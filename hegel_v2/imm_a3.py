"""A3: flat joint active IMM with immutable prequential reporting.

All ticks are one-based. The 7 scheduler states per (law, sensor) are idle
and a pending H or V in 1..3 ticks. The continuous approximation is a single
Gaussian per (law, sensor), tied across scheduler states. The discrete alarm
sums paths exactly under those IMM emission densities. See the conditional
filter reference below for a comparison with uncollapsed Gaussian histories.
"""

from collections import deque
import ctypes
import os
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from math import ceil, inf, isfinite, sqrt
from time import perf_counter, process_time

import numpy as np

from .contracts import (
    ALARM_CLASSES, ALPHA, DEV_BUNDLES, HOLD_COST, MAX_PROBES_PER_TICK, SIGMA_OBS,
    PROBE_IDS, DecisionReport, PublicStepView, certified_actions,
)
from .env import FAULTS, SPLIT_GRID, Environment, response
from .ledger import FeasibleHistoryLedger, OneSidedGroupLedger, PrequentialBandProposer

HAZARD = 1 / 192
WINDOW = 20
# Frozen development cutoff. Reproduce with calibrate_r0().
R0_ODDS_THRESHOLD = .30
_ROUND_OUT = 8*float(np.finfo(float).eps)
Q = np.diag([.005**2, .002**2])
R = SIGMA_OBS**2
LAWS = ((0., .5), (1.2, .5), (-1.2, .5), (.8, .5))
SPLITS = tuple((theta, k) for k in (.35, .65) for theta in (-1.2, 1.2))
SENSORS = {"id": (0., 1.), **FAULTS, "ramp+": (0., 1.), "ramp-": (0., 1.),
           "offset": (-.6, 1.), "discrepancy": (0., 1.)}
# A new instrument has its own affine prior. H switches carry the old sensor.
JUMP = np.diag([.01**2, .01**2])
BROAD_JUMP = np.diag([.25**2, .2**2])
_NODES, _WEIGHTS = np.polynomial.hermite.hermgauss(5)
_NODES *= np.sqrt(2.)
_WEIGHTS /= np.sqrt(np.pi)
_QUADRATURE = np.r_[_NODES, _WEIGHTS, HOLD_COST, ALPHA, R]
_QUADRATURE_PTR = _QUADRATURE.ctypes.data


@dataclass(frozen=True, slots=True)
class _State:
    weights: np.ndarray  # joint scheduler and mode probabilities
    mean: np.ndarray     # (n, 2)
    cov: np.ndarray      # (n, 2, 2)


def _edges(nh, nv, hazard):
    """Yield source, destination, probability, changed axes (H=1, V=2)."""
    n = nh * nv
    for i in range(n):
        h, v = divmod(i, nv)
        other_h = [a*nv + v for a in range(nh) if a != h]
        other_v = [h*nv + b for b in range(nv) if b != v]
        yield i, i, 1 - hazard, 0
        for lag in (2, 3, 5, 6):
            yield lag*n + i, (lag-1)*n + i, 1., 0
        for axis, dests, due, paired in ((1, other_h, 1, 4), (2, other_v, 4, 1)):
            for j in dests:
                p = hazard / (2 * len(dests))
                yield i, j, p / 2, axis
                for offset in range(3):
                    yield i, (paired + offset)*n + j, p / 8, axis
                yield due*n + i, j, 1 / len(dests), axis
        # Lag zero combines the two orders of initiation.
        for a in other_h:
            for b in other_v:
                yield i, a - v + b % nv, hazard / (8*len(other_h)*len(other_v)), 3


def _projection(mean, cov, z, variance):
    """Vectorized H=[1,z] innovation means, variances and P H^T."""
    cross = cov[:, :, 0] + cov[:, :, 1] * z[:, None]
    s = cross[:, 0] + cross[:, 1]*z + variance
    return mean[:, 0] + mean[:, 1]*z, s, cross


def _kalman(mean, cov, y, z, variance):
    mu, s, cross = _projection(mean, cov, z, variance)
    residual = y - mu
    gain = cross / s[:, None]
    a = np.eye(2) - gain[:, :, None] * np.column_stack((np.ones_like(z), z))[:, None, :]
    joseph = a @ cov @ a.transpose(0, 2, 1) + variance * gain[:, :, None] * gain[:, None, :]
    log_like = -.5 * (residual**2 / s + np.log(s))
    return mean + gain * residual[:, None], joseph, log_like


# Optional in-memory compilation fuses recurring operations on the small
# scheduler arrays. The NumPy implementations below remain the reference
# and are used on hosts without Linux memfd or a local C compiler.
_KERNEL = r"""
#include <math.h>
#include <string.h>

static void advance(int h, int v, double hazard, const double *p, double *out) {
    int n=h*v;
    double col[v], due[v];
    memset(col, 0, sizeof col);
    memset(due, 0, sizeof due);
    for (int i=0; i<n; i+=v) for (int j=0; j<v; j++) {
        col[j] += p[i+j];
        due[j] += p[n+i+j];
    }
    for (int i=0; i<n; i+=v) {
        double row=0, row_due=0, other=0;
        for (int j=0; j<v; j++) {
            row += p[i+j];
            row_due += p[4*n+i+j];
            other += col[j]-p[i+j];
        }
        for (int j=0; j<v; j++) {
            int a=i+j;
            double x=(col[j]-p[a])/(h-1), y=(row-p[a])/(v-1);
            out[a] = (1-hazard)*p[a] + (hazard*.25*x + (due[j]-p[n+a])/(h-1))
                   + (hazard*.25*y + (row_due-p[4*n+a])/(v-1))
                   + hazard*(other-(col[j]-p[a]))/(8*(h-1)*(v-1));
            out[n+a] = p[2*n+a] + hazard*.0625*y;
            out[2*n+a] = p[3*n+a] + hazard*.0625*y;
            out[3*n+a] = hazard*.0625*y;
            out[4*n+a] = p[5*n+a] + hazard*.0625*x;
            out[5*n+a] = p[6*n+a] + hazard*.0625*x;
            out[6*n+a] = hazard*.0625*x;
        }
    }
}

/* The two one-axis survivor sums avoid materializing 28 scheduler rows
   at each step. Forbid V: only an initial due H can fire in the first
   three ticks, and only a not-yet-due V can remain in the final three.
   The other axis is symmetric. Emissions already include normalization. */
void survivors(int h, int v, double hazard, int k, const double *initial,
               const double *e, double *out, const double *total) {
    int n=h*v;
    double *none=out, *H=out+n, *V=out+2*n, *both=out+3*n;
    double pre[n], tailH[n], tailV[n];
    for (int a=0; a<n; a++) {
        none[a]=H[a]=V[a]=initial[a];
        pre[a]=1.;
        tailH[a]=tailV[a]=0.;
    }
    for (int t=0; t<k; t++, e+=n) {
        double col[v], due[v];
        memset(col,0,sizeof col);
        memset(due,0,sizeof due);
        const double *ph=initial+((t<3) ? t+1 : 0)*n;
        const double *pv=initial+((t<3) ? t+4 : 0)*n;
        for (int i=0; i<n; i+=v) for (int j=0; j<v; j++) {
            col[j]+=H[i+j];
            if (t<3) due[j]+=pre[i+j]*ph[i+j];
        }
        for (int i=0; i<n; i+=v) {
            double row=0, delayed=0;
            for (int a=i; a<i+v; a++) {
                row+=V[a];
                if (t<3) delayed+=pre[a]*pv[a];
            }
            for (int j=0; j<v; j++) {
                int a=i+j;
                double x=(col[j]-H[a])/(h-1), y=(row-V[a])/(v-1);
                double u=(1-hazard)*H[a]+hazard*.25*x;
                double w=(1-hazard)*V[a]+hazard*.25*y;
                if (t<3) {
                    u+=(due[j]-pre[a]*ph[a])/(h-1);
                    w+=(delayed-pre[a]*pv[a])/(v-1);
                    pre[a]*=e[a];
                }
                if (t>=k-3) {
                    double pending=hazard*(4-k+t)/16;
                    tailH[a]=(tailH[a]+pending*x)*e[a];
                    tailV[a]=(tailV[a]+pending*y)*e[a];
                }
                none[a]*=(1-hazard)*e[a];
                H[a]=u*e[a];
                V[a]=w*e[a];
            }
        }
    }
    for (int a=0; a<n; a++) {
        if (k<3) {
            double pending=0.;
            for (int lag=k+1; lag<=3; lag++)
                pending+=initial[lag*n+a]+initial[(lag+3)*n+a];
            pending*=pre[a];
            none[a]+=pending;
            H[a]+=pending;
            V[a]+=pending;
        }
        H[a]=fmax(0.,H[a]+tailH[a]-none[a]);
        V[a]=fmax(0.,V[a]+tailV[a]-none[a]);
        both[a]=fmax(0.,total[a]-none[a]-H[a]-V[a]);
    }
}

/* Each factored row stores 7*n weights, 2*v means, 4*v covariance
   entries, then n emission likelihoods. */
static void forecast(int h, int v, double hazard, const double *reset,
                     const double *P0, const double *drift, const double *w,
                     const double *mu, const double *P, double *out) {
    int n=h*v;
    double *m=out+7*n, *cov=m+2*v;
    advance(h, v, hazard, w, out);
    for (int j=0; j<v; j++) {
        double kept=0, mass=0;
        for (int i=j; i<n; i+=v) {
            kept += (1-9*hazard/16)*w[i] + w[n+i] + w[2*n+i] + w[3*n+i]
                  + w[5*n+i] + w[6*n+i];
            for (int a=0; a<7; a++) mass += out[a*n+i];
        }
        double b=mass ? fmin(1.,kept/mass) : 0.;
        for (int x=2*j; x<2*j+2; x++) {
            m[x]=reset[x]+b*(mu[x]-reset[x]);
            for (int y=2*j; y<2*j+2; y++) {
                int a=2*x+y%2;
                cov[a]=b*P[a]+(1-b)*(P0[a]+b*(mu[x]-reset[x])*(mu[y]-reset[y]));
                if (x==y) cov[a] += x%2 ? .002*.002 : .005*.005;
            }
        }
        if (fabs(m[2*j])<.4) m[2*j]+=drift[j];
    }
}

static void marginal(int n, const double *p, double *mass) {
    for (int j=0; j<n; j++) {
        double sum=0;
        for (int a=0; a<7; a++) sum+=p[a*n+j];
        mass[j]=sum;
    }
}

static void condition(int n, double *w, double *ll) {
    double mass[n], peak=-INFINITY, sum=0;
    marginal(n, w, mass);
    for (int i=0; i<n; i++) if (mass[i]>0 && ll[i]>peak) peak=ll[i];
    for (int i=0; i<n; i++) ll[i]=mass[i]>0 ? exp(ll[i]-peak) : 0;
    for (int a=0; a<7*n; a+=n)
        for (int i=0; i<n; i++) sum+=(w[a+i]*=ll[i]);
    for (int a=0; a<7*n; a++) w[a]/=sum;
}

void measure(int h, int v, double y, const double *law, double anchor,
                    double noise, double *w) {
    int n=h*v;
    double *m=w+7*n, *P=m+2*v, ll[n], a[n], b[n], s[n], u[n], d[n];
    int count=law ? n : v;
    for (int i=0; i<count; i++) {
        int j=i%v;
        double z=law ? law[i/v] : anchor;
        double err=y-(m[2*j]+m[2*j+1]*z);
        a[i]=P[4*j]+P[4*j+1]*z;
        b[i]=P[4*j+2]+P[4*j+3]*z;
        s[i]=noise+a[i]+b[i]*z;
        u[i]=a[i]*err/s[i];
        d[i]=b[i]*err/s[i];
        ll[i]=-.5*(err*err/s[i]+log(s[i]));
    }
    if (!law) {
        for (int i=v; i<n; i+=v) memcpy(ll+i,ll,v*sizeof(double));
        for (int j=0; j<v; j++) {
            m[2*j]+=u[j]; m[2*j+1]+=d[j];
            // Joseph form for each shared, known-design sensor update.
            double *c=P+4*j, g=a[j]/s[j], k=b[j]/s[j];
            double A=1-g, B=-g*anchor, C=-k, D=1-k*anchor;
            double x=A*c[0]+B*c[2], z=A*c[1]+B*c[3];
            double r=C*c[0]+D*c[2], t=C*c[1]+D*c[3];
            c[0]=x*A+z*B+noise*g*g;
            c[1]=c[2]=x*C+z*D+noise*g*k;
            c[3]=r*C+t*D+noise*k*k;
        }
    }
    condition(n,w,ll);
    if (!law) return;
    double p[n];
    marginal(n,w,p);
    for (int j=0; j<v; j++) {
        double mass=0, du=0, dd=0, xx=0, xy=0, yy=0;
        for (int i=j; i<n; i+=v) {
            mass+=p[i]; du+=p[i]*u[i]; dd+=p[i]*d[i];
        }
        if (!mass) continue;
        du/=mass; dd/=mass;
        for (int i=j; i<n; i+=v) {
            double x=u[i]-du, y1=d[i]-dd;
            xx += p[i]*(x*x-a[i]*a[i]/s[i]);
            xy += p[i]*(x*y1-a[i]*b[i]/s[i]);
            yy += p[i]*(y1*y1-b[i]*b[i]/s[i]);
        }
        m[2*j]+=du; m[2*j+1]+=dd;
        P[4*j]+=xx/mass;
        P[4*j+1]=P[4*j+2]+=xy/mass;
        P[4*j+3]+=yy/mass;
    }
}

/* Each tape row contains Y and audit (NaN for either missing), two [level,value]
   pairs (-1 designates the boundary), H atoms and boundary atoms. */
void replay(int h, int v, double hazard, int k, const double *reset,
            const double *P0, const double *drift, const double *w,
            const double *mu, const double *P, const double *tape,
            double *out, double sd, double ref, double obs, double *scratch,
            const double *start, int previous, int window) {
    int n=h*v, stride=8*n+6*v;
    double *rows=out;
    if (!k) { forecast(h,v,hazard,reset,P0,drift,w,mu,P,out); return; }
    for (int t=0; t<k; t++, tape+=6+2*h, out+=stride) {
        double prior[n], ll[n], *e=out+stride-n;
        forecast(h,v,hazard,reset,P0,drift,w,mu,P,out);
        marginal(n,out,prior);
        for (int a=2; a<=4; a+=2) if (!isnan(tape[a])) {
            int boundary=tape[a]<0.;
            measure(h,v,tape[a+1],boundary ? tape+6+h : NULL,tape[a],
                    boundary ? obs : ref,out);
        }
        int clean=!isnan(tape[1]);
        if (clean) {
            for (int i=0; i<n; i++) {
                double err=(tape[6+i/v]-tape[1])/sd;
                ll[i]=-.5*err*err;
            }
            condition(n,out,ll);
        }
        if (t==k-1) memcpy(out+stride,out,(stride-n)*sizeof(double));
        if (!isnan(tape[0]))
            measure(h,v,tape[0],clean ? NULL : tape+6,tape[1],obs,out);
        marginal(n,out,e);
        for (int i=0; i<n; i++) e[i]=prior[i]>0 ? e[i]/prior[i] : 0.;
        w=out; mu=w+7*n; P=mu+2*v;
    }
    forecast(h,v,hazard,reset,P0,drift,w,mu,P,out+stride);
    if (scratch) {
        // Shift only finalized emissions. Overwrite every changed suffix
        // likelihood and select the corrected incoming scheduler checkpoint.
        int prior_count=previous<window ? previous : window-1;
        int kept=prior_count-k;
        if (kept>0 && previous>=window)
            memmove(scratch,scratch+n,kept*n*sizeof(double));
        if (kept<0) start=rows+(-kept-1)*stride;
        for (int i=kept>0 ? kept : 0; i<prior_count; i++)
            memcpy(scratch+i*n,rows+(i-kept+1)*stride-n,n*sizeof(double));
        double *classes=scratch+n*window, *weights=classes+4*n;
        marginal(n,out+stride,weights);
        survivors(h,v,hazard,prior_count+1,start,scratch,classes,weights);
        // Aggregate the unobstructed pre-probe forecast while it is hot.
        // The mode tags come from the sensor definitions, including drift.
        double *masses=weights+n, *law=masses+4, *lr=law+h, *tags=lr+1;
        for (int f=0; f<4; f++) {
            masses[f]=0.;
            for (int j=0; j<n; j++) masses[f]+=classes[f*n+j];
        }
        for (int i=0; i<h; i++) {
            law[i]=0.;
            for (int j=i*v; j<i*v+v; j++) law[i]+=weights[j];
        }
        double jump=0., ramp=0., old_jump=0., old_ramp=0.;
        for (int i=0; i<7*n; i+=v) for (int j=0; j<v; j++) {
            if (tags[j]>0.) { jump+=w[i+j]; old_jump+=out[i+j]; }
            if (tags[j]<0.) { ramp+=w[i+j]; old_ramp+=out[i+j]; }
        }
        *lr=(log(fmax(1e-300,jump))-log(fmax(1e-300,ramp)))-
            (log(fmax(1e-300,old_jump))-log(fmax(1e-300,old_ramp)));
    }
}

static double risk(int h, const double *atoms, const int *order, const double *p,
                   int nt, const double *cuts, double q, double lo, double hi,
                   double hold, double alpha) {
    double mean=0, var=0, cdf=0, mag=1.;
    for (int i=0; i<h; i++) { mean+=p[i]*atoms[i]; mag=fmax(mag,fabs(atoms[i])); }
    for (int i=0; i<h; i++) var+=p[i]*(atoms[i]-mean)*(atoms[i]-mean);
    double radius=q*fmax(.05,sqrt(var)) + 8*__DBL_EPSILON__*mag;
    lo=fmin(lo,mean-radius);
    hi=fmax(hi,mean+radius);
    for (int a=0; a<h; a++) {
        int i=order[a];
        cdf+=p[i];
        if (cdf>=alpha/2.) lo=fmin(lo,atoms[i]);
        if (cdf>=1.-alpha/2.) { hi=fmax(hi,atoms[i]); break; }
    }
    double loss=0.;
    for (int t=0; t<nt; t++) {
        double c=cuts[t];
        if (lo<=c && c<hi) loss+=hold;
        else if (atoms[order[0]]<=c && c<atoms[order[h-1]])
            for (int i=0; i<h; i++) if ((lo>c)!=(atoms[i]>c)) loss+=p[i];
    }
    return loss/nt;
}

static double entropy(double *p) {
    double val=0.;
    for (int i=0; i<4; i++) if (p[i]>0.) val-=p[i]*log(p[i]);
    return val;
}

/* The decision and diagnostic objectives share each quadrature likelihood.
   The only approximation here drops generators below 1e-4, never hypotheses
   in the conditional posterior. */
void probe(int h, int v, int factored, const double *m, const double *P,
           const double *weights, const double *classes, const double *atoms,
           const double *boundary, const double *cuts, int nt, const double *gh,
           double q, double lo, double hi, int steps, double tariff, double ref,
           double *result) {
    int n=h*v, order[h];
    double law[h], prior[4]={0}, active=0.;
    for (int i=0; i<h; i++) {
        int a=i;
        while (a && atoms[order[a-1]]>atoms[i]) { order[a]=order[a-1]; a--; }
        order[a]=i;
        law[i]=0.;
        for (int j=i*v; j<(i+1)*v; j++) {
            law[i]+=weights[j];
            if (weights[j]>=1e-4) active+=weights[j];
            if (classes) for (int b=0; b<4; b++) prior[b]+=classes[b*n+j];
        }
    }
    double base=isfinite(q) && !(isinf(lo) && lo<0 && isinf(hi) && hi>0)
        ? risk(h,atoms,order,law,nt,cuts,q,lo,hi,gh[10],gh[11]) : 0.;
    int decision=base*steps>tariff;
    result[6]=decision;
    if (!decision && !classes) return;
    double initial=entropy(prior);
    for (int b=0; b<3; b++) {
        double mu[n], sd[n], err=0., uncertainty=0.;
        for (int j=0; j<n; j++) {
            int a=factored ? j%v : j;
            double z=b==2 ? boundary[j] : (double)b;
            mu[j]=m[2*a]+z*m[2*a+1];
            sd[j]=sqrt(P[4*a]+z*P[4*a+1]+z*(P[4*a+2]+z*P[4*a+3])+
                       (b==2 ? gh[12] : ref));
        }
        for (int j=0; j<n; j++) if (weights[j]>=1e-4) for (int a=0; a<5; a++) {
            double y=mu[j]+sd[j]*gh[a], weight=weights[j]*gh[a+5]/active;
            double norm=0., alarms[4]={0};
            for (int i=0; i<h; i++) {
                law[i]=0.;
                for (int x=i*v; x<(i+1)*v; x++) {
                    double d=(y-mu[x])/sd[x], like=exp(-.5*d*d)/sd[x];
                    law[i]+=like*weights[x];
                    if (classes) for (int f=0; f<4; f++) alarms[f]+=like*classes[f*n+x];
                }
                norm+=law[i];
            }
            if (decision) {
                for (int i=0; i<h; i++) law[i]/=norm;
                err+=weight*risk(h,atoms,order,law,nt,cuts,q,lo,hi,gh[10],gh[11]);
            }
            if (classes) {
                norm=alarms[0]+alarms[1]+alarms[2]+alarms[3];
                for (int f=0; f<4; f++) alarms[f]/=norm;
                uncertainty+=weight*entropy(alarms);
            }
        }
        result[b]=steps*(base-err)-tariff;
        result[3+b]=initial-uncertainty;
    }
}
"""


def _load_kernel():
    if not hasattr(os, "memfd_create"):
        return None
    try:
        fd = os.memfd_create("hegel-imm")
        try:
            path = f"/proc/self/fd/{fd}"
            subprocess.run(["cc", "-std=c99", "-O3", "-march=native", "-fPIC", "-pipe", "-shared",
                            "-ffp-contract=off", "-x", "c", "-", "-lm", "-o", path],
                           input=_KERNEL.encode(), check=True, pass_fds=(fd,),
                           capture_output=True)
            kernel = ctypes.CDLL(path)
        finally:
            os.close(fd)
    except (OSError, subprocess.CalledProcessError):
        return None
    head = [ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int]
    kernel.survivors.argtypes = head + [ctypes.c_void_p]*4
    kernel.survivors.restype = None
    kernel.replay.argtypes = (head + [ctypes.c_void_p]*8 + [ctypes.c_double]*3
                              + [ctypes.c_void_p]*2 + [ctypes.c_int]*2)
    kernel.replay.restype = None
    I, D, P = ctypes.c_int, ctypes.c_double, ctypes.c_void_p
    kernel.probe.argtypes = [I, I, I, P, P, P, P, P, P, P, I, P, D, D, D, I, D, D, P]
    kernel.probe.restype = None
    kernel.measure.argtypes = [I, I, D, P, D, D, P]
    kernel.measure.restype = None
    return kernel


_native = _load_kernel()


class _Transition:
    """Matrix-free action of the scheduler, including its two projections.

    Only the idle state initiates a pair. A pending switch is deterministic
    until due and then changes exactly one axis. Uniform off-diagonal draws
    are a column/row sum minus the local element, even for moment columns.
    """
    def __init__(self, model, kind):
        self.model, self.kind = model, kind
        self.shape = {"transition": (model.size, model.size),
                      "carry": (model.n, model.size),
                      "flagged": (4*model.size, 4*model.size)}[kind]

    def __matmul__(self, values):
        m = self.model
        x = np.asarray(values, dtype=float)
        if x.shape[0] != self.shape[1]:
            raise ValueError("wrong number of scheduler states")
        extra = x.shape[1:]
        if self.kind == "carry":
            p = x.reshape(7, m.nh, m.nv, *extra)
            y = p[0]*(1-m.hazard) + p[2] + p[3] + p[5] + p[6]
            moved = p[1] + (7*m.hazard/16)*p[0]
            y += (moved.sum(0, keepdims=True)-moved)/(m.nh-1)
            return y.reshape(m.n, *extra)
        flags = self.kind == "flagged"
        p = x.reshape(4 if flags else 1, 7, m.nh, m.nv, *extra)
        y = np.zeros_like(p)
        idle = p[:, 0]
        y[:, 0] = idle*(1-m.hazard)
        y[:, 1:3] = p[:, 2:4]
        y[:, 4:6] = p[:, 5:7]
        for axis, due, pending in ((1, 1, 4), (2, 4, 1)):
            size = idle.shape[axis]
            change = (idle.sum(axis, keepdims=True)-idle)/(size-1)
            forced = (p[:, due].sum(axis, keepdims=True)-p[:, due])/(size-1)
            if axis == 1:
                both = (change.sum(2, keepdims=True)-change)*(m.hazard/(8*(m.nv-1)))
            for old in range(len(p)):
                target = y[old | axis if flags else 0]
                target[0] += forced[old] + (m.hazard/4)*change[old]
                target[pending:pending+3] += (m.hazard/16)*change[old]
        y[-1, 0] += both.sum(0)
        return y.reshape(self.shape[0], *extra)


class JointIMM:
    """Matrix-free transition kernel. Mode order is law-major, then sensor."""

    def __init__(self, laws=LAWS, sensors=tuple(SENSORS), hazard=HAZARD):
        self.laws, self.sensors = tuple(laws), tuple(sensors)
        nh, nv = len(laws), len(sensors)
        if min(nh, nv) < 2 or not 0 < hazard < 1:
            raise ValueError("expected multiple laws and sensors and a proper hazard")
        self.nh, self.nv, self.n = nh, nv, nh * nv
        self.hazard = hazard
        self.sensor_index = np.tile(np.arange(nv), nh)
        self._levels = (np.zeros(self.n), np.ones(self.n))
        self.size = 7*self.n
        self.names = self.sensors * nh
        self.reset_mean = np.array([SENSORS[k] for k in self.names])
        self.reset_cov = np.array([BROAD_JUMP if k == "discrepancy" else JUMP for k in self.names])
        self.drift = np.array([{"ramp+": .4/12, "ramp-": -.4/12}.get(k, 0.)
                               for k in self.names])
        self._reset_ptrs = (self.reset_mean.ctypes.data, self.reset_cov.ctypes.data,
                            self.drift.ctypes.data)
        self.transition = _Transition(self, "transition")
        self.carry = _Transition(self, "carry")
        self.flagged = _Transition(self, "flagged")

    @property
    def edges(self):
        # Enumeration is needed only by the small exact path reference.
        return tuple(_edges(self.nh, self.nv, self.hazard))

    def initial(self, factored=False):
        w = np.zeros(self.size)
        w[0] = 1.
        count = self.nv if factored else self.n
        return _State(w, self.reset_mean[:count].copy(),
                      np.broadcast_to(Q, (count, 2, 2)).copy())

    def targets(self, x, xi):
        return np.array([response(x, theta, kappa, xi if theta == 0 else 0.)
                         for theta, kappa in self.laws])

    def marginal(self, state):
        return state.weights.reshape(7, self.n).sum(axis=0)

    def predict(self, state):
        """Moment-match after instrument resets, including between-mean variance."""
        n = self.n
        w = self.transition @ state.weights
        total = w.reshape(7, n).sum(axis=0)
        # Accumulate E[u] and E[P + uu^T] on all sensor-preserving edges.
        m = state.mean
        second = state.cov + m[:, :, None]*m[:, None, :]
        stats = np.column_stack((np.ones(n), m, second.reshape(n, 4)))
        # H switches reuse the source V. Collapse lags before multiplying
        # by sufficient statistics, avoiding a tiled (7*n, 7) allocation.
        p = state.weights.reshape(7, n)
        same = (1-self.hazard)*p[0] + p[2] + p[3] + p[5] + p[6]
        change = p[1] + (7*self.hazard/16)*p[0]
        altered = (change[:, None]*stats).reshape(self.nh, self.nv, 7)
        kept = same[:, None]*stats + ((altered.sum(0)-altered)/(self.nh-1)).reshape(n, 7)
        kept /= np.where(total > 0, total, 1.)[:, None]
        reset = 1 - kept[:, 0]
        r = self.reset_mean
        mean = kept[:, 1:3] + reset[:, None]*r
        cov = kept[:, 3:].reshape(n, 2, 2) + reset[:, None, None]*(
            self.reset_cov + r[:, :, None]*r[:, None, :])
        cov += Q - mean[:, :, None]*mean[:, None, :]
        mean[:, 0] += np.where(abs(mean[:, 0]) < .4, self.drift, 0.)
        return _State(w, mean, cov)

    def _native_replay(self, prior, frames, sd, reference_noise, engine=None):
        """Batch the corrected suffix, retaining a checkpoint before each Y."""
        n, v, k = self.n, self.nv, len(frames)
        if (prior.weights.shape != (self.size,) or prior.mean.shape != (v, 2)
                or prior.cov.shape != (v, 2, 2)):
            raise ValueError("expected factored state")
        scratch = start = None
        previous = 0
        if engine is not None and 1 <= k <= 32:
            if not hasattr(engine, "_replay_tape"):
                engine._replay_tape = np.empty((32, 6+2*self.nh))
                engine._replay_tape_ptr = engine._replay_tape.ctypes.data
                work = engine._replay_work = np.ones((WINDOW+5)*n+5+self.nh+v)
                engine._replay_work_ptr = work.ctypes.data
                engine._replay_classes = work[WINDOW*n:(WINDOW+4)*n].reshape(4,n)
                engine._replay_weights = work[(WINDOW+4)*n:(WINDOW+5)*n]
                # Only cache addresses of fixed buffers owned for the
                # engine's lifetime. Posterior values change every tick.
                engine._replay_ptrs = {id(a): a.ctypes.data for a in
                                       (engine._replay_classes, engine._replay_weights)}
                extra = work[(WINDOW+5)*n:]
                engine._replay_masses = extra[:4]
                engine._replay_law = extra[4:4+self.nh]
                extra[-v:] = [0 if s == "id" else -1 if s in ("ramp+","ramp-") else 1
                              for s in self.sensors]
            previous = frames[-1].tick
            first = engine.frames[-min(WINDOW-1, len(engine.frames))]
            start = engine._address(first.prior.weights)
            scratch = engine._replay_work_ptr
            tape = engine._replay_tape
            tape_ptr = engine._replay_tape_ptr
            if k == 2 and not hasattr(engine, "_fast_rows"):
                # One slot per age in the rollback buffer plus two for
                # yesterday's and today's forecast. Cache the NumPy views
                # and addresses along with their owning storage. No public
                # prediction or ledger entry refers to these private rows.
                engine._fast_rows = []
                a, b = self.size, self.size+2*v
                for _ in range(engine.frames.maxlen+2):
                    block = np.empty((4, 8*n+6*v))
                    states = tuple(_State(row[:a], row[a:b].reshape(v,2),
                                          row[b:-n].reshape(v,2,2)) for row in block)
                    for state in (states[0], states[3]):
                        for array in (state.weights, state.mean, state.cov):
                            engine._replay_ptrs[id(array)] = array.ctypes.data
                    engine._fast_rows.append((block.ctypes.data, states,
                                              block[0,-n:], block[1,-n:]))
        elif k:
            tape = np.empty((k, 6+2*self.nh))
            tape_ptr = tape.ctypes.data
        if k:
            tape[:k, 2:6:2] = np.nan
            for row, frame in zip(tape, frames):
                row[0] = frame.y
                row[1] = frame.audit
                row[6:6+self.nh] = frame.atoms
                for a, probe in enumerate(frame.probes):
                    if probe.value is not None:
                        if probe.probe_id == "boundary_1":
                            row[6+self.nh:] = frame.boundary
                            row[2+2*a] = -1.
                        else:
                            row[2+2*a] = float(probe.probe_id == "std_1")
                        row[3+2*a] = probe.value
        if scratch is not None and k == 2:
            ptr, states, first_ll, last_ll = engine._fast_rows[previous % len(engine._fast_rows)]
            _native.replay(self.nh, v, self.hazard, k, *self._reset_ptrs,
                           engine._address(prior.weights), engine._address(prior.mean),
                           engine._address(prior.cov), tape_ptr, ptr, sd,
                           reference_noise**2, R, scratch, start, previous, WINDOW)
            frames[0].prior, frames[0].likelihood = prior, first_ll
            frames[1].prior, frames[1].likelihood = states[0], last_ll
            engine._prepared_prediction = states[3]
            return states[1], states[2], states[3]
        rows = np.empty((k+2 if k else 1, 8*n+6*v))
        w = np.ascontiguousarray(prior.weights, dtype=np.float64)
        m = np.ascontiguousarray(prior.mean, dtype=np.float64)
        p = np.ascontiguousarray(prior.cov, dtype=np.float64)
        _native.replay(self.nh, v, self.hazard, k, *self._reset_ptrs,
                       w.ctypes.data, m.ctypes.data, p.ctypes.data,
                       tape_ptr if k else None, rows.ctypes.data,
                       sd, reference_noise**2, R, scratch, start, previous, WINDOW)
        post = prior
        a, b = self.size, self.size+2*v
        for frame, row in zip(frames, rows):
            frame.prior = post
            frame.likelihood = row[-n:]
            post = _State(row[:a], row[a:b].reshape(v, 2), row[b:-n].reshape(v, 2, 2))
        row = rows[-1]
        predicted = _State(row[:a], row[a:b].reshape(v, 2), row[b:-n].reshape(v, 2, 2))
        if scratch is not None:
            engine._prepared_prediction = predicted
        if not k:
            return prior, None, predicted
        row = rows[-2]
        before = _State(row[:a], row[a:b].reshape(v, 2), row[b:-n].reshape(v, 2, 2))
        return post, before, predicted

    def predict_factored(self, state):
        """Mix each sensor once, marginalizing all H-only transitions first."""
        if _native is not None and self.n <= 512:
            return self._native_replay(state, (), .01, SIGMA_OBS)[2]
        n = self.nv
        weights = self.transition @ state.weights
        p = state.weights.reshape(7, self.nh, n).sum(axis=1)
        # An idle V switch (alone or paired) and a due V start afresh.
        carried = (1 - 9*self.hazard/16)*p[0] + p[1] + p[2] + p[3] + p[5] + p[6]
        total = weights.reshape(-1, n).sum(axis=0)
        b = np.divide(carried, total, where=total > 0, out=np.zeros(n)).clip(0., 1.)
        d = state.mean - self.reset_mean[:n]
        mean = self.reset_mean[:n] + b[:, None]*d
        cov = (Q + b[:, None, None]*state.cov +
               (1-b)[:, None, None]*(self.reset_cov[:n] +
                 b[:, None, None]*d[:, :, None]*d[:, None, :]))
        mean[:, 0] += np.where(abs(mean[:, 0]) < .4, self.drift[:n], 0.)
        return _State(weights, mean, cov)

    def read_factored(self, state, value, z, variance=R):
        """One shared Kalman observation per V for clean anchors/standards.

        For an unaudited reading each H implies a different innovation.
        Project each law, then average its Gaussian correction and between-
        law variance conditional on V. No joint Gaussian bank is stored.
        """
        n = self.nv
        if np.ndim(z) == 0:
            mean, cov, ll = _kalman(state.mean, state.cov, value, np.full(n, z), variance)
            return self.condition(_State(state.weights, mean, cov), np.tile(ll, self.nh))
        z = np.asarray(z)
        if z.size == self.n:
            z = z.reshape(self.nh, n)[:, 0]
        z = z.reshape(self.nh, 1)
        a = state.cov[:, 0, 0] + state.cov[:, 0, 1]*z
        b = state.cov[:, 1, 0] + state.cov[:, 1, 1]*z
        s = variance + a + b*z
        residual = value - state.mean[:, 0] - state.mean[:, 1]*z
        ll = -.5*(np.square(residual)/s + np.log(s))
        post = self.condition(state, ll.ravel())
        p = self.marginal(post).reshape(-1, n)
        total = p.sum(axis=0)
        p /= np.where(total > 0, total, 1.)
        u, v = a*residual/s, b*residual/s
        du, dv = (p*u).sum(0), (p*v).sum(0)
        u -= du
        v -= dv
        cov = state.cov.copy()
        cov[:, 0, 0] += (p*(u*u-a*a/s)).sum(0)
        cov[:, 1, 0] += (p*(u*v-a*b/s)).sum(0)
        cov[:, 0, 1] = cov[:, 1, 0]
        cov[:, 1, 1] += (p*(v*v-b*b/s)).sum(0)
        return _State(post.weights, state.mean + np.column_stack((du, dv)), cov)

    def replay_factored(self, prior, frames, sd=.01, reference_noise=SIGMA_OBS,
                        forecast_next=False, engine=None):
        """Recompute all readings and priors from the first altered frame."""
        if _native is not None and self.n <= 512:
            result = self._native_replay(prior, frames, sd, reference_noise, engine)
            return result if forecast_next else result[:2]
        state = prior
        for frame in frames:
            frame.prior = state
            predicted = state = self.predict_factored(state)
            for probe in frame.probes:
                if probe.value is not None:
                    boundary = probe.probe_id == "boundary_1"
                    z = frame.boundary if boundary else float(probe.probe_id == "std_1")
                    state = self.read_factored(state, probe.value, z,
                                               R if boundary else reference_noise**2)
            z = frame.atoms
            if frame.audit is not None:
                ll = -.5*((z-frame.audit)/sd)**2
                state = self.condition(state, ll.repeat(self.nv))
                z = frame.audit
            before = state
            if frame.y is not None:
                state = self.read_factored(state, frame.y, z)
            p = self.marginal(predicted)
            frame.likelihood = np.divide(self.marginal(state), p, out=np.zeros_like(p), where=p > 0)
        if forecast_next:
            return state, before, self.predict_factored(state)
        return state, before

    def condition(self, state, log_like):
        p = self.marginal(state)
        scale = np.max(log_like[p > 0])
        like = np.exp(np.where(p > 0, log_like - scale, -np.inf))
        w = state.weights.reshape(7, self.n) * like
        return _State((w / w.sum()).ravel(), state.mean, state.cov)

    def read(self, state, value, z, variance=R):
        mean, cov, ll = _kalman(state.mean, state.cov, value, z, variance)
        return self.condition(_State(state.weights, mean, cov), ll)

    def alarm_masses(self, initial, emissions):
        """Forward sum from immediately before the window. No hazard reset."""
        return self.alarm_joint(initial.weights, tuple(emissions)).sum(1)

    def alarm_joint(self, initial, emissions):
        p = np.zeros(4*self.size)
        p[:self.size] = initial
        for likelihood in emissions:
            p = self.flagged @ p
            p.reshape(-1, self.n)[:] *= likelihood
            p /= p.sum()
        return p.reshape(4, 7, self.n).sum(axis=1)


@dataclass(frozen=True, slots=True)
class ReferenceGap:
    paths: int
    discarded_mass: float
    max_probability_gap: float
    max_mean_gap: float
    max_alarm_gap: float
    min_positive_gain: float
    max_negative_gain: float


def exact_conditional_filter_reference(
    samples=((.9, .53), (.2, .07), (.86, -.49), (.91, -.56), (.75, -.72), (.8, -.85)),
) -> ReferenceGap:
    """Enumerate all (A/B x identity/polarity) histories for 1..8 (x,Y) pairs.

    Compare after *each* observation, including the least likely joint modes.
    No beam or resampling. The continuous gap is the maximum componentwise
    difference of conditional (b,g) means, not a pooled gain estimate.
    """
    if not 1 <= len(samples) <= 8:
        raise ValueError("reference horizon must be in 1..8")
    model = JointIMM(LAWS[:2], ("id", "polarity"))
    initial = approx = model.initial()
    src, dst, chance, bits = (np.array(c) for c in zip(*sorted(model.edges)))
    lengths = np.bincount(src)
    starts = np.cumsum(lengths) - lengths
    path, flag, mass = np.zeros(1, int), np.zeros(1, int), np.ones(1)
    mean, cov = initial.mean[:1], initial.cov[:1]
    prob_gap = mean_gap = alarm_gap = 0.
    pos, neg = inf, -inf
    emissions = []
    for x, y in samples:
        # Expand the outgoing edge list of every path, including duplicates
        # when histories enter the same mode by different routes.
        counts = lengths[path]
        parent = np.repeat(np.arange(len(path)), counts)
        offsets = np.cumsum(counts) - counts
        edge = np.arange(len(parent)) + (starts[path] - offsets)[parent]
        path = dst[edge]
        j = path % model.n
        flag = flag[parent] | bits[edge]
        reset = (bits[edge] & 2) != 0
        mean = np.where(reset[:, None], model.reset_mean[j], mean[parent])
        cov = np.where(reset[:, None, None], model.reset_cov[j], cov[parent]) + Q
        z = model.targets(x, 0.).repeat(model.nv)
        mean, cov, ll = _kalman(mean, cov, y, z[j], R)
        mass = mass[parent] * chance[edge] * np.exp(ll - ll.max())
        mass /= mass.sum()
        exact = np.bincount(j, mass, minlength=model.n)
        moments = np.column_stack([np.bincount(j, mass*u, minlength=model.n) for u in mean.T])
        exact_flags = np.bincount(flag, mass, minlength=4)

        predicted = model.predict(approx)
        approx = model.read(predicted, y, z)
        posterior = model.marginal(approx)
        emissions.append(posterior / model.marginal(predicted))
        alarms = model.alarm_masses(initial, emissions)
        prob_gap = max(prob_gap, np.max(abs(exact - posterior)))
        live = exact > 0
        conditional = moments[live] / exact[live, None]
        mean_gap = max(mean_gap, np.max(abs(conditional - approx.mean[live])))
        alarm_gap = max(alarm_gap, np.max(abs(alarms - exact_flags)))
        pos = min(pos, approx.mean[::2, 1].min())
        neg = max(neg, approx.mean[1::2, 1].max())
    return ReferenceGap(len(path), 0., float(prob_gap), float(mean_gap),
                        float(alarm_gap), float(pos), float(neg))


def _single_band(prob, atoms, q):
    """Scalar readout for a single issue, without row-sized scratch arrays."""
    z = atoms.tolist()
    p = prob.tolist()
    mean = float(prob @ atoms)
    if len(z) == 4:
        var = (p[0]*(z[0]-mean)**2 + p[1]*(z[1]-mean)**2
               + p[2]*(z[2]-mean)**2 + p[3]*(z[3]-mean)**2)
    else:
        var = sum(w*(x-mean)**2 for w, x in zip(p, z))
    sd = sqrt(var)
    radius = max(.05, sd)*q + _ROUND_OUT*max(1., abs(min(z)), abs(max(z)))
    lo, hi = mean-radius, mean+radius
    dominant = max(p)
    if dominant > 1 - ALPHA/2:
        mode = z[p.index(dominant)]
        return mean, sd, min(lo, mode), max(hi, mode)
    cdf = 0.
    for i in sorted(range(len(z)), key=z.__getitem__):
        cdf += p[i]
        if cdf >= ALPHA/2:
            lo = min(lo, z[i])
        if cdf >= 1-ALPHA/2:
            hi = max(hi, z[i])
            break
    return mean, sd, float(lo), float(hi)


def _single_risk(prob, atoms, thresholds, q, mandatory):
    _, _, lo, hi = _single_band(prob, atoms, q)
    lo, hi = min(lo, mandatory[0]), max(hi, mandatory[1])
    z = atoms.tolist()
    p = prob.tolist()
    # Away from a crossing, even a bad draw cannot change the action.
    left, right = min(z), max(z)
    total = 0.
    for c in thresholds:
        if lo <= c < hi:
            total += HOLD_COST
        elif left <= c < right:
            total += sum(w for w, x in zip(p, z) if (x > c) != (lo > c))
    return total/len(thresholds)


def _bands(prob, atoms, q, order=None):
    """Invert the clean discrete mixture CDF and hull with the score proposal.

    Rows index alternative probe outcomes. Never add sensor noise to a clean
    atom, even for a boundary read.
    """
    if order is None:
        order = np.argsort(atoms)
    cdf = np.cumsum(prob[:, order], axis=1)
    low = atoms[order[np.argmax(cdf >= ALPHA/2, axis=1)]]
    high = atoms[order[np.argmax(cdf >= 1-ALPHA/2, axis=1)]]
    mean = prob @ atoms
    sd = np.sqrt(np.sum(prob * (atoms - mean[:, None])**2, axis=1))
    # A learned noiseless slope can differ from its generating value by
    # several ulps. Round the hull outwards on the scale of the atoms.
    radius = np.maximum(.05, sd)*q
    radius += 8*np.finfo(float).eps * max(1., np.max(abs(atoms)))
    return mean, sd, np.minimum(low, mean - radius), np.maximum(high, mean + radius)


def _risk(prob, atoms, thresholds, q, mandatory, order=None):
    """Expected threshold loss of the actual protected reporting rule."""
    _, _, low, high = _bands(prob, atoms, q, order)
    low = np.minimum(low, mandatory[0])
    high = np.maximum(high, mandatory[1])
    above = prob @ (atoms[:, None] > thresholds)
    errors = np.where(low[:, None] > thresholds, 1 - above,
                      np.where(high[:, None] <= thresholds, above, HOLD_COST))
    return errors.mean(axis=1)


@dataclass(slots=True)
class _Frame:
    """Private inference checkpoint. No issued prediction is stored here."""
    tick: int
    x: float
    prior: _State
    posterior: _State
    emission: np.ndarray
    probes: tuple = ()
    y: float | None = None
    audit: float | None = None


def _validated_split(pairs):
    """Screen proposed knots against the existing .5 hinge, forward in time.

    Ridge coefficients are used for the screen only. Both signs of a
    validated knot become available to the discrete reporting mixture.
    """
    x, residual = np.asarray(pairs).T
    hinge = np.maximum(0., x[:, None] - SPLIT_GRID)
    fit = hinge[:48]
    slopes = (fit.T @ residual[:48]) / ((fit**2).sum(axis=0) + 1e-4)
    errors = (hinge * slopes - residual[:, None])**2
    choice = int(errors[:48].sum(axis=0).argmin())
    validation = errors[48:].sum(axis=0)
    parent = SPLIT_GRID.index(.5)
    if (choice != parent and np.count_nonzero(hinge[48:, choice]) >= 4
            and validation[parent] > 0 and validation[choice] <= .9*validation[parent]):
        return SPLIT_GRID[choice]
    return None


def classify_alarm(masses, threshold):
    """Return the diagnostic call and odds of the strongest changed class."""
    i = 1 + int(np.argmax(masses[1:]))
    odds = float(masses[i]) / float(masses[0]) if masses[0] else inf
    if odds <= threshold:
        return "NONE", odds
    if masses[i] < .8*sum(masses[1:]):
        return "UNKNOWN", odds
    return ALARM_CLASSES[i], odds


@lru_cache(maxsize=1)
def clean_dev_pool():
    """Prequential cold-start scores pooled over clean development prefixes."""
    scores = []
    for bundle in DEV_BUNDLES:
        env = Environment(bundle, "R0")
        policy = A3(probe_phase=env.probe_phase, dev_pool=())
        read = env.reader()
        for _ in range(20):
            env.commit(policy(env.start_tick(), read))
            if policy.last_score is not None:
                scores.append(policy.last_score)
    return tuple(scores)


class A3:
    """One controller per episode. Pass public schedule phase and noise design.

    For the finite alternation benchmark supply FeasibleHistoryLedger.delay_alt10()
    (jitter=True for its placebo). split_grid enables the common three-knot
    diagnostic basis. Extra knots stay in shadow until clean forward validation.
    No episode identity, evaluator state or private time is required.
    """

    def __init__(self, *, probe_phase=1, reference_noise=SIGMA_OBS, split_grid=False, real=False,
                 ledger=None, dev_pool=None, alarm_threshold=R0_ODDS_THRESHOLD, scheduled=True):
        if probe_phase not in range(1, 9) or reference_noise <= 0 or alarm_threshold < 0:
            raise ValueError("invalid probe phase, noise scale or alarm threshold")
        self.phase = probe_phase
        self.real = real
        self.reference_noise = reference_noise
        self.scheduled = scheduled
        self.ledger = OneSidedGroupLedger() if ledger is None else ledger
        self.proposer = PrequentialBandProposer(clean_dev_pool() if dev_pool is None else dev_pool)
        self.last_score = None
        self.model = JointIMM(LAWS + SPLITS if split_grid else LAWS)
        self.active_knots = {.5}
        self._pairs = deque(maxlen=64) if split_grid else None
        self._reportable = np.array([k == .5 for _, k in self.model.laws])
        self.state = self.model.initial()
        self.frames = deque(maxlen=32)
        self.xi_A = 0.
        self._xx = self._xr = 0.
        self.alarm_threshold = alarm_threshold
        self.alarm_masses = np.array([1., 0., 0., 0.])
        self.odds = 0.
        self.version = 0
        self.discarded_mass = 0.  # no beam
        self._schedule = {}
        self.probe_values = {}
        self.confirmed = {}

    @property
    def sensor_probabilities(self):
        p = self.model.marginal(self.state).reshape(-1, self.model.nv).sum(axis=0)
        return dict(zip(self.model.sensors, p.tolist()))

    def _probe_design(self, name):
        if name == "boundary_1":
            return self.model.targets(1., self.xi_A).repeat(self.model.nv), R
        return self.model._levels[name == "std_1"], self.reference_noise**2

    def _assimilate(self, state, probe):
        if probe.value is None:
            return state
        if len(state.mean) == self.model.nv:
            if probe.probe_id == "boundary_1":
                z, variance = self._probe_design(probe.probe_id)
            else:
                z, variance = float(probe.probe_id == "std_1"), self.reference_noise**2
            if _native is not None and self.model.n <= 512:
                n, v = self.model.size, self.model.nv
                data = np.concatenate((state.weights, state.mean.ravel(), state.cov.ravel()))
                boundary = probe.probe_id == "boundary_1"
                if boundary:
                    design = z[::v].copy()
                _native.measure(self.model.nh, v, probe.value,
                                design.ctypes.data if boundary else None, 0. if boundary else z,
                                variance, data.ctypes.data)
                return _State(data[:n], data[n:n+2*v].reshape(v, 2),
                              data[n+2*v:].reshape(v, 2, 2))
            return self.model.read_factored(state, probe.value, z, variance)
        return self.model.read(state, probe.value, *self._probe_design(probe.probe_id))

    @property
    def clean_sd(self):
        """Common audit discrepancy in latent units for flat and factored filters."""
        return .30 if self.real else .01

    def _learn_a(self, frame):
        # The moving origin on real replays has no physical A slope.
        if self.real:
            return
        # Estimate the persistent slope from audited clean pairs only. No
        # writes from a B visit or retraining at a return to A.
        x = frame.x
        residual = frame.audit - response(x)
        if frame.tick <= 128 and x > 0 and abs(residual) <= .3*x + 1e-12:
            self._xx += x*x
            self._xr += x*residual
            self.xi_A = self._xr / self._xx
        self._record_pair(frame, residual)

    def _record_pair(self, frame, residual):
        if self._pairs is not None:
            self._pairs.append((frame.x, residual))
            if len(self._pairs) == 64:
                knot = _validated_split(self._pairs)
                if knot is not None:
                    self.active_knots.add(knot)
                    self._reportable |= np.array([k == knot for _, k in self.model.laws])

    def _replay(self, view):
        """Incorporate yesterday's Y and late evidence at its original tick."""
        if not self.frames:
            if view.tick != 1 or view.new_audits or view.prev_y_obs is not None:
                raise ValueError("expected a new episode")
            return
        if self.frames[-1].tick + 1 != view.tick or (view.prev_y_obs is None and not self.real):
            raise ValueError("expected the next public tick")
        self.frames[-1].y = view.prev_y_obs
        start = view.tick - 1
        self.last_score = None
        for audit in view.new_audits:
            frame = self.frames[audit.tick - view.tick]
            if frame.tick != audit.tick:
                raise ValueError("audit outside rollback buffer")
            self.ledger.audit(audit.tick, audit.z_clean)
            self.last_score = self.proposer.audit(audit.tick, audit.z_clean)
            frame.audit = audit.z_clean
            if not self.ledger.model_escape:
                self._learn_a(frame)
            start = min(start, audit.tick)

        # Only a posterior is recomputed. Historical actions, costs, scales
        # and coverage debts remain those of the immutable original issue.
        for frame in list(self.frames)[start - view.tick:]:
            if frame.tick != start:
                frame.prior = self.state
            predicted = self.model.predict(frame.prior)
            state = predicted
            for probe in frame.probes:
                state = self._assimilate(state, probe)
            z = self.model.targets(frame.x, self.xi_A).repeat(self.model.nv)
            if frame.audit is not None:
                # Clean audit anchors the observation model even under law
                # mismatch. The soft discrepancy scale affects inference only.
                state = self.model.condition(state, -.5*((z - frame.audit)/self.clean_sd)**2)
                z.fill(frame.audit)
            self.state = state if frame.y is None else self.model.read(state, frame.y, z)
            frame.posterior = self.state
            frame.emission = self._emission(predicted)

    def _emission(self, predicted):
        """Joint likelihood of all readings this tick up to a common factor."""
        if predicted is self.state:
            return self.model._levels[1]
        p = self.model.marginal(predicted)
        return np.divide(self.model.marginal(self.state), p, out=np.zeros_like(p), where=p > 0)

    def _mode_weights(self, view, atoms):
        weights = (self._alarm_weights if getattr(self, "_alarm_state", None) is self.state
                   else self.model.marginal(self.state))
        if self._pairs is not None and len(self.model.laws) > len(LAWS):
            reportable = weights * self._reportable.repeat(self.model.nv)
            if reportable.sum() > 0:
                weights = reportable / reportable.sum()
        if isinstance(self.ledger, FeasibleHistoryLedger):
            support = self.ledger.support(view.tick)
            if support:
                possible = np.isin(atoms, tuple(support)).repeat(self.model.nv)
                restricted = weights * possible
                if restricted.sum() > 0:
                    weights = restricted / restricted.sum()
        return weights

    def _mandatory(self, view):
        ledger = self.ledger
        args = (view.demand_bin, "direct")
        if isinstance(ledger, FeasibleHistoryLedger) and not ledger.model_escape:
            required = ledger.required(view.tick, *args)
            return min(required, default=inf), max(required, default=-inf)
        if ledger.preview(view.tick, (0., 0.), *args) == (-inf, inf):
            return -inf, inf
        return inf, -inf

    def _prepare_alarm(self, prior):
        """Roll just once per issue. Probes reweight this same joint prefix.

        Previous emissions include all delayed corrections at their original
        times. Each scalar read depends on the final mode only, so conditioning
        on the mode removes its likelihood from the flag posterior.
        """
        if getattr(self, "_prepared_prediction", None) is self.state:
            self._alarm_classes = self._replay_classes
            self._alarm_weights = self._replay_weights
            self._alarm_state = self.state
            masses = self.alarm_masses = self._replay_masses
            self.odds = (float(max(masses[1],masses[2],masses[3]))/float(masses[0])
                         if masses[0] else inf)
            return
        window = list(self.frames)[1-WINDOW:]
        m = self.model
        if not hasattr(self, "_alarm_history"):
            self._alarm_history = np.ones((WINDOW, m.n))
            self._alarm_classes = np.empty((4, m.n))
        first = window[0].prior if window else prior
        initial = first.weights if isinstance(first, _State) else first
        k = len(window)
        if k:
            if isinstance(window[0], _Frame):
                self._alarm_history[:k] = [f.emission for f in window]
            else:
                self._alarm_history[:k] = [f.likelihood for f in window]
        self._alarm_state = self.state
        self._alarm_weights = m.marginal(self.state)
        if _native is not None and m.n <= 512:
            _native.survivors(m.nh, m.nv, m.hazard, k+1, initial.ctypes.data,
                              self._alarm_history.ctypes.data, self._alarm_classes.ctypes.data,
                              self._alarm_weights.ctypes.data)
        else:
            self._alarm_classes[:] = m.alarm_joint(initial, self._alarm_history[:k+1])
        self._refresh_odds()

    def _refresh_odds(self):
        masses = self.alarm_masses = self._alarm_classes.sum(1)
        self.odds = float(max(masses[1], masses[2], masses[3]))/float(masses[0]) if masses[0] else inf

    def _finish_alarm(self):
        if self.state is not self._alarm_state:
            weights = self.model.marginal(self.state)
            ratio = np.divide(weights, self._alarm_weights,
                              out=np.zeros_like(weights), where=self._alarm_weights > 0)
            self._alarm_classes *= ratio
            self._refresh_odds()
            self._alarm_weights = weights
            self._alarm_state = self.state
        return self.alarm_masses

    def _address(self, array):
        buffers = getattr(self, "_replay_ptrs", None)
        return (buffers and buffers.get(id(array))) or array.ctypes.data

    def _native_probe(self, view, atoms, q, mandatory, weights, ambiguous):
        m, state = self.model, self.state
        # Cache only the design, never the posterior. A learned slope or a
        # scope commit changes the boundary predictions even for x_t <= .4.
        key = (self.xi_A, getattr(self, "_branch", None),
               getattr(getattr(self, "scope", None), "version", None))
        if getattr(self, "_boundary_key", None) != key:
            self._boundary_key = key
            self._boundary_design = self._probe_design("boundary_1")[0]
            self._boundary_ptr = self._boundary_design.ctypes.data
        _native.probe(m.nh, m.nv, len(state.mean) == m.nv, self._address(state.mean),
                      self._address(state.cov), self._address(weights),
                      self._address(self._alarm_classes) if ambiguous else None,
                      atoms.ctypes.data, self._boundary_ptr, self._threshold_ptr,
                      len(view.thresholds), _QUADRATURE_PTR, q, *mandatory,
                      min(5, view.remaining_ticks), view.probe_cost,
                      self.reference_noise**2, self._scores_ptr)
        if not ambiguous and not self._scores[6]:
            return None
        best = None
        best_gain = 0.
        if ambiguous:
            self.diagnostic_values = {}
        for i, name in enumerate(PROBE_IDS):
            if name not in view.legal_probes:
                continue
            if self._scores[6]:
                self.probe_values[name] = float(self._scores[i])
            if ambiguous:
                gain = float(self._scores[3+i])
                self.diagnostic_values[name] = gain
                if gain > best_gain:
                    best_gain, best = gain, name
        if best is not None:
            return best
        return max(self.probe_values, key=self.probe_values.get)

    def _best_probe(self, view, atoms, q):
        """Five-point quadrature for decision cost and diagnostic information."""
        if self.odds <= self.alarm_threshold and self.state.weights.max() > .999:
            return None
        if self.odds > self.alarm_threshold and hasattr(self, "_alarm_state"):
            masses = self.alarm_masses
            strongest = max(masses[1], masses[2], masses[3])
            changed = 1. - masses[0]
            ambiguous = self.odds > self.alarm_threshold and (
                strongest < .85*changed or .15 <= changed <= .90)
        else:
            ambiguous = False
        self.probe_values = {None: 0.}
        nv = self.model.nv
        weights = self._mode_weights(view, atoms)
        mandatory = self._mandatory(view) if isfinite(q) else (-inf, inf)
        decision = mandatory != (-inf, inf)
        if not decision and not ambiguous:
            return None
        if getattr(self, "_thresholds", None) != view.thresholds:
            self._thresholds = view.thresholds
            self.thresholds_arr = np.asarray(view.thresholds, dtype=float)
            self._threshold_ptr = self.thresholds_arr.ctypes.data
            self._scores = np.empty(7)
            self._scores_ptr = self._scores.ctypes.data
        if (_native is not None and self.model.n <= 512 and
                atoms.shape == (self.model.nh,) and atoms.dtype == np.float64 and
                atoms.flags.c_contiguous):
            return self._native_probe(view, atoms, q, mandatory, weights, ambiguous)
        if decision:
            law = weights.reshape(-1, nv).sum(1)
            steps = min(5, view.remaining_ticks)
            cost = _single_risk(law, atoms, view.thresholds, q, mandatory)
            decision = steps*cost > view.probe_cost
        if not decision and not ambiguous:
            return None
        if decision:
            order = np.argsort(atoms)
            args = atoms, self.thresholds_arr, q, mandatory, order
        if ambiguous:
            entropy = -masses @ np.log(masses.clip(min=1e-300))
            best = None
            best_gain = 0.
            self.diagnostic_values = {}
        live = weights >= 1.e-4
        generator = weights[live]
        generator = (generator[:, None]*_WEIGHTS).ravel()/generator.sum()
        mean, cov = self.state.mean, self.state.cov
        if len(mean) == nv:
            idx = self.model.sensor_index
            mean, cov = mean[idx], cov[idx]
        for name in view.legal_probes:
            mu, s, _ = _projection(mean, cov, *self._probe_design(name))
            y = mu[live, None] + np.sqrt(s[live, None])*_NODES
            # Only the quadrature generators are pruned. The likelihood
            # still scores every joint mode, including tiny alternatives.
            likelihood = np.exp(-.5*(y.reshape(-1, 1) - mu)**2 / s) / np.sqrt(s)
            if decision:
                posterior = (likelihood*weights).reshape(len(generator), -1, nv).sum(axis=2)
                posterior /= posterior.sum(axis=1, keepdims=True)
                expected = generator @ _risk(posterior, *args)
                self.probe_values[name] = float(steps*(cost - expected) - view.probe_cost)
            if ambiguous:
                posterior = likelihood @ self._alarm_classes.T
                posterior /= posterior.sum(axis=1, keepdims=True)
                gain = entropy + generator @ (posterior*np.log(posterior.clip(min=1e-300))).sum(1)
                self.diagnostic_values[name] = float(gain)
                if gain > best_gain:
                    best_gain, best = gain, name
        if ambiguous and best is not None:
            return best
        return max(self.probe_values, key=self.probe_values.get)

    def _acquire(self, view, buy, atoms, q):
        if view.tick == 1 and self.scheduled and view.remaining_probe_cap:
            # Stretch the lattice for the lower blind-cell caps.
            stride = max(8, ceil(view.remaining_ticks / view.remaining_probe_cap))
            self._schedule = {t: f"std_{i%2}" for i, t in
                              enumerate(range(self.phase, view.remaining_ticks+1, stride))}
        due = self._schedule.pop(view.tick, None)
        acquired = []
        if not view.legal_probes:
            return ()
        limit = min(MAX_PROBES_PER_TICK - view.probes_used_tick, view.remaining_probe_cap)
        for _ in range(limit):
            if due in view.legal_probes:
                name, due = due, None
            elif view.remaining_probe_cap - len(acquired) > len(self._schedule):
                name = self._best_probe(view, atoms, q)
                # Below the hinge, a weak passive signal can hide both a
                # law switch and a gain change. Once paths arrive at the
                # same mode, later reads cannot recover the switch time.
                # After the clean fitting prefix, anchor such quiet ticks
                # while reserving two full ticks for reactive purchases.
                if (name is None and not acquired and view.tick > 128 and not self.confirmed
                        and self.odds <= self.alarm_threshold and not view.demand_bin
                        and abs(atoms[0]) <= SIGMA_OBS and "boundary_1" in view.legal_probes
                        and view.remaining_probe_cap - len(self._schedule) > 2*MAX_PROBES_PER_TICK):
                    name = "boundary_1"
            else:
                break
            if name is None:
                break
            cpu, wall = process_time(), perf_counter()
            probe = buy(name)
            self._sim_cpu += process_time() - cpu
            self._sim_wall += perf_counter() - wall
            acquired.append(probe)
            self.state = self._assimilate(self.state, probe)
            self._finish_alarm()
        return tuple(acquired)

    def __call__(self, view: PublicStepView, buy) -> DecisionReport:
        cpu, wall = process_time(), perf_counter()
        self._sim_cpu = self._sim_wall = 0.
        self._replay(view)
        prior = self.state
        predicted = self.state = self.model.predict(prior)
        atoms = self.model.targets(view.x_t, self.xi_A)
        role = "direct"
        q = self.proposer.quantile(role, view.demand_bin)
        self._prepare_alarm(prior)
        probes = self._acquire(view, buy, atoms, q)
        self.frames.append(_Frame(view.tick, view.x_t, prior, self.state,
                                  self._emission(predicted), probes))
        self._finish_alarm()
        alarm, self.odds = classify_alarm(self.alarm_masses, self.alarm_threshold)
        p = self._mode_weights(view, atoms).reshape(1, -1, self.model.nv).sum(axis=2)
        z_hat, sd, low, high = _single_band(p[0], atoms, q)
        base = low, high
        args = view.tick, base, view.demand_bin, role
        full = self.ledger.is_full_cover(view.tick, self.ledger.preview(*args))
        band = self.ledger.issue(*args)
        self.proposer.register(view.tick, z_hat, sd, role, view.demand_bin)
        actions = certified_actions(*band, view.thresholds)
        # The mask records confirmed component replacements. Reversible IMM
        # inference and additive clean training are tracked by state_version.
        writes = frozenset()
        if not self.ledger.model_escape and alarm in ("H", "V", "BOTH"):
            writes = frozenset("HV" if alarm == "BOTH" else alarm)
            if "H" in writes:
                self.confirmed["H"] = (view.tick, self.model.laws[int(p.argmax())], self.xi_A)
            if "V" in writes:
                j = int(self.model.marginal(self.state).argmax())
                self.confirmed["V"] = (view.tick, self.model.names[j], tuple(self.state.mean[j]))
        self.version += 1
        return DecisionReport(view.tick, z_hat, *band, *base, role, actions,
                              full, band != base, alarm, writes, self.version,
                              self.ledger.model_escape, process_time()-cpu-self._sim_cpu,
                              perf_counter()-wall-self._sim_wall)


@dataclass(frozen=True, slots=True)
class NullCalibration:
    threshold: float
    window_maxima: tuple[float, ...]
    false_alarm_rate: float
    calls_per_thousand: float


def calibrate_r0() -> NullCalibration:
    """Choose a strict odds cutoff on matched clean development windows.

    Diagnostic acquisitions depend on the cutoff. Use the deployed rule
    and check that its matched-window quantile remains a fixed point.
    UNKNOWN counts as a call. This is in-sample development telemetry.
    """
    maxima, all_odds = [], []
    for bundle in DEV_BUNDLES:
        env = Environment(bundle, "R0")
        policy = A3(probe_phase=env.probe_phase)
        odds = []
        read = env.reader()
        for _ in range(env.horizon):
            env.commit(policy(env.start_tick(), read))
            odds.append(policy.odds)
        maxima.append(max(odds[env.onset-1:env.onset-1+WINDOW]))
        all_odds.extend(odds)
    cutoff = ceil(100 * sorted(maxima)[ceil(.95*len(maxima))-1]) / 100
    return NullCalibration(cutoff, tuple(maxima), sum(o > cutoff for o in maxima)/len(maxima),
                           1000*sum(o > cutoff for o in all_odds)/len(all_odds))
