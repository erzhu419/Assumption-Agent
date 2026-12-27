/* Row kernels for lattice.py. Build without reassociation or contraction.
 * Arrays are contiguous, native-endian binary64 except for byte masks. */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>

static inline double lower(double a, double b) { return a < b ? a : b; }
static inline double upper(double a, double b) { return a > b ? a : b; }
static inline double clip(double x, double lo, double hi)
{
    return x < lo ? lo : (x > hi ? hi : x);
}

typedef struct { double speed, distance; } Observation;

/* Call-local index into immutable input rows. Hash whole words via memcpy
 * so unaligned masks and binary64 bit patterns use the same lookup. */
typedef struct {
    uint64_t hash;
    size_t row_plus_one;
    const void *first, *second;
} RowEntry;

static RowEntry *row_table(size_t rows, size_t *mask)
{
    size_t slots = 16;
    while (slots / 2 < rows) {
        if (slots > SIZE_MAX / (2 * sizeof(RowEntry)))
            return NULL;
        slots *= 2;
    }
    *mask = slots - 1;
    return calloc(slots, sizeof(RowEntry));
}

static uint64_t hash_bytes(uint64_t hash, const void *data, size_t bytes)
{
    const unsigned char *p = data;
    const uint64_t prime = UINT64_C(1099511628211);
    while (bytes >= sizeof(uint64_t)) {
        uint64_t word;
        memcpy(&word, p, sizeof(word));
        hash = (hash ^ word) * prime;
        p += sizeof(word);
        bytes -= sizeof(word);
    }
    while (bytes--)
        hash = (hash ^ *p++) * prime;
    return hash;
}

static RowEntry *row_slot(RowEntry *table, size_t mask, const void *a, size_t na,
                          const void *b, size_t nb)
{
    uint64_t hash = hash_bytes(UINT64_C(14695981039346656037), a, na);
    hash = hash_bytes(hash, b, nb);
    size_t slot = (hash ^ (hash >> 32)) & mask;
    while (table[slot].row_plus_one) {
        RowEntry *entry = &table[slot];
        if (hash == entry->hash && !memcmp(a, entry->first, na) && !memcmp(b, entry->second, nb))
            return entry;
        slot = (slot + 1) & mask;
    }
    table[slot] = (RowEntry){hash, 0, a, b};
    return &table[slot];
}

/* NumPy's in-place minimum can keep either operand on opposite-zero ties.
 * The Python caller probes both orderings for the active batch shape. */
static inline double gap_minimum(double best, double gap, int signed_zero_mode)
{
    if (gap < best)
        return gap;
    if (gap == 0. && best == 0. && signbit(best) != signbit(gap))
        return signed_zero_mode & (signbit(best) ? 1 : 2) ? -0. : 0.;
    return best;
}

int hc_continuous_gap_follower_min_gap(
    size_t rows, size_t times, const double *x, const double *v,
    double rear_gap0, double rear_v0, size_t delay, double brake, double dt,
    const double *prior, size_t history_size, int signed_zero_mode, double *minimum)
{
    const size_t last = times - 1;
    const size_t capacity = delay + 1;
    if (!times || times > SIZE_MAX / sizeof(double) ||
        !capacity || capacity > SIZE_MAX / sizeof(Observation) ||
        last > SIZE_MAX - delay - 4096)
        return -1;
    const size_t bytes = times * sizeof(double);
    size_t mask;
    RowEntry *table = row_table(rows, &mask);
    if (!table)
        return -1;
    Observation *ring = malloc(capacity * sizeof(*ring));
    if (!ring) {
        free(table);
        return -1;
    }
    if (history_size > capacity) {
        prior += 2 * (history_size - capacity);
        history_size = capacity;
    }

    for (size_t row = 0; row < rows; ++row, x += times, v += times) {
        RowEntry *entry = row_slot(table, mask, x, bytes, v, bytes);
        if (entry->row_plus_one) {
            minimum[row] = minimum[entry->row_plus_one - 1];
            continue;
        }
        double cruise = upper(rear_v0, 14.);
        for (size_t j = 0; j < times; ++j)
            cruise = upper(v[j], cruise);
        const double terminal = v[last], limit = 2. + terminal;
        double gap = rear_gap0, target = rear_v0, best = gap;
        size_t nonclosing_ticks = 0;
        int settled = 0;

        for (size_t j = 0; j < history_size; ++j)
            ring[j] = (Observation){prior[2*j], prior[2*j+1]};
        size_t len = history_size, next = len == capacity ? 0 : len;
        for (size_t k = 0; k < last + delay + 4096; ++k) {
            ring[next] = (Observation){v[k < last ? k : last], gap};
            if (++next == capacity)
                next = 0;
            if (len < capacity)
                ++len;
            /* Once full, the next slot to overwrite is the oldest sample. */
            const Observation obs = len > delay ? ring[next] : (Observation){v[0], rear_gap0};
            const double desired = obs.speed + .5 * (obs.distance - (2. + target));
            const double change = clip(desired - target, -brake * dt, 2. * dt);
            target = clip(target + change, 0., cruise);
            if (k >= last + delay && fabs(gap - limit) < 1.e-12 &&
                fabs(target - terminal) < 1.e-12) {
                target = terminal;
                best = gap_minimum(best, limit, signed_zero_mode);
            }
            const double advance = k < last ? x[k+1] - x[k] : terminal * dt;
            const double delta = advance - dt * target;
            gap = gap + delta;
            best = gap_minimum(best, gap, signed_zero_mode);
            if (k >= last) {
                nonclosing_ticks = target <= terminal && delta >= 0. ? nonclosing_ticks + 1 : 0;
                if (nonclosing_ticks >= delay + 2) {
                    settled = 1;
                    break;
                }
            }
        }
        minimum[row] = settled ? best : -INFINITY;
        entry->row_plus_one = row + 1;
    }
    free(ring);
    free(table);
    return 0;
}

#define ROUND_OFF_M 1.e-10
#define HEADING_DECAY_S .5
#define FOLLOWER_DT .05
#define BRANCH_TOL (256. * DBL_EPSILON)

static inline double square(double x) { return x * x; }

static inline double quintic(double u)
{
    return clip(u * u * u * (10. + u * (-15. + 6.*u)), 0., 1.);
}

typedef struct {
    double q, slope, peak, bend;
} Curve;

typedef struct {
    double residual, decay_rate, sin_res, cos_res, sin_res_yaw, cos_res_yaw;
} Heading;

typedef struct {
    double linear, offset, margin;
} Endpoint;

typedef struct {
    double length, width, offset_x, offset_y, box_yaw, psi0, y_min, y_max;
    double eps, arm, max_decel, remaining, scale_q;
    double x, y, rotation[8], integral[8];
    int side_blocked;
} Lane;

enum { START, DURATION, ORIGIN, SHIFT, SPEED, ACCEL, DV, PARAMETERS };

/* Heading decay depends only on the time grid, even across delay choices. */
static void heading_profile(const Lane *e, const double *t, size_t times, Heading *headings)
{
    double previous_z = 0.;
    const double sin_yaw = sin(e->box_yaw), cos_yaw = cos(e->box_yaw);
    for (size_t j = 0; j < times; ++j) {
        Heading *h = &headings[j];
        h->residual = h->decay_rate = 0.;
        if (e->psi0) {
            const double z = upper(0., e->remaining - t[j]) / HEADING_DECAY_S;
            h->residual = e->psi0 * quintic(z) / e->scale_q;
            const double u_peak = lower(upper(.5, z), previous_z);
            h->decay_rate = fabs(e->psi0) * 30. * square(u_peak*(1.-u_peak))
                            / (HEADING_DECAY_S * e->scale_q);
            previous_z = z;
        }
        h->sin_res = h->residual ? sin(h->residual) : 0.;
        h->cos_res = h->residual ? cos(h->residual) : 1.;
        h->sin_res_yaw = h->residual ? sin(h->residual + e->box_yaw) : sin_yaw;
        h->cos_res_yaw = h->residual ? cos(h->residual + e->box_yaw) : cos_yaw;
    }
}

/* Positive indices identify the single endpoint needing a NumPy check
 * against 1/2. Other extrema or multiple ties require a full replay. */
typedef struct {
    ptrdiff_t midpoint_plus_one, side;
} ClockCheck;

/* All policies on one clock share its exact quintic and interval extrema. */
static ClockCheck profile(const double *t, size_t times, double start, double duration, Curve *curve)
{
    const double a = .5 * (1. - 1./sqrt(3.));
    double lo = 0., previous = 0.;
    ClockCheck check = {0, 0};
    for (size_t j = 0; j < times; ++j) {
        const double u = clip((t[j] - start) / duration, 0., 1.);
        /* Each grid point can be either end of a closed interval. */
        if (fabs(u - a) <= BRANCH_TOL * (1. + a) ||
            fabs(u - (1. - a)) <= BRANCH_TOL * (2. - a))
            check.midpoint_plus_one = -1;
        if (fabs(u - .5) <= BRANCH_TOL * 1.5) {
            check.midpoint_plus_one = check.midpoint_plus_one ? -1 : (ptrdiff_t)j + 1;
            check.side = (u > .5) - (u < .5);
        }
        const double slope = 30. * square(u * (1. - u));
        const double curvature = fabs(60. * u * (1. - u) * (1. - 2.*u));
        Curve *h = &curve[j];
        h->q = quintic(u);
        h->slope = slope;
        if (j) {
            h->peak = (lo <= .5 && u >= .5 ? 1.875 : upper(curve[j-1].slope, slope)) / duration;
            const int critical = (lo <= a && u >= a) || (lo <= 1.-a && u >= 1.-a);
            h->bend = (critical ? 10./sqrt(3.) : upper(previous, curvature)) / square(duration);
        }
        lo = u;
        previous = curvature;
    }
    return check;
}

static inline double clamped_speed(double linear, double dv, double q, int *near)
{
    const double speed = linear - dv * q;
    *near |= fabs(speed - 1.) <= BRANCH_TOL * (1. + fabs(linear) + fabs(dv));
    return upper(1., speed);
}

static inline Endpoint endpoint(const Lane *e, const double *p, const Curve *h,
                                const Heading *heading, double t, double t0, int *near)
{
    const double linear = p[SPEED] + p[ACCEL] * (t - t0);
    const double speed = clamped_speed(linear, p[DV], h->q, near);
    const int hold = h->slope == 0. || p[SHIFT] == 0.;
    double psi = 0., s, c;
    if (hold) {
        s = e->psi0 ? heading->sin_res : 0.;
        c = e->psi0 ? heading->cos_res : 1.;
    } else {
        psi = atan2(p[SHIFT] * h->slope / p[DURATION], speed);
        if (e->psi0)
            psi += heading->residual;
        s = sin(psi);
        c = cos(psi);
    }
    const double offset = p[ORIGIN] + p[SHIFT]*h->q;
    const double centre = offset + e->offset_x * s + e->offset_y * c;
    if (e->box_yaw) {
        s = hold ? heading->sin_res_yaw : sin(psi + e->box_yaw);
        c = hold ? heading->cos_res_yaw : cos(psi + e->box_yaw);
    }
    const double radius = .5 * (e->length * fabs(s) + e->width * fabs(c));
    const double margin = lower(e->y_max - centre, centre - e->y_min) - radius;
    return (Endpoint){linear, offset, margin};
}

static inline int stop_envelope_ok(const Lane *e, double low, double high, double speed,
                                   double angle, double direction, double *slack, int *near)
{
    const double pad = e->y + e->eps + .5*fabs(e->offset_y)*square(angle);
    const double v = upper(0., speed);
    double reach = e->x + v * (.5*v/e->max_decel);
    if (!e->side_blocked) {
        const double travel = v * HEADING_DECAY_S;
        double peak = upper(e->x, .5*travel);
        for (int i = 1; i < 8; ++i)
            peak = upper(peak, e->rotation[i] + travel*e->integral[i]);
        const double error = (e->x*10./sqrt(3.) + travel*1.875) / (8. * 8 * 8);
        reach = lower(reach, peak + error);
    }
    const double pi = 0x1.921fb54442d18p+1;
    *near |= fabs(angle - pi) <= BRANCH_TOL * (1. + pi);
    const double left = direction > 0. && angle <= pi ? e->x : reach;
    const double right = direction < 0. && angle <= pi ? e->x : reach;
    const double lo = low + e->offset_y - pad - angle*left;
    const double hi = high + e->offset_y + pad + angle*right;
    const double ymin = e->y_min - ROUND_OFF_M, ymax = e->y_max + ROUND_OFF_M;
    *slack = lower(*slack, lower(lo - ymin, ymax - hi));
    return lo >= ymin && hi <= ymax;
}

/* Keep just two adjacent endpoints. A zero mask stride broadcasts the
 * corresponding dimension, including a scalar mask or no STOP checks. */
int hc_lane_segment_ok(
    size_t rows, size_t times, const double *t, const double *params,
    const uint8_t *stop, ptrdiff_t row_stride, ptrdiff_t time_stride,
    double length, double width, double offset_x, double offset_y, double box_yaw,
    double psi0, double y_min, double y_max, double eps, double arm, double max_decel,
    int side_blocked, double elapsed_s, uint8_t *result, uint8_t *boundary,
    ptrdiff_t *clock_checks)
{
    const double c = fabs(cos(box_yaw)), s = fabs(sin(box_yaw));
    Lane e = {.length=length, .width=width, .offset_x=offset_x, .offset_y=offset_y,
              .box_yaw=box_yaw, .psi0=psi0, .y_min=y_min, .y_max=y_max, .eps=eps,
              .arm=arm, .max_decel=max_decel, .side_blocked=side_blocked,
              .remaining=upper(FOLLOWER_DT, HEADING_DECAY_S - elapsed_s),
              .x=fabs(offset_x) + .5 * (length*c + width*s),
              .y=.5 * (width*c + length*s)};
    e.scale_q = quintic(e.remaining / HEADING_DECAY_S);
    for (int i = 1; i < 8; ++i) {
        const double u = i / 8., u2 = u * u;
        e.rotation[i] = e.x * (1. - u2 * u * (10. - 15.*u + 6.*u*u));
        e.integral[i] = u - u2 * u2 * (2.5 - 3.*u + u*u);
    }

    /* Keep all delay/duration pairs in GRID_V3, with bounded replacement
     * for larger custom grids. Match both clock parameters bit for bit. */
    enum { SLOTS = 16 };
    if (times < 2 || times > SIZE_MAX / (SLOTS * sizeof(Curve)))
        return -1;
    Curve *storage = malloc(SLOTS * times * sizeof(*storage));
    Heading *headings = malloc(times * sizeof(*headings));
    /* A broadcast mask has one exact key byte. Leave noncontiguous masks
     * on the ordinary strided path instead of materializing a copy. */
    const int dedup = rows > 1 && (time_stride == 0 || time_stride == 1);
    size_t mask = 0;
    RowEntry *table = dedup ? row_table(rows, &mask) : NULL;
    if (!storage || !headings || (dedup && !table)) {
        free(storage);
        free(headings);
        free(table);
        return -1;
    }
    heading_profile(&e, t, times, headings);
    const double *keys[SLOTS] = {NULL};
    ClockCheck checks[SLOTS];
    int next = 0;
    for (size_t row = 0; row < rows; ++row) {
        const double *p = params + row * PARAMETERS;
        const uint8_t *row_stop = stop + (ptrdiff_t)row * row_stride;
        RowEntry *entry = NULL;
        if (table) {
            entry = row_slot(table, mask, p, PARAMETERS * sizeof(*p),
                             row_stop, time_stride ? times - 1 : 1);
            if (entry->row_plus_one) {
                size_t prev = entry->row_plus_one - 1;
                result[row] = result[prev];
                boundary[row] = boundary[prev];
                clock_checks[2*row] = clock_checks[2*prev];
                clock_checks[2*row+1] = clock_checks[2*prev+1];
                continue;
            }
        }
        int slot = 0;
        while (slot < SLOTS && keys[slot] && memcmp(keys[slot], p, 2 * sizeof(double)) != 0)
            ++slot;
        if (slot == SLOTS || !keys[slot]) {
            slot = next;
            next = (next + 1) % SLOTS;
            keys[slot] = p;
            checks[slot] = profile(t, times, p[START], p[DURATION], storage + slot * times);
        }
        const Curve *curve = storage + slot * times;
        const double shift = p[SHIFT], dv = p[DV];
        int fits = 1, near = 0, decayed = 0;
        double slack = INFINITY;
        Endpoint l = endpoint(&e, p, curve, headings, t[0], t[0], &near);
        for (size_t j = 1; j < times; ++j) {
            const Endpoint h = endpoint(&e, p, &curve[j], &headings[j], t[j], t[0], &near);
            const double peak = curve[j].peak, bend = curve[j].bend;
            const double v_min = clamped_speed(lower(l.linear, h.linear), dv, curve[j].q, &near);
            const double v_rate = upper(fabs(p[ACCEL]), fabs(p[ACCEL] - dv*peak));
            const double d_rate = fabs(shift) * peak;
            double yaw_rate = (fabs(shift) * bend + d_rate * v_rate / v_min) / v_min;
            if (psi0)
                yaw_rate += headings[j].decay_rate;
            const double between = .5 * (t[j] - t[j-1]) * (d_rate + arm * yaw_rate);
            const double margin = lower(l.margin, h.margin) - eps - between;
            fits &= margin >= -ROUND_OFF_M;
            slack = lower(slack, margin + ROUND_OFF_M);
            if (row_stop[(ptrdiff_t)(j-1)*time_stride]) {
                const double v_max = upper(l.linear, h.linear) - dv*curve[j-1].q;
                double angle = atan2(d_rate, v_min);
                double direction = shift;
                if (psi0) {
                    const double residual = headings[j-1].residual;
                    angle += fabs(residual);
                    if (shift * psi0 < 0.) {
                        if (residual == 0. && t[j-1] >= e.remaining)
                            decayed = 1;
                        else
                            near |= fabs(residual) <= BRANCH_TOL * (1. + fabs(psi0));
                        if (residual != 0.)
                            direction = 0.;
                    }
                }
                fits &= stop_envelope_ok(&e, lower(l.offset, h.offset), upper(l.offset, h.offset),
                                         v_max, angle, direction, &slack, &near);
            }
            l = h;
        }
        result[row] = fits;
        /* A different intermediate branch can leave ample final slack.
         * Recheck both kinds of ties without changing permitted clearance. */
        const double scale = 1. + arm + fabs(y_min) + fabs(y_max) + fabs(p[ORIGIN]) +
                             fabs(shift) + fabs(dv) + fabs(psi0);
        near |= fabs(slack) <= BRANCH_TOL * scale;
        boundary[row] = near || decayed || checks[slot].midpoint_plus_one;
        clock_checks[2*row] = near ? -1 : checks[slot].midpoint_plus_one;
        clock_checks[2*row+1] = checks[slot].side;
        if (entry)
            entry->row_plus_one = row + 1;
    }
    free(table);
    free(headings);
    free(storage);
    return 0;
}
