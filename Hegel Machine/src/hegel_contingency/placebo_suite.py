"""Gate 0A negative controls on matched windows of raw detections.

Rows carry a binary y, split_group, train/dev/holdout split and nuisance
columns. These columns are *only* for auditing. The frozen scorer sees a
16-frame tensor. Unsplit rows may be used for isolated intervention tests.
Intervals resample complete roots, keeping repeated controls and all paired
predictions together. They condition on the fitted models and OOF scores.
"""
from __future__ import annotations

from collections import Counter
from itertools import permutations, product
from math import ceil, isfinite

import numpy as np

from .locus_features import (
    DetectionBox, FEATURE_INDEX, FrameDetections, b3_logit,
    extract_causal_locus_tensor, relative_emergence_phase,
)


def _metrics(y, s):
    """AUROC (half credit for ties) and stepwise AP at distinct thresholds."""
    n = y.sum()
    if n == 0 or n == len(y):
        return None, None
    order = np.argsort(-s, kind="stable")
    ends = np.append(np.flatnonzero(np.diff(s[order])), len(s) - 1)
    tp = np.cumsum(y[order])[ends]
    fp = ends + 1 - tp
    hits = np.diff(tp, prepend=0)
    auc = 1 - hits @ (fp - .5 * np.diff(fp, prepend=0)) / (n * (len(y) - n))
    ap = hits @ (tp / (ends + 1)) / n
    return float(auc), float(ap)


def _inputs(y, scores):
    y, s = np.asarray(y), np.asarray(scores, float)
    if (y.ndim != 1 or y.shape != s.shape or not np.isfinite(s).all()
            or not np.isin(y, [0, 1]).all()):
        raise ValueError("expected aligned binary labels and finite scores")
    return y.astype(int), s


def auroc(y, scores):
    return _metrics(*_inputs(y, scores))[0]


def average_precision(y, scores):
    return _metrics(*_inputs(y, scores))[1]


def _estimates(groups, statistic, primary, seed, n_boot):
    """statistic(indices) returns a mapping of paired scalar measurements."""
    if n_boot < 0 or any(g is None or not str(g).strip() for g in groups):
        raise ValueError("invalid bootstrap or missing root")
    roots, membership = np.unique(groups, return_inverse=True)
    k = len(roots)
    idx = np.arange(len(groups))
    values = statistic(idx)
    draws = {key: [] for key in values}
    rng = np.random.default_rng(seed)
    if k >= 2:
        for _ in range(n_boot):
            counts = np.bincount(rng.integers(0, k, k), minlength=k)
            sample = np.repeat(idx, counts[membership])
            for key, x in statistic(sample).items():
                if x is not None:
                    draws[key].append(x)
    cis = {key: np.quantile(xs, [.025, .975]).tolist() if xs else None
           for key, xs in draws.items()}
    return dict(values, ci95=cis[primary], cis=cis, n=len(groups), n_roots=k,
                n_boot_valid=len(draws[primary]))


def evaluate_scores(y, scores, groups, *, seed=0, n_boot=200):
    """Paired root bootstrap for a single frozen vector of scores."""
    y, s = _inputs(y, scores)
    if len(groups) != len(y):
        raise ValueError("expected one split_group per observation")

    def measure(i):
        auc, ap = _metrics(y[i], s[i])
        return dict(auroc=auc, ap=ap)

    return _estimates(groups, measure, "auroc", seed, n_boot)


def _report(result, passed):
    return dict(result, status="DIAGNOSTIC" if passed is None else "PASS" if passed else "FAIL")


def _diagnostic(reason):
    return dict(status="DIAGNOSTIC", reason=reason, ci95=None)


def _labels(rows):
    y = np.asarray([r["y"] for r in rows])
    if not np.isin(y, [0, 1]).all():
        raise ValueError("non-binary outcome")
    groups = [r["split_group"] for r in rows]
    if any(g is None or not str(g).strip() for g in groups):
        raise ValueError("missing split_group")
    return y.astype(int), np.array(groups)


def _held(rows):
    return [r for r in rows if r.get("split", "holdout") == "holdout"]


def prefix_tensor(row):
    """The decision endpoint is inclusive. Discard any suffix and row metadata."""
    return extract_causal_locus_tensor(row["frames"][:16])


def _tensor(row):
    return row["tensor"] if "tensor" in row else prefix_tensor(row)


def _logistic(x, y, train, test):
    """Ridge logistic regression with fold-local scaling and balanced priors."""
    a = x[train]
    mean, std = a.mean(0), a.std(0)
    if np.all(std <= 1.e-10):
        return np.zeros(len(x[test]))
    z = np.column_stack(((x - mean) / np.where(std > 1.e-10, std, 1.), np.ones(len(x))))
    a, b = z[train], y[train]
    weights = len(b) / (2 * np.bincount(b)[b])
    penalty = np.eye(a.shape[1])
    penalty[-1, -1] = 0.
    w = np.zeros(a.shape[1])
    for _ in range(30):
        p = 1 / (1 + np.exp(-np.clip(a @ w, -35., 35.)))
        grad = a.T @ (weights * (p - b)) + penalty @ w
        h = (a.T * (weights * p * (1 - p))) @ a + penalty
        step = np.linalg.solve(h, grad)
        w -= step
        if np.max(np.abs(step)) < 1.e-8:
            break
    # A balanced null fit may differ between folds at machine precision.
    return np.round(z[test] @ w, 12)


def _source_odds(x, y, train, test):
    # Joint categorical classifier. Smoothed, balanced class likelihoods
    # prevent OOF fold prevalence from becoming a feature.
    pos, neg = [Counter(x[i] for i in train if y[i] == label) for label in (1, 0)]
    n_pos, n_neg = sum(pos.values()), sum(neg.values())
    pseudo = 2 / len(train)
    return [(pos[x[i]] / n_pos + pseudo) / (neg[x[i]] / n_neg + pseudo) for i in test]


def _oof(rows, x, seed, n_boot, fit=_logistic):
    y, groups = _labels(rows)
    roots = np.unique(groups)
    if len(roots) < 5:
        return _diagnostic("five distinct split_groups required"), None
    scores = np.empty(len(y))
    for fold in np.array_split(np.random.default_rng(seed).permutation(roots), 5):
        mask = np.isin(groups, fold)
        if np.unique(y[~mask]).size < 2:
            return _diagnostic("single class in training fold"), None
        scores[mask] = fit(x, y, np.flatnonzero(~mask), np.flatnonzero(mask))
    result = evaluate_scores(y, scores, groups, seed=seed, n_boot=n_boot)
    return _report(dict(result, folds=5), result["auroc"] <= .55), scores


def probe_source_only(rows, model=None, *, seed=0, n_boot=200):
    """OOF source/era/camera odds on exactly the matched strata."""
    x = [(r["source"], r["era"], r["camera"]) for r in rows]
    return _oof(rows, x, seed, n_boot, _source_odds)[0]


def probe_position_only(rows, model=None, *, seed=0, n_boot=200):
    columns = ("elapsed", "remaining", "clip_num", "ep", "hud_clk")
    x = np.asarray([[r[c] for c in columns] for r in rows], float)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite position covariate")
    return dict(_oof(rows, x, seed, n_boot)[0], columns=list(columns))


def _nuisance(rows, x, model, seed, n_boot):
    if not np.isfinite(x).all():
        raise ValueError("nonfinite nuisance covariate")
    result, oof = _oof(rows, x, seed, n_boot)
    if model is None or oof is None:
        return result
    # In addition to the stand-alone OOF check, ask whether adding just this
    # nuisance to B3 can recover the temporal lift on the SAME held-out rows.
    test = np.array([r.get("split", "holdout") == "holdout" for r in rows])
    train = np.array([r.get("split") == "train" for r in rows])
    y, groups = _labels(rows)
    if np.unique(y[test]).size < 2:
        return dict(result, status="DIAGNOSTIC", reason="no two-class evaluation panel")
    tensors = [_tensor(r) for r in rows]
    b = np.array([b3_logit(t, model.spec) for t in tensors])
    joint = np.column_stack((b, x))
    if np.unique(y[train]).size == 2:
        nuisance = _logistic(x, y, train, test)
        augmented = _logistic(joint, y, train, test)
    elif test.all():
        nuisance = oof
        augmented = _oof(rows, joint, seed, 0)[1]
    else:
        return dict(result, status="DIAGNOSTIC", reason="no two-class training panel")
    full = np.array([model.score(t) for t, keep in zip(tensors, test) if keep])
    b, y = b[test], y[test]

    def measure(i):
        base, alone, joint_auc, temporal = [_metrics(y[i], s[i])[0]
                                            for s in (b, nuisance, augmented, full)]
        if base is None:
            return dict(nuisance_auroc=None, delta_auroc=None, temporal_lift=None, margin=None)
        return dict(nuisance_auroc=alone, delta_auroc=joint_auc - base,
                    temporal_lift=temporal - base, margin=temporal - joint_auc)

    gain = _estimates(groups[test], measure, "margin", seed, n_boot)
    result["gain_check"] = gain
    if result["status"] != "FAIL":
        if gain["temporal_lift"] <= 0:
            return dict(result, status="DIAGNOSTIC", reason="no positive temporal lift to challenge")
        return _report(result, gain["margin"] > 0)
    return result


def probe_hud_only(rows, model=None, *, seed=0, n_boot=200):
    """HUD clock visibility and optional measured HUD-border summaries."""
    x = np.asarray([np.r_[r["hud_clk"], r.get("hud_border", [])] for r in rows], float)
    return _nuisance(rows, x, model, seed, n_boot)


def probe_missingness_only(rows, model=None, *, seed=0, n_boot=200):
    def features(row):
        counts = [len(f.boxes) for f in row["frames"][:16]]
        tensor = _tensor(row)
        previous = tensor[:-1, :, FEATURE_INDEX["present"]].sum(axis=1)
        linked = np.count_nonzero(tensor[1:, :, FEATURE_INDEX["previous_slot"]], axis=1)
        return [*counts, counts.count(0), *(previous - linked)]
    x = np.asarray([features(r) for r in rows], float)
    return _nuisance(rows, x, model, seed, n_boot)


def _maxima(rows, errors, seed, n_boot):
    keys = list(errors[0])

    def measure(i):
        return {k: max(errors[j][k] for j in i) for k in keys}
    return _estimates([r["split_group"] for r in rows], measure, keys[0], seed, n_boot)


def probe_suffix_replacement(rows, model=None, *, seed=0, n_boot=200):
    rows = _held(rows)
    if not rows:
        return _diagnostic("no evaluation windows")
    errors = []
    dummy = FrameDetections(0, (DetectionBox(.1, .1, .9, .9, "heavy_occluder"),))
    for r in rows:
        history = list(r["frames"][:16])
        a = _tensor(r)
        changed = dict(r, frames=history + [dummy] * 16, remaining=-1., episode="replacement",
                       record_id="new", event_peak_sec=1.e9, outcome="other", future_frames=[dummy])
        b = prefix_tensor(changed)
        errors.append(dict(max_tensor_delta=float(np.max(np.abs(a - b))),
                           max_score_delta=float(abs(model.score(a) - model.score(b)))))
    result = _maxima(rows, errors, seed, n_boot)
    return _report(result, result["max_tensor_delta"] == result["max_score_delta"] == 0.)


def _overlay(frame):
    """Mask top/bottom 12% and upper-right watermark, preserving coordinates."""
    boxes = []
    for b in frame.boxes:
        x2, y1, y2 = b.x2, max(b.y1, .12), min(b.y2, .88)
        if x2 > .80 and y1 < .25:
            # Retain the larger unobscured rectangle.
            if (.80 - b.x1) * (y2 - y1) > (x2 - b.x1) * (y2 - .25):
                x2 = .80
            else:
                y1 = .25
        if x2 > b.x1 and y2 > y1:
            boxes.append(DetectionBox(b.x1, y1, x2, y2, b.class_group, b.conf))
    return FrameDetections(frame.frame_index, tuple(boxes))


def _ranks(x):
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - .5 * counts)[inv]
    return ranks - ranks.mean()


def probe_overlay_substitution(rows, model=None, *, seed=0, n_boot=200):
    rows = _held(rows)
    if not rows:
        return _diagnostic("no evaluation windows")
    original = np.array([model.score(_tensor(r)) for r in rows])
    masked = np.array([model.score(extract_causal_locus_tensor([_overlay(f) for f in r["frames"][:16]]))
                       for r in rows])

    def measure(i):
        a, b = original[i], masked[i]
        x, y = _ranks(a), _ranks(b)
        den = np.linalg.norm(x) * np.linalg.norm(y)
        k = ceil(len(i) / 10)
        # Include ties at the decile boundary instead of breaking by row order.
        u, v = [z >= np.partition(z, -k)[-k] for z in (a, b)]
        return dict(spearman=float(np.clip(x @ y / den, -1., 1.)) if den else None,
                    top_decile_jaccard=float((u & v).sum() / (u | v).sum()))

    result = _estimates([r["split_group"] for r in rows], measure, "spearman", seed, n_boot)
    rho = result["spearman"]
    return _report(result, None if rho is None else rho >= .90)


def probe_playback_correction(rows, model=None, *, seed=0, n_boot=200):
    """Change media time, verify normalized phase, then recover the 10 Hz grid."""
    rows = _held(rows)
    if not rows:
        return _diagnostic("no evaluation windows")
    factors = (.75, 1.25)
    errors = []
    for row in rows:
        frames = row["frames"][:16]
        times = np.array([f.offset_s for f in frames])
        orig = _tensor(row)
        phase = orig[:, :, FEATURE_INDEX["phi"]]
        err = dict(max_time_delta=0., max_phi_delta=0., max_tensor_delta=0., max_score_delta=0.)
        for factor in factors:
            media = times / factor
            restored = media * factor
            err["max_time_delta"] = max(err["max_time_delta"], float(np.max(abs(restored - times))))
            for j, slot in zip(*np.nonzero(phase)):
                phi = float(phase[j, slot])
                onset = int(j - round(phi * 15))
                scaled = relative_emergence_phase(media, onset, int(j))
                err["max_phi_delta"] = max(err["max_phi_delta"], float(abs(scaled - phi)))
            corrected = [FrameDetections(round(float(t * 10)) + 15, f.boxes)
                         for t, f in zip(restored, frames)]
            tensor = extract_causal_locus_tensor(corrected)
            err["max_tensor_delta"] = max(err["max_tensor_delta"], float(abs(orig - tensor).max()))
            err["max_score_delta"] = max(err["max_score_delta"], float(abs(
                model.score(orig) - model.score(tensor))))
        errors.append(err)
    result = _maxima(rows, errors, seed, n_boot)
    return _report(dict(result, factors=list(factors)), all(result[k] <= 1.e-7 for k in errors[0]))


def _components(rows, model):
    tensors = [_tensor(r) for r in rows]
    b = np.array([b3_logit(t, model.spec) for t in tensors])
    delta = np.array([model.delta_theta(t) for t in tensors])
    return b, model.b3_scale * b + model.b3_bias, delta


def _lift(y, b, full):
    a0, p0 = _metrics(y, b)
    a, p = _metrics(y, full)
    return dict(b3_auroc=a0, b3_ap=p0, auroc=a, ap=p,
                delta_auroc=None if a is None else a - a0,
                delta_ap=None if p is None else p - p0)


def evaluate_lift(y, baseline, scores, groups, *, seed=0, n_boot=200):
    """Paired held-out lift, with the same resampled roots in both models."""
    y, baseline = _inputs(y, baseline)
    _, scores = _inputs(y, scores)
    if len(groups) != len(y):
        raise ValueError("expected one split_group per observation")

    def measure(i):
        stats = _lift(y[i], baseline[i], scores[i])
        return {k: stats[k] for k in ("delta_auroc", "delta_ap")}

    return _estimates(groups, measure, "delta_auroc", seed, n_boot)


def probe_time_order_destruction(rows, model=None, *, seed=0, n_boot=200):
    """Re-track both disrupted histories. Freeze B3 and the static snapshot."""
    rows = _held(rows)
    y, groups = _labels(rows)
    if np.unique(y).size < 2:
        return _diagnostic("two evaluation classes required")
    b, fixed, delta = _components(rows, model)
    rng = np.random.default_rng(seed)
    reverse, shuffled = [], []
    for r in rows:
        snapshot = _tensor(r)

        def disrupted(order):
            frames = [FrameDetections(j, r["frames"][k].boxes) for j, k in enumerate(order)]
            return model.delta_theta(extract_causal_locus_tensor(frames), snapshot=snapshot)
        reverse.append(disrupted(range(15, -1, -1)))
        shuffled.append(disrupted(rng.permutation(16)))
    clean = fixed + delta
    rev, perm = fixed + reverse, fixed + shuffled

    def measure(i):
        original, _ = _metrics(y[i], clean[i])
        base, _ = _metrics(y[i], b[i])
        a, _ = _metrics(y[i], rev[i])
        p, _ = _metrics(y[i], perm[i])
        return dict(auroc=original, b3_auroc=base, reverse_auroc=a, shuffled_auroc=p,
                    delta_auroc=None if base is None else original - base,
                    delta_auroc_drop=None if base is None else original - (a + p) / 2)

    result = _estimates(groups, measure, "delta_auroc_drop", seed, n_boot)
    return _report(result, result["delta_auroc"] > 0 and result["delta_auroc_drop"] > 0)


def _root_permutations(blocks, n_perm, rng):
    """Enumerate within-stratum assignments when they fit the draw budget."""
    total = 1
    for block in blocks:
        for k in range(2, len(block) + 1):
            total *= k
            if total > n_perm:
                draws = (tuple(rng.permutation(b) for b in blocks) for _ in range(n_perm))
                return False, draws
    return True, product(*(permutations(b) for b in blocks))


def probe_b3_stratified_residual_permutation(rows, model=None, *, seed=0,
                                              n_boot=200, n_perm=200):
    """Permute root mean residuals within strata of root mean B3 on holdout."""
    if n_perm < 1:
        raise ValueError("positive permutation count required")
    rows = _held(rows)
    y, groups = _labels(rows)
    if np.unique(y).size < 2:
        return _diagnostic("two evaluation classes required")
    b, fixed, delta = _components(rows, model)
    full = fixed + delta
    result = _estimates(groups, lambda i: _lift(y[i], b[i], full[i]), "delta_auroc", seed, n_boot)
    _, membership, counts = np.unique(groups, return_inverse=True, return_counts=True)
    root_b = np.bincount(membership, weights=b) / counts
    root_delta = np.bincount(membership, weights=delta) / counts
    # Keep ties together. Use one pool if deciles would average fewer than two roots.
    edges = np.quantile(root_b, np.arange(1, 10) / 10) if len(root_b) >= 20 else []
    bins = np.searchsorted(edges, root_b)
    strata = [np.flatnonzero(bins == k) for k in np.unique(bins)]
    exact, draws = _root_permutations([root_delta[s] for s in strata], n_perm,
                                      np.random.default_rng(seed))
    shuffled = np.empty_like(root_delta)
    null = []
    for draw in draws:
        for idx, values in zip(strata, draw):
            shuffled[idx] = values
        # Apply one shift per root, retaining its within-root window differences.
        null.append(_metrics(y, full + (shuffled - root_delta)[membership]))
    null = np.asarray(null) - [result["b3_auroc"], result["b3_ap"]]
    # Exhaustive permutations already include the observed assignment.
    correction = 0 if exact else 1
    for name, values in zip(("delta_auroc", "delta_ap"), null.T):
        result["permuted_" + name] = float(values.mean())
        result["null_interval_" + name] = np.quantile(values, [.025, .975]).tolist()
        p = (correction + int((values >= result[name]).sum())) / (len(null) + correction)
        result["p_value" if name == "delta_auroc" else "p_value_ap"] = p
    result.update(n_perm=len(null), exact=exact, stratum_sizes=[len(s) for s in strata])
    return _report(result, result["delta_auroc"] > 0 and result["p_value"] < .05)


def _disjoint(rows):
    split = {}
    for r in rows:
        arm = r.get("split")
        if arm not in {"train", "dev", "holdout"}:
            return False
        if split.setdefault(r["split_group"], arm) != arm:
            return False
    return True


def _transfer(rows, model, seed, n_boot):
    y, groups = _labels(rows)
    if np.unique(y).size < 2:
        return _diagnostic("two holdout classes required")
    b, fixed, delta = _components(rows, model)
    full = fixed + delta
    result = _estimates(groups, lambda i: _lift(y[i], b[i], full[i]), "delta_auroc", seed, n_boot)
    return _report(result, result["delta_auroc"] > 0)


def probe_repost_component_holdout(rows, model=None, *, seed=0, n_boot=200,
                                   chronological_rows=None, chronological_model=None):
    """Check component isolation and a second, strictly later, frozen evaluation."""
    if not any(r.get("split") == "train" for r in rows):
        return _diagnostic("training roots required to verify isolation")
    if not _disjoint(rows):
        return dict(status="FAIL", reason="unknown split or repeated root across splits", ci95=None)
    result = _transfer(_held(rows), model, seed, n_boot)
    if chronological_rows is None:
        chronological_rows = rows
        chronological_model = model
        later = [r for r in _held(rows) if r.get("chronological")]
    else:
        later = _held(chronological_rows)
    earlier = [r for r in chronological_rows if r.get("split") in ("train", "dev")]
    if not _disjoint(chronological_rows):
        chrono = dict(status="FAIL", reason="chronological split leakage", ci95=None)
    elif (not later or not any(r["split"] == "train" for r in earlier)
          or chronological_model is None):
        chrono = _diagnostic("chronological cohort and its frozen model required")
    else:
        try:
            old = [float(r["era"]) for r in earlier]
            new = [float(r["era"]) for r in later]
        except (KeyError, TypeError, ValueError):
            chrono = _diagnostic("ordered numeric eras required")
        else:
            if not all(map(isfinite, old + new)) or max(old) >= min(new):
                chrono = dict(status="FAIL", reason="era overlap", ci95=None)
            else:
                chrono = _transfer(later, chronological_model, seed, n_boot)
                chrono.update(last_fit_era=max(old), first_test_era=min(new))
    statuses = {result["status"], chrono["status"]}
    status = "FAIL" if "FAIL" in statuses else "DIAGNOSTIC" if "DIAGNOSTIC" in statuses else "PASS"
    return dict(result, component_status=result["status"], chronological=chrono, status=status)


def run_full_placebo_suite(rows, model, *, seed=0, n_boot=200, n_perm=200,
                            chronological_rows=None, chronological_model=None):
    """Execute all ten probes on one locked panel and optional era panel."""
    if any("split" in r for r in rows) and not _disjoint(rows):
        raise ValueError("unrecognized split or split_group contamination")
    rows = [dict(r, tensor=_tensor(r)) for r in rows]
    options = dict(seed=seed, n_boot=n_boot)
    probes = (
        probe_suffix_replacement, probe_source_only, probe_position_only, probe_hud_only,
        probe_missingness_only, probe_overlay_substitution, probe_time_order_destruction,
        probe_playback_correction,
    )
    result = {probe.__name__.removeprefix("probe_"): probe(rows, model, **options)
              for probe in probes}
    result["b3_stratified_residual_permutation"] = probe_b3_stratified_residual_permutation(
        rows, model, **options, n_perm=n_perm)
    result["repost_component_holdout"] = probe_repost_component_holdout(
        rows, model, **options, chronological_rows=chronological_rows,
        chronological_model=chronological_model)
    return result
