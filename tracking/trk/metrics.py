"""Tracking quality metrics without ground truth (and with it, once the GUI's
pair labels exist). All metrics are on accepted cells unless stated."""
import numpy as np
import pandas as pd

from . import footprints as fp
from . import tracks as trk


def accepted_only(tracks):
    t = tracks[tracks["seg_label"] == "A"]
    return trk.finish(t) if len(t) else t


def session_index(sessions):
    return {s.pid: i for i, s in enumerate(sessions)}


# ── Track-level ──────────────────────────────────────────────────────────────

def track_lengths(tracks_acc):
    n = tracks_acc.groupby("track_id")["session"].nunique()
    return n.value_counts().sort_index().rename_axis("n_sessions").reset_index(name="n_tracks")


def survival(tracks_acc, sessions, max_gap):
    """Fraction of session i's accepted cells whose track has an accepted ROI in
    session i + delta, for delta = 1..max_gap."""
    pids = [s.pid for s in sessions]
    days = {s.pid: s.day for s in sessions}
    members = tracks_acc.groupby("track_id")["pid"].apply(set).to_dict()
    tid = tracks_acc.groupby("pid")["track_id"].apply(list).to_dict()
    rows = []
    for i, p in enumerate(pids):
        cells = tid.get(p, [])
        if not cells:
            continue
        for d in range(1, max_gap + 1):
            if i + d >= len(pids):
                break
            q = pids[i + d]
            found = np.mean([q in members[t] for t in cells])
            rows.append(dict(pid=p, pid_later=q, delta=d, days=days[q] - days[p], n_cells=len(cells), frac_found=found))
    return pd.DataFrame(rows)


def session_matrix(tracks_acc, sessions):
    """M[i, j]: fraction of session i's accepted cells whose track reaches session j."""
    pids = [s.pid for s in sessions]
    pos = {p: i for i, p in enumerate(pids)}
    M = np.full((len(pids), len(pids)), np.nan)
    members = tracks_acc.groupby("track_id")["pid"].apply(set).to_dict()
    for p, g in tracks_acc.groupby("pid"):
        if p not in pos:
            continue
        tids = g["track_id"].to_numpy()
        for q in pids:
            M[pos[p], pos[q]] = np.mean([q in members[t] for t in tids])
    return pids, M


def ref_jitter(tracks_acc, sessions, registration, um_per_pixel):
    """Spread of each multi-session track's centroids in the reference space
    (mean distance to the track's mean position), in um. Only trustworthy when
    every member's session registered to the reference (ref_ok column); the
    single reference fails for sessions far from it in time."""
    ref, ok = {}, {}
    ref_pass = (dict(zip(registration.ref["pid"], registration.ref["pass"].astype(str).str.lower() == "true"))
                if getattr(registration, "ref", None) is not None else {})
    for s in sessions:
        ref[s.pid] = fp.ref_centroids(s, registration.to_ref(s.pid))
        ok[s.pid] = bool(ref_pass.get(s.pid, True))
    rows = []
    for t, g in tracks_acc.groupby("track_id"):
        if len(g) < 2:
            continue
        pts = np.array([ref[p][r] for p, r in zip(g["pid"], g["roi_id"])])
        if np.isnan(pts).any():
            continue
        jit = np.hypot(*(pts - pts.mean(axis=0)).T).mean() * um_per_pixel
        rows.append(dict(track_id=int(t), n_sessions=len(g), jitter_um=float(jit),
                         ref_ok=all(ok[p] for p in g["pid"]),
                         ref_y=float(pts[:, 0].mean()), ref_x=float(pts[:, 1].mean())))
    return pd.DataFrame(rows)


def pair_spread(geo, tracks_acc, um_per_pixel):
    """Per track, from its linked pairs (gap <= edge_max_gap) measured with the
    pairwise transforms: median and max centroid distance after registration
    (um) and the smallest IoU. Independent of the single-reference registration."""
    n = tracks_acc.groupby("track_id")["session"].nunique().rename("n_sessions")
    if geo is None or not len(geo):
        return pd.DataFrame(columns=["track_id", "n_sessions", "edge_dist_med_um", "edge_dist_max_um", "edge_iou_min"])
    g = geo.groupby("track_id").agg(edge_dist_med_um=("geo_dist_px", "median"), edge_dist_max_um=("geo_dist_px", "max"),
                                    edge_iou_min=("geo_iou", "min"), n_edges=("geo_iou", "size"))
    g[["edge_dist_med_um", "edge_dist_max_um"]] *= um_per_pixel
    return g.join(n).reset_index()


# ── Edge-level ───────────────────────────────────────────────────────────────

def edge_geometry(edges, sessions, registration):
    """For each edge (earlier session first) whose session pair was registered:
    distance and IoU after registration, the best IoU of A's ROI with any other
    accepted B ROI (nearest non-member), and the pair's Gate-1 status."""
    by_pid = {s.pid: s for s in sessions}
    reg_pass = {(r["pid_a"], r["pid_b"]): bool(r["pass"]) for r in registration.pair_rows()}
    out = []
    for (pa, pb), g in edges.groupby(["pid_a", "pid_b"]):
        t = registration.pair(pa, pb)
        if t is None:
            continue
        sa, sb = by_pid[pa], by_pid[pb]
        ra = g["roi_a"].to_numpy(int)
        rb = g["roi_b"].to_numpy(int)
        acc_b = sb.accepted
        Ma_b, Ma_w, ca = fp.mapped_masks(sa, ra, t.pull, sb.dims)
        cols = np.unique(np.concatenate([rb, acc_b]))
        Mb_b, Mb_w = fp.masks(sb, cols)
        iou, _, cos = fp.overlap(Ma_b, Ma_w, Mb_b, Mb_w)
        pos = {c: i for i, c in enumerate(cols)}
        jb = np.array([pos[r] for r in rb])
        own = iou[np.arange(len(ra)), jb]
        acc_mask = np.isin(cols, acc_b)
        other = np.where(acc_mask[None, :], iou, -1.0)
        other[np.arange(len(ra)), jb] = -1.0
        best_other = other.max(axis=1) if other.shape[1] else np.full(len(ra), np.nan)
        dist = np.hypot(*(sb.cent[rb] - ca).T)
        out.append(g.assign(geo_dist_px=dist, geo_iou=own, geo_fp_cos=cos[np.arange(len(ra)), jb],
                            geo_best_other_iou=np.maximum(best_other, 0), reg_pass=reg_pass.get((pa, pb))))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def transitivity(direct):
    """direct: matched pair table (pid_a, roi_a, pid_b, roi_b) from a pairwise
    matcher. For sessions i < j < k with all three pairs matched: does a -> b -> c
    agree with the direct a -> c match? Returns counts by gap pattern."""
    m = {}
    for pa, ra, pb, rb in direct[trk.EDGE_KEY].itertuples(index=False):
        m.setdefault((pa, pb), {})[int(ra)] = int(rb)
    pairs = set(m)
    rows = []
    for (pi, pj) in pairs:
        for (pj2, pk) in pairs:
            if pj2 != pj or (pi, pk) not in pairs:
                continue
            ij, jk, ik = m[(pi, pj)], m[(pj, pk)], m[(pi, pk)]
            cons = inc = und = 0
            for a, b in ij.items():
                if b not in jk:
                    continue
                c = jk[b]
                if a not in ik:
                    und += 1
                elif ik[a] == c:
                    cons += 1
                else:
                    inc += 1
            rows.append(dict(pid_i=pi, pid_j=pj, pid_k=pk, consistent=cons, inconsistent=inc, direct_missing=und))
    return pd.DataFrame(rows)


def agreement(tracks_x, tracks_y, sessions, max_gap):
    """Two methods on the accepted ROIs both cover: implied-edge Jaccard (edges
    up to max_gap sessions), adjusted Rand index of the track partitions, and the
    edges only one method has."""
    from sklearn.metrics import adjusted_rand_score
    order = session_index(sessions)
    key = ["pid", "roi_id"]
    common = tracks_x[key].merge(tracks_y[key], on=key)
    tx = tracks_x.merge(common, on=key)
    ty = tracks_y.merge(common, on=key)
    ex = trk.implied_edges(tx, order, max_gap)
    ey = trk.implied_edges(ty, order, max_gap)
    sx = set(map(tuple, ex[trk.EDGE_KEY].to_numpy().tolist()))
    sy = set(map(tuple, ey[trk.EDGE_KEY].to_numpy().tolist()))
    union = sx | sy
    m = tx[key + ["track_id"]].merge(ty[key + ["track_id"]], on=key, suffixes=("_x", "_y"))
    ari = adjusted_rand_score(m["track_id_x"], m["track_id_y"]) if len(m) else np.nan
    only = [dict(zip(trk.EDGE_KEY, e), only_in="x") for e in sorted(sx - sy)] + \
           [dict(zip(trk.EDGE_KEY, e), only_in="y") for e in sorted(sy - sx)]
    dis = pd.DataFrame(only, columns=trk.EDGE_KEY + ["only_in"])
    if len(dis):
        dis["gap"] = dis["pid_b"].map(order) - dis["pid_a"].map(order)
    summ = dict(n_common_rois=len(common), n_edges_x=len(sx), n_edges_y=len(sy), n_edges_both=len(sx & sy),
                edge_jaccard=len(sx & sy) / len(union) if union else np.nan, ari=ari)
    return summ, dis


# ── Segmentation context ─────────────────────────────────────────────────────

def segmentation_context(tracks):
    """Tracks with at least one accepted ROI and at least one other ROI: how
    many also hold non-accepted ROIs (only methods that track every component,
    i.e. ROICaT, can have these)."""
    g = tracks.groupby("track_id")["seg_label"]
    n_acc = g.apply(lambda s: (s == "A").sum())
    n_other = g.apply(lambda s: (s != "A").sum())
    multi = (n_acc >= 1) & (n_acc + n_other >= 2)
    labels = tracks[tracks["track_id"].isin(n_acc.index[multi & (n_other > 0)]) & (tracks["seg_label"] != "A")]
    return dict(n_tracks_with_accepted_multi=int(multi.sum()),
                n_with_nonaccepted=int((multi & (n_other > 0)).sum()),
                frac_with_nonaccepted=float((multi & (n_other > 0)).sum() / max(multi.sum(), 1)),
                nonaccepted_labels=labels["seg_label"].replace("", "blank").value_counts().to_dict())


# ── With manual labels ───────────────────────────────────────────────────────

def score_against_labels(edges_implied, pair_labels):
    """Edge precision/recall against the GUI's pair labels (label same/not_same).
    Labelled-same pairs missing from the method count as misses; labelled
    not_same pairs present count as false positives."""
    key = trk.EDGE_KEY
    lab = pair_labels.drop_duplicates(key, keep="last")
    m = lab.merge(edges_implied[key].assign(predicted=True), on=key, how="left")
    m["predicted"] = m["predicted"].eq(True)
    same = m["label"] == "same"
    tp, fp_, fn = int((same & m["predicted"]).sum()), int((~same & m["predicted"]).sum()), int((same & ~m["predicted"]).sum())
    return dict(n_labelled=len(m), tp=tp, fp=fp_, fn=fn,
                precision=tp / (tp + fp_) if tp + fp_ else np.nan, recall=tp / (tp + fn) if tp + fn else np.nan)
