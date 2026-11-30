"""Pass-1 baseline matcher: stage-1 registration + footprint overlap + Hungarian.

For each registered session pair (A, B) (pairs/<A>__<B>.npz pulls A points into B):
1. Accepted A footprints are carried into B's grid.
2. Candidates: accepted B ROIs whose centroid is within candidate_radius_px.
3. Evidence per candidate: centroid distance, IoU, Dice, cosine of footprint
   weights, area ratio, mutual nearest, IoU rank and margin, and the
   neighbour-displacement residual (how far this pair's displacement is from
   the median displacement of the k nearest matched pairs: the "context").
4. Hungarian assignment on 1 - IoU among candidates passing the gates.
5. Chance level: the same matching with A shifted by +-null_offset_px.
6. Rescue: accepted cells left unmatched that overlap a non-accepted ROI of the
   other session (candidates for cells the segmentation missed).
Tracks: matched edges, strongest first, joined by union-find without ever
putting two ROIs of one session in a track (tracks.link_edges)."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from . import footprints as fp
from . import tracks as trk

BIG = 1e6
SWEEP_IOU = (0.3, 0.4, 0.5, 0.6, 0.7)   # match / chance counts reported at these IoU cut-offs
NULL_DIRS = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], float)


def _gated_assignment(iou, dist, min_iou, max_dist):
    gate = (iou >= min_iou) & (dist <= max_dist)
    if not gate.any():
        return np.array([], int), np.array([], int)
    cost = np.where(gate, 1.0 - iou, BIG)
    i, j = linear_sum_assignment(cost)
    keep = gate[i, j]
    return i[keep], j[keep]


def neighbour_residual(ca, disp, mi, mj, cand_i, cand_j, k):
    """|displacement - median displacement of the k nearest matched pairs| for
    each candidate (i, j); a matched pair never counts as its own neighbour."""
    out = np.full(len(cand_i), np.nan)
    if len(mi) < 2:
        return out
    tree = cKDTree(ca[mi])
    kk = min(k + 1, len(mi))
    _, nb = tree.query(ca[cand_i], k=kk)
    nb = np.atleast_2d(nb)
    matched_pos = {(a, b): n for n, (a, b) in enumerate(zip(mi, mj))}
    mdisp = disp[mi, mj]
    for c, (i, j) in enumerate(zip(cand_i, cand_j)):
        self_n = matched_pos.get((i, j))
        use = [n for n in nb[c] if n != self_n][:k]
        med = np.median(mdisp[use], axis=0)
        out[c] = float(np.hypot(*(disp[i, j] - med)))
    return out


def match_pair(sa, sb, transform, bcfg, offset=(0.0, 0.0)):
    """Accepted-to-accepted matching of A into B. Returns a dict with the
    candidate table (indices are positions in sa.accepted / sb.accepted)."""
    ra, rb = sa.accepted, sb.accepted
    Ma_b, Ma_w, ca = fp.mapped_masks(sa, ra, transform.pull, sb.dims, offset)
    Mb_b, Mb_w = fp.masks(sb, rb)
    cb = sb.cent[rb]
    if len(ra) == 0 or len(rb) == 0:
        return dict(ra=ra, rb=rb, mi=np.array([], int), mj=np.array([], int), cand=pd.DataFrame())
    iou, dice, cos = fp.overlap(Ma_b, Ma_w, Mb_b, Mb_w)
    dist = cdist(ca, cb)
    mi, mj = _gated_assignment(iou, dist, bcfg["min_iou"], bcfg["max_dist_px"])
    return dict(ra=ra, rb=rb, ca=ca, cb=cb, iou=iou, dice=dice, cos=cos, dist=dist, mi=mi, mj=mj)


def candidate_table(sa, sb, m, bcfg):
    ra, rb = m["ra"], m["rb"]
    if not len(m["mi"]) and "dist" not in m:
        return pd.DataFrame()
    dist, iou = m["dist"], m["iou"]
    ci, cj = np.nonzero(dist <= bcfg["candidate_radius_px"])
    disp = m["cb"][None, :, :] - m["ca"][:, None, :]
    resid = neighbour_residual(m["ca"], disp, m["mi"], m["mj"], ci, cj, bcfg["neighbors_k"])
    nearest_b = dist.argmin(axis=1)
    nearest_a = dist.argmin(axis=0)
    masked = np.where(dist <= bcfg["candidate_radius_px"], iou, -1.0)
    srt = -np.sort(-masked, axis=1)
    best = srt[:, 0]
    second = np.where(srt[:, 1] >= 0, srt[:, 1], 0.0) if srt.shape[1] > 1 else np.zeros(len(ra))
    rank = (masked[ci, :] > iou[ci, cj][:, None]).sum(axis=1) + 1
    matched = set(zip(m["mi"].tolist(), m["mj"].tolist()))
    area_a, area_b = sa.area[ra[ci]], sb.area[rb[cj]]
    return pd.DataFrame(dict(
        pid_a=sa.pid, roi_a=ra[ci], pid_b=sb.pid, roi_b=rb[cj],
        dist_px=dist[ci, cj], iou=iou[ci, cj], dice=m["dice"][ci, cj], fp_cos=m["cos"][ci, cj],
        area_ratio=np.minimum(area_a, area_b) / np.maximum(np.maximum(area_a, area_b), 1),
        mutual_nearest=(nearest_b[ci] == cj) & (nearest_a[cj] == ci),
        iou_rank=rank, iou_margin=np.where(rank == 1, best[ci] - second[ci], iou[ci, cj] - best[ci]),
        nbr_resid_px=resid, snr_a=sa.snr[ra[ci]], snr_b=sb.snr[rb[cj]],
        matched=[(a, b) in matched for a, b in zip(ci, cj)]))


def null_matches(sa, sb, transform, bcfg, return_iou=False):
    """Mean number of gated Hungarian matches with A offset by null_offset_px
    in 4 directions: matches expected from chance alone. With return_iou, also
    the IoU of every chance match (all 4 offsets; weight each by 1/4)."""
    n, ious = [], []
    for d in NULL_DIRS:
        m = match_pair(sa, sb, transform, bcfg, offset=d * bcfg["null_offset_px"])
        n.append(len(m["mi"]))
        if len(m["mi"]):
            ious.append(m["iou"][m["mi"], m["mj"]])
    mean = float(np.mean(n))
    if return_iou:
        return mean, (np.concatenate(ious) if ious else np.zeros(0))
    return mean


def rescue(src, dst, rois_src, mapper, bcfg):
    """Unmatched accepted ROIs of src overlapping a non-accepted ROI of dst."""
    other = np.flatnonzero(dst.label != "A")
    if len(rois_src) == 0 or len(other) == 0:
        return pd.DataFrame()
    Ms_b, Ms_w, cs = fp.mapped_masks(src, rois_src, mapper, dst.dims)
    Md_b, Md_w = fp.masks(dst, other)
    iou, _, cos = fp.overlap(Ms_b, Ms_w, Md_b, Md_w)
    dist = cdist(cs, dst.cent[other])
    ok = (iou >= bcfg["rescue_min_iou"]) & (dist <= bcfg["max_dist_px"])
    i, j = np.nonzero(ok)
    return pd.DataFrame(dict(pid_src=src.pid, roi_src=rois_src[i], pid_dst=dst.pid, roi_dst=other[j],
                             dst_label=dst.label[other[j]], iou=iou[i, j], fp_cos=cos[i, j], dist_px=dist[i, j]))


def run(sessions, registration, bcfg, log=print):
    """Match every registered pair, link tracks. Returns dict of DataFrames."""
    by_pid = {s.pid: s for s in sessions}
    order = {s.pid: i for i, s in enumerate(sessions)}
    cand_all, pair_rows, rescue_all = [], [], []
    for r in registration.pair_rows():
        a, b = by_pid.get(r["pid_a"]), by_pid.get(r["pid_b"])
        t = registration.pair(r["pid_a"], r["pid_b"])
        if a is None or b is None or t is None:
            continue
        m = match_pair(a, b, t, bcfg)
        cand = candidate_table(a, b, m, bcfg)
        n_match = len(m["mi"])
        n_null, null_iou = null_matches(a, b, t, bcfg, return_iou=True)
        real_iou = m["iou"][m["mi"], m["mj"]] if n_match else np.zeros(0)
        sweep = {}
        for thr in SWEEP_IOU:
            k = f"{int(round(100 * thr)):02d}"
            sweep[f"n_matched_iou{k}"] = int((real_iou >= thr).sum())
            sweep[f"n_null_iou{k}"] = float((null_iou >= thr).sum() / len(NULL_DIRS))
        un_a = np.setdiff1d(m["ra"], m["ra"][m["mi"]]) if n_match else m["ra"]
        un_b = np.setdiff1d(m["rb"], m["rb"][m["mj"]]) if n_match else m["rb"]
        resc = pd.concat([rescue(a, b, un_a, t.pull, bcfg), rescue(b, a, un_b, t.push, bcfg)], ignore_index=True)
        gap = order[b.pid] - order[a.pid]
        if len(cand):
            cand.insert(4, "gap", gap)
            cand["reg_pass"] = bool(r["pass"])
            cand["reg_corr"] = r.get("corr_final")
            cand_all.append(cand)
        rescue_all.append(resc)
        pair_rows.append(dict(pid_a=a.pid, pid_b=b.pid, session_a=a.session, session_b=b.session, gap=gap,
                              days=b.day - a.day, reg_pass=bool(r["pass"]), reg_corr=r.get("corr_final"),
                              reg_match_excess=r.get("match_excess_final"), n_acc_a=len(m["ra"]),
                              n_acc_b=len(m["rb"]), n_matched=n_match, n_null=n_null,
                              fdr_est=n_null / n_match if n_match else np.nan,
                              frac_a_matched=n_match / max(len(m["ra"]), 1), n_rescue=len(resc), **sweep))
        log(f"  {a.session} -> {b.session} gap {gap}: {n_match} matched of {len(m['ra'])}/{len(m['rb'])} "
            f"accepted, chance {n_null:.1f}, rescue {len(resc)}{'' if r['pass'] else '  (registration FAIL)'}")
    cand = pd.concat(cand_all, ignore_index=True) if cand_all else pd.DataFrame()
    pairs = pd.DataFrame(pair_rows)
    edges = cand[cand["matched"]].copy() if len(cand) else pd.DataFrame(columns=trk.EDGE_KEY + ["gap", "iou"])
    edges["score"] = edges["iou"]
    link_in = edges[edges["reg_pass"]] if bcfg.get("link_require_pass", True) and len(edges) else edges
    nodes = [(s.pid, int(k)) for s in sessions for k in s.accepted]
    session_of = {n: n[0] for n in nodes}
    assign, linked = trk.link_edges(nodes, session_of, link_in)
    edges = edges.merge(linked[trk.EDGE_KEY + ["link"]], on=trk.EDGE_KEY, how="left")
    edges["link"] = edges["link"].fillna("registration_fail")
    track_of = trk.number_tracks(assign, order)
    tracks = trk.track_table(sessions, track_of)
    trk.check(tracks)
    return dict(tracks=tracks, edges=edges, candidates=cand, pairs=pairs,
                rescue=pd.concat(rescue_all, ignore_index=True) if rescue_all else pd.DataFrame())
