"""ROICaT output (OLL_Processing/oll_roicat.py) -> canonical track tables.

oll_roicat.py feeds ROICaT the rows of each session's stat.npy, optionally
filtered (tracking_params.json); stat.npy row i is CaImAn component i (written
by oll_caiman_segmentation._save_caiman_as_suite2p_gui). The ROI selection is
rebuilt exactly as OLL_Processing src/f31/roicat_io._roicat_selection_mask does
and checked against the ROI counts ROICaT recorded, so a ROICaT index is never
translated to the wrong component.

Extra files written by oll_roicat.py since the seed fix (read when present):
  roicat_similarities/<name>.npz   sparse (n_roi_total, n_roi_total) similarities
  roicat_quality_metrics.npz       per-ROI / per-cluster quality arrays"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import sparse

from . import tracks as trk


def load_raw(raw_dir):
    with open(os.path.join(raw_dir, "roicat_labels.json")) as f:
        labels = json.load(f)
    p = os.path.join(raw_dir, "tracking_params.json")
    params = json.load(open(p)) if os.path.exists(p) else {}
    return labels, params


def selection(seg_dir, params):
    """Boolean mask over all components: the ROIs ROICaT was given. Mirrors
    oll_roicat._filter_stat (and roicat_io._roicat_selection_mask)."""
    iscell = np.load(os.path.join(seg_dir, "iscell.npy"))
    n = len(iscell)
    min_snr, rval_thr, border = params.get("min_snr"), params.get("rval_thr"), params.get("border_pix")
    if any(v is not None for v in (min_snr, rval_thr, border)):
        scores = np.load(os.path.join(seg_dir, "quality_scores.npz"))
        mask = np.ones(n, bool)
        if min_snr is not None:
            mask &= scores["snr"].astype(np.float32) >= min_snr
        if rval_thr is not None:
            mask &= scores["rval"].astype(np.float32) >= rval_thr
        if border is not None:
            ops = np.load(os.path.join(seg_dir, "ops.npy"), allow_pickle=True).item()
            H, W = int(ops["Ly"]), int(ops["Lx"])
            stat = np.load(os.path.join(seg_dir, "stat.npy"), allow_pickle=True)
            for i in range(n):
                if mask[i]:
                    cy, cx = (float(v) for v in stat[i].get("med", [H / 2, W / 2])[:2])
                    if cy < border or cy > H - border or cx < border or cx > W - border:
                        mask[i] = False
        return mask
    if params.get("segmentation_params"):
        return iscell[:, 0] > 0.5
    return np.ones(n, bool)


def index_maps(labels, params, seg_dirs):
    """{session_id: component index of each ROICaT ROI}; raises on a count mismatch."""
    out = {}
    for sid, n_exp in zip(labels["session_ids"], labels["n_roi_bySession"]):
        comp = np.flatnonzero(selection(seg_dirs[sid], params))
        if len(comp) != n_exp:
            raise ValueError(f"{sid}: rebuilt ROICaT selection has {len(comp)} ROIs, roicat_labels.json "
                             f"has {n_exp}; the run does not match this segmentation")
        out[sid] = comp
    return out


def load_similarities(raw_dir):
    out = {}
    for p in sorted(glob.glob(os.path.join(raw_dir, "roicat_similarities", "*.npz"))):
        try:
            out[os.path.splitext(os.path.basename(p))[0]] = sparse.load_npz(p).tocsr()
        except (ValueError, OSError):
            pass
    return out


def load_quality(raw_dir):
    p = os.path.join(raw_dir, "roicat_quality_metrics.npz")
    if not os.path.exists(p):
        return {}
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def convert(raw_dir, sessions, max_gap=3):
    """Returns dict(tracks, edges, info). Tracks hold every ROI ROICaT was given
    (accepted or not, seg_label says which); ROIs ROICaT left unclustered (-1)
    become single-session tracks. Edges: ROI pairs sharing a cluster within
    max_gap sessions, with ROICaT's similarities when saved."""
    labels, params = load_raw(raw_dir)
    by_session = {s.session: s for s in sessions}
    missing = [sid for sid in labels["session_ids"] if sid not in by_session]
    if missing:
        raise ValueError(f"ROICaT sessions not loaded: {missing}")
    seg_dirs = {sid: by_session[sid].fold for sid in labels["session_ids"]}
    maps = index_maps(labels, params, seg_dirs)
    for sid, comp in maps.items():
        K = by_session[sid].K
        if len(comp) and comp.max() >= K:
            raise ValueError(f"{sid}: stat.npy has more rows than results.hdf5 components ({K})")

    quality = load_quality(raw_dir)
    n_total = int(sum(labels["n_roi_bySession"]))
    per_roi = {k: v for k, v in quality.items() if v.ndim == 1 and len(v) == n_total}
    offsets = np.concatenate([[0], np.cumsum(labels["n_roi_bySession"])[:-1]]).astype(int)

    rows, gidx = [], {}
    next_single = 0
    for si, sid in enumerate(labels["session_ids"]):
        s = by_session[sid]
        for local, (lab, comp) in enumerate(zip(labels["labels_bySession"][si], maps[sid])):
            g = int(offsets[si] + local)
            row = dict(roicat_label=int(lab), pid=s.pid, session=sid, roi_id=int(comp), seg_label=s.label[comp],
                       global_index=g, **{f"rq_{k}": float(v[g]) for k, v in per_roi.items()})
            if lab < 0:
                row["key"] = f"single{next_single}"
                next_single += 1
            else:
                row["key"] = f"c{int(lab)}"
            rows.append(row)
            gidx[(s.pid, int(comp))] = g
    df = pd.DataFrame(rows)
    # Tracks numbered by their first (session, roi), as the other methods
    order = {s.pid: i for i, s in enumerate(sessions)}
    first = df.assign(o=df["pid"].map(order)).sort_values(["o", "roi_id"]).drop_duplicates("key")
    ids = {k: i for i, k in enumerate(first["key"])}
    df["track_id"] = df["key"].map(ids)
    dup = df.duplicated(["track_id", "pid"], keep="first")
    df["roicat_dup_in_session"] = dup
    if dup.any():  # HDBSCAN can put two ROIs of one session in a cluster: split extras off
        base = int(df["track_id"].max()) + 1
        df.loc[dup, "track_id"] = base + np.arange(int(dup.sum()))
    tracks = trk.finish(df.drop(columns=["key"]))
    trk.check(tracks)

    edges = trk.implied_edges(tracks, order, max_gap)
    sims = load_similarities(raw_dir)
    if len(edges):
        ga = np.array([gidx[(p, r)] for p, r in edges[["pid_a", "roi_a"]].itertuples(index=False)])
        gb = np.array([gidx[(p, r)] for p, r in edges[["pid_b", "roi_b"]].itertuples(index=False)])
        for name, S in sims.items():
            edges[f"sim_{name}"] = np.asarray(S[ga, gb]).ravel()
        if "dconj_pruned" in sims:      # a sparse distance; absent (stored 0) = pruned away
            d = edges["sim_dconj_pruned"].where(edges["sim_dconj_pruned"] != 0)
            edges["sim_dconj_pruned"] = d
            edges["score"] = 1.0 - d
        else:
            edges["score"] = np.nan
    info = dict(raw_dir=raw_dir, params=params, n_roi_total=n_total, n_dup_in_session=int(dup.sum()),
                similarities=sorted(sims), quality_keys=sorted(quality))
    return dict(tracks=tracks, edges=edges, info=info)
