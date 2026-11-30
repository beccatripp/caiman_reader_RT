#!/usr/bin/env python
"""Audit tracking quality for one mouse x plane (compute step; audit_plots.py draws).

Methods: the newest baseline-* and roicat-* folders (or --methods). Metrics are
on accepted cells; ROICaT tracks are restricted to their accepted ROIs.
  registration_pairs.csv     Gate-1 QC of every registered pair (stage-1 run)
  pairs_chance_<m>.csv       baseline only: matches vs chance (A offset 40 px), FDR by pair
  lengths_<m>.csv            tracks by number of sessions
  survival_<m>.csv           fraction of session-i cells found in session i + delta
  session_matrix_<m>.csv     fraction of session-i cells whose track reaches session j
  spread_<m>.csv             per track, from its linked pairs (pairwise transforms):
                             median / max centroid distance (um), smallest IoU
  jitter_<m>.csv             spread of each track's centroids in reference space (um);
                             only tracks with ref_ok are trustworthy (single reference
                             registration fails for sessions far from it)
  edge_geometry_<m>.csv      IoU / distance after registration of every edge within
                             edge_max_gap sessions, vs the best non-member overlap
  transitivity_<m>.csv       baseline only: a->b->c against the direct a->c match
  disagreements.csv          edges only one method has (review list for the GUI)
  pair_label_scores.csv      precision / recall vs GUI pair labels, when any exist
  summary.json, log.txt

Output <output_root>/<mouse>/<plane>/audit/<YY-MM-DD>-vNNN/ (never overwritten).

  python tracking/scripts/audit_compute.py --mouse RB06 --plane plane0
  sbatch --array=0-1 tracking/slurm/audit.sbatch --mouse RB06
"""
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import pandas as pd

import trk  # noqa: F401
from trk import cli, io, metrics
from trk import tracks as trk_t


def describe(x):
    x = pd.Series(x).dropna()
    if not len(x):
        return {}
    return dict(n=int(len(x)), mean=float(x.mean()), median=float(x.median()),
                p10=float(x.quantile(0.1)), p90=float(x.quantile(0.9)))


def main():
    ap = cli.parser(__doc__)
    ap.add_argument("--methods", nargs="+", help="method folder names (default: newest baseline-* and roicat-*)")
    a = ap.parse_args()
    cfg, mouse, plane = cli.resolve(a)
    acfg = cfg["audit"]
    mdirs = cli.method_dirs(cfg, mouse, plane, a.methods)
    if not mdirs:
        sys.exit("no method folders to audit")
    out = cli.dated_version_dir(os.path.join(cfg["output_root"], mouse, plane, "audit"))
    log = cli.Log()
    log(f"{mouse} {plane}: auditing {list(mdirs)} -> {out}")
    registration = io.Registration(cfg, mouse, plane)
    sessions = io.load_sessions(cfg, mouse, plane, log=log)
    order = metrics.session_index(sessions)
    reg = registration.pairs.copy()
    io.write_csv_new(reg, os.path.join(out, "registration_pairs.csv"))
    summary = dict(mouse=mouse, plane=plane, methods={k: v for k, v in mdirs.items()},
                   sessions=[s.pid for s in sessions], n_sessions=len(sessions),
                   registration=dict(dir=registration.dir, n_pairs=len(reg), n_pass=int(reg["pass"].sum()),
                                     failed=reg.loc[~reg["pass"], ["session_a", "session_b"]].values.tolist()),
                   per_method={}, run=io.run_info(cfg))

    acc_tracks = {}
    for name, d in mdirs.items():
        log(f"[{name}]")
        tracks = cli.read_tracks(d)
        tracks = tracks[tracks["pid"].isin(order)]
        ta = metrics.accepted_only(tracks)
        acc_tracks[name] = ta
        ms = dict(n_rois=len(tracks), n_accepted=len(ta), n_tracks_accepted=int(ta["track_id"].nunique()))

        lengths = metrics.track_lengths(ta)
        io.write_csv_new(lengths, os.path.join(out, f"lengths_{name}.csv"))
        multi = ta.groupby("track_id")["session"].nunique()
        ms["frac_cells_in_multi_tracks"] = float(ta["track_id"].map(multi).gt(1).mean()) if len(ta) else np.nan
        ms["n_tracks_all_sessions"] = int((multi == len(sessions)).sum())

        surv = metrics.survival(ta, sessions, acfg["max_gap_survival"])
        io.write_csv_new(surv, os.path.join(out, f"survival_{name}.csv"))
        if len(surv):
            ms["survival_by_delta"] = {int(k): float(v) for k, v in surv.groupby("delta")["frac_found"].mean().round(4).items()}
            nonmono = surv.groupby("delta")["frac_found"].mean().diff().gt(0.02).sum()
            ms["survival_nonmonotone_steps"] = int(nonmono)

        pids, M = metrics.session_matrix(ta, sessions)
        io.write_csv_new(pd.DataFrame(M, index=pids, columns=pids).reset_index(names="pid"),
                         os.path.join(out, f"session_matrix_{name}.csv"))

        jit = metrics.ref_jitter(ta, sessions, registration, cfg["um_per_pixel"])
        io.write_csv_new(jit, os.path.join(out, f"jitter_{name}.csv"))
        ms["jitter_um_ref_ok"] = describe(jit.loc[jit["ref_ok"], "jitter_um"]) if len(jit) else {}
        ms["n_tracks_ref_ok"] = int(jit["ref_ok"].sum()) if len(jit) else 0

        edges = trk_t.implied_edges(ta, order, acfg["edge_max_gap"])
        geo = metrics.edge_geometry(edges, sessions, registration)
        io.write_csv_new(geo, os.path.join(out, f"edge_geometry_{name}.csv"))
        spread = metrics.pair_spread(geo, ta, cfg["um_per_pixel"])
        io.write_csv_new(spread, os.path.join(out, f"spread_{name}.csv"))
        if len(spread):
            ms["track_edge_dist_med_um"] = describe(spread["edge_dist_med_um"])
            ms["frac_tracks_edge_over_5um"] = float((spread["edge_dist_max_um"] > 5).mean())
        if len(geo):
            ms["edges"] = dict(
                n=len(edges), n_with_registration=len(geo), iou=describe(geo["geo_iou"]),
                dist_px=describe(geo["geo_dist_px"]),
                frac_iou_below_gate=float((geo["geo_iou"] < cfg["baseline"]["min_iou"]).mean()),
                frac_other_overlaps_more=float((geo["geo_best_other_iou"] > geo["geo_iou"]).mean()),
                frac_on_failed_registration=float((geo["reg_pass"] == False).mean()))  # noqa: E712
            ms["edges_by_gap"] = geo.groupby("gap").agg(n=("geo_iou", "size"), iou_median=("geo_iou", "median"),
                                                        frac_iou_below_gate=("geo_iou", lambda x: float(
                                                            (x < cfg["baseline"]["min_iou"]).mean()))
                                                        ).reset_index().to_dict("records")

        ms["segmentation_context"] = metrics.segmentation_context(tracks) if len(tracks) else {}

        if name.startswith("baseline"):
            pc = glob.glob(os.path.join(d, f"pairs_{name}.csv"))
            if pc:
                pairs = pd.read_csv(pc[0])
                io.write_csv_new(pairs, os.path.join(out, f"pairs_chance_{name}.csv"))
                g = pairs.groupby("gap")[["n_matched", "n_null"]].sum()
                ms["chance_fdr_by_gap"] = {int(k): float(v) for k, v in (g["n_null"] / g["n_matched"].clip(lower=1)).round(4).items()}
                ms["chance_fdr_failed_registration"] = float(
                    pairs.loc[~pairs["reg_pass"], "n_null"].sum() / max(pairs.loc[~pairs["reg_pass"], "n_matched"].sum(), 1))
                ms["n_rescue"] = int(pairs["n_rescue"].sum())
                sweep = sorted(c[len("n_matched_iou"):] for c in pairs.columns if c.startswith("n_matched_iou"))
                if sweep:
                    ok = pairs[pairs["reg_pass"]]
                    ms["chance_by_iou_threshold"] = [
                        dict(min_iou=int(k) / 100, n_matched=int(ok[f"n_matched_iou{k}"].sum()),
                             n_chance=float(ok[f"n_null_iou{k}"].sum()),
                             fdr=float(ok[f"n_null_iou{k}"].sum() / max(ok[f"n_matched_iou{k}"].sum(), 1)))
                        for k in sweep]
            ep = os.path.join(d, f"edges_{name}.csv")
            if os.path.exists(ep):
                direct = pd.read_csv(ep)
                tr = metrics.transitivity(direct)
                io.write_csv_new(tr, os.path.join(out, f"transitivity_{name}.csv"))
                if len(tr):
                    c, i_ = tr["consistent"].sum(), tr["inconsistent"].sum()
                    ms["transitivity"] = dict(consistent=int(c), inconsistent=int(i_),
                                              direct_missing=int(tr["direct_missing"].sum()),
                                              frac_inconsistent=float(i_ / max(c + i_, 1)))
                ms["link_status"] = {str(k): int(v) for k, v in direct["link"].value_counts().items()}

        if name.startswith("roicat"):
            rq = [c for c in tracks.columns if c.startswith("rq_")]
            ms["roicat_quality"] = {c: describe(pd.to_numeric(ta[c], errors="coerce")) for c in rq}
            if "roicat_dup_in_session" in tracks:
                ms["roicat_dup_in_session"] = int(tracks["roicat_dup_in_session"].astype(str).eq("True").sum())

        summary["per_method"][name] = ms
        log(f"  {ms['n_accepted']} accepted ROIs, {ms['n_tracks_accepted']} tracks, "
            f"{100 * ms['frac_cells_in_multi_tracks']:.0f}% of cells in multi-session tracks; "
            f"survival d=1 {ms.get('survival_by_delta', {}).get(1, np.nan):.2f}; "
            f"edge IoU median {ms.get('edges', {}).get('iou', {}).get('median', np.nan):.2f}; "
            f"tracks with a link > 5 um {100 * ms.get('frac_tracks_edge_over_5um', np.nan):.0f}%; "
            f"FDR by gap {ms.get('chance_fdr_by_gap', '-')}")
        for r in ms.get("chance_by_iou_threshold", []):
            log(f"    min IoU {r['min_iou']:.1f}: {r['n_matched']} matched, {r['n_chance']:.0f} chance, FDR {r['fdr']:.1%}")

    # Method agreement
    names = list(acc_tracks)
    if len(names) >= 2:
        x, y = names[0], names[1]
        summ, dis = metrics.agreement(acc_tracks[x], acc_tracks[y], sessions, acfg["edge_max_gap"])
        dis["only_in"] = dis["only_in"].map({"x": x, "y": y})
        io.write_csv_new(dis, os.path.join(out, "disagreements.csv"))
        summary["agreement"] = dict(x=x, y=y, **summ)
        log(f"agreement {x} vs {y}: edge Jaccard {summ['edge_jaccard']:.2f}, ARI {summ['ari']:.2f}, "
            f"{len(dis)} disagreeing edges")

    # Manual pair labels from the correction GUI (any method's useredits)
    lab_files = sorted(glob.glob(os.path.join(cfg["output_root"], mouse, plane, "*", "pairlabels_*_useredits*.csv")))
    if lab_files:
        labs = pd.concat([pd.read_csv(f) for f in lab_files], ignore_index=True)
        rows = []
        for name, ta in acc_tracks.items():
            e = trk_t.implied_edges(ta, order)
            rows.append(dict(method=name, label_files=len(lab_files), **metrics.score_against_labels(e, labs)))
        io.write_csv_new(pd.DataFrame(rows), os.path.join(out, "pair_label_scores.csv"))
        summary["pair_label_scores"] = rows

    io.write_json_new(summary, os.path.join(out, "summary.json"))
    log(f"done -> {out}")
    log.save(os.path.join(out, "log.txt"))


if __name__ == "__main__":
    main()
