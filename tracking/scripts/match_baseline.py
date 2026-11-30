#!/usr/bin/env python
"""Pass-1 baseline tracking for one mouse x plane (trk/baseline.py):
stage-1 registration transforms + footprint IoU + Hungarian, linked into tracks.

Output <output_root>/<mouse>/<plane>/baseline-<version>/ (never overwritten):
  tracks_baseline-<v>.csv      every accepted ROI with its track (canonical format)
  edges_baseline-<v>.csv       matched pairs with evidence, link status (joined /
                               same / conflict / registration_fail)
  candidates_baseline-<v>.csv.gz  every accepted pair within candidate_radius_px
                               with evidence (pass-2 training rows)
  pairs_baseline-<v>.csv       per session pair: matches, chance matches, FDR estimate
  rescue_baseline-<v>.csv      unmatched accepted cells overlapping non-accepted ROIs
  run.json, log.txt

  python tracking/scripts/match_baseline.py --mouse RB06 --plane plane0
  sbatch --array=0-1 tracking/slurm/match_baseline.sbatch --mouse RB06
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import trk  # noqa: F401
from trk import baseline, cli, io


def main():
    ap = cli.parser(__doc__)
    ap.add_argument("--version", help="default: config baseline.version")
    a = ap.parse_args()
    cfg, mouse, plane = cli.resolve(a)
    bcfg = cfg["baseline"]
    method = f"baseline-{a.version or bcfg['version']}"
    out = io.new_dir(io.method_dir(cfg, mouse, plane, method))
    log = cli.Log()
    t0 = time.time()
    registration = io.Registration(cfg, mouse, plane)
    sessions = io.load_sessions(cfg, mouse, plane, log=log)
    log(f"{mouse} {plane}: {len(sessions)} sessions loaded in {time.time() - t0:.0f} s; registration {registration.dir}")
    res = baseline.run(sessions, registration, bcfg, log=log)
    io.write_csv_new(res["tracks"], os.path.join(out, f"tracks_{method}.csv"))
    io.write_csv_new(res["edges"], os.path.join(out, f"edges_{method}.csv"))
    res["candidates"].to_csv(os.path.join(out, f"candidates_{method}.csv.gz"), index=False, mode="x")
    io.write_csv_new(res["pairs"], os.path.join(out, f"pairs_{method}.csv"))
    io.write_csv_new(res["rescue"], os.path.join(out, f"rescue_{method}.csv"))
    t = res["tracks"]
    n_len = t.groupby("track_id").size()
    io.write_json_new(io.run_info(cfg, method=method, mouse=mouse, plane=plane, params=bcfg,
                                  registration=registration.dir, sessions=[s.pid for s in sessions],
                                  label_files={s.pid: s.label_file for s in sessions},
                                  n_tracks=int(len(n_len)), n_multi=int((n_len > 1).sum()),
                                  minutes=round((time.time() - t0) / 60, 1)),
                      os.path.join(out, "run.json"))
    p = res["pairs"]
    log(f"{len(t)} accepted ROIs -> {len(n_len)} tracks, {int((n_len > 1).sum())} span 2+ sessions; "
        f"pair matches {int(p['n_matched'].sum())}, chance {p['n_null'].sum():.0f}; "
        f"{time.time() - t0:.0f} s -> {out}")
    log.save(os.path.join(out, "log.txt"))


if __name__ == "__main__":
    main()
