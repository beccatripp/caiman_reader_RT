#!/usr/bin/env python
"""Convert one ROICaT run (OLL_Processing/oll_roicat.py output) to the canonical
track tables (trk/roicat_adapter.py).

Reads   <roicat.raw_root>/<run>/<mouse>/plane<n>/   (or --raw-dir)
Writes  <output_root>/<mouse>/<plane>/roicat-<run>/  (never overwritten):
  tracks_roicat-<run>.csv   every ROI ROICaT was given, with seg_label, roicat_label,
                            and per-ROI quality columns rq_* when saved
  edges_roicat-<run>.csv    ROI pairs sharing a cluster within audit.edge_max_gap
                            sessions, with ROICaT's similarities when saved
  run.json, log.txt

  python tracking/scripts/import_roicat.py --mouse RB06 --plane plane0
  sbatch --array=0-1 tracking/slurm/import_roicat.sbatch --mouse RB06
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import trk  # noqa: F401
from trk import cli, io, roicat_adapter


def main():
    ap = cli.parser(__doc__)
    ap.add_argument("--run", help="default: config roicat.run")
    ap.add_argument("--raw-dir", help="ROICaT output folder (default from config)")
    a = ap.parse_args()
    cfg, mouse, plane = cli.resolve(a)
    run = a.run or cfg["roicat"]["run"]
    raw = a.raw_dir or os.path.join(cfg["roicat"]["raw_root"], run, mouse, plane)
    method = f"roicat-{run}"
    if not os.path.exists(os.path.join(raw, "roicat_labels.json")):
        sys.exit(f"no roicat_labels.json in {raw}")
    out = io.new_dir(io.method_dir(cfg, mouse, plane, method))
    log = cli.Log()
    labels, _ = roicat_adapter.load_raw(raw)
    sessions = io.load_sessions(cfg, mouse, plane, sessions=set(labels["session_ids"]), log=log)
    res = roicat_adapter.convert(raw, sessions, max_gap=cfg["audit"]["edge_max_gap"])
    io.write_csv_new(res["tracks"], os.path.join(out, f"tracks_{method}.csv"))
    io.write_csv_new(res["edges"], os.path.join(out, f"edges_{method}.csv"))
    t = res["tracks"]
    acc = t[t["seg_label"] == "A"]
    n_acc = acc.groupby("track_id")["session"].nunique()
    io.write_json_new(io.run_info(cfg, method=method, mouse=mouse, plane=plane, sessions=[s.pid for s in sessions],
                                  label_files={s.pid: s.label_file for s in sessions}, **res["info"]),
                      os.path.join(out, "run.json"))
    log(f"{len(t)} ROIs ({len(acc)} accepted) -> {t['track_id'].nunique()} tracks; accepted cells in tracks "
        f"spanning 2+ sessions: {int(n_acc[n_acc > 1].sum())}; split same-session duplicates: "
        f"{res['info']['n_dup_in_session']}; similarities saved: {res['info']['similarities']} -> {out}")
    log.save(os.path.join(out, "log.txt"))


if __name__ == "__main__":
    main()
