#!/usr/bin/env python
"""Step 0 (read-only on the data): are the inputs of one mouse x plane fit for tracking?

Per session:
  stat.npy rows == results.hdf5 components (ROICaT indices = component indices)
  stat.npy masks agree with the hdf5 footprints (median Dice over components)
  iscell.npy accepted == idx_components
  label file from the label table found; accepted (A) count
  ops.npy meanImg present; registration transform to the reference present
and which registered pairs exist / pass Gate 1.

Writes <output_root>/<mouse>/_checks/<YY-MM-DD>-vNNN/inputs_<plane>.csv and log.

  python tracking/scripts/check_inputs.py --mouse RB06 --plane plane0
  sbatch --array=0-1 tracking/slurm/check_inputs.sbatch --mouse RB06
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import pandas as pd

import trk  # noqa: F401  (puts classifier/ on the path)
from trk import cli, io


def stat_dice(sess, stat, n_check=60, seed=0):
    """Median Dice between stat.npy masks and our thresholded footprints, over a
    random sample of components (stat ypix/xpix are in the movie orientation)."""
    rng = np.random.default_rng(seed)
    ks = rng.choice(sess.K, min(n_check, sess.K), replace=False)
    W = sess.dims[1]
    d = []
    for k in ks:
        r, c, _ = sess.pix[k]
        mine = set((r * W + c).tolist())
        st = stat[k]
        theirs = set((np.asarray(st["ypix"]) * W + np.asarray(st["xpix"])).tolist())
        if mine or theirs:
            d.append(2 * len(mine & theirs) / (len(mine) + len(theirs)))
    return float(np.median(d)) if d else np.nan


def main():
    ap = cli.parser(__doc__)
    a = ap.parse_args()
    cfg, mouse, plane = cli.resolve(a)
    log = cli.Log()
    sessions = io.load_sessions(cfg, mouse, plane, log=log)
    try:
        registration = io.Registration(cfg, mouse, plane)
    except FileNotFoundError as e:
        registration = None
        log(f"WARNING {e}")
    rows = []
    for s in sessions:
        row = dict(pid=s.pid, session=s.session, n_components=s.K, n_idx=int((s.label != io.CAIMAN_REJ).sum()),
                   n_accepted=len(s.accepted), n_rejected=int((s.label == "R").sum()),
                   n_blank=int((s.label == "").sum()), label_file=os.path.basename(s.label_file),
                   mean_img=s.mean_img is not None)
        sp = os.path.join(s.fold, "stat.npy")
        if os.path.exists(sp):
            stat = np.load(sp, allow_pickle=True)
            row["n_stat"] = len(stat)
            row["stat_rows_match"] = len(stat) == s.K
            row["stat_mask_dice"] = stat_dice(s, stat) if len(stat) == s.K else np.nan
        else:
            row.update(n_stat=0, stat_rows_match=False, stat_mask_dice=np.nan)
        ip = os.path.join(s.fold, "iscell.npy")
        if os.path.exists(ip):
            isc = np.load(ip)[:, 0] > 0.5
            row["iscell_matches_idx"] = len(isc) == s.K and bool(np.array_equal(isc, s.label != io.CAIMAN_REJ))
        if registration is not None:
            row["ref_transform"] = registration.to_ref(s.pid) is not None
            row["ref_pass"] = (bool(registration.ref.set_index("pid").loc[s.pid, "pass"])
                               if registration.ref is not None and s.pid in set(registration.ref["pid"]) else None)
        problems = []
        if not row["stat_rows_match"]:
            problems.append("stat_rows")
        if not (row.get("stat_mask_dice", 0) >= 0.95):
            problems.append("stat_masks")
        if row.get("iscell_matches_idx") is False:
            problems.append("iscell")
        if not row["label_file"]:
            problems.append("no_labels")
        if not row["mean_img"]:
            problems.append("no_meanImg")
        if registration is not None and not row.get("ref_transform"):
            problems.append("not_registered")
        row["problems"] = ";".join(problems)
        rows.append(row)
        log(f"  {s.session}: K={s.K} idx={row['n_idx']} A={row['n_accepted']} stat={row['n_stat']} "
            f"dice={row.get('stat_mask_dice', np.nan):.3f} {row['problems'] or 'ok'}")
    df = pd.DataFrame(rows)
    out = cli.dated_version_dir(os.path.join(cfg["output_root"], mouse, "_checks"))
    io.write_csv_new(df, os.path.join(out, f"inputs_{plane}.csv"))
    if registration is not None:
        reg_sessions = {p for r in registration.pair_rows() for p in (r["pid_a"], r["pid_b"])}
        missing = sorted({s.pid for s in sessions} - reg_sessions)
        log(f"registration {registration.dir}: {int(registration.pairs['pass'].sum())}/{len(registration.pairs)} "
            f"pairs pass; sessions without any registered pair: {missing}")
    bad = df[df["problems"] != ""]
    log(f"{mouse} {plane}: {len(df)} sessions, {len(bad)} with problems -> {out}")
    log.save(os.path.join(out, f"log_{plane}.txt"))


if __name__ == "__main__":
    main()
