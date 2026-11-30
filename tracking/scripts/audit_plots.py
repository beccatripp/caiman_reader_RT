#!/usr/bin/env python
"""Figures for the newest audit of one mouse x plane (audit_compute.py output),
written into that audit folder as png + svg:
  overview             survival vs chance-level, pair matches vs chance, track
                       lengths, edge IoU vs best other ROI, centroid spread, Gate 1
  session_matrix       fraction of row-session cells found in column session
  filmstrip_<m>_random / _worst   tracks (3+ sessions) followed across sessions:
                       crop of the reference-aligned enhanced mean image, ROI outline
  disagreements        edges only one method has, both ends side by side

  python tracking/scripts/audit_plots.py --mouse RB06 --plane plane0 [--audit-dir DIR]
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import pandas as pd

import trk  # noqa: F401
from trk import cli, io, metrics, plots


def read(out, name):
    p = os.path.join(out, name)
    return pd.read_csv(p, keep_default_na=False, na_values=[""]) if os.path.exists(p) and os.path.getsize(p) > 1 else None


def short(session):
    return io.session_date(session)[3:]


def main():
    ap = cli.parser(__doc__)
    ap.add_argument("--audit-dir")
    a = ap.parse_args()
    cfg, mouse, plane = cli.resolve(a)
    acfg = cfg["audit"]
    out = a.audit_dir or cli.newest_dir(os.path.join(cfg["output_root"], mouse, plane, "audit"))
    with open(os.path.join(out, "summary.json")) as f:
        summary = json.load(f)
    names = list(summary["methods"])
    tag = f"{mouse} {plane}"
    print(f"{tag}: figures for {out} ({names})")

    data = {n: dict(survival=read(out, f"survival_{n}.csv"), lengths=read(out, f"lengths_{n}.csv"),
                    geometry=read(out, f"edge_geometry_{n}.csv"), jitter=read(out, f"jitter_{n}.csv"),
                    pairs_chance=read(out, f"pairs_chance_{n}.csv"), spread=read(out, f"spread_{n}.csv"))
            for n in names}
    r = read(out, "registration_pairs.csv")
    if r is not None:
        r["pass"] = r["pass"].astype(str).str.lower().isin(["true", "1"])
    data["_registration"] = r
    plots.overview(data, f"{tag}: tracking audit ({os.path.basename(out)})", os.path.join(out, "overview"))

    mats = {}
    for n in names:
        m = read(out, f"session_matrix_{n}.csv")
        if m is not None:
            mats[n] = (list(m["pid"]), m.drop(columns="pid").to_numpy(float))
    if mats:
        plots.session_matrices(mats, tag, os.path.join(out, "session_matrix"))

    # Image galleries: each crop centred on its ROI in its own session's image
    sessions = io.load_sessions(cfg, mouse, plane)
    ref = plots.NativeImages(sessions)
    sess_of = {s.pid: s.session for s in sessions}
    half = acfg["crop_px"] // 2
    rng = np.random.default_rng(acfg["seed"])
    for n in names:
        tracks = metrics.accepted_only(cli.read_tracks(summary["methods"][n]))
        sp = data[n]["spread"]
        if sp is None or not len(sp):
            continue
        sp = sp[sp["n_sessions"] >= 3]
        picks = {"random": sp.sample(min(acfg["n_filmstrip_random"], len(sp)), random_state=int(rng.integers(1e9))),
                 "worst": sp.nsmallest(acfg["n_filmstrip_worst"], "edge_iou_min")}
        for kind, sel in picks.items():
            rows = []
            for _, t in sel.iterrows():
                g = tracks[tracks["track_id"] == t["track_id"]].sort_values("session")
                members = [(p, int(roi), f"{short(sess_of[p])} #{int(roi)}") for p, roi in zip(g["pid"], g["roi_id"])]
                lab = (f"track {int(t['track_id'])}\n{int(t['n_sessions'])} sess\n"
                       f"max link {t['edge_dist_max_um']:.1f} um\nmin IoU {t['edge_iou_min']:.2f}")
                rows.append((lab, members, None))
            plots.filmstrip(rows, ref, half, f"{tag} {n}: {kind} tracks (3+ sessions); each crop centred on its "
                            f"ROI in its own session", os.path.join(out, f"filmstrip_{n}_{kind}"))
        print(f"  {n}: filmstrips {list(picks)}")

    dis = read(out, "disagreements.csv")
    if dis is not None and len(dis):
        take = dis.groupby("only_in", group_keys=False).apply(
            lambda d: d.sample(min(10, len(d)), random_state=acfg["seed"]))
        items = []
        for _, e in take.iterrows():
            items.append(dict(pid_a=e["pid_a"], roi_a=int(e["roi_a"]), pid_b=e["pid_b"], roi_b=int(e["roi_b"]),
                              only_in=e["only_in"], centre_a=ref.centre(e["pid_a"], int(e["roi_a"])),
                              centre_b=ref.centre(e["pid_b"], int(e["roi_b"])),
                              label_a=f"{short(sess_of[e['pid_a']])} roi {int(e['roi_a'])}",
                              label_b=f"{short(sess_of[e['pid_b']])} roi {int(e['roi_b'])}"))
        plots.disagreement_gallery(items, ref, half, f"{tag}: edges only one method has (sample)",
                                   os.path.join(out, "disagreements"), plots.color_of(names))
        print(f"  disagreements: {len(items)} shown of {len(dis)}")
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
