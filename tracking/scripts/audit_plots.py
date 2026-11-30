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
                    pairs_chance=read(out, f"pairs_chance_{n}.csv")) for n in names}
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

    # Image galleries need the sessions and the reference transforms
    registration = io.Registration(cfg, mouse, plane)
    sessions = io.load_sessions(cfg, mouse, plane)
    ref = plots.RefImages(sessions, registration)
    sess_of = {s.pid: s.session for s in sessions}
    half = acfg["crop_px"] // 2
    rng = np.random.default_rng(acfg["seed"])
    for n in names:
        tracks = metrics.accepted_only(cli.read_tracks(summary["methods"][n]))
        jit = data[n]["jitter"]
        if jit is None or not len(jit):
            continue
        jit = jit[jit["n_sessions"] >= 3]
        geo = data[n]["geometry"]
        tr_iou = None
        if geo is not None and len(geo):
            key = tracks.set_index(["pid", "roi_id"])["track_id"]
            g = geo.assign(track_id=[key.get((p, r), -1) for p, r in zip(geo["pid_a"], geo["roi_a"])])
            tr_iou = g.groupby("track_id")["geo_iou"].min()
        picks = {"random": jit.sample(min(acfg["n_filmstrip_random"], len(jit)), random_state=int(rng.integers(1e9)))}
        if tr_iou is not None:
            worst_ids = tr_iou[tr_iou.index.isin(jit["track_id"])].nsmallest(acfg["n_filmstrip_worst"]).index
            picks["worst"] = jit.set_index("track_id").loc[worst_ids].reset_index()
        for kind, sel in picks.items():
            rows = []
            for _, t in sel.iterrows():
                g = tracks[tracks["track_id"] == t["track_id"]].sort_values("session")
                members = [(p, int(roi), short(sess_of[p])) for p, roi in zip(g["pid"], g["roi_id"])]
                lab = f"#{int(t['track_id'])}\n{int(t['n_sessions'])} sess\n{t['jitter_um']:.1f} um"
                if tr_iou is not None and t["track_id"] in tr_iou.index:
                    lab += f"\nmin IoU {tr_iou[t['track_id']]:.2f}"
                rows.append((lab, members, (t["ref_y"], t["ref_x"])))
            plots.filmstrip(rows, ref, half, f"{tag} {n}: {kind} tracks (3+ sessions), reference-aligned crops",
                            os.path.join(out, f"filmstrip_{n}_{kind}"))
        print(f"  {n}: filmstrips {list(picks)}")

    dis = read(out, "disagreements.csv")
    if dis is not None and len(dis):
        take = dis.groupby("only_in", group_keys=False).apply(
            lambda d: d.sample(min(10, len(d)), random_state=acfg["seed"]))
        items = []
        for _, e in take.iterrows():
            pa = ref.roi_points(e["pid_a"], int(e["roi_a"]))
            pb = ref.roi_points(e["pid_b"], int(e["roi_b"]))
            centre = np.concatenate([pa, pb]).mean(axis=0) if len(pa) + len(pb) else (0, 0)
            items.append(dict(pid_a=e["pid_a"], roi_a=int(e["roi_a"]), pid_b=e["pid_b"], roi_b=int(e["roi_b"]),
                              only_in=e["only_in"], centre=centre,
                              label_a=f"{short(sess_of[e['pid_a']])} roi {int(e['roi_a'])}",
                              label_b=f"{short(sess_of[e['pid_b']])} roi {int(e['roi_b'])}"))
        plots.disagreement_gallery(items, ref, half, f"{tag}: edges only one method has (sample)",
                                   os.path.join(out, "disagreements"), plots.color_of(names))
        print(f"  disagreements: {len(items)} shown of {len(dis)}")
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
