"""End to end on a synthetic data tree: check_inputs, match_baseline,
import_roicat (fake ROICaT output), audit_compute, audit_plots.

  python -m pytest tracking/tests/test_scripts_e2e.py"""
import csv
import json
import os
import subprocess
import sys
import tempfile

import h5py
import numpy as np
import pandas as pd
import yaml
from scipy import ndimage
from scipy.sparse import csc_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import trk  # noqa: F401
from cmclf import registration as reg
from test_tracking import H, W, disk, world

SCRIPTS = os.path.join(HERE, "..", "scripts")
MOUSE, PLANE = "RB99", "plane0"
DATES = ["26-03-01", "26-03-02", "26-03-03", "26-03-04"]


def write_plane(fold, cents, labels):
    os.makedirs(fold)
    K = len(cents)
    rows, cols, vals = [], [], []
    stat = []
    for k, (cy, cx) in enumerate(cents):
        r, c, w = disk(cy, cx)
        rows.append(r * W + c), cols.append(np.full(len(r), k)), vals.append(w)
        stat.append(dict(ypix=r.astype(np.int32), xpix=c.astype(np.int32), lam=w.astype(np.float32),
                         med=[float(r.mean()), float(c.mean())], npix=len(r)))
    A = csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(H * W, K))
    idx = np.flatnonzero(np.array(labels) != "X")
    T_ = 200
    rng = np.random.default_rng(K)
    with h5py.File(os.path.join(fold, "results.hdf5"), "w") as h:
        e = h.create_group("estimates")
        g = e.create_group("A")
        g["data"], g["indices"], g["indptr"], g["shape"] = A.data, A.indices, A.indptr, np.array(A.shape)
        e["dims"] = np.array([H, W])
        e["idx_components"] = idx
        e["C"] = rng.random((K, T_))
        e["YrA"] = rng.normal(0, 0.1, (K, T_))
        e["SNR_comp"] = rng.uniform(1, 10, K)
        e["r_values"] = rng.uniform(0, 1, K)
    with open(os.path.join(fold, "run_parameters.txt"), "w") as f:
        f.write("fs=10\n")
    cover = np.asarray(A.sum(axis=1)).reshape(H, W)
    img = ndimage.gaussian_filter(cover, 1.0) + 0.05 * rng.random((H, W)) + 0.2
    np.save(os.path.join(fold, "ops.npy"), dict(meanImg=img, Ly=H, Lx=W))
    np.save(os.path.join(fold, "stat.npy"), np.array(stat, dtype=object))
    np.save(os.path.join(fold, "iscell.npy"), np.stack([np.isin(np.arange(K), idx), np.ones(K)], 1).astype(np.float32))
    with open(os.path.join(fold, "results_quality_model_xgboost-02.csv"), "w", newline="") as f:
        csv.writer(f).writerows([(int(k), labels[k]) for k in idx])
    return img


def build_tree(tmp):
    rng = np.random.default_rng(1)
    base = world(160, 3)
    data = os.path.join(tmp, "Segmentation_caImAn_002")
    to_sess = [reg.Transform((H, W), np.deg2rad(a), s) for a, s in
               [(0, (0, 0)), (1.5, (2.0, -3.0)), (-1.0, (-3.0, 1.5)), (2.0, (1.0, 2.5))]]
    pids, table, seen_all = [], [], []
    for d, t in zip(DATES, to_sess):
        seen = np.flatnonzero(rng.random(len(base)) > 0.15)
        pos = t.pull(base[seen])
        ok = (pos[:, 0] > 12) & (pos[:, 0] < H - 12) & (pos[:, 1] > 12) & (pos[:, 1] < W - 12)
        seen, pos = seen[ok], pos[ok]
        labels = list(rng.choice(["A", "A", "A", "R", "X"], len(seen)))
        sid = f"{d}-OLL"
        fold = os.path.join(data, sid, MOUSE, PLANE)
        write_plane(fold, pos, labels)
        pid = f"{sid}_{MOUSE}_{PLANE}"
        pids.append(pid)
        seen_all.append(seen)
        table.append(dict(pid=pid, date=d, mouse=MOUSE, plane=PLANE, classifier="xgboost-02",
                          label_file="results_quality_model_xgboost-02.csv", plane_dir=f"{sid}/{MOUSE}/{PLANE}",
                          training_plane=False, locked_test=False))
    lt = os.path.join(tmp, "labels.csv")
    pd.DataFrame(table).to_csv(lt, index=False)

    # Registration in the stage-1 format (true transforms; pair A->B pull = t_B o t_A^-1, rigid)
    rdir = os.path.join(tmp, "registration", "v2", f"{MOUSE}_{PLANE}")
    os.makedirs(os.path.join(rdir, "pairs")), os.makedirs(os.path.join(rdir, "ref"))
    rows = []
    for i in range(len(pids)):
        for j in range(i + 1, min(i + 4, len(pids))):
            ti, tj = to_sess[i], to_sess[j]
            theta = tj.theta - ti.theta
            # rigid composite as a single rotation + shift: fit from points
            P = np.random.default_rng(0).uniform(0, H, (50, 2))
            Q = tj.pull(ti.push(P))
            best = reg.Transform((H, W), theta, (0, 0))
            shift = np.mean(Q - best.pull(P), axis=0)
            Rinv = reg._rot(-theta)
            t = reg.Transform((H, W), theta, shift @ Rinv.T)
            assert np.abs(t.pull(P) - Q).max() < 1e-6
            t.save(os.path.join(rdir, "pairs", f"{pids[i]}__{pids[j]}.npz"), pid_a=pids[i], pid_b=pids[j], mode="rigid")
            rows.append(dict(pid_a=pids[i], pid_b=pids[j], session_a=pids[i][:12], session_b=pids[j][:12], gap=j - i,
                             corr_final=0.7, match_excess_final=0.15, **{"pass": not (i == 1 and j == 2)}))
    pd.DataFrame(rows).to_csv(os.path.join(rdir, "pairs.csv"), index=False)
    ref_rows = []
    for p, t in zip(pids, to_sess):
        t.save(os.path.join(rdir, "ref", f"{p}.npz"), ref_pid=pids[0], pid=p, mode="rigid")
        ref_rows.append(dict(pid=p, session=p[:12], **{"pass": True}))
    pd.DataFrame(ref_rows).to_csv(os.path.join(rdir, "ref.csv"), index=False)
    json.dump(dict(reference=pids[0]), open(os.path.join(rdir, "summary.json"), "w"))

    # Fake ROICaT output: true identities over all components
    raw = os.path.join(tmp, "out", "_roicat_raw", "v01", MOUSE, PLANE)
    os.makedirs(raw)
    json.dump(dict(session_ids=[f"{d}-OLL" for d in DATES], n_sessions=4,
                   labels_bySession=[[int(c) for c in s] for s in seen_all],
                   n_roi_bySession=[len(s) for s in seen_all]), open(os.path.join(raw, "roicat_labels.json"), "w"))
    json.dump({"segmentation_params": False}, open(os.path.join(raw, "tracking_params.json"), "w"))
    np.savez(os.path.join(raw, "roicat_quality_metrics.npz"),
             sample_silhouette=np.random.default_rng(0).random(sum(len(s) for s in seen_all)))

    cfg = yaml.safe_load(open(os.path.join(HERE, "..", "config_tracking.yaml")))
    cfg.update(data_root=data, output_root=os.path.join(tmp, "out"), label_table=lt,
               registration_root=os.path.join(tmp, "registration", "v2"))
    cfg["roicat"]["raw_root"] = os.path.join(tmp, "out", "_roicat_raw")
    cfg["audit"].update(n_filmstrip_random=4, n_filmstrip_worst=4)
    cp = os.path.join(tmp, "config.yaml")
    yaml.safe_dump(cfg, open(cp, "w"))
    return cp, cfg


def run(script, cp, *extra):
    r = subprocess.run([sys.executable, os.path.join(SCRIPTS, script), "--mouse", MOUSE, "--plane", PLANE,
                        "--config", cp, "--allow-login-node", *extra], capture_output=True, text=True)
    assert r.returncode == 0, f"{script} failed:\n{r.stdout}\n{r.stderr}"
    return r.stdout


def test_pipeline_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        cp, cfg = build_tree(tmp)
        out = run("check_inputs.py", cp)
        assert "0 with problems" in out, out
        run("match_baseline.py", cp)
        bm = "baseline-" + cfg["baseline"]["version"]
        mdir = os.path.join(cfg["output_root"], MOUSE, PLANE, bm)
        tr = pd.read_csv(os.path.join(mdir, f"tracks_{bm}.csv"))
        assert tr.groupby("track_id")["pid"].nunique().max() == 4
        # never overwrite
        r = subprocess.run([sys.executable, os.path.join(SCRIPTS, "match_baseline.py"), "--mouse", MOUSE, "--plane",
                            PLANE, "--config", cp, "--allow-login-node"], capture_output=True, text=True)
        assert r.returncode != 0 and "exists" in (r.stdout + r.stderr)
        run("import_roicat.py", cp)
        out = run("audit_compute.py", cp)
        adir = sorted(os.listdir(os.path.join(cfg["output_root"], MOUSE, PLANE, "audit")))[-1]
        adir = os.path.join(cfg["output_root"], MOUSE, PLANE, "audit", adir)
        summ = json.load(open(os.path.join(adir, "summary.json")))
        assert set(summ["per_method"]) == {bm, "roicat-v01"}
        assert summ["agreement"]["edge_jaccard"] > 0.8, summ["agreement"]
        b = summ["per_method"][bm]
        assert b["transitivity"]["frac_inconsistent"] < 0.05
        assert max(b["chance_fdr_by_gap"].values()) < 0.05
        run("audit_plots.py", cp)
        for f in ["overview.png", "session_matrix.png", f"filmstrip_{bm}_random.png",
                  "filmstrip_roicat-v01_worst.png", "overview.svg"]:
            assert os.path.exists(os.path.join(adir, f)), f
