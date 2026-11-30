"""Synthetic tests for tracking/trk: known warp, known turnover.

  python -m pytest tracking/tests        (or: python tracking/tests/test_tracking.py)"""
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import trk  # noqa: F401
from cmclf import registration as reg
from trk import baseline, metrics, roicat_adapter
from trk import tracks as T
from trk.io import Session

H = W = 256
BCFG = dict(candidate_radius_px=10, min_iou=0.3, max_dist_px=6, neighbors_k=8, null_offset_px=40,
            rescue_min_iou=0.5, link_require_pass=True)


def disk(cy, cx, rad=4.5):
    r0, c0 = int(cy), int(cx)
    rr, cc = np.mgrid[r0 - 7:r0 + 8, c0 - 7:c0 + 8]
    d2 = (rr - cy) ** 2 + (cc - cx) ** 2
    keep = (d2 <= rad ** 2) & (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
    w = np.exp(-d2[keep] / (2 * rad ** 2))
    return rr[keep], cc[keep], w


def make_session(pid, cents, labels):
    pix = [disk(*c) for c in cents]
    cent = np.array([[np.average(r, weights=w), np.average(c, weights=w)] for r, c, w in pix])
    K = len(cents)
    return Session(pid=pid, session=pid.split("_")[0], fold="", dims=(H, W), label=np.array(labels, dtype=object),
                   label_file="x", cent=cent, area=np.array([len(r) for r, _, _ in pix], float), pix=pix,
                   snr=np.ones(K), rval=np.ones(K), mean_img=None)


def world(n=150, seed=0):
    """Cell positions on a jittered grid (>= 14 px apart) inside the FOV."""
    rng = np.random.default_rng(seed)
    g = np.stack(np.meshgrid(np.arange(25, 231, 16.0), np.arange(25, 231, 16.0)), -1).reshape(-1, 2)
    g = g + rng.uniform(-1.5, 1.5, g.shape)
    return g[rng.choice(len(g), n, replace=False)]


class FakeRegistration:
    def __init__(self, pids, transforms, passed=None):
        rows = []
        for (a, b), t in transforms.items():
            rows.append(dict(pid_a=a, pid_b=b, session_a=a.split("_")[0], session_b=b.split("_")[0],
                             gap=pids.index(b) - pids.index(a), corr_final=0.8,
                             match_excess_final=0.2, **{"pass": (passed or {}).get((a, b), True)}))
        self.pairs = pd.DataFrame(rows)
        self._t = transforms
        self._ref = {p: reg.Transform((H, W)) for p in pids}

    def pair_rows(self):
        return self.pairs.to_dict("records")

    def pair(self, a, b):
        return self._t.get((a, b))

    def to_ref(self, pid):
        return self._ref[pid]


def three_sessions(turnover=0.2, seed=0):
    """Sessions 1-3 of one population: session k sees each cell with prob 1 - turnover,
    at positions moved by a known rigid transform. Returns sessions, registration,
    true identity {(pid, roi): cell}."""
    rng = np.random.default_rng(seed)
    base = world(160, seed)
    pids = ["26-03-01-OLL_M_plane0", "26-03-02-OLL_M_plane0", "26-03-03-OLL_M_plane0"]
    to_sess = [reg.Transform((H, W)), reg.Transform((H, W), np.deg2rad(2.0), (3.2, -2.1)),
               reg.Transform((H, W), np.deg2rad(-1.5), (-2.4, 4.0))]
    sessions, ident = [], {}
    for k, (pid, t) in enumerate(zip(pids, to_sess)):
        seen = np.flatnonzero(rng.random(len(base)) > turnover)
        pos = t.pull(base[seen])
        ok = (pos[:, 0] > 10) & (pos[:, 0] < H - 10) & (pos[:, 1] > 10) & (pos[:, 1] < W - 10)
        seen, pos = seen[ok], pos[ok]
        labels = ["A"] * len(seen)
        sessions.append(make_session(pid, pos, labels))
        for roi, cell in enumerate(seen):
            ident[(pid, roi)] = int(cell)

    def a_to_b(i, j):  # pull map A-space -> B-space: B = t_j(t_i^-1(A))
        ti, tj = to_sess[i], to_sess[j]

        class Composite:
            def pull(self, pts):
                return tj.pull(ti.push(pts, n_iter=1))

            def push(self, pts, n_iter=30):
                return ti.pull(tj.push(pts, n_iter=1))
        return Composite()

    transforms = {(pids[i], pids[j]): a_to_b(i, j) for i in range(3) for j in range(i + 1, 3)}
    return sessions, FakeRegistration(pids, transforms), ident


# ── Matching ─────────────────────────────────────────────────────────────────

def test_pair_matching_precision_recall_and_chance():
    sessions, registration, ident = three_sessions()
    a, b = sessions[0], sessions[1]
    t = registration.pair(a.pid, b.pid)
    m = baseline.match_pair(a, b, t, BCFG)
    pred = {(int(m["ra"][i]), int(m["rb"][j])) for i, j in zip(m["mi"], m["mj"])}
    truth = {(ra, rb) for ra in range(a.K) for rb in range(b.K) if ident[(a.pid, ra)] == ident[(b.pid, rb)]}
    tp = len(pred & truth)
    assert tp / len(pred) > 0.95 and tp / len(truth) > 0.95
    assert baseline.null_matches(a, b, t, BCFG) <= 0.05 * len(pred)
    cand = baseline.candidate_table(a, b, m, BCFG)
    matched = cand[cand["matched"]]
    assert len(matched) == len(pred)
    assert matched["iou"].median() > 0.7 and matched["nbr_resid_px"].median() < 1.0
    assert (matched["iou_rank"] == 1).mean() > 0.95


def test_baseline_tracks_follow_true_identity():
    sessions, registration, ident = three_sessions()
    res = baseline.run(sessions, registration, BCFG, log=lambda *a: None)
    tr = res["tracks"]
    T.check(tr)
    assert len(tr) == sum(s.K for s in sessions)
    # pairs of ROIs sharing a track should share a true cell, and vice versa
    order = {s.pid: i for i, s in enumerate(sessions)}
    e = T.implied_edges(tr, order)
    same = [ident[(pa, ra)] == ident[(pb, rb)] for pa, ra, pb, rb in e[T.EDGE_KEY].itertuples(index=False)]
    assert np.mean(same) > 0.97
    n_true = sum(1 for (p, r) in ident for (q, s) in ident
                 if order[p] < order[q] and ident[(p, r)] == ident[(q, s)])
    assert len(e) / n_true > 0.95
    assert (res["pairs"]["fdr_est"] < 0.05).all()


def test_failed_registration_is_not_linked():
    sessions, registration, _ = three_sessions()
    registration.pairs["pass"] = False
    res = baseline.run(sessions, registration, BCFG, log=lambda *a: None)
    assert (res["tracks"]["n_sessions"] == 1).all()
    assert set(res["edges"]["link"]) == {"registration_fail"}


# ── Linking and edits ────────────────────────────────────────────────────────

def test_link_conflict_keeps_stronger_edge():
    nodes = [("A", 1), ("B", 1), ("C", 1), ("C", 2)]
    edges = pd.DataFrame([("A", 1, "B", 1, 0.9), ("B", 1, "C", 1, 0.8), ("A", 1, "C", 2, 0.7)],
                         columns=T.EDGE_KEY + ["score"])
    assign, linked = T.link_edges(nodes, {n: n[0] for n in nodes}, edges)
    assert assign[("A", 1)] == assign[("C", 1)] != assign[("C", 2)]
    assert linked.set_index("score").loc[0.7, "link"] == "conflict"


def _table():
    return T.finish(pd.DataFrame(dict(track_id=[0, 0, 0, 1, 2], pid=["a", "b", "c", "a", "c"],
                                      session=["a", "b", "c", "a", "c"], roi_id=[1, 1, 1, 2, 2],
                                      seg_label=["A"] * 5)))


def test_detach_and_merge():
    df = _table()
    d2, partners = T.detach(df, "b", 1)
    assert sorted(partners) == [("a", 1), ("c", 1)]
    assert d2.loc[(d2.pid == "b") & (d2.roi_id == 1), "track_id"].item() >= T.NEW_ID_START
    T.check(d2)
    m = T.merge(df, "a", 2, "c", 2)
    assert m.loc[(m.pid == "c") & (m.roi_id == 2), "track_id"].item() == 1
    with pytest.raises(ValueError):
        T.merge(df, "a", 1, "c", 2)          # track 0 already has c:1
    m2 = T.merge(df, "a", 1, "c", 2, replace=True)
    T.check(m2)
    assert m2.loc[(m2.pid == "c") & (m2.roi_id == 1), "track_id"].item() >= T.NEW_ID_START
    assert len(df) == 5 and df["track_id"].tolist() == [0, 0, 0, 1, 2]   # input untouched


# ── ROICaT adapter ───────────────────────────────────────────────────────────

def test_roicat_adapter_maps_indices_and_splits_duplicates():
    with tempfile.TemporaryDirectory() as tmp:
        sess = []
        for k, sid in enumerate(["26-01-01-OLL", "26-01-02-OLL"]):
            fold = os.path.join(tmp, sid, "M", "plane0")
            os.makedirs(fold)
            np.save(os.path.join(fold, "iscell.npy"), np.array([[1, 5], [0, 1], [1, 3], [1, 2]], float))
            s = make_session(f"{sid}_M_plane0", world(4, k), ["A", "X", "A", "R"])
            s.fold = fold
            sess.append(s)
        raw = os.path.join(tmp, "raw")
        os.makedirs(raw)
        labels = dict(session_ids=["26-01-01-OLL", "26-01-02-OLL"], n_sessions=2,
                      labels_bySession=[[0, -1, 1, 0], [0, 1, -1, 2]], n_roi_bySession=[4, 4])
        json.dump(labels, open(os.path.join(raw, "roicat_labels.json"), "w"))
        json.dump({"segmentation_params": False}, open(os.path.join(raw, "tracking_params.json"), "w"))
        res = roicat_adapter.convert(raw, sess)
        tr = res["tracks"]
        T.check(tr)
        assert len(tr) == 8 and res["info"]["n_dup_in_session"] == 1
        t0 = tr.set_index(["pid", "roi_id"])["track_id"]
        assert t0[(sess[0].pid, 0)] == t0[(sess[1].pid, 0)]
        assert t0[(sess[0].pid, 2)] == t0[(sess[1].pid, 1)]
        assert t0[(sess[0].pid, 3)] != t0[(sess[0].pid, 0)]          # same-session duplicate split off
        assert tr.set_index(["pid", "roi_id"]).loc[(sess[1].pid, 1), "seg_label"] == "X"
        # a filtered run whose counts don't match must refuse
        json.dump({"segmentation_params": True}, open(os.path.join(raw, "tracking_params.json"), "w"))
        with pytest.raises(ValueError):
            roicat_adapter.convert(raw, sess)


# ── Metrics ──────────────────────────────────────────────────────────────────

def test_metrics_on_perfect_tracking():
    sessions, registration, ident = three_sessions(turnover=0.0)
    rows = [dict(track_id=ident[(s.pid, r)], pid=s.pid, session=s.session, roi_id=r, seg_label="A")
            for s in sessions for r in range(s.K)]
    tr = T.finish(pd.DataFrame(rows))
    surv = metrics.survival(tr, sessions, 2)
    assert surv["frac_found"].min() > 0.9
    summ, dis = metrics.agreement(tr, tr, sessions, 3)
    assert summ["edge_jaccard"] == 1.0 and summ["ari"] == 1.0 and len(dis) == 0
    order = metrics.session_index(sessions)
    geo = metrics.edge_geometry(T.implied_edges(tr, order, 3), sessions, registration)
    assert geo["geo_iou"].median() > 0.7 and (geo["geo_best_other_iou"] < geo["geo_iou"]).mean() > 0.95
    jit = metrics.ref_jitter(tr, sessions, registration, 1.0)
    assert len(jit) > 0


def test_transitivity_counts():
    d = pd.DataFrame([("i", 1, "j", 1), ("j", 1, "k", 1), ("i", 1, "k", 1),
                      ("i", 2, "j", 2), ("j", 2, "k", 2), ("i", 2, "k", 3)], columns=T.EDGE_KEY)
    tr = metrics.transitivity(d)
    assert tr[["consistent", "inconsistent"]].sum().tolist() == [1, 1]


def test_score_against_labels():
    e = pd.DataFrame([("a", 1, "b", 1), ("a", 2, "b", 2)], columns=T.EDGE_KEY)
    labs = pd.DataFrame([("a", 1, "b", 1, "same"), ("a", 2, "b", 2, "not_same"), ("a", 3, "b", 3, "same")],
                        columns=T.EDGE_KEY + ["label"])
    s = metrics.score_against_labels(e, labs)
    assert (s["tp"], s["fp"], s["fn"]) == (1, 1, 1)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
