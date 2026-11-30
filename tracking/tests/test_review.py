"""Chained alignment, review actions, versioned edit files, and a GUI smoke run.

  python -m pytest tracking/tests/test_review.py"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import trk  # noqa: F401
from cmclf import registration as reg
from trk import align, review
from trk import labels as L
from trk import tracks as T
from test_tracking import FakeRegistration, H, W


# ── alignment ────────────────────────────────────────────────────────────────

def test_chained_alignment_matches_direct_transform():
    pids = ["a", "b", "c"]
    ta = reg.Transform((H, W))
    tb = reg.Transform((H, W), np.deg2rad(2.0), (3.0, -1.0))
    tc = reg.Transform((H, W), np.deg2rad(-1.0), (-2.0, 2.5))
    world = {"a": ta, "b": tb, "c": tc}

    def pair(x, y):  # x-space -> y-space as a fitted rigid Transform
        th = world[y].theta - world[x].theta
        P = np.random.default_rng(0).uniform(0, H, (40, 2))
        Q = world[y].pull(world[x].push(P))
        base = reg.Transform((H, W), th, (0, 0))
        s = np.mean(Q - base.pull(P), axis=0) @ reg._rot(-th).T
        return reg.Transform((H, W), th, s)

    fr = FakeRegistration(pids, {("a", "b"): pair("a", "b"), ("b", "c"): pair("b", "c")})
    al = align.Aligner(fr)
    assert al.path("a", "c") == ["a", "b", "c"]
    assert al.path("c", "a") == ["c", "b", "a"]
    P = np.random.default_rng(1).uniform(50, 200, (20, 2))
    truth = tc.pull(ta.push(P))
    assert np.abs(al.mapper("a", "c")(P) - truth).max() < 1e-3
    assert np.abs(al.mapper("c", "a")(truth) - P).max() < 1e-3
    assert al.describe("a", "c")[:2] == (2, 0)


def test_alignment_avoids_failed_steps():
    t = reg.Transform((H, W))
    fr = FakeRegistration(["a", "b", "c"], {("a", "c"): t, ("a", "b"): t, ("b", "c"): t},
                          passed={("a", "c"): False})
    al = align.Aligner(fr)
    assert al.path("a", "c") == ["a", "b", "c"]          # two passing steps beat one failed step
    assert al.describe("a", "c")[1] == 0


# ── review actions ───────────────────────────────────────────────────────────

def _state():
    df = T.finish(pd.DataFrame(dict(track_id=[0, 0, 0, 1, 2], pid=["s1", "s2", "s3", "s1", "s3"],
                                    session=["s1", "s2", "s3", "s1", "s3"], roi_id=[1, 1, 1, 2, 2],
                                    seg_label=["A"] * 5)))
    order = {"s1": 0, "s2": 1, "s3": 2}
    info = lambda pid, roi: dict(session=pid, seg_label="R")  # noqa: E731
    return review.ReviewState(df, pd.DataFrame(columns=L.LABEL_COLS), order, info, user="t")


def test_review_actions_and_undo():
    st = _state()
    st.nomatch(("s1", 1), ("s3", 1), "wrong_neighbour", "adjacent cell")
    assert st.track_of(("s3", 1)) != st.track_of(("s1", 1))
    lab = st.labels[-1]
    assert (lab["label"], lab["pid_a"], lab["pid_b"], lab["error_type"]) == ("not_same", "s1", "s3", "wrong_neighbour")
    st.merge(("s1", 1), ("s3", 2), "missed_link")
    assert st.track_of(("s3", 2)) == st.track_of(("s1", 1))
    with pytest.raises(ValueError):
        st.merge(("s1", 1), ("s3", 1))                    # track already has s3:2
    assert st.track_of(("s3", 1)) != st.track_of(("s1", 1))   # failed merge changed nothing
    st.merge(("s1", 2), ("s2", 7))                        # rejected ROI not in the table yet
    assert st.track_of(("s2", 7)) == st.track_of(("s1", 2))
    assert st.tracks.set_index(["pid", "roi_id"]).loc[("s2", 7), "seg_label"] == "R"
    st.confirm(("s1", 1), {"s1", "s2", "s3"})
    assert sum(r["action"] == "confirm" for r in st.labels) == 2
    st.detach(("s2", 1), {"s1", "s2"}, "split_roi")
    assert st.members(st.track_of(("s2", 1))).shape[0] == 1
    assert [r["pid_b"] for r in st.labels if r["action"] == "detach"] == ["s2"]   # only shown partner (s1)
    st.flag(("s1", 2), None, "z_shift", "fades")
    T.check(st.tracks)
    n = len(st.labels)
    st.undo()
    assert len(st.labels) == n - 1
    st.undo()
    assert st.members(st.track_of(("s2", 1))).shape[0] == 3
    assert dict(st.counts) == {"nomatch": 1, "merge": 2, "confirm": 1}


# ── edit files ───────────────────────────────────────────────────────────────

def test_edit_versions_never_overwrite():
    with tempfile.TemporaryDirectory() as d:
        m = "baseline-v09"
        st = _state()
        st.tracks.to_csv(os.path.join(d, f"tracks_{m}.csv"), index=False)
        model_bytes = open(os.path.join(d, f"tracks_{m}.csv"), "rb").read()
        tr, lab, base = L.load_base(d, m)
        assert base == 0 and len(tr) == 5
        e1 = L.EditSession(d, m)
        assert e1.version == 1
        st.nomatch(("s1", 1), ("s2", 1))
        e1.save(st.tracks, st.labels_df())
        e1.save(st.tracks, st.labels_df())                      # same session may rewrite its own version
        assert os.path.basename(e1.tracks_path) == f"tracks_{m}_useredits.csv"
        e2 = L.EditSession(d, m)
        assert e2.version == 2
        tr2, lab2, base2 = L.load_base(d, m)
        assert base2 == 1 and len(lab2) == 1 and lab2["label"].iloc[0] == "not_same"
        st2 = review.ReviewState(tr2, lab2, {"s1": 0, "s2": 1, "s3": 2}, lambda p, r: {}, user="t")
        st2.confirm(("s1", 1), {"s3"})
        e2.save(st2.tracks, st2.labels_df())
        assert os.path.exists(os.path.join(d, f"pairlabels_{m}_useredits-v02.csv"))
        assert len(L.read_labels(e2.labels_path)) == 2           # cumulative
        e_stale = L.EditSession.__new__(L.EditSession)
        e_stale.mdir, e_stale.method, e_stale.version, e_stale.created = d, m, 2, False
        with pytest.raises(FileExistsError):
            e_stale.save(st2.tracks, st2.labels_df())
        assert open(os.path.join(d, f"tracks_{m}.csv"), "rb").read() == model_bytes
        L.append_review_log(os.path.join(d, "log.csv"), dict(user="t", n_merge=1))
        L.append_review_log(os.path.join(d, "log.csv"), dict(user="t", n_merge=2))
        assert len(pd.read_csv(os.path.join(d, "log.csv"))) == 2


# ── GUI smoke run on the synthetic tree ──────────────────────────────────────

def test_gui_smoke():
    tk = pytest.importorskip("tkinter")
    try:
        r = tk.Tk()
        r.destroy()
    except tk.TclError:
        pytest.skip("no display")
    import test_scripts_e2e as e2e
    sys.path.insert(0, os.path.join(HERE, ".."))
    import track_reader as tr
    with tempfile.TemporaryDirectory() as tmp:
        cp, cfg = e2e.build_tree(tmp)
        e2e.run("match_baseline.py", cp)
        method = "baseline-" + cfg["baseline"]["version"]
        from trk import io
        cfg = io.load_config(cp)
        data = tr.Data(cfg, e2e.MOUSE, e2e.PLANE, method)
        tracks, labels, base = L.load_base(data.mdir, method)
        state = review.ReviewState(tracks, labels, data.index, data.roi_info)
        edit = L.EditSession(data.mdir, method)
        root = tk.Tk()
        root.withdraw()
        app = tr.App(root, data, state, edit, 3, data.pids[:3], base)
        assert "random tracks" in app.queues
        app.qname.set("random tracks")
        app.step_queue(1)
        assert app.sel and app.sel2
        root.update()
        app.do_confirm()
        app.etype.set("wrong_neighbour")
        app.do_nomatch()
        app.do_flag()
        app.do_undo()

        class Ev:  # click on the primary's centroid in panel 1
            pass
        ev = Ev()
        ev.inaxes, ev.button = app.axes[0], 1
        cy, cx = data.contours_in(app.sel[0], app.pids[0])[1][app.sel[1]]
        ev.xdata, ev.ydata = cx, cy
        app.on_click(ev)
        app.shift_all(1)
        app.shift_all(-1)
        root.update()
        assert app.save()
        assert os.path.exists(edit.tracks_path) and os.path.exists(edit.labels_path)
        assert os.path.exists(os.path.join(cfg["output_root"], "tracking_review_log.csv"))
        labs = L.read_labels(edit.labels_path)
        assert set(labs["action"]) == {"confirm", "nomatch"}
        root.destroy()
