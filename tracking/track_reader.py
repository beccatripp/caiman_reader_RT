#!/usr/bin/env python
"""Track reader: look at and correct cross-session ROI tracks.

2-3 sessions side by side, all shown in the first panel's pixel grid (aligned
through the pairwise stage-1 registrations, chained when needed; the panel
title says how). Each track has its own colour in every panel; accepted ROIs
not tracked across the shown sessions are grey; non-accepted ROIs are faint
dotted outlines (toggle).

Mouse
  left click            select an ROI (primary): its track lights up in every panel
  right click           second ROI (secondary), usually in another panel
  toolbar               zoom / pan (switch it off again to click ROIs)
Keys (not while typing in the note box)
  m  merge: secondary joins the primary's track
  d  detach: primary leaves its track
  n  no match: primary and secondary are different cells (unlinks them)
  c  confirm: the primary's links to the shown panels are right
  f  flag: record the error type / note for the selection, change nothing
  u / ctrl+z  undo        z  zoom to selection        space / backspace  next / previous queue item
  left / right  move all panels one session earlier / later        ctrl+s  save
Every action stores the chosen error type and note, so the kinds of errors can be
counted later.

Files: model files are never written. A session saves its own new version
tracks_<method>_useredits[-vNN].csv + pairlabels_<method>_useredits[-vNN].csv in
the method folder, starting from --edits (latest version by default), and
appends to <output_root>/tracking_review_log.csv.

Run in an OnDemand Desktop with caiman_classifier_env (pandas + Tk):
  conda activate caiman_classifier_env
  python tracking/track_reader.py --mouse RB06 --plane plane0 --method baseline-v03
  python tracking/track_reader.py --mouse RB06 --plane plane0 --method baseline-v03 --sessions 26-03-10 26-03-11 26-03-12
"""
import argparse
import glob
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.path import Path as MPath
from scipy.spatial.distance import cdist

import trk  # noqa: F401  (puts classifier/ on the path)
from cmclf import registration as creg
from trk import align, footprints as fp, io
from trk import labels as L
from trk import review

GREY, REJ = "#9a9a9a", "#707070"
SEL, SEL2, MATE = "#ffd400", "#00e5ff", "#ffffff"
CAND_RADIUS = 10


def short(session):
    return io.session_date(session)[3:]


def track_colour(tid):
    import colorsys
    h = (int(tid) * 0.6180339887) % 1.0
    return colorsys.hsv_to_rgb(h, 0.8, 1.0)


# ── Data ─────────────────────────────────────────────────────────────────────

class Data:
    def __init__(self, cfg, mouse, plane, method):
        self.cfg, self.mouse, self.plane, self.method = cfg, mouse, plane, method
        planes = io.plane_dirs(cfg, mouse, plane)
        self.meta = {p["pid"]: p for p in planes}
        self.pids = [p["pid"] for p in planes]
        self.index = {p: i for i, p in enumerate(self.pids)}
        self.table, _ = io.label_table(cfg)
        self.reg = io.Registration(cfg, mouse, plane)
        self.aligner = align.Aligner(self.reg)
        self.mdir = io.method_dir(cfg, mouse, plane, method)
        if not os.path.exists(os.path.join(self.mdir, f"tracks_{method}.csv")):
            sys.exit(f"no tracks_{method}.csv in {self.mdir}")
        self._sess, self._cont, self._img, self._warp, self._mcont, self._trace = {}, {}, {}, {}, {}, {}
        self.candidates = self._load_lookup(f"candidates_{method}.csv.gz")
        self.edges = self._load_lookup(f"edges_{method}.csv")
        self.audit = self._newest_audit()

    def _load_lookup(self, name):
        p = os.path.join(self.mdir, name)
        if not os.path.exists(p):
            return {}
        df = pd.read_csv(p)
        if df.empty or "pid_a" not in df:
            return {}
        return {(a, int(ra), b, int(rb)): r for (a, ra, b, rb), r in
                zip(df[["pid_a", "roi_a", "pid_b", "roi_b"]].itertuples(index=False), df.to_dict("records"))}

    def _newest_audit(self):
        dirs = sorted(glob.glob(os.path.join(self.cfg["output_root"], self.mouse, self.plane, "audit", "*-v[0-9]*")))
        for d in reversed(dirs):
            if os.path.exists(os.path.join(d, f"edge_geometry_{self.method}.csv")):
                return d
        return None

    def session(self, pid):
        if pid not in self._sess:
            t0 = time.time()
            self._sess[pid] = io.load_session(self.meta[pid], self.table, self.cfg["mask_threshold"], light=True)
            print(f"  loaded {pid} ({time.time() - t0:.1f} s)")
        return self._sess[pid]

    def contours(self, pid):
        if pid not in self._cont:
            s = self.session(pid)
            self._cont[pid] = [fp.contour(s, k) for k in range(s.K)]
        return self._cont[pid]

    def image(self, pid, enhanced):
        key = (pid, enhanced)
        if key not in self._img:
            m = self.session(pid).mean_img
            if m is None:
                m = np.zeros(self.session(pid).dims)
            self._img[key] = creg.enhance(m, 12) if enhanced else m
        return self._img[key]

    def image_in(self, pid, frame, enhanced):
        key = (pid, frame, enhanced)
        if key not in self._warp:
            self._warp[key] = self.aligner.warp_into(self.image(pid, enhanced), pid, frame)
        return self._warp[key]

    def contours_in(self, pid, frame):
        """(list of (N, 2) outlines, (K, 2) centroids) of session pid in frame's grid."""
        key = (pid, frame)
        if key not in self._mcont:
            cs = self.contours(pid)
            s = self.session(pid)
            f = (lambda x: x) if pid == frame else self.aligner.mapper(pid, frame)
            if f is None:
                self._mcont[key] = None
            else:
                lens = [len(c) for c in cs]
                allp = np.concatenate([c for c in cs if len(c)]) if any(lens) else np.zeros((0, 2))
                mp = f(allp) if len(allp) else allp
                out, i = [], 0
                for n in lens:
                    out.append(mp[i:i + n])
                    i += n
                self._mcont[key] = (out, f(s.cent))
        return self._mcont[key]

    def trace(self, pid, roi):
        key = (pid, roi)
        if key not in self._trace:
            self._trace[key] = io.read_trace(self.session(pid).fold, roi)
        return self._trace[key]

    def roi_info(self, pid, roi):
        s = self.session(pid)
        return dict(session=s.session, seg_label=s.label[roi])

    def link_evidence(self, a, pid_k):
        """ROIs of session pid_k near ROI a once a is carried into pid_k:
        list of dicts sorted by IoU (all labels)."""
        sa, sk = self.session(a[0]), self.session(pid_k)
        f = self.aligner.mapper(a[0], pid_k)
        if f is None:
            return []
        Mb, Mw, c = fp.mapped_masks(sa, np.array([a[1]]), f, sk.dims)
        d = cdist(c, sk.cent)[0]
        near = np.flatnonzero(d <= CAND_RADIUS)
        if not len(near):
            return []
        Kb, Kw = fp.masks(sk, near)
        iou, _, cos = fp.overlap(Mb, Mw, Kb, Kw)
        rows = [dict(roi=int(k), iou=float(iou[0, j]), cos=float(cos[0, j]), dist=float(d[k]), label=sk.label[k],
                     snr=float(sk.snr[k])) for j, k in enumerate(near)]
        return sorted(rows, key=lambda r: -r["iou"])

    def pair_row(self, a, b, table):
        if self.index[a[0]] > self.index[b[0]]:
            a, b = b, a
        return table.get((a[0], int(a[1]), b[0], int(b[1])))


# ── Review queue ─────────────────────────────────────────────────────────────

def build_queues(data, state, rng):
    """{name: list of items}; an item is dict(a, b, panels, why)."""
    q = {}
    if data.audit:
        geo = pd.read_csv(os.path.join(data.audit, f"edge_geometry_{data.method}.csv"))
        if len(geo):
            def items(df, why):
                return [dict(a=(r.pid_a, int(r.roi_a)), b=(r.pid_b, int(r.roi_b)),
                             why=f"{why}: IoU {r.geo_iou:.2f}, {r.geo_dist_px:.1f} px apart, gap {int(r.gap)}")
                        for r in df.itertuples()]
            q["weakest links (IoU)"] = items(geo.sort_values("geo_iou"), "weak link")
            q["longest links (distance)"] = items(geo.sort_values("geo_dist_px", ascending=False), "long link")
            q["another ROI overlaps more"] = items(
                geo[geo["geo_best_other_iou"] > geo["geo_iou"]].sort_values("geo_iou"), "other ROI overlaps more")
        dp = os.path.join(data.audit, "disagreements.csv")
        if os.path.exists(dp):
            dis = pd.read_csv(dp)
            for who, g in dis.groupby("only_in"):
                tag = "only this method links" if who == data.method else f"only {who} links"
                q[tag] = [dict(a=(r.pid_a, int(r.roi_a)), b=(r.pid_b, int(r.roi_b)), why=f"{tag} (gap {int(r.gap)})")
                          for r in g.sample(frac=1, random_state=0).itertuples()]
    rp = os.path.join(data.mdir, f"rescue_{data.method}.csv")
    if os.path.exists(rp) and os.path.getsize(rp) > 5:
        rs = pd.read_csv(rp)
        if len(rs):
            q["unmatched cell over a rejected ROI"] = [
                dict(a=(r.pid_src, int(r.roi_src)), b=(r.pid_dst, int(r.roi_dst)),
                     why=f"possible missed cell: IoU {r.iou:.2f} with a '{r.dst_label}' ROI")
                for r in rs.sample(frac=1, random_state=0).itertuples()]
    t = state.tracks
    n = t.groupby("track_id")["pid"].nunique()
    multi = n[n >= 3].index.to_numpy()
    rng.shuffle(multi)
    rand = []
    for tid in multi[:500]:
        m = t[t["track_id"] == tid].assign(i=lambda d: d["pid"].map(data.index)).sort_values("i")
        k = int(rng.integers(0, len(m) - 1))
        rand.append(dict(a=(m["pid"].iloc[k], int(m["roi_id"].iloc[k])),
                         b=(m["pid"].iloc[k + 1], int(m["roi_id"].iloc[k + 1])), why=f"random track {tid}"))
    q["random tracks"] = rand
    return {k: v for k, v in q.items() if v}


# ── App ──────────────────────────────────────────────────────────────────────

class App:
    def __init__(self, root, data, state, edit, n_panels, start_pids, base):
        self.root, self.data, self.state, self.edit = root, data, state, edit
        self.n = n_panels
        self.pids = list(start_pids)
        self.sel = self.sel2 = None
        self.loaded_at = time.time()
        self.viewed = set(self.pids)
        self.base = base
        self.queues = build_queues(data, state, np.random.default_rng(0))
        self.qname = tk.StringVar(value=next(iter(self.queues), ""))
        self.qpos = -1
        self.etype = tk.StringVar(value="")
        self.note = tk.StringVar(value="")
        self.show_rej = tk.BooleanVar(value=True)
        self.enh = tk.BooleanVar(value=True)
        self.colour_any = tk.BooleanVar(value=False)
        self.zoom_px = tk.IntVar(value=45)
        self.status = tk.StringVar(value="")
        self._lims = None
        self._build()
        self.redraw(reset_view=True)

    # ── layout ───────────────────────────────────────────────────────────────
    def _build(self):
        r = self.root
        r.title(f"Track reader: {self.data.mouse} {self.data.plane} {self.data.method} "
                f"(base {'model' if self.base == 0 else f'v{self.base:02d}'}, saves v{self.edit.version:02d})")
        top = ttk.Frame(r)
        top.pack(side=tk.TOP, fill=tk.X, padx=4, pady=2)
        names = [f"{short(self.data.meta[p]['session'])}" for p in self.data.pids]
        self.sess_boxes = []
        for i in range(self.n):
            f = ttk.Frame(top)
            f.pack(side=tk.LEFT, padx=6)
            ttk.Label(f, text=f"Panel {i + 1}" + (" (frame)" if i == 0 else "")).pack(side=tk.LEFT)
            ttk.Button(f, text="<", width=2, command=lambda i=i: self.shift_panel(i, -1)).pack(side=tk.LEFT)
            cb = ttk.Combobox(f, values=names, width=7, state="readonly")
            cb.pack(side=tk.LEFT)
            cb.bind("<<ComboboxSelected>>", lambda e, i=i: self.pick_session(i))
            ttk.Button(f, text=">", width=2, command=lambda i=i: self.shift_panel(i, 1)).pack(side=tk.LEFT)
            self.sess_boxes.append(cb)
        ttk.Button(top, text="all <", command=lambda: self.shift_all(-1)).pack(side=tk.LEFT, padx=(12, 0))
        ttk.Button(top, text="all >", command=lambda: self.shift_all(1)).pack(side=tk.LEFT)
        ttk.Checkbutton(top, text="non-accepted ROIs", variable=self.show_rej, command=self.redraw).pack(side=tk.LEFT, padx=8)
        ttk.Checkbutton(top, text="enhanced image", variable=self.enh, command=self.redraw).pack(side=tk.LEFT)
        ttk.Checkbutton(top, text="colour tracks linked anywhere", variable=self.colour_any,
                        command=self.redraw).pack(side=tk.LEFT, padx=8)

        qf = ttk.Frame(r)
        qf.pack(side=tk.TOP, fill=tk.X, padx=4, pady=2)
        ttk.Label(qf, text="Review queue").pack(side=tk.LEFT)
        ttk.Combobox(qf, textvariable=self.qname, values=list(self.queues), width=30, state="readonly").pack(side=tk.LEFT)
        ttk.Button(qf, text="< prev", command=lambda: self.step_queue(-1)).pack(side=tk.LEFT)
        ttk.Button(qf, text="next >", command=lambda: self.step_queue(1)).pack(side=tk.LEFT)
        self.qlabel = ttk.Label(qf, text="", width=60)
        self.qlabel.pack(side=tk.LEFT, padx=6)
        ttk.Label(qf, text="zoom px").pack(side=tk.LEFT)
        ttk.Spinbox(qf, from_=15, to=300, increment=10, textvariable=self.zoom_px, width=5).pack(side=tk.LEFT)

        af = ttk.Frame(r)
        af.pack(side=tk.TOP, fill=tk.X, padx=4, pady=2)
        ttk.Label(af, text="Error type").pack(side=tk.LEFT)
        ttk.Combobox(af, textvariable=self.etype, values=review.ERROR_TYPES, width=16, state="readonly").pack(side=tk.LEFT)
        ttk.Label(af, text="Note").pack(side=tk.LEFT, padx=(8, 0))
        self.note_entry = ttk.Entry(af, textvariable=self.note, width=40)
        self.note_entry.pack(side=tk.LEFT)
        for txt, fn in [("Merge (m)", self.do_merge), ("Detach (d)", self.do_detach), ("No match (n)", self.do_nomatch),
                        ("Confirm (c)", self.do_confirm), ("Flag (f)", self.do_flag), ("Undo (u)", self.do_undo),
                        ("Save", self.save)]:
            ttk.Button(af, text=txt, command=fn).pack(side=tk.LEFT, padx=2)
        ttk.Label(af, textvariable=self.status, foreground="#1d5fb0").pack(side=tk.LEFT, padx=8)

        body = ttk.PanedWindow(r, orient=tk.HORIZONTAL)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        left = ttk.Frame(body)
        right = ttk.Frame(body)
        body.add(left, weight=4)
        body.add(right, weight=2)

        self.fig = Figure(figsize=(5 * self.n, 6.4), dpi=90)
        gs = self.fig.add_gridspec(2, self.n, height_ratios=[5, 1], hspace=0.18, wspace=0.04,
                                   left=0.03, right=0.99, top=0.93, bottom=0.06)
        self.axes = []
        for i in range(self.n):
            ax = self.fig.add_subplot(gs[0, i], sharex=self.axes[0] if i else None, sharey=self.axes[0] if i else None)
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_anchor("N")
            self.axes.append(ax)
        self.taxes = [self.fig.add_subplot(gs[1, i]) for i in range(self.n)]
        self.canvas = FigureCanvasTkAgg(self.fig, master=left)
        self.toolbar = NavigationToolbar2Tk(self.canvas, left)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.canvas.mpl_connect("button_press_event", self.on_click)

        self.info = tk.Text(right, width=62, height=22, font=("Courier", 9), wrap="none")
        self.info.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.sfig = Figure(figsize=(4.6, 3.4), dpi=90)
        self.scanvas = FigureCanvasTkAgg(self.sfig, master=right)
        self.scanvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        for k, fn in [("m", self.do_merge), ("d", self.do_detach), ("n", self.do_nomatch), ("c", self.do_confirm),
                      ("f", self.do_flag), ("u", self.do_undo), ("z", self.zoom_to_sel)]:
            r.bind(f"<KeyPress-{k}>", self._key(fn))
        r.bind("<Control-z>", self._key(self.do_undo))
        r.bind("<Control-s>", lambda e: self.save())
        r.bind("<space>", self._key(lambda: self.step_queue(1)))
        r.bind("<BackSpace>", self._key(lambda: self.step_queue(-1)))
        r.bind("<Left>", self._key(lambda: self.shift_all(-1)))
        r.bind("<Right>", self._key(lambda: self.shift_all(1)))
        r.protocol("WM_DELETE_WINDOW", self.on_close)

    def _key(self, fn):
        def handler(event):
            if isinstance(event.widget, (tk.Entry, ttk.Entry, tk.Text, ttk.Spinbox, ttk.Combobox)):
                return None
            fn()
            return "break"
        return handler

    # ── sessions ─────────────────────────────────────────────────────────────
    def set_pids(self, pids, reset_view=False):
        frame_changed = pids[0] != self.pids[0]
        self.pids = list(pids)
        self.viewed.update(self.pids)
        self.redraw(reset_view=reset_view or frame_changed)

    def shift_panel(self, i, d):
        j = self.data.index[self.pids[i]] + d
        if 0 <= j < len(self.data.pids):
            p = list(self.pids)
            p[i] = self.data.pids[j]
            self.set_pids(p)

    def shift_all(self, d):
        idx = [self.data.index[p] + d for p in self.pids]
        if all(0 <= j < len(self.data.pids) for j in idx):
            self.set_pids([self.data.pids[j] for j in idx])

    def pick_session(self, i):
        j = self.sess_boxes[i].current()
        p = list(self.pids)
        p[i] = self.data.pids[j]
        self.set_pids(p)

    # ── drawing ──────────────────────────────────────────────────────────────
    def _tracked_tids(self):
        t = self.state.tracks
        if self.colour_any.get():
            n = t.groupby("track_id")["pid"].nunique()
            return set(n[n >= 2].index)
        shown = t[t["pid"].isin(self.pids)]
        n = shown.groupby("track_id")["pid"].nunique()
        return set(n[n >= 2].index)

    def redraw(self, reset_view=False):
        if not reset_view and self.axes[0].images:
            self._lims = (self.axes[0].get_xlim(), self.axes[0].get_ylim())
        elif reset_view:
            self._lims = None
        frame = self.pids[0]
        tracked = self._tracked_tids()
        sel_tid = self.state.track_of(self.sel) if self.sel else None
        tid_of = self.state._tid
        self._hit = []
        for i, (ax, pid) in enumerate(zip(self.axes, self.pids)):
            self.sess_boxes[i].current(self.data.index[pid])
            ax.clear()
            ax.set_xticks([]), ax.set_yticks([])
            s = self.data.session(pid)
            img = self.data.image_in(pid, frame, self.enh.get())
            mc = self.data.contours_in(pid, frame)
            n_steps, n_fail, desc = self.data.aligner.describe(pid, frame) if i else (0, 0, "frame")
            title = f"{short(s.session)}  ({len(s.accepted)} accepted)"
            if i:
                title += f"\naligned: {desc}" + (f"  [{n_fail} FAILED step]" if n_fail else "")
            ax.set_title(title, fontsize=8, color="#b00000" if n_fail else "#000000")
            if img is None or mc is None:
                ax.text(0.5, 0.5, "no registration path to the frame session", ha="center", transform=ax.transAxes)
                self._hit.append(None)
                continue
            lo, hi = np.nanpercentile(img, [1, 99.5])
            ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
            outlines, cents = mc
            segs, cols, lws, styles = [], [], [], []
            hsegs, hcols, hlws = [], [], []
            for k, c in enumerate(outlines):
                if len(c) < 3:
                    continue
                lab = s.label[k]
                tid = tid_of.get((pid, k))
                key = (pid, k)
                xy = np.stack([c[:, 1], c[:, 0]], axis=1)
                if self.sel and key == self.sel:
                    hsegs.append(xy), hcols.append(SEL), hlws.append(2.6)
                elif self.sel2 and key == self.sel2:
                    hsegs.append(xy), hcols.append(SEL2), hlws.append(2.4)
                elif sel_tid is not None and tid == sel_tid:
                    hsegs.append(xy), hcols.append(MATE), hlws.append(2.4)
                if lab != "A" and tid is None:
                    if not self.show_rej.get():
                        continue
                    segs.append(xy), cols.append((0.85, 0.85, 0.85, 0.9)), lws.append(0.9), styles.append((0, (2, 2)))
                    continue
                if tid is not None and tid in tracked:
                    col = (*track_colour(tid), 0.95 if self.sel is None else 0.55)
                    segs.append(xy), cols.append(col), lws.append(1.3), styles.append("solid")
                else:
                    segs.append(xy), cols.append((0.62, 0.62, 0.62, 0.9)), lws.append(0.8), styles.append("solid")
            ax.add_collection(LineCollection(segs, colors=cols, linewidths=lws, linestyles=styles))
            if hsegs:
                ax.add_collection(LineCollection(hsegs, colors=hcols, linewidths=hlws, zorder=5))
            self._hit.append((outlines, cents))
            H, W = img.shape
            ax.set_xlim(-0.5, W - 0.5)
            ax.set_ylim(H - 0.5, -0.5)
        if self._lims:
            self.axes[0].set_xlim(self._lims[0])
            self.axes[0].set_ylim(self._lims[1])
        self.draw_traces()
        self.canvas.draw_idle()
        self.show_info()
        self.draw_strip()

    def panel_roi(self, pid):
        """ROI to show for panel pid: the primary or secondary if there, else the
        primary's track member."""
        for r in (self.sel, self.sel2):
            if r and r[0] == pid:
                return r
        return self.state.partner_in(self.sel, pid) if self.sel else None

    def draw_traces(self):
        for ax, pid in zip(self.taxes, self.pids):
            ax.clear()
            ax.tick_params(labelsize=7)
            roi = self.panel_roi(pid)
            if roi is None:
                ax.axis("off")
                continue
            try:
                y, fs = self.data.trace(*roi)
            except Exception as e:  # missing traces must not stop review
                ax.text(0.5, 0.5, f"no trace ({e})", transform=ax.transAxes, ha="center", fontsize=7)
                continue
            t = np.arange(len(y)) / fs
            ax.plot(t, y, lw=0.5, color="#2a78d6")
            ax.set_title(f"{short(self.data.session(pid).session)} #{roi[1]}  dF/F (display only)", fontsize=7)
            ax.set_xlabel("s", fontsize=7)

    def draw_strip(self):
        self.sfig.clear()
        if not self.sel:
            self.scanvas.draw_idle()
            return
        m = self.state.members(self.state.track_of(self.sel))
        mem = sorted(((p, int(r)) for p, r in zip(m["pid"], m["roi_id"])), key=lambda x: self.data.index[x[0]])
        if not mem:
            mem = [self.sel]
        if len(mem) > 12:
            keep = set(np.linspace(0, len(mem) - 1, 12).round().astype(int))
            mem = [x for i, x in enumerate(mem) if i in keep or x[0] in self.pids]
        ncol = min(6, len(mem))
        nrow = int(np.ceil(len(mem) / ncol))
        half = 20
        for i, (pid, roi) in enumerate(mem):
            ax = self.sfig.add_subplot(nrow, ncol, i + 1)
            ax.set_xticks([]), ax.set_yticks([])
            s = self.data.session(pid)
            img = self.data.image(pid, True)
            cy, cx = s.cent[roi]
            y0, x0 = int(round(cy)) - half, int(round(cx)) - half
            H, W = img.shape
            crop = np.full((2 * half, 2 * half), np.nan)
            ys, xs, ye, xe = max(y0, 0), max(x0, 0), min(y0 + 2 * half, H), min(x0 + 2 * half, W)
            crop[ys - y0:ye - y0, xs - x0:xe - x0] = img[ys:ye, xs:xe]
            ax.imshow(np.nan_to_num(crop), cmap="gray", vmin=-1.5, vmax=3)
            c = self.data.contours(pid)[roi]
            if len(c):
                ax.plot(c[:, 1] - x0, c[:, 0] - y0, color=SEL if (pid, roi) == self.sel else "#eda100", lw=1)
            ax.set_title(short(s.session), fontsize=7, color="#b00000" if pid in self.pids else "#000000")
        self.sfig.suptitle(f"track {self.state.track_of(self.sel)}: each crop centred on its ROI (red = shown)",
                           fontsize=8)
        self.scanvas.draw_idle()

    # ── evidence ─────────────────────────────────────────────────────────────
    def show_info(self):
        T = self.info
        T.delete("1.0", tk.END)
        st = self.state
        lines = [f"edits: {dict(st.counts)}  labels: {len(st.labels)}  {'UNSAVED' if st.dirty else 'saved'}", ""]
        if not self.sel:
            lines.append("Left-click an ROI. Right-click a second ROI for merge / no match.")
            T.insert(tk.END, "\n".join(lines))
            return
        a = self.sel
        s = self.data.session(a[0])
        tid = st.track_of(a)
        lines.append(f"PRIMARY {short(s.session)} #{a[1]}  [{s.label[a[1]] or 'blank'}]  snr {s.snr[a[1]]:.1f}  "
                     f"r {s.rval[a[1]]:.2f}  area {int(s.area[a[1]])} px")
        if tid is not None:
            m = st.members(tid).assign(i=lambda d: d["pid"].map(self.data.index)).sort_values("i")
            mem = ", ".join(f"{short(x)}#{int(r)}" for x, r in zip(m["session"], m["roi_id"]))
            lines.append(f"track {tid}: {len(m)} sessions: {mem}")
        else:
            lines.append("not in the track table")
        lines.append("")
        lines.append("Evidence in the other panels (ROIs within 10 px once carried over):")
        for pid in self.pids:
            if pid == a[0]:
                continue
            mate = st.partner_in(a, pid)
            n_steps, n_fail, desc = self.data.aligner.describe(a[0], pid)
            lines.append(f" {short(self.data.session(pid).session)}  via {desc}{'  FAILED step' if n_fail else ''}")
            ev = self.data.link_evidence(a, pid)
            if not ev:
                lines.append("    no ROI nearby")
            for r in ev[:4]:
                tag = "LINKED " if mate and mate[1] == r["roi"] else ("2nd    " if self.sel2 == (pid, r["roi"]) else "       ")
                extra = ""
                cand = self.data.pair_row(a, (pid, r["roi"]), self.data.candidates)
                if cand:
                    extra = (f" resid {cand.get('nbr_resid_px', np.nan):.1f}px mutual {'Y' if cand.get('mutual_nearest') else 'N'}"
                             f" margin {cand.get('iou_margin', np.nan):+.2f}")
                edge = self.data.pair_row(a, (pid, r["roi"]), self.data.edges)
                if edge:
                    sims = {k[4:]: v for k, v in edge.items() if k.startswith("sim_") and pd.notna(v)}
                    if sims:
                        extra += " " + " ".join(f"{k} {v:.2f}" for k, v in sims.items())
                lines.append(f"  {tag}#{r['roi']:<4d} [{r['label'] or 'blank':1s}] IoU {r['iou']:.2f} cos {r['cos']:.2f} "
                             f"d {r['dist']:.1f}px snr {r['snr']:.1f}{extra}")
            if mate and all(r["roi"] != mate[1] for r in ev[:4]):
                lines.append(f"  LINKED #{mate[1]} is more than 10 px away / not overlapping")
        if self.sel2:
            s2 = self.data.session(self.sel2[0])
            lines += ["", f"SECONDARY {short(s2.session)} #{self.sel2[1]} [{s2.label[self.sel2[1]] or 'blank'}] "
                          f"track {st.track_of(self.sel2)}"]
        labs = st.labels_for(a)
        if labs:
            lines += ["", "Labels for this ROI:"]
            for r in labs[-6:]:
                lines.append(f"  {r['action']:8s} {r['label']:8s} {str(r['pid_a'])[3:8]}#{r['roi_a']} - "
                             f"{str(r['pid_b'])[3:8]}#{r['roi_b']} {r['error_type']} {r['note']}")
        T.insert(tk.END, "\n".join(lines))

    # ── interaction ──────────────────────────────────────────────────────────
    def on_click(self, ev):
        if self.toolbar.mode or ev.inaxes not in self.axes or ev.xdata is None:
            return
        i = self.axes.index(ev.inaxes)
        hit = self._hit[i]
        if hit is None:
            return
        outlines, cents = hit
        p = np.array([ev.ydata, ev.xdata])
        d = np.hypot(*(cents - p).T)
        best, best_area = None, np.inf
        for k in np.flatnonzero(d < 30):
            c = outlines[k]
            if len(c) >= 3 and MPath(c).contains_point(p):
                area = len(self.data.session(self.pids[i]).pix[k][0])
                lab = self.data.session(self.pids[i]).label[k]
                if not self.show_rej.get() and lab != "A" and self.state.track_of((self.pids[i], k)) is None:
                    continue
                if area < best_area:
                    best, best_area = k, area
        if best is None and d.min() <= 6:
            best = int(d.argmin())
        if best is None:
            return
        roi = (self.pids[i], int(best))
        if ev.button == 3:
            self.sel2 = None if self.sel2 == roi else roi
        else:
            self.sel = roi
            if self.sel2 == roi:
                self.sel2 = None
        self.redraw()

    def zoom_to_sel(self):
        if not self.sel:
            return
        mc = self.data.contours_in(self.sel[0], self.pids[0])
        if mc is None:
            return
        cy, cx = mc[1][self.sel[1]]
        z = self.zoom_px.get()
        self.axes[0].set_xlim(cx - z, cx + z)
        self.axes[0].set_ylim(cy + z, cy - z)
        self.canvas.draw_idle()

    def step_queue(self, d):
        items = self.queues.get(self.qname.get(), [])
        if not items:
            return
        labelled = {(r["pid_a"], int(float(r["roi_a"])), str(r["pid_b"]), str(r["roi_b"])) for r in self.state.labels}
        pos = self.qpos
        for _ in range(len(items)):
            pos = (pos + d) % len(items)
            it = items[pos]
            a, b = it["a"], it["b"]
            if (a[0], a[1], b[0], str(b[1])) not in labelled:
                break
        self.qpos = pos
        it = items[pos]
        a, b = it["a"], it["b"]
        ia, ib = self.data.index[a[0]], self.data.index[b[0]]
        if ia > ib:
            a, b, ia, ib = b, a, ib, ia
        pids = [a[0], b[0]]
        if self.n == 3:
            extra = ib + 1 if ib + 1 < len(self.data.pids) else ia - 1
            pids.append(self.data.pids[max(extra, 0)])
        self.sel, self.sel2 = a, b
        self.qlabel.config(text=f"{pos + 1}/{len(items)}  {it['why']}")
        self.set_pids(pids, reset_view=True)
        self.zoom_to_sel()

    def _act(self, fn):
        try:
            msg = fn()
        except ValueError as e:
            self.status.set(str(e))
            return
        self.status.set(msg)
        self.redraw()

    def _need(self, two=False):
        if not self.sel:
            self.status.set("select an ROI first (left click)")
            return False
        if two and not self.sel2:
            self.status.set("select a second ROI (right click)")
            return False
        return True

    def do_merge(self):
        if not self._need(two=True):
            return
        try:
            msg = self.state.merge(self.sel, self.sel2, self.etype.get(), self.note.get())
        except ValueError as e:
            if "already has ROI" in str(e) and messagebox.askyesno(
                    "Replace?", f"{e}.\nDetach that ROI and link the selected one instead?"):
                msg = self.state.merge(self.sel, self.sel2, self.etype.get(), self.note.get(), replace=True)
            else:
                self.status.set(str(e))
                return
        self.status.set(msg)
        self.redraw()

    def do_detach(self):
        if self._need():
            self._act(lambda: self.state.detach(self.sel, set(self.pids), self.etype.get(), self.note.get()))

    def do_nomatch(self):
        if self._need(two=True):
            self._act(lambda: self.state.nomatch(self.sel, self.sel2, self.etype.get(), self.note.get()))

    def do_confirm(self):
        if self._need():
            self._act(lambda: self.state.confirm(self.sel, set(self.pids), self.etype.get(), self.note.get()))

    def do_flag(self):
        if self._need():
            self._act(lambda: self.state.flag(self.sel, self.sel2, self.etype.get(), self.note.get()))

    def do_undo(self):
        self._act(self.state.undo)

    def save(self):
        try:
            path = self.edit.save(self.state.tracks, self.state.labels_df())
        except (OSError, FileExistsError) as e:
            messagebox.showerror("Not saved", str(e))
            return False
        c = self.state.counts
        L.append_review_log(os.path.join(self.data.cfg["output_root"], "tracking_review_log.csv"), dict(
            saved_at=time.strftime("%Y-%m-%d %H:%M:%S"), loaded_at=time.strftime("%Y-%m-%d %H:%M:%S",
                                                                                   time.localtime(self.loaded_at)),
            user=self.state.user, mouse=self.data.mouse, plane=self.data.plane, method=self.data.method,
            base="model" if self.base == 0 else f"v{self.base:02d}", saved_file=os.path.basename(path),
            sessions_viewed=len(self.viewed), minutes_open=round((time.time() - self.loaded_at) / 60, 1),
            n_merge=c["merge"], n_detach=c["detach"], n_nomatch=c["nomatch"], n_confirm=c["confirm"],
            n_flag=c["flag"], n_labels_total=len(self.state.labels)))
        self.state.dirty = False
        self.status.set(f"saved {os.path.basename(path)}")
        self.show_info()
        return True

    def on_close(self):
        if self.state.dirty:
            ans = messagebox.askyesnocancel("Unsaved edits", "Save before closing?")
            if ans is None or (ans and not self.save()):
                return
        self.root.destroy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mouse", required=True)
    ap.add_argument("--plane", required=True)
    ap.add_argument("--method", required=True, help="method folder, e.g. baseline-v03")
    ap.add_argument("--sessions", nargs="+", help="2 or 3 session dates (YY-MM-DD) to start with")
    ap.add_argument("--panels", type=int, default=3, choices=[2, 3])
    ap.add_argument("--edits", default="latest", help="start from: latest (default) | model | <version number>")
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = io.load_config(a.config)
    print(f"{a.mouse} {a.plane} {a.method}: loading ...")
    data = Data(cfg, a.mouse, a.plane, a.method)
    tracks, labels, base = L.load_base(data.mdir, a.method, a.edits)
    edit = L.EditSession(data.mdir, a.method)
    print(f"  base: {'model' if base == 0 else f'edit v{base:02d}'}; this session saves version {edit.version}"
          f" ({os.path.basename(edit.tracks_path)}); audit: {data.audit}")
    state = review.ReviewState(tracks, labels, data.index, data.roi_info)
    n = len(a.sessions) if a.sessions else a.panels
    if a.sessions:
        by_date = {io.session_date(data.meta[p]["session"]): p for p in data.pids}
        miss = [s for s in a.sessions if s not in by_date]
        if miss:
            sys.exit(f"sessions not found: {miss}")
        start = [by_date[s] for s in a.sessions]
    else:
        mid = len(data.pids) // 2
        start = data.pids[mid:mid + n]
    root = tk.Tk()
    root.geometry("1700x1000")
    App(root, data, state, edit, n, start, base)
    root.mainloop()


if __name__ == "__main__":
    main()
