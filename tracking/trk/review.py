"""Review state behind the correction GUI: the edited track table, the manual
pair labels, and undo. No GUI code, so it can be tested.

Actions (a = primary ROI, b = secondary ROI, each a (pid, roi) tuple):
  merge(a, b)       b joins a's track (b leaves its old track)          label same
  detach(a)         a becomes a single-session track; not_same with its
                    former partners in the sessions on screen
  nomatch(a, b)     not_same; if linked, b is detached
  confirm(a, shown) same, for a and each track member in the shown sessions
  flag(a, b)        an observation only (label 'flag'); nothing changes
Every action records the error type and note chosen in the GUI."""
import getpass
import time
from collections import Counter

import pandas as pd

from . import tracks as trk
from .labels import LABEL_COLS

ERROR_TYPES = [
    "",                    # none / correct
    "wrong_neighbour",     # linked to an adjacent, different cell
    "missed_link",         # same cell, not linked
    "split_roi",           # one cell segmented as two ROIs in a session
    "merged_roi",          # one ROI covers two cells
    "registration",        # sessions misaligned locally (drift, warp)
    "not_a_cell",          # ROI is not a cell (segmentation error)
    "z_shift",             # cell moved out of / into the plane
    "activity_only",       # same place, activity looks different
    "other",
]


class ReviewState:
    def __init__(self, tracks, labels, session_index, roi_info, user=None):
        """session_index {pid: position by date}; roi_info(pid, roi) ->
        dict(session=..., seg_label=...) for ROIs not yet in the table."""
        self.tracks = trk.finish(tracks) if len(tracks) else tracks.copy()
        self.labels = labels[LABEL_COLS].to_dict("records") if len(labels) else []
        self.order = session_index
        self.roi_info = roi_info
        self.user = user or getpass.getuser()
        self.undo_stack = []
        self.counts = Counter()
        self.dirty = False
        self._index()

    # ── lookups ──────────────────────────────────────────────────────────────
    def _index(self):
        self._tid = dict(zip(zip(self.tracks["pid"], self.tracks["roi_id"].astype(int)), self.tracks["track_id"]))

    def track_of(self, a):
        t = self._tid.get((a[0], int(a[1])))
        return None if t is None else int(t)

    def members(self, tid):
        if tid is None:
            return self.tracks.iloc[0:0]
        return self.tracks[self.tracks["track_id"] == tid]

    def partner_in(self, a, pid):
        """ROI of a's track in session pid, or None."""
        m = self.members(self.track_of(a))
        m = m[m["pid"] == pid]
        return None if m.empty else (pid, int(m["roi_id"].iloc[0]))

    def labels_for(self, a):
        key = (a[0], int(a[1]))
        out = []
        for r in self.labels:
            ra = (r["pid_a"], int(float(r["roi_a"])))
            rb = (str(r["pid_b"]), int(float(r["roi_b"]))) if str(r["roi_b"]) not in ("", "nan") else None
            if ra == key or rb == key:
                out.append(r)
        return out

    # ── helpers ──────────────────────────────────────────────────────────────
    def _ordered(self, a, b):
        return (a, b) if self.order.get(a[0], 0) <= self.order.get(b[0], 0) else (b, a)

    def _push(self):
        self.undo_stack.append((self.tracks.copy(), len(self.labels), self.counts.copy()))
        self.undo_stack = self.undo_stack[-200:]

    def _label(self, a, b, label, action, etype, note):
        if b is not None:
            a, b = self._ordered(a, b)
        self.labels.append(dict(pid_a=a[0], roi_a=int(a[1]), pid_b=b[0] if b else "", roi_b=int(b[1]) if b else "",
                                label=label, action=action, error_type=etype or "", note=note or "",
                                track_id_before=self.track_of(a) if self.track_of(a) is not None else "",
                                time=time.strftime("%Y-%m-%d %H:%M:%S"), user=self.user))

    def _ensure_row(self, a):
        if self.track_of(a) is not None:
            return
        info = self.roi_info(*a)
        row = dict(track_id=trk.next_track_id(self.tracks), pid=a[0], session=info["session"], roi_id=int(a[1]),
                   seg_label=info["seg_label"])
        self.tracks = trk.finish(pd.concat([self.tracks, pd.DataFrame([row])], ignore_index=True))
        self._index()

    def _done(self, action):
        self.counts[action] += 1
        self.dirty = True
        self._index()

    # ── actions ──────────────────────────────────────────────────────────────
    def merge(self, a, b, etype="", note="", replace=False):
        """Raises ValueError (nothing changed) if a's track already has an ROI in
        b's session and replace is False."""
        if a[0] == b[0]:
            raise ValueError("both ROIs are in the same session")
        self._push()
        try:
            self._ensure_row(a)
            self._ensure_row(b)
            self.tracks = trk.merge(self.tracks, a[0], int(a[1]), b[0], int(b[1]), replace=replace)
        except ValueError:
            self.undo(count=False)
            raise
        self._index()
        self._label(a, b, "same", "merge", etype, note)
        self._done("merge")
        return f"merged {b[0][:8]} #{b[1]} into track {self.track_of(a)}"

    def detach(self, a, shown_pids, etype="", note=""):
        if self.track_of(a) is None:
            raise ValueError("ROI is not in a track")
        self._push()
        self.tracks, partners = trk.detach(self.tracks, a[0], int(a[1]))
        self._index()
        for p, r in partners:
            if p in shown_pids:
                self._label(a, (p, int(r)), "not_same", "detach", etype, note)
        if not any(p in shown_pids for p, _ in partners):
            self._label(a, None, "not_same", "detach", etype, note)
        self._done("detach")
        return f"detached {a[0][:8]} #{a[1]} ({len(partners)} former partners)"

    def nomatch(self, a, b, etype="", note=""):
        self._push()
        linked = self.track_of(a) is not None and self.track_of(a) == self.track_of(b)
        self._label(a, b, "not_same", "nomatch", etype, note)
        if linked:
            self.tracks, _ = trk.detach(self.tracks, b[0], int(b[1]))
        self._done("nomatch")
        return "not the same cell" + (" (unlinked)" if linked else "")

    def confirm(self, a, shown_pids, etype="", note=""):
        m = self.members(self.track_of(a))
        others = [(p, int(r)) for p, r in zip(m["pid"], m["roi_id"]) if p in shown_pids and p != a[0]]
        if not others:
            raise ValueError("no linked ROI in the other panels to confirm")
        self._push()
        for b in others:
            self._label(a, b, "same", "confirm", etype, note)
        self._done("confirm")
        return f"confirmed {len(others)} link(s)"

    def flag(self, a, b=None, etype="", note=""):
        self._push()
        self._label(a, b, "flag", "flag", etype, note)
        self._done("flag")
        return f"flagged ({etype or 'no type'})"

    def undo(self, count=True):
        if not self.undo_stack:
            return "nothing to undo"
        self.tracks, n, counts = self.undo_stack.pop()
        del self.labels[n:]
        if count:
            self.counts = counts
        self._index()
        self.dirty = True
        return "undone"

    def labels_df(self):
        return pd.DataFrame(self.labels, columns=LABEL_COLS)
