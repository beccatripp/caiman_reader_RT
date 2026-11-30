"""Canonical track tables, shared by every tracking method and the correction GUI.

tracks_<method>.csv   one row per ROI: track_id, pid, session, roi_id, seg_label,
                      n_sessions (sessions in the track), + method columns.
                      roi_id is the CaImAn component index, the key of the label files.
edges_<method>.csv    pid_a, roi_a, pid_b, roi_b, gap, score (+ evidence columns).

Tracks hold at most one ROI per session."""
import numpy as np
import pandas as pd

TRACK_COLS = ["track_id", "pid", "session", "roi_id", "seg_label", "n_sessions"]
EDGE_KEY = ["pid_a", "roi_a", "pid_b", "roi_b"]
NEW_ID_START = 1_000_000      # IDs created by user edits


class _UnionFind:
    def __init__(self, nodes, session_of):
        self.parent = {n: n for n in nodes}
        self.sessions = {n: {session_of[n]} for n in nodes}

    def find(self, n):
        root = n
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[n] != root:
            self.parent[n], n = root, self.parent[n]
        return root

    def union_if_disjoint(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return "same"
        if self.sessions[ra] & self.sessions[rb]:
            return "conflict"
        if len(self.sessions[ra]) < len(self.sessions[rb]):
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.sessions[ra] |= self.sessions.pop(rb)
        return "joined"


def link_edges(nodes, session_of, edges, score_col="score"):
    """Greedy linking: edges in order of decreasing score join two tracks unless
    that would put two ROIs of one session in a track (the weaker edge loses).
    nodes: hashable (pid, roi) keys. Returns ({node: component root}, edges with
    a 'link' column: joined / same / conflict)."""
    uf = _UnionFind(nodes, session_of)
    e = edges.sort_values(score_col, ascending=False, kind="mergesort").copy()
    status = []
    for a_pid, a_roi, b_pid, b_roi in e[EDGE_KEY].itertuples(index=False):
        a, b = (a_pid, int(a_roi)), (b_pid, int(b_roi))
        status.append(uf.union_if_disjoint(a, b) if a in uf.parent and b in uf.parent else "missing")
    e["link"] = status
    return {n: uf.find(n) for n in nodes}, e


def number_tracks(assign, session_order):
    """Component roots -> track ids 0..N-1, ordered by each track's first
    (session, roi) so ids are reproducible."""
    first = {}
    for (pid, roi), root in assign.items():
        key = (session_order[pid], roi)
        if root not in first or key < first[root]:
            first[root] = key
    ids = {root: i for i, root in enumerate(sorted(first, key=first.get))}
    return {n: ids[r] for n, r in assign.items()}


def track_table(sessions, track_of, extra=None):
    """sessions: list of io.Session; track_of: {(pid, roi): track_id} for the
    ROIs to include. extra: {(pid, roi): {col: value}}."""
    by_pid = {s.pid: s for s in sessions}
    rows = []
    for (pid, roi), t in track_of.items():
        s = by_pid[pid]
        row = dict(track_id=int(t), pid=pid, session=s.session, roi_id=int(roi), seg_label=s.label[roi])
        if extra and (pid, roi) in extra:
            row.update(extra[(pid, roi)])
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=TRACK_COLS)
    return finish(df)


def finish(df):
    df = df.copy()
    df["n_sessions"] = df.groupby("track_id")["session"].transform("nunique")
    rest = [c for c in df.columns if c not in TRACK_COLS]
    return df.sort_values(["track_id", "session"]).reset_index(drop=True)[TRACK_COLS + rest]


def check(df):
    """Raise if a track holds two ROIs of one session or an ROI appears twice."""
    dup = df.duplicated(["pid", "roi_id"])
    if dup.any():
        raise ValueError(f"ROIs in more than one row: {df.loc[dup, ['pid', 'roi_id']].values[:5].tolist()}")
    two = df.duplicated(["track_id", "pid"])
    if two.any():
        raise ValueError(f"tracks with two ROIs in one session: {sorted(df.loc[two, 'track_id'].unique())[:10]}")


def implied_edges(df, session_index, max_gap=None):
    """Every pair of ROIs that share a track, earlier session first, with gap in
    sessions (session_index: {pid: position by date})."""
    rows = []
    for t, g in df.groupby("track_id"):
        if len(g) < 2:
            continue
        g = g.assign(si=g["pid"].map(session_index)).sort_values("si")
        m = g[["pid", "roi_id", "si"]].to_numpy()
        for i in range(len(m)):
            for j in range(i + 1, len(m)):
                gap = int(m[j][2]) - int(m[i][2])
                if max_gap is None or gap <= max_gap:
                    rows.append((m[i][0], int(m[i][1]), m[j][0], int(m[j][1]), gap, int(t)))
    return pd.DataFrame(rows, columns=EDGE_KEY + ["gap", "track_id"])


# ── Edits (used by the correction GUI; never applied to a model file in place) ──

def next_track_id(df):
    return max(NEW_ID_START, int(df["track_id"].max()) + 1 if len(df) else NEW_ID_START)


def detach(df, pid, roi):
    """The ROI leaves its track and becomes a new single-session track.
    Returns (new table, the ROIs it was linked to)."""
    df = df.copy()
    sel = (df["pid"] == pid) & (df["roi_id"] == roi)
    if not sel.any():
        raise KeyError((pid, roi))
    old = int(df.loc[sel, "track_id"].iloc[0])
    partners = df[(df["track_id"] == old) & ~sel][["pid", "roi_id"]].to_records(index=False).tolist()
    df.loc[sel, "track_id"] = next_track_id(df)
    return finish(df), partners


def merge(df, pid_a, roi_a, pid_b, roi_b, replace=False):
    """ROI b joins ROI a's track. If a's track already has an ROI in b's
    session, that ROI is detached when replace=True, else ValueError."""
    df = df.copy()
    sa = (df["pid"] == pid_a) & (df["roi_id"] == roi_a)
    sb = (df["pid"] == pid_b) & (df["roi_id"] == roi_b)
    if not sa.any() or not sb.any():
        raise KeyError("ROI not in the track table")
    ta = int(df.loc[sa, "track_id"].iloc[0])
    clash = (df["track_id"] == ta) & (df["pid"] == pid_b) & ~sb
    if clash.any():
        if not replace:
            raise ValueError(f"track {ta} already has ROI {int(df.loc[clash, 'roi_id'].iloc[0])} in {pid_b}")
        df.loc[clash, "track_id"] = next_track_id(df)
    df.loc[sb, "track_id"] = ta
    return finish(df)
