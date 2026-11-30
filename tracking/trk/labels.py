"""Versioned user-edit files for tracking, same rules as the segmentation labels:
the method's model files (tracks_<method>.csv, edges_...) are never written;
corrections go to indexed files next to them:

  tracks_<method>_useredits.csv       (version 1), _useredits-v02.csv, ...
      full track table after the edits (same columns as tracks_<method>.csv)
  pairlabels_<method>_useredits.csv   (version 1), -v02, ...
      every manual decision, cumulative: pid_a, roi_a, pid_b, roi_b, label
      (same / not_same / flag), action, error_type, note, track_id_before, time, user

One new version per GUI session: it starts from a chosen base (the model or an
earlier version) and saves only to its own new version, never to an existing one."""
import csv
import glob
import os
import re

import pandas as pd

SUFFIX = "_useredits"
LABEL_COLS = ["pid_a", "roi_a", "pid_b", "roi_b", "label", "action", "error_type", "note",
              "track_id_before", "time", "user"]
REVIEW_LOG_FIELDS = ["saved_at", "loaded_at", "user", "mouse", "plane", "method", "base", "saved_file",
                     "sessions_viewed", "minutes_open", "n_merge", "n_detach", "n_nomatch", "n_confirm", "n_flag",
                     "n_labels_total"]


def edit_path(mdir, method, kind, version):
    stem = os.path.join(mdir, f"{kind}_{method}{SUFFIX}")
    return stem + (".csv" if version == 1 else f"-v{version:02d}.csv")


def versions(mdir, method):
    """Existing edit versions (from the tracks files), ascending."""
    stem = os.path.join(mdir, f"tracks_{method}{SUFFIX}")
    out = []
    for p in glob.glob(glob.escape(stem) + "*.csv"):
        m = re.fullmatch(r"(?:-v(\d+))?\.csv", p[len(stem):])
        if m:
            out.append(int(m.group(1) or 1))
    return sorted(out)


def read_tracks(path):
    return pd.read_csv(path, keep_default_na=False, dtype={"seg_label": str, "pid": str, "session": str})


def read_labels(path):
    if not path or not os.path.exists(path):
        return pd.DataFrame(columns=LABEL_COLS)
    return pd.read_csv(path, keep_default_na=False, dtype={"note": str, "error_type": str, "pid_b": str})


def load_base(mdir, method, which="latest"):
    """(tracks, pair labels, base version: 0 = model). which: latest | model | int."""
    vs = versions(mdir, method)
    if which == "model" or (which == "latest" and not vs):
        v = 0
    elif which == "latest":
        v = vs[-1]
    else:
        v = int(which)
        if v not in vs:
            raise FileNotFoundError(f"no edit version {v} for {method} (have {vs})")
    if v == 0:
        return read_tracks(os.path.join(mdir, f"tracks_{method}.csv")), pd.DataFrame(columns=LABEL_COLS), 0
    return (read_tracks(edit_path(mdir, method, "tracks", v)),
            read_labels(edit_path(mdir, method, "pairlabels", v)), v)


class EditSession:
    """Owns the one new version this GUI session saves to."""

    def __init__(self, mdir, method):
        self.mdir, self.method = mdir, method
        self.version = max(versions(mdir, method), default=0) + 1
        self.created = False

    @property
    def tracks_path(self):
        return edit_path(self.mdir, self.method, "tracks", self.version)

    @property
    def labels_path(self):
        return edit_path(self.mdir, self.method, "pairlabels", self.version)

    def save(self, tracks, labels):
        """Write (or rewrite, within this session) this session's version."""
        for p in (self.tracks_path, self.labels_path):
            if os.path.exists(p) and not self.created:
                raise FileExistsError(f"{p} was written by someone else; reopen to pick a new version")
        for df, p in ((tracks, self.tracks_path), (labels, self.labels_path)):
            tmp = p + ".tmp"
            df.to_csv(tmp, index=False)
            os.replace(tmp, p)
        self.created = True
        return self.tracks_path


def append_review_log(path, row):
    """Append-only; a logging failure never blocks a save."""
    try:
        new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=REVIEW_LOG_FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)
    except OSError as e:
        print(f"review log not written: {e}")
