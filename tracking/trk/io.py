"""Config, sessions of one mouse x plane, segmentation labels, registration
transforms, and never-overwrite output folders."""
import csv
import glob
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import yaml

from . import REPO_DIR, TRACKING_DIR
from cmclf import io as cio
from cmclf import registration as reg
from cmclf.features import footprint_geometry

CAIMAN_REJ = "X"      # component not in idx_components (rejected by CaImAn, never reviewed)
ACCEPTED = "A"


def load_config(path=None):
    path = os.path.abspath(path or os.path.join(TRACKING_DIR, "config_tracking.yaml"))
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = path
    return cfg


def git_commit():
    try:
        return subprocess.run(["git", "-C", REPO_DIR, "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def session_date(session):
    """'26-03-12-OLL' -> '26-03-12'."""
    return "-".join(session.split("-")[:3])


def day_number(session):
    return pd.Timestamp("20" + session_date(session)).toordinal()


# ── Planes and labels ────────────────────────────────────────────────────────

def plane_dirs(cfg, mouse, plane):
    """All <session>/<mouse>/<plane> folders with a results.hdf5, by date."""
    hits = sorted(glob.glob(os.path.join(cfg["data_root"], "*", mouse, plane, cio.HDF5_NAME)))
    return [cio.plane_from_dir(os.path.dirname(h)) for h in hits]


def label_table(cfg):
    path = cfg["label_table"]
    if not os.path.isabs(path):
        path = os.path.join(REPO_DIR, path)
    with open(path, newline="") as f:
        rows = {r["pid"]: r for r in csv.DictReader(f)}
    return rows, os.path.basename(path)


def seg_labels(p, table, K, idx):
    """Per-component label: the label file's A/R/F/'' for idx_components, and
    CAIMAN_REJ for everything else. Returns (labels, label file path or None)."""
    lab = np.full(K, CAIMAN_REJ, dtype=object)
    lab[idx] = ""
    row = table.get(p["pid"])
    path = os.path.join(p["dir"], row["label_file"]) if row else None
    if path and os.path.exists(path):
        for k, v in cio.read_labels(path):
            if 0 <= k < K:
                lab[k] = v
    else:
        path = None
    return lab, path


# ── Sessions ─────────────────────────────────────────────────────────────────

@dataclass
class Session:
    pid: str
    session: str
    fold: str
    dims: tuple
    label: np.ndarray          # (K,) A/R/F/''/X
    label_file: str
    cent: np.ndarray           # (K, 2) weighted centroid (row, col), movie orientation
    area: np.ndarray           # (K,)
    pix: list                  # per component (rows, cols, weights) of the thresholded mask
    snr: np.ndarray
    rval: np.ndarray
    mean_img: np.ndarray
    extra: dict = field(default_factory=dict)

    @property
    def K(self):
        return len(self.label)

    @property
    def accepted(self):
        return np.flatnonzero(self.label == ACCEPTED)

    @property
    def day(self):
        return day_number(self.session)


def load_plane_light(fold):
    """Footprints, quality metrics and mean image only (no traces): fast enough
    to load many sessions in the GUI. Traces: read_trace()."""
    import h5py
    meta = cio.plane_from_dir(fold)
    with h5py.File(os.path.join(fold, cio.HDF5_NAME), "r") as h5:
        est = h5["estimates"]
        A = cio._sparse(est["A"])
        dims = tuple(int(d) for d in est["dims"][()])
        idx = np.asarray(est["idx_components"][()], dtype=int)
        K = A.shape[1]
        snr = cio._quality_metric(est, fold, "SNR_comp", "snr", K)
        rval = cio._quality_metric(est, fold, "r_values", "rval", K)
        fs = cio._frame_rate(h5, fold)
    order = cio._footprint_order(A, dims, idx, fold)
    z = np.zeros((K, 1))
    plane = cio.Plane(fold=fold, A=A, dims=dims, order=order, idx=idx, C=z, YrA=z, F_dff=None, b=None, f=None,
                      snr=snr, rval=rval, noise=np.full(K, np.nan), fs=fs, mean_img=None,
                      **{k: meta[k] for k in ("pid", "session", "mouse", "plane")})
    plane.mean_img = cio._mean_image(plane)
    return plane


def read_trace(fold, roi):
    """(dF/F or C trace of one component, frame rate)."""
    import h5py
    with h5py.File(os.path.join(fold, cio.HDF5_NAME), "r") as h5:
        est = h5["estimates"]
        C = est["C"]
        F = est.get("F_dff")
        if isinstance(F, h5py.Dataset) and F.shape == C.shape:
            y = np.asarray(F[roi], float)
        else:
            y = np.asarray(C[roi], float)
            base = np.percentile(y, 8)
            y = (y - base) / max(abs(base), 1e-9) if base != 0 else y
        fs = cio._frame_rate(h5, fold)
    return y, fs or 1.0


def load_session(p, table, thr, keep_traces=False, light=False):
    plane = load_plane_light(p["dir"]) if light else cio.load_plane(p["dir"])
    geom = footprint_geometry(plane, thr)
    lab, path = seg_labels(p, table, plane.K, plane.idx)
    s = Session(pid=p["pid"], session=p["session"], fold=p["dir"], dims=tuple(plane.dims), label=lab,
                label_file=path or "", cent=np.stack([geom["cy"], geom["cx"]], axis=1), area=geom["area"],
                pix=geom["pix_rc"], snr=plane.snr, rval=plane.rval, mean_img=plane.mean_img)
    if keep_traces:
        s.extra.update(F_dff=plane.F_dff, C=plane.C, fs=plane.fs)
    return s


def load_sessions(cfg, mouse, plane, sessions=None, log=print, keep_traces=False, light=False):
    table, _ = label_table(cfg)
    out = []
    for p in plane_dirs(cfg, mouse, plane):
        if sessions and p["session"] not in sessions and session_date(p["session"]) not in sessions:
            continue
        try:
            s = load_session(p, table, cfg["mask_threshold"], keep_traces, light)
        except Exception as e:  # one broken plane must not stop the group
            log(f"  {p['pid']}: could not load ({e})")
            continue
        if not s.label_file:
            log(f"  {p['pid']}: no label file in {cfg['label_table']}; no accepted cells")
        out.append(s)
    return out


# ── Registration ─────────────────────────────────────────────────────────────

class Registration:
    """The stage-1 registration of one mouse x plane: pairwise transforms
    (pairs/<A>__<B>.npz pull A-space points into B) and reference transforms
    (ref/<pid>.npz pull reference points into the session)."""

    def __init__(self, cfg, mouse, plane):
        self.dir = os.path.join(cfg["registration_root"], f"{mouse}_{plane}")
        if not os.path.isdir(self.dir):
            raise FileNotFoundError(f"no registration for {mouse} {plane}: {self.dir}")
        self.pairs = pd.read_csv(os.path.join(self.dir, "pairs.csv"))
        self.pairs["pass"] = self.pairs["pass"].astype(str).str.lower().isin(["true", "1"])
        ref_csv = os.path.join(self.dir, "ref.csv")
        self.ref = pd.read_csv(ref_csv) if os.path.exists(ref_csv) else None
        with open(os.path.join(self.dir, "summary.json")) as f:
            self.summary = json.load(f)
        self._cache = {}

    def pair_rows(self):
        return self.pairs.to_dict("records")

    def pair(self, pid_a, pid_b):
        """Transform pulling A-space points into B, or None."""
        key = ("pair", pid_a, pid_b)
        if key not in self._cache:
            path = os.path.join(self.dir, "pairs", f"{pid_a}__{pid_b}.npz")
            self._cache[key] = reg.Transform.load(path) if os.path.exists(path) else None
        return self._cache[key]

    def to_ref(self, pid):
        """Transform pulling reference points into the session, or None."""
        key = ("ref", pid)
        if key not in self._cache:
            path = os.path.join(self.dir, "ref", f"{pid}.npz")
            self._cache[key] = reg.Transform.load(path) if os.path.exists(path) else None
        return self._cache[key]

    @property
    def reference(self):
        return self.summary.get("reference")


# ── Outputs ──────────────────────────────────────────────────────────────────

def method_dir(cfg, mouse, plane, method):
    return os.path.join(cfg["output_root"], mouse, plane, method)


def new_dir(path):
    """Create an output folder that must not exist yet (never overwrite)."""
    if os.path.exists(path):
        sys.exit(f"{path} exists: pick a new version instead of overwriting")
    os.makedirs(path)
    return path


def write_csv_new(df, path):
    with open(path, "x", newline="") as f:
        df.to_csv(f, index=False)


def write_json_new(obj, path):
    with open(path, "x") as f:
        json.dump(obj, f, indent=2, default=str)


def run_info(cfg, **extra):
    return dict(git_commit=git_commit(), config=cfg.get("_config_path"),
                created=pd.Timestamp.now().isoformat(timespec="seconds"), **extra)
