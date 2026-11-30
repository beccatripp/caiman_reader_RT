"""Shared command-line handling: --mouse with --plane, or one plane per SLURM
array task (sorted plane names of that mouse)."""
import argparse
import glob
import os
import re
import sys
import time

import pandas as pd

from cmclf import jobs
from . import io


def parser(doc):
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mouse", required=True)
    ap.add_argument("--plane", help="plane0 / plane1 (default: array task index into the mouse's planes)")
    ap.add_argument("--task-id", type=int, help="default $SLURM_ARRAY_TASK_ID")
    ap.add_argument("--config")
    ap.add_argument("--allow-login-node", action="store_true", help=argparse.SUPPRESS)
    return ap


def planes_of(cfg, mouse):
    hits = glob.glob(os.path.join(cfg["data_root"], "*", mouse, "plane*"))
    return sorted({os.path.basename(h) for h in hits})


def resolve(a):
    """(cfg, mouse, plane) from parsed args; guards the login node."""
    cfg = io.load_config(a.config)
    if not a.allow_login_node:
        jobs.guard_login_node()
    if a.plane:
        return cfg, a.mouse, a.plane
    t = jobs.task_id(a.task_id)
    planes = planes_of(cfg, a.mouse)
    if t is None or t >= len(planes):
        sys.exit(f"give --plane, or an array task 0..{len(planes) - 1} for {planes}")
    return cfg, a.mouse, planes[t]


def dated_version_dir(base):
    """<base>/<YY-MM-DD>-v<NNN>, the next unused version for today (created)."""
    day = time.strftime("%y-%m-%d")
    os.makedirs(base, exist_ok=True)
    used = [int(m.group(1)) for d in os.listdir(base) if (m := re.fullmatch(rf"{day}-v(\d+)", d))]
    return io.new_dir(os.path.join(base, f"{day}-v{max(used, default=0) + 1:03d}"))


def newest_dir(base):
    dirs = sorted(d for d in glob.glob(os.path.join(base, "*-v[0-9][0-9][0-9]")) if os.path.isdir(d))
    if not dirs:
        sys.exit(f"nothing in {base}")
    return dirs[-1]


def method_dirs(cfg, mouse, plane, names=None):
    """{method name: folder}. Default: the newest baseline-* and roicat-* folders."""
    root = os.path.join(cfg["output_root"], mouse, plane)
    # only finished runs: run.json is written last, after the track table
    found = sorted(d for d in os.listdir(root)
                   if os.path.exists(os.path.join(root, d, "run.json"))
                   and os.path.exists(os.path.join(root, d, f"tracks_{d}.csv"))) if os.path.isdir(root) else []
    if names:
        miss = [n for n in names if n not in found]
        if miss:
            sys.exit(f"no such method folders in {root}: {miss}")
        pick = names
    else:
        pick = [x for x in ([d for d in found if d.startswith(p)][-1:] for p in ("baseline-", "roicat-")) for x in x]
    return {n: os.path.join(root, n) for n in pick}


def read_tracks(folder):
    name = os.path.basename(folder)
    return pd.read_csv(os.path.join(folder, f"tracks_{name}.csv"), keep_default_na=False,
                       dtype={"seg_label": str})


class Log:
    """print plus a copy in a log file inside the output folder."""

    def __init__(self):
        self.lines = []

    def __call__(self, *msg):
        s = " ".join(str(m) for m in msg)
        print(s, flush=True)
        self.lines.append(s)

    def save(self, path):
        with open(path, "x") as f:
            f.write("\n".join(self.lines) + "\n")
