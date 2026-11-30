"""Audit figures (matplotlib, Agg). Methods take categorical slots in fixed
order (validated palette: first three slots pass all-pairs CVD checks)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from cmclf import registration as reg

SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
PASS, FAIL = "#52514e", "#e34948"

plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "font.size": 9, "axes.titlesize": 10,
                     "lines.linewidth": 2, "svg.fonttype": "none"})


def color_of(names):
    return {n: SERIES[i % len(SERIES)] for i, n in enumerate(names)}


def save(fig, path_stem):
    fig.savefig(path_stem + ".png", dpi=150, bbox_inches="tight")
    fig.savefig(path_stem + ".svg", bbox_inches="tight")
    plt.close(fig)


def overview(data, title, path_stem):
    """data: {method: dict(survival, lengths, geometry, jitter, pairs_chance)}, + reg pairs."""
    names = [n for n in data if n != "_registration"]
    col = color_of(names)
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    ax = ax.ravel()

    a = ax[0]
    for n in names:
        s = data[n].get("survival")
        if s is None or not len(s):
            continue
        a.scatter(s["delta"] + (names.index(n) - 0.5) * 0.15, s["frac_found"], s=9, color=col[n], alpha=0.35, lw=0)
        m = s.groupby("delta")["frac_found"].mean()
        a.plot(m.index, m.values, color=col[n], marker="o", ms=4, label=n)
    a.set(title="Cells found again in session i + delta", xlabel="delta (sessions)", ylabel="fraction of session-i cells",
          ylim=(0, 1))
    a.legend(frameon=False)

    a = ax[1]
    for n in names:
        p = data[n].get("pairs_chance")
        if p is None or not len(p):
            continue
        g = p.groupby("gap")[["n_matched", "n_null"]].sum()
        a.bar(g.index - 0.2, g["n_matched"], width=0.38, color=col[n], label=f"{n} matched")
        a.bar(g.index + 0.2, g["n_null"], width=0.38, color=INK2, label="chance (A shifted 40 px)")
        for gap, r in g.iterrows():
            a.text(gap, max(r["n_matched"], r["n_null"]) * 1.02, f"FDR {r['n_null'] / max(r['n_matched'], 1):.1%}",
                   ha="center", va="bottom", color=INK, fontsize=8)
    a.set(title="Direct pair matches vs chance (baseline)", xlabel="session gap", ylabel="matches (all pairs)")
    a.legend(frameon=False, fontsize=8)

    a = ax[2]
    for n in names:
        L = data[n].get("lengths")
        if L is None or not len(L):
            continue
        a.plot(L["n_sessions"], L["n_tracks"], color=col[n], marker="o", ms=3, label=n)
    a.set_yscale("log")
    a.set(title="Track length", xlabel="sessions in track", ylabel="tracks (log)")
    a.legend(frameon=False)

    a = ax[3]
    bins = np.linspace(0, 1, 41)
    for n in names:
        g = data[n].get("geometry")
        if g is None or not len(g):
            continue
        w = np.full(len(g), 1.0 / len(g))
        a.hist(g["geo_iou"], bins=bins, weights=w, histtype="step", color=col[n], lw=2, label=f"{n}: linked pair")
        a.hist(g["geo_best_other_iou"].clip(lower=0.001), bins=bins, weights=w, histtype="step", color=col[n],
               lw=1.2, ls="--", label=f"{n}: best other ROI")
    a.set(title="Footprint IoU after registration (edges, gap <= 3)", xlabel="IoU", ylabel="fraction of edges",
          yscale="log")
    a.legend(frameon=False, fontsize=8)

    a = ax[4]
    for n in names:
        j = data[n].get("spread")
        if j is None or not len(j):
            continue
        a.hist(j["edge_dist_max_um"].clip(upper=10), bins=np.linspace(0, 10, 41),
               weights=np.full(len(j), 1.0 / len(j)), histtype="step", color=col[n], lw=2,
               label=f"{n} (median {j['edge_dist_max_um'].median():.1f} um)")
    a.set(title="Largest link distance per track (pairwise registration)",
          xlabel="max centroid distance between linked ROIs (um)", ylabel="fraction of tracks (last bin = 10+)")
    a.legend(frameon=False)

    a = ax[5]
    r = data.get("_registration")
    if r is not None and len(r):
        for gap, mk in zip(sorted(r["gap"].unique()), "o^s"):
            g = r[r["gap"] == gap]
            x = np.arange(len(r))[r["gap"].to_numpy() == gap]
            a.scatter(x, g["corr_final"], marker=mk, s=18, c=np.where(g["pass"], PASS, FAIL), label=f"gap {gap}")
        a.axhline(0.5, color=INK2, lw=1, ls=":")
        a.set(title="Gate 1: registration per pair (red = fail)", xlabel="pair (by date)", ylabel="image corr")
        a.legend(frameon=False, fontsize=8)
    from matplotlib.ticker import MaxNLocator
    for a in ax[:3]:
        a.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.suptitle(title, color=INK)
    fig.tight_layout()
    save(fig, path_stem)


def session_matrices(mats, title, path_stem):
    """mats: {method: (labels, M)}."""
    n = len(mats)
    fig, ax = plt.subplots(1, n, figsize=(6.5 * n, 6), squeeze=False)
    for a, (name, (labels, M)) in zip(ax[0], mats.items()):
        im = a.imshow(M, vmin=0, vmax=1, cmap="Blues")
        short = [l.split("_")[0][:8] for l in labels]
        step = max(1, len(short) // 18)
        a.set_xticks(range(0, len(short), step), short[::step], rotation=90, fontsize=7)
        a.set_yticks(range(0, len(short), step), short[::step], fontsize=7)
        a.grid(False)
        a.set(title=f"{name}: cells of row session found in column session")
        fig.colorbar(im, ax=a, fraction=0.046)
    fig.suptitle(title, color=INK)
    fig.tight_layout()
    save(fig, path_stem)


# ── Image crops in reference space ───────────────────────────────────────────

class NativeImages:
    """Each session's own enhanced mean image and ROI outlines, no warping:
    crops are centred on each ROI in its own session, so a crop strip never
    depends on a registration that may have failed."""

    def __init__(self, sessions, sigma=12):
        self.by_pid = {s.pid: s for s in sessions}
        self.sigma = sigma
        self._img = {}

    def image(self, pid):
        if pid not in self._img:
            s = self.by_pid[pid]
            self._img[pid] = None if s.mean_img is None else reg.enhance(s.mean_img, self.sigma)
        return self._img[pid]

    def roi_points(self, pid, roi):
        r, c, _ = self.by_pid[pid].pix[roi]
        return np.stack([r, c], axis=1).astype(float)

    def centre(self, pid, roi):
        return self.by_pid[pid].cent[roi]


class RefImages:
    """Enhanced mean images warped to the registration reference, and ROI
    outlines pushed there, cached per session."""

    def __init__(self, sessions, registration, sigma=12):
        self.by_pid = {s.pid: s for s in sessions}
        self.registration = registration
        self.sigma = sigma
        self._img = {}

    def image(self, pid):
        if pid not in self._img:
            s, t = self.by_pid[pid], self.registration.to_ref(pid)
            if s.mean_img is None or t is None:
                self._img[pid] = None
            else:
                self._img[pid] = t.warp_image(reg.enhance(s.mean_img, self.sigma))
        return self._img[pid]

    def roi_points(self, pid, roi):
        s, t = self.by_pid[pid], self.registration.to_ref(pid)
        r, c, _ = s.pix[roi]
        pts = np.stack([r, c], axis=1).astype(float)
        return t.push(pts) if t is not None and len(pts) else pts


def _crop(img, cy, cx, half):
    H, W = img.shape
    y0, x0 = int(round(cy)) - half, int(round(cx)) - half
    out = np.full((2 * half, 2 * half), np.nan)
    ys, xs = max(y0, 0), max(x0, 0)
    ye, xe = min(y0 + 2 * half, H), min(x0 + 2 * half, W)
    if ye > ys and xe > xs:
        out[ys - y0:ye - y0, xs - x0:xe - x0] = img[ys:ye, xs:xe]
    return out, y0, x0


def _outline(a, pts, y0, x0, half, color):
    if not len(pts):
        return
    m = np.zeros((2 * half, 2 * half))
    r = np.rint(pts[:, 0] - y0).astype(int)
    c = np.rint(pts[:, 1] - x0).astype(int)
    ok = (r >= 0) & (r < 2 * half) & (c >= 0) & (c < 2 * half)
    m[r[ok], c[ok]] = 1
    if m.any():
        a.contour(m, levels=[0.5], colors=[color], linewidths=1.2)


def _panel(a, ref, pid, roi, centre, half, color, label):
    img = ref.image(pid)
    a.set_xticks([]), a.set_yticks([])
    a.grid(False)
    if img is None:
        a.text(0.5, 0.5, "no image", ha="center", va="center", transform=a.transAxes, fontsize=7)
        return
    crop, y0, x0 = _crop(img, centre[0], centre[1], half)
    a.imshow(np.clip((np.nan_to_num(crop) + 1.5) / 4.5, 0, 1), cmap="gray", vmin=0, vmax=1)
    if roi is not None:
        _outline(a, ref.roi_points(pid, roi), y0, x0, half, color)
    a.set_title(label, fontsize=6.5, color=INK, pad=2)


def filmstrip(rows, ref, half, title, path_stem, max_cols=12, color="#eda100"):
    """rows: list of (row label, [(pid, roi, session label)], centre). centre None:
    each crop centred on its own ROI (NativeImages); else a shared (y, x)."""
    if not rows:
        return
    ncol = min(max(len(m) for _, m, _ in rows), max_cols)
    fig, ax = plt.subplots(len(rows), ncol, figsize=(1.15 * ncol + 1.2, 1.25 * len(rows) + 0.6), squeeze=False)
    for i, (lab, members, centre) in enumerate(rows):
        if len(members) > max_cols:
            members = [members[k] for k in np.linspace(0, len(members) - 1, max_cols).round().astype(int)]
        for j in range(ncol):
            a = ax[i, j]
            if j >= len(members):
                a.axis("off")
                continue
            pid, roi, slab = members[j]
            c = ref.centre(pid, roi) if centre is None else centre
            _panel(a, ref, pid, roi, c, half, color, slab)
        ax[i, 0].set_ylabel(lab, fontsize=7, rotation=0, ha="right", va="center", color=INK)
    fig.suptitle(title, color=INK)
    fig.tight_layout()
    save(fig, path_stem)


def disagreement_gallery(items, ref, half, title, path_stem, colors):
    """items: list of dict(pid_a, roi_a, pid_b, roi_b, only_in, centre, label_a, label_b)."""
    if not items:
        return
    ncol = 4  # 2 edges per row, each 2 panels
    nrow = int(np.ceil(len(items) / 2))
    fig, ax = plt.subplots(nrow, ncol, figsize=(2.2 * ncol, 2.3 * nrow), squeeze=False)
    for k, it in enumerate(items):
        i, j = divmod(k, 2)
        c = colors.get(it["only_in"], INK)
        _panel(ax[i, 2 * j], ref, it["pid_a"], it["roi_a"], it.get("centre_a", it.get("centre")), half, c, it["label_a"])
        _panel(ax[i, 2 * j + 1], ref, it["pid_b"], it["roi_b"], it.get("centre_b", it.get("centre")), half, c,
               it["label_b"])
        ax[i, 2 * j].set_ylabel(f"only {it['only_in']}", fontsize=7, color=INK)
    for k in range(len(items), nrow * 2):
        i, j = divmod(k, 2)
        ax[i, 2 * j].axis("off"), ax[i, 2 * j + 1].axis("off")
    handles = [Line2D([], [], color=c, lw=2, label=f"edge only in {n}") for n, c in colors.items()]
    fig.legend(handles=handles, loc="upper right", frameon=False, fontsize=8)
    fig.suptitle(title, color=INK)
    fig.tight_layout()
    save(fig, path_stem)
