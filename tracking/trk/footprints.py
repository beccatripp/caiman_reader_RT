"""Footprints across sessions: masks of one session carried into another
session's pixel grid through a registration Transform, and their overlap."""
import numpy as np
from scipy.sparse import csc_matrix


def _stack_pix(sess, rois):
    rows, cols, ws, owner = [], [], [], []
    for j, k in enumerate(rois):
        r, c, w = sess.pix[k]
        rows.append(r), cols.append(c), ws.append(w), owner.append(np.full(len(r), j))
    if not rows:
        return np.zeros((0, 2)), np.zeros(0), np.zeros(0, int)
    pts = np.stack([np.concatenate(rows), np.concatenate(cols)], axis=1).astype(float)
    return pts, np.concatenate(ws).astype(float), np.concatenate(owner)


def _to_sparse(pts, w, owner, n, dims):
    H, W = dims
    r, c = np.rint(pts[:, 0]).astype(int), np.rint(pts[:, 1]).astype(int)
    ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
    flat = r[ok] * W + c[ok]
    Mw = csc_matrix((w[ok], (flat, owner[ok])), shape=(H * W, n))
    Mw.sum_duplicates()
    Mb = Mw.copy()
    Mb.data[:] = 1.0
    return Mb, Mw


def masks(sess, rois):
    """Binary and weighted masks of `rois` in the session's own grid: (H*W, n)."""
    pts, w, owner = _stack_pix(sess, rois)
    return _to_sparse(pts, w, owner, len(rois), sess.dims)


def mapped_masks(sess, rois, pull, dims, offset=(0.0, 0.0)):
    """Masks of `rois` carried into another grid: `pull` maps this session's
    (row, col) points to the other's (a Transform's .pull, or .push for the
    inverse direction). offset is added after mapping (chance-level control).
    Returns (binary, weighted, centroids in the other grid)."""
    pts, w, owner = _stack_pix(sess, rois)
    off = np.asarray(offset, float)
    if len(pts):
        pts = pull(pts) + off
    Mb, Mw = _to_sparse(pts, w, owner, len(rois), dims)
    cent = pull(sess.cent[rois]) + off if len(rois) else np.zeros((0, 2))
    return Mb, Mw, cent


def overlap(Ma_b, Ma_w, Mb_b, Mb_w):
    """IoU, Dice and cosine similarity of footprint weights, (n_a, n_b) dense."""
    inter = np.asarray((Ma_b.T @ Mb_b).todense())
    area_a = np.asarray(Ma_b.sum(axis=0)).ravel()
    area_b = np.asarray(Mb_b.sum(axis=0)).ravel()
    union = area_a[:, None] + area_b[None, :] - inter
    iou = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)
    tot = area_a[:, None] + area_b[None, :]
    dice = np.where(tot > 0, 2 * inter / np.maximum(tot, 1e-9), 0.0)
    dot = np.asarray((Ma_w.T @ Mb_w).todense())
    na = np.sqrt(np.asarray(Ma_w.multiply(Ma_w).sum(axis=0)).ravel())
    nb = np.sqrt(np.asarray(Mb_w.multiply(Mb_w).sum(axis=0)).ravel())
    cos = dot / np.maximum(na[:, None] * nb[None, :], 1e-12)
    return iou, dice, cos


def contour(sess, roi):
    """Outline of a thresholded footprint as (N, 2) (row, col) points in the
    session's own grid (longest closed line), or an empty array."""
    import contourpy
    r, c, _ = sess.pix[roi]
    if len(r) == 0:
        return np.zeros((0, 2))
    r0, c0 = r.min() - 1, c.min() - 1
    m = np.zeros((r.max() - r0 + 2, c.max() - c0 + 2))
    m[r - r0, c - c0] = 1.0
    lines = contourpy.contour_generator(z=m).lines(0.5)
    if not lines:
        return np.zeros((0, 2))
    xy = max(lines, key=len)                    # contourpy gives (x=col, y=row)
    return np.stack([xy[:, 1] + r0, xy[:, 0] + c0], axis=1)


def ref_centroids(sess, transform):
    """Session centroids in reference space (transform pulls ref -> session)."""
    if transform is None:
        return np.full((sess.K, 2), np.nan)
    return transform.push(sess.cent)
