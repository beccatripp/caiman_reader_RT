"""Mapping points and images between any two sessions through the pairwise
stage-1 registrations (pairs/<A>__<B>.npz pull A points into B), chained over
intermediate sessions when the two were not registered directly.

The single-reference registration is not used: it fails for sessions far in
time from the reference (RB06: about half the sessions)."""
import heapq

import numpy as np
from scipy import ndimage

FAIL_COST = 10.0      # a failed registration step costs as much as 10 passing ones


class Aligner:
    def __init__(self, registration):
        self.reg = registration
        self.adj = {}
        for r in registration.pair_rows():
            a, b, ok = r["pid_a"], r["pid_b"], bool(r["pass"])
            w = 1.0 if ok else FAIL_COST
            self.adj.setdefault(a, []).append((b, w, ok))
            self.adj.setdefault(b, []).append((a, w, ok))
        self._paths = {}

    def path(self, src, dst):
        """Cheapest chain of registered pairs src -> dst: list of pids (src first),
        or None when the two are not connected."""
        if src == dst:
            return [src]
        key = (src, dst)
        if key in self._paths:
            return self._paths[key]
        dist, prev = {src: 0.0}, {}
        heap = [(0.0, src)]
        while heap:
            d, u = heapq.heappop(heap)
            if u == dst:
                break
            if d > dist.get(u, np.inf):
                continue
            for v, w, _ in self.adj.get(u, []):
                nd = d + w
                if nd < dist.get(v, np.inf):
                    dist[v], prev[v] = nd, u
                    heapq.heappush(heap, (nd, v))
        if dst not in dist:
            self._paths[key] = None
            return None
        p = [dst]
        while p[-1] != src:
            p.append(prev[p[-1]])
        self._paths[key] = p[::-1]
        return self._paths[key]

    def describe(self, src, dst):
        """(n steps, n failed steps, readable path)."""
        p = self.path(src, dst)
        if p is None:
            return None, None, "not registered"
        fails = 0
        for x, y in zip(p[:-1], p[1:]):
            ok = next((o for v, _, o in self.adj[x] if v == y), False)
            fails += not ok
        names = [q.split("_")[0][3:8] for q in p]
        return len(p) - 1, fails, " > ".join(names)

    def _step(self, x, y):
        t = self.reg.pair(x, y)
        if t is not None:
            return t.pull
        t = self.reg.pair(y, x)
        if t is not None:
            return t.push
        raise KeyError(f"no registration between {x} and {y}")

    def mapper(self, src, dst):
        """Function taking (N, 2) (row, col) points in src to dst."""
        p = self.path(src, dst)
        if p is None:
            return None
        steps = [self._step(x, y) for x, y in zip(p[:-1], p[1:])]

        def f(pts):
            q = np.atleast_2d(np.asarray(pts, float))
            for s in steps:
                q = s(q)
            return q
        return f

    def warp_into(self, img, src_pid, frame_pid):
        """Image of session src_pid resampled into frame_pid's pixel grid."""
        if src_pid == frame_pid:
            return np.asarray(img, float)
        g = self.mapper(frame_pid, src_pid)     # frame points -> where to sample src
        if g is None:
            return None
        H, W = img.shape
        rr, cc = np.mgrid[:H, :W]
        q = g(np.stack([rr.ravel(), cc.ravel()], axis=1))
        out = ndimage.map_coordinates(np.asarray(img, float), [q[:, 0], q[:, 1]], order=1, mode="constant",
                                      cval=np.nan)
        return out.reshape(H, W)
