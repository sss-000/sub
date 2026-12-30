"""People in, railway out:  python entry.py city.json network.json

The network is a free-form graph (nodes anywhere, straight track between them). Simulated annealing
shortens it while three adaptive prices keep it above a target for people near the track, directness
between the population peaks, and protection against single breaks.
"""
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
from numba import njit

COVER, DETOUR, CUT = 0.745, 1.400, 0.030      # targets the network must meet
STEPS = 1_500_000
NMAX, DMAX, HALF, R = 700, 10, 30.0, 0.999
T0, T1 = 0.7, 0.015

# st (float state): 0 length, 1 people covered
# op log rows: kind, a, b, x, y   kind 0 = edge added, 1 = edge removed, 2 = node moved from (x, y), 3 = node born


@njit(nogil=True, fastmath=True)
def cover_edge(X, a, b, sign, cells, bstart, bitem, cnt, st):
    ax, ay, bx, by = X[a, 0], X[a, 1], X[b, 0], X[b, 1]
    dx, dy = bx - ax, by - ay
    q = dx * dx + dy * dy
    y0 = max(0, int(math.floor(min(ay, by) - R + 31)))
    y1 = min(61, int(math.floor(max(ay, by) + R + 31)))
    for r in range(y0, y1 + 1):
        # part of the segment that can reach this row of 1 km buckets
        lo, hi = r - 31 - R, r - 30 + R
        t0, t1 = 0.0, 1.0
        if abs(dy) > 1e-9:
            u, v = (lo - ay) / dy, (hi - ay) / dy
            if u > v:
                u, v = v, u
            t0, t1 = max(0.0, u), min(1.0, v)
            if t0 > t1:
                continue
        xa, xb = ax + t0 * dx, ax + t1 * dx
        x0 = max(0, int(math.floor(min(xa, xb) - R + 31)))
        x1 = min(61, int(math.floor(max(xa, xb) + R + 31)))
        for i in range(bstart[r * 62 + x0], bstart[r * 62 + x1 + 1]):
            c = bitem[i]
            px, py = cells[c, 0] - ax, cells[c, 1] - ay
            t = (px * dx + py * dy) / q if q > 1e-12 else 0.0
            t = 0.0 if t < 0 else (1.0 if t > 1 else t)
            ex, ey = px - t * dx, py - t * dy
            if ex * ex + ey * ey <= R * R:
                if sign > 0:
                    if cnt[c] == 0:
                        st[1] += cells[c, 2]
                    cnt[c] += 1
                else:
                    cnt[c] -= 1
                    if cnt[c] == 0:
                        st[1] -= cells[c, 2]
    st[0] += sign * math.sqrt(q)


@njit(nogil=True)
def has(adj, deg, a, b):
    for k in range(deg[a]):
        if adj[a, k] == b:
            return True
    return False


@njit(nogil=True)
def link(X, adj, deg, a, b, cells, bstart, bitem, cnt, st):
    adj[a, deg[a]] = b
    deg[a] += 1
    adj[b, deg[b]] = a
    deg[b] += 1
    cover_edge(X, a, b, 1, cells, bstart, bitem, cnt, st)


@njit(nogil=True)
def unlink(X, adj, deg, a, b, cells, bstart, bitem, cnt, st):
    for u, v in ((a, b), (b, a)):
        for k in range(deg[u]):
            if adj[u, k] == v:
                deg[u] -= 1
                adj[u, k] = adj[u, deg[u]]
                break
    cover_edge(X, a, b, -1, cells, bstart, bitem, cnt, st)


@njit(nogil=True)
def structure(X, adj, deg, alive, np_, disc, low, par, below, it, stack, order):
    """Cut-off km, or -1 if some peak isn't reached. disc[i] < 0 marks unreached nodes."""
    disc[:] = -1
    n, top = 0, 0
    stack[0] = 0
    disc[0] = low[0] = 0
    par[0] = -1
    it[0] = 0
    below[0] = 1
    n = 1
    seen = 1
    cut = 0.0
    while top >= 0:
        u = stack[top]
        if it[u] < deg[u]:
            v = adj[u, it[u]]
            it[u] += 1
            if disc[v] < 0:
                disc[v] = low[v] = n
                n += 1
                par[v] = u
                it[v] = 0
                below[v] = 1 if v < np_ else 0
                seen += below[v]
                top += 1
                stack[top] = v
            elif v != par[u] and disc[v] < low[u]:
                low[u] = disc[v]
        else:
            top -= 1
            p = par[u]
            if p >= 0:
                if low[u] < low[p]:
                    low[p] = low[u]
                if low[u] > disc[p] and 0 < below[u] < np_:
                    cut += math.hypot(X[u, 0] - X[p, 0], X[u, 1] - X[p, 1])
                below[p] += below[u]
    return cut if seen == np_ else -1.0


@njit(nogil=True, fastmath=True)
def detour(X, adj, deg, n, np_, inv, W, wsum, dist, heap, hkey, pos, ptr, nbr, nkm):
    """Mean network km / straight km over the peak pairs (weighted by W)."""
    # chains of plain bends count as 1 link, dead ends without a peak are left out
    m = 0
    for i in range(n):
        ptr[i] = m
        if deg[i] == 0 or (i >= np_ and deg[i] < 3):
            continue
        for k in range(deg[i]):
            p, j = i, adj[i, k]
            d = math.hypot(X[i, 0] - X[j, 0], X[i, 1] - X[j, 1])
            while j >= np_ and deg[j] == 2:
                q = adj[j, 0] if adj[j, 0] != p else adj[j, 1]
                p, j = j, q
                d += math.hypot(X[p, 0] - X[j, 0], X[p, 1] - X[j, 1])
            if j == i or (j >= np_ and deg[j] == 1):
                continue
            nbr[m] = j
            nkm[m] = d
            m += 1
    ptr[n] = m
    tot = 0.0
    for s in range(np_ - 1):
        for i in range(n):
            dist[i] = 1e18
            pos[i] = -1
        dist[s] = 0.0
        heap[0] = s
        hkey[0] = 0.0
        pos[s] = 0
        size = 1
        left = np_ - 1 - s
        while size > 0 and left > 0:
            u, d = heap[0], hkey[0]
            pos[u] = -2
            size -= 1
            if size > 0:
                x, kx = heap[size], hkey[size]
                i = 0
                while True:
                    c = 2 * i + 1
                    if c >= size:
                        break
                    if c + 1 < size and hkey[c + 1] < hkey[c]:
                        c += 1
                    if hkey[c] >= kx:
                        break
                    heap[i], hkey[i] = heap[c], hkey[c]
                    pos[heap[i]] = i
                    i = c
                heap[i], hkey[i] = x, kx
                pos[x] = i
            if s < u < np_:
                left -= 1
                tot += d * inv[s, u] * W[s, u]
            for k in range(ptr[u], ptr[u + 1]):
                v = nbr[k]
                nd = d + nkm[k]
                if nd < dist[v] and pos[v] != -2:
                    dist[v] = nd
                    i = pos[v]
                    if i < 0:
                        i = size
                        size += 1
                    while i > 0:
                        p = (i - 1) >> 1
                        if hkey[p] <= nd:
                            break
                        heap[i], hkey[i] = heap[p], hkey[p]
                        pos[heap[i]] = i
                        i = p
                    heap[i], hkey[i] = v, nd
                    pos[v] = i
    return tot / wsum


@njit(nogil=True)
def anneal(seed, steps, cells, bstart, bitem, np_, X, alive, E0, n0, inv, W, tc, td, tk, t0, t1):
    np.random.seed(seed)
    N = len(X)
    adj = np.zeros((N, DMAX + 2), np.int64)
    deg = np.zeros(N, np.int64)
    cnt = np.zeros(len(cells), np.int64)
    st = np.zeros(2)
    pop = cells[:, 2].sum()
    wsum = 0.0
    for i in range(np_):
        for j in range(i + 1, np_):
            wsum += W[i, j]
    for k in range(len(E0)):
        if not has(adj, deg, E0[k, 0], E0[k, 1]) and deg[E0[k, 0]] < DMAX and deg[E0[k, 1]] < DMAX:
            link(X, adj, deg, E0[k, 0], E0[k, 1], cells, bstart, bitem, cnt, st)
    n = n0                                    # nodes in use are among 0..n-1
    disc, low, par, below, it, stack, order = [np.zeros(N, np.int64) for _ in range(7)]
    dist, hkey = np.zeros(N), np.zeros(N * 2)
    heap, pos, ptr = np.zeros(N * 2, np.int64), np.zeros(N, np.int64), np.zeros(N + 1, np.int64)
    nbr, nkm = np.zeros(N * (DMAX + 2), np.int64), np.zeros(N * (DMAX + 2))
    log = np.zeros((400, 5))
    cumpop = np.cumsum(cells[:, 2])

    cut = structure(X, adj, deg, alive, np_, disc, low, par, below, it, stack, order)
    det = detour(X, adj, deg, n, np_, inv, W, wsum, dist, heap, hkey, pos, ptr, nbr, nkm)
    lc, ld, lk = 900.0, 200.0, 200.0          # km of track a whole unit of each shortfall is worth
    e_cov = max(0.0, tc - st[1] / pop)
    e_det = max(0.0, det - td)
    e_cut = max(0.0, cut / st[0] - tk)
    E = st[0] + lc * e_cov + ld * e_det + lk * e_cut
    best, bn = 1e18, 0
    bX, badj, bdeg = X.copy(), adj.copy(), deg.copy()
    acc, nt = 0, 0
    trace = np.zeros((130, 10))
    every = max(500, steps // 120)
    for step in range(steps):
        f = step / steps
        T = t0 * (t1 / t0) ** f
        if step % every == 0:
            # prices rise while a target is missed and fall while it is met
            g = 1.04 if f < 0.9 else 1.08
            lc = min(6e3, lc * g) if st[1] / pop < tc else max(300.0, lc / 1.03)
            ld = min(2e3, ld * g) if det > td else max(20.0, ld / 1.03)
            lk = min(4e3, lk * g) if cut / st[0] > tk else max(50.0, lk / 1.03)
            if nt < len(trace):
                trace[nt, 0], trace[nt, 1], trace[nt, 2], trace[nt, 3], trace[nt, 4] = f, T, st[0], st[1] / pop, det
                trace[nt, 5], trace[nt, 6], trace[nt, 7], trace[nt, 8], trace[nt, 9] = cut / st[0], lc, ld, lk, n
                nt += 1
            e_cov = max(0.0, tc - st[1] / pop)
            e_det = max(0.0, det - td)
            e_cut = max(0.0, cut / st[0] - tk)
            E = st[0] + lc * e_cov + ld * e_det + lk * e_cut
        nl = 0
        s0, s1 = st[0], st[1]
        u = np.random.random()
        ok, topo = False, True
        sig = 0.08 + 0.5 * (1 - f) * np.random.random()

        if u < 0.34:                          # move a node
            a = np.random.randint(np_, n) if n > np_ else 0
            if a >= np_ and deg[a] > 0:
                nx_, ny_ = X[a, 0] + sig * np.random.normal(), X[a, 1] + sig * np.random.normal()
                if abs(nx_) < HALF and abs(ny_) < HALF:
                    for k in range(deg[a]):
                        cover_edge(X, a, adj[a, k], -1, cells, bstart, bitem, cnt, st)
                    log[0, 0], log[0, 1], log[0, 3], log[0, 4] = 2, a, X[a, 0], X[a, 1]
                    nl = 1
                    X[a, 0], X[a, 1] = nx_, ny_
                    for k in range(deg[a]):
                        cover_edge(X, a, adj[a, k], 1, cells, bstart, bitem, cnt, st)
                    ok = True
        elif u < 0.42:                        # bend an edge at a new node
            a = np.random.randint(0, n)
            if deg[a] > 0:
                b = adj[a, np.random.randint(0, deg[a])]
                c = -1
                for i in range(np_, N):
                    if deg[i] == 0:
                        c = i
                        break
                if c >= 0:
                    t = 0.25 + 0.5 * np.random.random()
                    x = X[a, 0] + t * (X[b, 0] - X[a, 0]) + 2 * sig * np.random.normal()
                    y = X[a, 1] + t * (X[b, 1] - X[a, 1]) + 2 * sig * np.random.normal()
                    if abs(x) < HALF and abs(y) < HALF:
                        X[c, 0], X[c, 1] = x, y
                        n = max(n, c + 1)
                        unlink(X, adj, deg, a, b, cells, bstart, bitem, cnt, st)
                        link(X, adj, deg, a, c, cells, bstart, bitem, cnt, st)
                        link(X, adj, deg, c, b, cells, bstart, bitem, cnt, st)
                        log[0, 0], log[0, 1], log[0, 2] = 1, a, b
                        log[1, 0], log[1, 1], log[1, 2] = 0, a, c
                        log[2, 0], log[2, 1], log[2, 2] = 0, c, b
                        nl = 3
                        ok = True
        elif u < 0.50:                        # drop a bend, or a dead end
            a = np.random.randint(np_, n) if n > np_ else 0
            if a >= np_ and deg[a] == 2:
                b, c = adj[a, 0], adj[a, 1]
                if not has(adj, deg, b, c):
                    unlink(X, adj, deg, a, b, cells, bstart, bitem, cnt, st)
                    unlink(X, adj, deg, a, c, cells, bstart, bitem, cnt, st)
                    link(X, adj, deg, b, c, cells, bstart, bitem, cnt, st)
                    log[0, 0], log[0, 1], log[0, 2] = 1, a, b
                    log[1, 0], log[1, 1], log[1, 2] = 1, a, c
                    log[2, 0], log[2, 1], log[2, 2] = 0, b, c
                    nl = 3
                    ok = True
            elif a >= np_ and deg[a] == 1:
                b = adj[a, 0]
                unlink(X, adj, deg, a, b, cells, bstart, bitem, cnt, st)
                log[0, 0], log[0, 1], log[0, 2] = 1, a, b
                nl = 1
                ok, topo = True, False
        elif u < 0.58:                        # remove an edge
            a = np.random.randint(0, n)
            if deg[a] > 0:
                b = adj[a, np.random.randint(0, deg[a])]
                unlink(X, adj, deg, a, b, cells, bstart, bitem, cnt, st)
                log[0, 0], log[0, 1], log[0, 2] = 1, a, b
                nl = 1
                ok = True
        elif u < 0.66:                        # join 2 nearby nodes
            a = np.random.randint(0, n)
            if 0 < deg[a] < DMAX:
                lim, b, seen = 1.0 + 5.0 * np.random.random(), -1, 0
                for i in range(n):
                    if i != a and 0 < deg[i] < DMAX and abs(X[i, 0] - X[a, 0]) < lim and abs(X[i, 1] - X[a, 1]) < lim:
                        seen += 1
                        if np.random.random() * seen < 1:
                            b = i
                if b >= 0 and not has(adj, deg, a, b):
                    link(X, adj, deg, a, b, cells, bstart, bitem, cnt, st)
                    log[0, 0], log[0, 1], log[0, 2] = 0, a, b
                    nl = 1
                    ok = True
        elif u < 0.76:                        # reach out to people nobody serves yet
            c = np.searchsorted(cumpop, np.random.random() * pop)
            c = min(c, len(cells) - 1)
            if cnt[c] == 0:
                x, y = cells[c, 0] + 0.5 * np.random.normal(), cells[c, 1] + 0.5 * np.random.normal()
                b, bd = -1, 5.0
                for i in range(n):
                    if 0 < deg[i] < DMAX:
                        d = math.hypot(X[i, 0] - x, X[i, 1] - y) * (1 + 0.5 * np.random.random())
                        if d < bd:
                            b, bd = i, d
                c = -1
                for i in range(np_, N):
                    if deg[i] == 0:
                        c = i
                        break
                if b >= 0 and c >= 0 and abs(x) < HALF and abs(y) < HALF:
                    X[c, 0], X[c, 1] = x, y
                    n = max(n, c + 1)
                    link(X, adj, deg, b, c, cells, bstart, bitem, cnt, st)
                    log[0, 0], log[0, 1], log[0, 2] = 0, b, c
                    nl = 1
                    ok, topo = True, False
                    if np.random.random() < 0.5:        # and carry on to a neighbour of b: a small loop
                        k = adj[b, np.random.randint(0, deg[b])]
                        if k != c and deg[k] < DMAX:
                            link(X, adj, deg, c, k, cells, bstart, bitem, cnt, st)
                            log[1, 0], log[1, 1], log[1, 2] = 0, c, k
                            nl = 2
                            topo = True
                            if np.random.random() < 0.7:
                                unlink(X, adj, deg, b, k, cells, bstart, bitem, cnt, st)
                                log[2, 0], log[2, 1], log[2, 2] = 1, b, k
                                nl = 3
        elif u < 0.88:                        # hang one end of an edge on another node
            a = np.random.randint(0, n)
            if deg[a] > 0:
                b = adj[a, np.random.randint(0, deg[a])]
                c = -1
                if np.random.random() < 0.6 and deg[b] > 1:
                    c = adj[b, np.random.randint(0, deg[b])]
                else:
                    seen = 0
                    for i in range(n):
                        if i != a and i != b and 0 < deg[i] and abs(X[i, 0] - X[b, 0]) < 3 and abs(X[i, 1] - X[b, 1]) < 3:
                            seen += 1
                            if np.random.random() * seen < 1:
                                c = i
                if c >= 0 and c != a and deg[c] < DMAX and not has(adj, deg, a, c):
                    unlink(X, adj, deg, a, b, cells, bstart, bitem, cnt, st)
                    link(X, adj, deg, a, c, cells, bstart, bitem, cnt, st)
                    log[0, 0], log[0, 1], log[0, 2] = 1, a, b
                    log[1, 0], log[1, 1], log[1, 2] = 0, a, c
                    nl = 2
                    ok = True
        elif u < 0.95:                        # route an edge through a node close to it
            a = np.random.randint(0, n)
            if deg[a] > 0:
                b = adj[a, np.random.randint(0, deg[a])]
                L = math.hypot(X[a, 0] - X[b, 0], X[a, 1] - X[b, 1])
                c, seen = -1, 0
                for i in range(n):
                    if i != a and i != b and 0 < deg[i] < DMAX - 1:
                        ex = math.hypot(X[i, 0] - X[a, 0], X[i, 1] - X[a, 1]) + math.hypot(X[i, 0] - X[b, 0], X[i, 1] - X[b, 1]) - L
                        if ex < 1.5:
                            seen += 1
                            if np.random.random() * seen < 1:
                                c = i
                if c >= 0:
                    unlink(X, adj, deg, a, b, cells, bstart, bitem, cnt, st)
                    log[0, 0], log[0, 1], log[0, 2] = 1, a, b
                    nl = 1
                    for q in (a, b):
                        if not has(adj, deg, q, c):
                            link(X, adj, deg, q, c, cells, bstart, bitem, cnt, st)
                            log[nl, 0], log[nl, 1], log[nl, 2] = 0, q, c
                            nl += 1
                    ok = True
        else:                                 # melt a node into a neighbour
            a = np.random.randint(np_, n) if n > np_ else 0
            if a >= np_ and deg[a] > 2:
                b = adj[a, np.random.randint(0, deg[a])]
                if deg[a] + deg[b] < DMAX:
                    while deg[a] > 0:
                        c = adj[a, 0]
                        unlink(X, adj, deg, a, c, cells, bstart, bitem, cnt, st)
                        log[nl, 0], log[nl, 1], log[nl, 2] = 1, a, c
                        nl += 1
                        if c != b and not has(adj, deg, b, c):
                            link(X, adj, deg, b, c, cells, bstart, bitem, cnt, st)
                            log[nl, 0], log[nl, 1], log[nl, 2] = 0, b, c
                            nl += 1
                    ok = True
        if not ok:
            continue

        room = E - T * math.log(np.random.random() + 1e-300)
        take = False
        nc, ndet = cut, det
        base = st[0] + lc * max(0.0, tc - st[1] / pop)
        if base <= room:
            nc = structure(X, adj, deg, alive, np_, disc, low, par, below, it, stack, order)
            if nc >= 0:
                if topo:                      # track cut loose from every peak goes too
                    for i in range(np_, n):
                        if deg[i] > 0 and disc[i] < 0:
                            while deg[i] > 0 and nl < 390:
                                c = adj[i, 0]
                                unlink(X, adj, deg, i, c, cells, bstart, bitem, cnt, st)
                                log[nl, 0], log[nl, 1], log[nl, 2] = 1, i, c
                                nl += 1
                base = st[0] + lc * max(0.0, tc - st[1] / pop) + lk * max(0.0, nc / st[0] - tk)
                if base <= room:
                    if topo:
                        ndet = detour(X, adj, deg, n, np_, inv, W, wsum, dist, heap, hkey, pos, ptr, nbr, nkm)
                    base += ld * max(0.0, ndet - td)
                    take = base <= room
        if take:
            E, cut, det = base, nc, ndet
            acc += 1
            if f > 0.5 and st[0] < best and st[1] / pop >= tc and det <= td and cut / st[0] <= tk:
                best, bn = st[0], n
                bX[:n], badj[:n], bdeg[:n] = X[:n], adj[:n], deg[:n]
        else:
            for k in range(nl - 1, -1, -1):
                a, b = int(log[k, 1]), int(log[k, 2])
                if log[k, 0] == 0:
                    unlink(X, adj, deg, a, b, cells, bstart, bitem, cnt, st)
                elif log[k, 0] == 1:
                    link(X, adj, deg, a, b, cells, bstart, bitem, cnt, st)
                else:
                    for q in range(deg[a]):
                        cover_edge(X, a, adj[a, q], -1, cells, bstart, bitem, cnt, st)
                    X[a, 0], X[a, 1] = log[k, 3], log[k, 4]
                    for q in range(deg[a]):
                        cover_edge(X, a, adj[a, q], 1, cells, bstart, bitem, cnt, st)
            st[0], st[1] = s0, s1
    if best > 1e17:
        bn = n
        bX[:n], badj[:n], bdeg[:n] = X[:n], adj[:n], deg[:n]
    return best, bn, bX, badj, bdeg, np.array([st[0], st[1] / pop, det, cut / st[0], lc, ld, lk, acc / steps]), trace[:nt]


def prepare(city):
    P = np.array(city["peaks"], float)
    C = np.array(city["people"], float)
    r = np.clip(np.floor(C[:, 1] + 31), 0, 61).astype(int)
    c = np.clip(np.floor(C[:, 0] + 31), 0, 61).astype(int)
    key = r * 62 + c
    order = np.argsort(key, kind="stable")
    start = np.searchsorted(key[order], np.arange(62 * 62 + 1))
    return P, C, start.astype(np.int64), order.astype(np.int64)


def solve(job):
    city, seed, steps, tc, td, tk = job
    P, C, start, item = prepare(city)
    n = len(P)
    X = np.zeros((NMAX, 2))
    X[:n] = P
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    # start: the relative neighbourhood graph of the peaks (connected, with loops)
    E = [(i, j) for i in range(n) for j in range(i + 1, n)
         if not np.any(np.maximum(D[i], D[j])[(np.arange(n) != i) & (np.arange(n) != j)] < D[i, j])]
    inv = 1 / np.maximum(D, 1e-9)
    W = np.ones((n, n))
    alive = np.zeros(NMAX, np.int64)
    out = anneal(seed, steps, C, start, item, n, X, alive, np.array(E, np.int64), n, inv, W, tc, td, tk, T0, T1)
    best, bn, bX, badj, bdeg, info, trace = out

    links = sorted({(min(i, int(j)), max(i, int(j))) for i in range(bn) for j in badj[i, :bdeg[i]]})
    used = sorted({i for l in links for i in l} | set(range(n)))
    new = {u: k for k, u in enumerate(used)}
    net = {"nodes": [[float(q) for q in bX[u]] for u in used], "links": [[new[a], new[b]] for a, b in links],
           "peaks": list(range(n))}
    return best, info.tolist(), net


def main():
    city = json.load(open(sys.argv[1]))
    goal = (COVER, DETOUR, CUT)
    solve((city, 0, 1, *goal))                      # compile once, then both threads run free
    t = time.time()
    solve((city, 0, 40_000, *goal))
    rate = 40_000 / (time.time() - t)
    # the step count is fixed; only a machine too slow to finish inside the limit gets fewer steps
    steps = STEPS if STEPS / rate < 450 else int(450 * rate)
    with ThreadPoolExecutor(2) as pool:
        res = list(pool.map(solve, [(city, seed, steps, *goal) for seed in (1, 2)]))

    def rank(r):
        best, info, _ = r
        if best < 1e17:
            return best
        length, cover, det, cut = info[:4]          # no fully valid state was met: take the nearest miss
        return 1e4 + length + 3e4 * (max(0, COVER - cover) + max(0, det - DETOUR) + max(0, cut - CUT))

    res.sort(key=rank)
    json.dump(res[0][2], open(sys.argv[2], "w"))


if __name__ == "__main__":
    main()
