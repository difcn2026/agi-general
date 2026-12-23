# -*- coding: utf-8 -*-
"""GI-51: self planner for BabyAI PutNext (pick X, place next to Y)."""
from __future__ import annotations
from pathlib import Path

import re
import sys

ROOT = Path(__file__).resolve().parents[1]
for p in ((str(ROOT) + r"\gi38"), (str(ROOT) + r"\gi50")):
    if p not in sys.path:
        sys.path.insert(0, p)
from unlock_planner import _bfs_front  # noqa: E402
from self_planner import DIRS  # noqa: E402

DROP = 4


def parse_putnext(mission):
    m = re.match(
        r"put (?:the|a|an) (\w+)(?: (\w+))? next to (?:the|a|an) (\w+)(?: (\w+))?",
        mission.strip())
    if not m:
        raise ValueError(f"unsupported putnext mission: {mission!r}")
    a, b, c, d = m.groups()
    def pair(c1, c2):
        if c2 is None:
            return (None, c1)
        return (c1, c2)
    return pair(a, b), pair(c, d)


def _find(env, color, typ):
    u = env.unwrapped
    out = []
    for y in range(u.height):
        for x in range(u.width):
            o = u.grid.get(x, y)
            if o is not None and o.type == typ and (color is None or getattr(o, "color", None) == color):
                out.append((x, y))
    return out


def plan_putnext(env):
    u = env.unwrapped
    (xc, xt), (yc, yt) = parse_putnext(u.mission)
    xs = _find(env, xc, xt)
    ys = _find(env, yc, yt)
    if not xs or not ys:
        raise ValueError("putnext objects not found")
    X, Y = xs[0], ys[0]
    prefix = []
    path1 = _bfs_front(env, X, blocked_locked=True)
    if path1 is None:
        # X may be cornered by movable objects; move one blocker away.
        for dx, dy in DIRS:
            bx, by = X[0] + dx, X[1] + dy
            if not (0 <= bx < u.width and 0 <= by < u.height):
                continue
            o = u.grid.get(bx, by)
            if o is None or o.type not in ("key", "ball", "box"):
                continue
            pb = _bfs_front(env, (bx, by), blocked_locked=True)
            if pb is None:
                continue
            seqb = list(pb) + [3]
            for a in seqb:
                obs, r, term, trunc, info = env.step(a)
                if term or trunc:
                    break
            free = []
            for fy in range(u.height):
                for fx in range(u.width):
                    if u.grid.get(fx, fy) is not None:
                        continue
                    if (fx, fy) in (X, Y):
                        continue
                    if max(abs(fx - X[0]), abs(fy - X[1])) <= 1:
                        continue
                    pf = _bfs_front(env, (fx, fy), blocked_locked=True)
                    if pf is not None:
                        free.append(((fx, fy), pf))
            if not free:
                return None
            (_, _), pf = min(free, key=lambda z: len(z[1]))
            seqd = list(pf) + [4]
            for a in seqd:
                obs, r, term, trunc, info = env.step(a)
                if term or trunc:
                    break
            prefix = seqb + seqd
            path1 = _bfs_front(env, X, blocked_locked=True)
            if path1 is not None:
                break
    if path1 is None:
        return None
    seq = list(prefix) + list(path1) + [3]
    # prefix actions were already executed during blocker clearing;
    # only path1+pickup remain to simulate.
    for a in list(path1) + [3]:
        obs, r, term, trunc, info = env.step(a)
        if term or trunc:
            break
    # possible placement cells adjacent to Y, with an agent stand cell behind
    placements = []
    for dx, dy in DIRS:
        px, py = Y[0] + dx, Y[1] + dy
        if not (0 <= px < u.width and 0 <= py < u.height):
            continue
        if u.grid.get(px, py) is not None:
            continue
        placements.append((px, py))
    best = None
    for px, py in placements:
        path2 = _bfs_front(env, (px, py), blocked_locked=True)
        if path2 is None:
            continue
        # _bfs_front ends facing the placement cell, which is what drop needs.
        if best is None or len(path2) < len(best):
            best = path2
    if best is None:
        return None
    return seq + list(best) + [DROP]
