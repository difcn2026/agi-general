# -*- coding: utf-8 -*-
"""GI-50: self planner for BabyAI Unlock (locked door + matching key)."""
from __future__ import annotations
from pathlib import Path

import re
import sys
from collections import deque

ROOT = Path(__file__).resolve().parents[1]
if (str(ROOT) + r"\gi38") not in sys.path:
    sys.path.insert(0, (str(ROOT) + r"\gi38"))
from self_planner import DIRS, LEFT, RIGHT, FORWARD, TOGGLE  # noqa: E402


def parse_unlock(mission):
    m = re.match(r"open (?:the|a|an) (\w+) door", mission.strip())
    if not m:
        raise ValueError(f"unsupported unlock mission: {mission!r}")
    return m.group(1)


def _bfs_front(env, target, blocked_locked=True):
    u = env.unwrapped
    grid = {}
    doors = {}
    for y in range(u.height):
        for x in range(u.width):
            o = u.grid.get(x, y)
            grid[(x, y)] = o
            if o is not None and o.type == "door":
                doors[(x, y)] = o
    ax, ay = map(int, u.agent_pos); ad = int(u.agent_dir)
    open_mask = 0
    for i, (p, o) in enumerate(doors.items()):
        if o.is_open:
            open_mask |= 1 << i
    door_idx = {p: i for i, p in enumerate(doors)}

    def blocked(x, y, om):
        o = grid.get((x, y))
        if o is None:
            return False
        if o.type == "door":
            if blocked_locked and getattr(o, "is_locked", False):
                return True
            return not bool(om & (1 << door_idx[(x, y)]))
        return o.type in ("wall", "key", "ball", "box", "goal")

    start = (ax, ay, ad, open_mask)
    q = deque([(start, [])]); seen = {start}
    while q:
        (x, y, d, om), path = q.popleft()
        fx, fy = DIRS[d]
        if (x + fx, y + fy) == target:
            return path
        for a in (LEFT, RIGHT, FORWARD, TOGGLE):
            if a == LEFT:
                ns = (x, y, (d - 1) % 4, om)
            elif a == RIGHT:
                ns = (x, y, (d + 1) % 4, om)
            elif a == FORWARD:
                nx, ny = x + fx, y + fy
                if blocked(nx, ny, om):
                    continue
                ns = (nx, ny, d, om)
            else:
                nx, ny = x + fx, y + fy
                if (nx, ny) not in doors:
                    continue
                o = doors[(nx, ny)]
                if getattr(o, "is_locked", False):
                    continue
                bit = 1 << door_idx[(nx, ny)]
                ns = (x, y, d, om ^ bit)
            if ns not in seen:
                seen.add(ns); q.append((ns, path + [a]))
    return None


def plan_unlock(env):
    u = env.unwrapped
    color = parse_unlock(u.mission)
    doors = [(x, y) for y in range(u.height) for x in range(u.width)
             if u.grid.get(x, y) is not None and u.grid.get(x, y).type == "door"
             and u.grid.get(x, y).color == color]
    keys = [(x, y) for y in range(u.height) for x in range(u.width)
            if u.grid.get(x, y) is not None and u.grid.get(x, y).type == "key"
            and u.grid.get(x, y).color == color]
    if not doors or not keys:
        raise ValueError("unlock target/key not found")
    # prefer a locked door
    target_door = next((p for p in doors if u.grid.get(*p).is_locked), doors[0])
    key = keys[0]
    path1 = _bfs_front(env, key, blocked_locked=True)
    if path1 is None:
        return None
    seq = list(path1) + [3]  # pickup
    # simulate to update agent/carrying for phase 2
    for a in seq:
        obs, r, term, trunc, info = env.step(a)
        if term or trunc:
            break
    path2 = _bfs_front(env, target_door, blocked_locked=True)
    if path2 is None:
        return None
    return seq + list(path2) + [5]  # unlock via toggle
