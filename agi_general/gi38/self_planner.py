# -*- coding: utf-8 -*-
"""GI-38 self-produced BabyAI GoTo planner (no BabyAIBot oracle).

State: (x, y, dir, open_mask). Actions: left/right/forward/toggle.
Goal: agent front cell == target object cell (GoTo verifier semantics).
"""
from __future__ import annotations

import re
from collections import deque

DIRS = [(1, 0), (0, 1), (-1, 0), (0, -1)]
LEFT = 0
RIGHT = 1
FORWARD = 2
TOGGLE = 5


def parse_task(mission):
    m = mission.strip()
    for op, pat in (
        ("goto", r"go to (?:the|a|an) (\w+) (\w+)"),
        ("pickup", r"pick up (?:the|a|an) (\w+) (\w+)"),
        ("open", r"open (?:the|a|an) (\w+) door"),
    ):
        mm = re.match(pat, m)
        if mm:
            if op == "open":
                return op, mm.group(1), "door"
            return op, mm.group(1), mm.group(2)
    raise ValueError(f"unsupported mission: {mission!r}")


def parse_mission(mission):
    op, color, typ = parse_task(mission)
    if op != "goto":
        raise ValueError(f"not a GoTo mission: {mission!r}")
    return color, typ


def read_world(env):
    u = env.unwrapped
    grid = {}
    for y in range(u.height):
        for x in range(u.width):
            o = u.grid.get(x, y)
            grid[(x, y)] = o
    ax, ay = map(int, u.agent_pos)
    ad = int(u.agent_dir)
    return grid, (ax, ay, ad)


def plan(env):
    u = env.unwrapped
    grid, (ax, ay, ad) = read_world(env)
    op, color, typ = parse_task(u.mission)
    targets = [(x, y) for (x, y), o in grid.items()
               if o is not None and o.type == typ and getattr(o, "color", None) == color]
    if not targets:
        raise ValueError(f"target not found: {color} {typ}")
    final_action = None
    if op == "pickup":
        final_action = 3
    elif op == "open":
        final_action = 5
    doors = {p: i for i, (p, o) in enumerate(grid.items())
             if o is not None and o.type == "door"}
    open_mask = 0
    for p, i in doors.items():
        if grid[p].is_open:
            open_mask |= (1 << i)

    def blocked(x, y, om):
        if not (0 <= x < u.width and 0 <= y < u.height):
            return True
        o = grid[(x, y)]
        if o is None:
            return False
        if o.type == "door":
            return not bool(om & (1 << doors[(x, y)]))
        if o.type in ("key", "ball", "box", "goal"):
            return True
        return o.type == "wall"

    start = (ax, ay, ad, open_mask)
    q = deque([(start, [])])
    seen = {start}
    while q:
        (x, y, d, om), path = q.popleft()
        fx, fy = DIRS[d]
        if (x + fx, y + fy) in targets:
            return path if final_action is None else path + [final_action]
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
                o = grid[(nx, ny)]
                if not o.is_open and not getattr(o, "is_locked", False):
                    ns = (x, y, d, om | (1 << doors[(nx, ny)]))
                elif o.is_open:
                    ns = (x, y, d, om & ~(1 << doors[(nx, ny)]))
                else:
                    continue
            if ns not in seen:
                seen.add(ns)
                np = path + [a]
                q.append((ns, np))
    return None
