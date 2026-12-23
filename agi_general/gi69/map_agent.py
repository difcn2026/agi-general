# -*- coding: utf-8 -*-
"""GI-69: partial-observation map agent (no truth-state) for BabyAI GoTo."""
from __future__ import annotations
from pathlib import Path

import sys
from collections import deque

import numpy as np
from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX

ROOT = Path(__file__).resolve().parents[1]
if (str(ROOT) + r"\gi38") not in sys.path:
    sys.path.insert(0, (str(ROOT) + r"\gi38"))
from self_planner import DIRS, parse_task  # noqa: E402

EMPTY = OBJECT_TO_IDX["empty"]
UNSEEN = OBJECT_TO_IDX["unseen"]
DOOR = OBJECT_TO_IDX["door"]
WALL = OBJECT_TO_IDX["wall"]
LEFT, RIGHT, FORWARD = 0, 1, 2


def passable(v):
    if v is None:
        return False
    t, c, s = v
    if t == EMPTY:
        return True
    if t == DOOR and s == 0:
        return True
    return False


class MapAgent:
    def __init__(self, mission):
        self.op, self.color, self.typ = parse_task(mission)
        self.pos = (0, 0)
        self.map = {}
        self.dir = 0
        self.carrying = None

    def _update_view(self, obs):
        img = obs["image"]
        d = int(obs["direction"])
        self.dir = d
        f = DIRS[d]
        r = DIRS[(d + 1) % 4]
        for i in range(7):
            for j in range(7):
                ty, co, st = [int(x) for x in img[i, j]]
                if ty == UNSEEN:
                    continue
                dx = f[0] * (6 - j) + r[0] * (i - 3)
                dy = f[1] * (6 - j) + r[1] * (i - 3)
                if dx == 0 and dy == 0:
                    # agent's own cell may show a carried object; do not
                    # write it into the map as a permanent object
                    continue
                p = (self.pos[0] + dx, self.pos[1] + dy)
                self.map[p] = (ty, co, st)
        # agent's carried object is rendered in its own view cell
        ty, co, st = [int(x) for x in img[3, 6]]
        self.carrying = None if ty in (UNSEEN, EMPTY) else (ty, co, st)

    def _has_key(self):
        return (self.carrying is not None and self.carrying[0] == OBJECT_TO_IDX["key"]
                and self.carrying[1] == COLOR_TO_IDX[self.color])

    def _find_key(self):
        for p, v in self.map.items():
            if v[0] == OBJECT_TO_IDX["key"] and v[1] == COLOR_TO_IDX[self.color]:
                return p
        return None

    def _target(self):
        for p, v in self.map.items():
            if v[0] == OBJECT_TO_IDX[self.typ] and v[1] == COLOR_TO_IDX[self.color]:
                return p
        return None

    def _goal_action(self):
        if self.op == "pickup":
            return 3
        if self.op == "open":
            return 5
        return 2

    def _plan_front(self, goal):
        # BFS over known map, goal: facing goal cell
        start = (self.pos[0], self.pos[1], self.dir)
        q = deque([(start, [])]); seen = {start}
        while q:
            (x, y, d), path = q.popleft()
            fx, fy = DIRS[d]
            if (x + fx, y + fy) == goal:
                return path
            for a in (LEFT, RIGHT, FORWARD):
                if a == LEFT:
                    ns = (x, y, (d - 1) % 4)
                elif a == RIGHT:
                    ns = (x, y, (d + 1) % 4)
                else:
                    nx, ny = x + fx, y + fy
                    if not passable(self.map.get((nx, ny))):
                        continue
                    ns = (nx, ny, d)
                if ns not in seen:
                    seen.add(ns); q.append((ns, path + [a]))
        return None

    def _plan_frontier(self):
        # BFS over known passable; goal: stand on frontier cell facing unknown
        start = (self.pos[0], self.pos[1], self.dir)
        q = deque([(start, [])]); seen = {start}
        while q:
            (x, y, d), path = q.popleft()
            fx, fy = DIRS[d]
            nxt = (x + fx, y + fy)
            if nxt not in self.map or self.map.get(nxt) is None:
                return path + [FORWARD]
            front = self.map.get(nxt)
            if front is not None and front[0] == DOOR and front[2] != 0:
                # unlocked closed door: open it to continue exploration
                if front[2] == 1:
                    return path + [5]
            if passable(front):
                ns = (x + fx, y + fy, d)
                if ns not in seen:
                    seen.add(ns); q.append((ns, path + [FORWARD]))
            for a in (LEFT, RIGHT):
                nd = (d - 1) % 4 if a == LEFT else (d + 1) % 4
                ns = (x, y, nd)
                if ns not in seen:
                    seen.add(ns); q.append((ns, path + [a]))
        return None

    def _plan_face_door(self, closed_only=True):
        # BFS over known passable map; goal: stand facing a known closed door
        start = (self.pos[0], self.pos[1], self.dir)
        q = deque([(start, [])]); seen = {start}
        while q:
            (x, y, d), path = q.popleft()
            fx, fy = DIRS[d]
            front = self.map.get((x + fx, y + fy))
            if front is not None and front[0] == DOOR and front[2] != 0:
                return path + [5]
            for a in (LEFT, RIGHT, FORWARD):
                if a == LEFT:
                    ns = (x, y, (d - 1) % 4)
                elif a == RIGHT:
                    ns = (x, y, (d + 1) % 4)
                else:
                    nx, ny = x + fx, y + fy
                    if not passable(self.map.get((nx, ny))):
                        continue
                    ns = (nx, ny, d)
                if ns not in seen:
                    seen.add(ns); q.append((ns, path + [a]))
        return None

    def _front_ok(self, obs):
        img = obs["image"]
        ty, co, st = [int(x) for x in img[3, 5]]
        if ty == UNSEEN:
            return True
        return ty == EMPTY or (ty == DOOR and st == 0)

    def act(self, obs):
        self._update_view(obs)
        target = self._target()
        need_key = False
        if self.op == "open" and target is not None:
            door = self.map.get(target)
            locked = door is not None and door[2] == 2
            if locked and not self._has_key():
                need_key = True
                key = self._find_key()
                if key is not None:
                    path = self._plan_front(key)
                    if path is not None:
                        return path[0] if path else 3
        if target is not None and not need_key:
            path = self._plan_front(target)
            if path is not None:
                return path[0] if path else self._goal_action()
        path = self._plan_frontier()
        if path:
            return path[0]
        door_path = self._plan_face_door()
        if door_path:
            return door_path[0]
        return FORWARD
