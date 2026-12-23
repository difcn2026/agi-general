# -*- coding: utf-8 -*-
"""GI-77: partial-observation map agent for PutNext."""
from __future__ import annotations
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
for p in ((str(ROOT) + r"\gi69"), (str(ROOT) + r"\gi51"), (str(ROOT) + r"\gi38")):
    if p not in sys.path:
        sys.path.insert(0, p)
from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX  # noqa: E402
from map_agent import MapAgent, EMPTY, DOOR, passable  # noqa: E402
from putnext_planner import parse_putnext  # noqa: E402


class PutNextMapAgent(MapAgent):
    def __init__(self, mission):
        (self.xcolor, self.xtype), (self.ycolor, self.ytype) = parse_putnext(mission)
        self.op = "putnext"
        self.color = self.xcolor
        self.typ = self.xtype
        self.pos = (0, 0)
        self.map = {}
        self.dir = 0
        self.carrying = None
        self.clearing = None

    def _find_obj(self, color, typ):
        for p, v in self.map.items():
            if v[0] == OBJECT_TO_IDX[typ] and (color is None or v[1] == COLOR_TO_IDX[color]):
                return p
        return None

    def _carrying_x(self):
        return (self.carrying is not None
                and self.carrying[0] == OBJECT_TO_IDX[self.xtype]
                and (self.xcolor is None or self.carrying[1] == COLOR_TO_IDX[self.xcolor]))

    def act(self, obs):
        self._update_view(obs)
        x = self._find_obj(self.xcolor, self.xtype)
        y = self._find_obj(self.ycolor, self.ytype)
        if self.carrying is None:
            self.clearing = None
        if self._carrying_x():
            if x is not None:
                self.map[x] = (EMPTY, 0, 0)
            if y is not None:
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    c = (y[0] + dx, y[1] + dy)
                    if self.map.get(c) is not None and self.map[c][0] == EMPTY:
                        path = self._plan_front(c)
                        if path is not None:
                            return path[0] if path else 4
                    if c not in self.map:
                        path = self._plan_front(c)
                        if path is not None:
                            return path[0] if path else 4
        elif self.carrying is not None:
            # carrying a blocker: drop it at a known empty cell far from X
            if self.clearing and self.clearing.get("pos"):
                self.map[self.clearing["pos"]] = (EMPTY, 0, 0)
            if x is not None:
                candidates = [p for p, v in self.map.items()
                              if v[0] == EMPTY and abs(p[0] - x[0]) + abs(p[1] - x[1]) >= 2]
                for c in candidates:
                    path = self._plan_front(c)
                    if path is not None:
                        return path[0] if path else 4
        else:
            if x is not None:
                path = self._plan_front(x)
                if path is not None:
                    return path[0] if path else 3
                # X unreachable: try moving an adjacent movable blocker
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    b = (x[0] + dx, x[1] + dy)
                    bv = self.map.get(b)
                    if bv is None or bv[0] not in (OBJECT_TO_IDX["box"],
                                                  OBJECT_TO_IDX["ball"],
                                                  OBJECT_TO_IDX["key"]):
                        continue
                    bpath = self._plan_front(b)
                    if bpath is not None:
                        self.clearing = {"pos": b}
                        return bpath[0] if bpath else 3
        # explore
        path = self._plan_frontier()
        if path:
            return path[0]
        door_path = self._plan_face_door()
        if door_path:
            return door_path[0]
        return 2
