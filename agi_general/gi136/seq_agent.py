# -*- coding: utf-8 -*-
"""GI-136: sequence GoTo parser using BabyAI instruction leaves."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gi69")); sys.path.insert(0, str(ROOT / "gi38"))
from map_agent import MapAgent  # noqa: E402
from self_planner import DIRS  # noqa: E402
from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX  # noqa: E402


class SeqGoToMapAgent(MapAgent):
    def __init__(self):
        super().__init__("go to the red ball")

    def set_desc(self, desc):
        s = str(desc).replace(" None", "").strip().lower()
        self.op = "goto"
        self.color = None
        for c in COLOR_TO_IDX:
            if c in s:
                self.color = c
        self.typ = "ball"
        for t in ("ball", "box", "key", "door"):
            if t in s:
                self.typ = t

    def _target(self):
        cands = []
        for p, v in self.map.items():
            if v[0] != OBJECT_TO_IDX[self.typ]:
                continue
            if self.color is not None and v[1] != COLOR_TO_IDX[self.color]:
                continue
            cands.append(p)
        if not cands:
            return None
        return min(cands, key=lambda p: abs(p[0] - self.pos[0]) + abs(p[1] - self.pos[1]))


def walk(node):
    if hasattr(node, "instr_a") and hasattr(node, "instr_b"):
        yield from walk(node.instr_a)
        yield from walk(node.instr_b)
    else:
        yield node
