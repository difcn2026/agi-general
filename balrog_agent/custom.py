# -*- coding: utf-8 -*-
"""BALROG custom agent adapter for AGI General POV+learned-forward planner.

This is a non-LLM custom agent for the official BALROG evaluator:
it decodes the 112x112 POV observation to a 7x7 local cell grid,
then uses the project's map agent (with learned/pseudo front model)
and mission-parser sequence agent.
"""
from __future__ import annotations
import os

import sys
from collections import namedtuple
from pathlib import Path

ROOT = Path(os.environ.get("AGI_GENERAL_ROOT", "")).resolve()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "gi169"))
for p in (ROOT / "gi69", ROOT / "gi77", ROOT / "gi38", ROOT / "gi131",
          ROOT / "gi136", ROOT / "gi155", ROOT / "gi169", ROOT / "gi170",
          ROOT / "gi173", ROOT / "gi180", ROOT / "gi181", ROOT / "gi86"):
    sys.path.insert(0, str(p))

from run_balrog_pov import decode, ACTIONS  # noqa: E402
from gi181.pov_learned_mission import (  # noqa: E402
    FwdWild, FwdPutNext, FwdMissionSeq, front_ok,
)
from gi170.pov_putnext import PovPutNextAgent  # noqa: E402
from self_planner import DIRS  # noqa: E402
from minigrid.core.constants import OBJECT_TO_IDX, COLOR_TO_IDX  # noqa: E402

LLMResponse = namedtuple(
    "LLMResponse",
    ["model_id", "completion", "stop_reason", "input_tokens", "output_tokens", "reasoning"],
)


def _make(action):
    return LLMResponse(
        model_id="agi-general-pov",
        completion=ACTIONS[action],
        stop_reason="none",
        input_tokens=0,
        output_tokens=0,
        reasoning="pov-map-agent",
    )


class CustomAgent:
    """Custom BALROG agent that bypasses the LLM and uses the POV map agent."""

    def __init__(self, client_factory, prompt_builder):
        self.client = client_factory()
        self.prompt_builder = prompt_builder
        self.agent = None
        self.mission = None
        self.last_a = None
        self.last_front = False
        self.last_pd = 0

    def reset(self):
        self.agent = None
        self.mission = None
        self.last_a = None
        self.last_front = False
        self.last_pd = 0
        if self.prompt_builder is not None:
            self.prompt_builder.reset()

    def _new_agent(self, mission):
        m = mission.lower()
        if "put " in m and " put " in (" " + m) and " next to " in m:
            return FwdPutNext(mission), "putnext"
        if (" then " in m or " after you " in m) and ("pick up" in m or "go to" in m):
            return FwdMissionSeq(mission), "seq"
        return FwdWild(mission), "wild"

    def act(self, obs, prev_action=None):
        mission = obs.get("mission", "")
        if self.agent is None or self.mission != mission:
            self.agent, self.kind = self._new_agent(mission)
            self.mission = mission
            self.last_a = None
            self.last_front = False
            self.last_pd = int(obs.get("direction", 0))

        # Apply the previous step's position/direction update before decoding.
        if self.last_a is not None:
            if self.last_a in (0, 1):
                self.agent.dir = int(obs.get("direction", self.agent.dir))
            if self.last_a == 2 and self.last_front:
                f = DIRS[self.last_pd]
                self.agent.pos = (self.agent.pos[0] + f[0], self.agent.pos[1] + f[1])

        raw = decode(obs["image"])
        pseudo = {"image": raw, "direction": obs["direction"], "mission": mission}
        a = self.agent.act(pseudo)
        fo = self.agent._front_ok(pseudo)

        if self.kind == "putnext" and a == 3:
            f = DIRS[int(obs["direction"])]
            front = (self.agent.pos[0] + f[0], self.agent.pos[1] + f[1])
            x = self.agent._find_obj(self.agent.xcolor, self.agent.xtype)
            if x == front:
                col = (COLOR_TO_IDX[self.agent.xcolor] if self.agent.xcolor is not None
                       else self.agent.map.get(front, (0, 0, 0))[1])
                self.agent._known_carry = (OBJECT_TO_IDX[self.agent.xtype], col, 0)
            else:
                self.agent._known_carry = (OBJECT_TO_IDX["ball"], 0, 0)
        elif self.kind == "putnext" and a == 4:
            self.agent._known_carry = None

        self.last_a = a
        self.last_front = fo
        self.last_pd = int(obs.get("direction", 0))
        return _make(a)
