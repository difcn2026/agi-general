# -*- coding: utf-8 -*-
"""GI-170: POV putnext with carrying carried from action history."""
from __future__ import annotations

import importlib.util
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import gymnasium as gym
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gi155" / "Minigrid-master"))
import minigrid  # noqa: E402
minigrid.register_minigrid_envs()
for p in (ROOT / "gi69", ROOT / "gi77", ROOT / "gi38", ROOT / "gi131", ROOT / "gi136", ROOT / "gi155", ROOT / "gi169"):
    sys.path.insert(0, str(p))
from putnext_map_agent import PutNextMapAgent  # noqa: E402
from run_balrog_pov import decode, load_wrapper, make_env, ACTIONS  # noqa: E402
from self_planner import DIRS  # noqa: E402
from minigrid.core.constants import OBJECT_TO_IDX, COLOR_TO_IDX  # noqa: E402

OUT = ROOT / "gi170"


class PovPutNextAgent(PutNextMapAgent):
    def __init__(self, mission):
        super().__init__(mission)
        self._known_carry = None

    def _update_view(self, obs):
        super()._update_view(obs)
        if self._known_carry is not None:
            self.carrying = self._known_carry


def run(wrapper_cls, seed):
    env = make_env("putnext", seed)
    wrapper = wrapper_cls(env, num_dists=0)
    obs, info = wrapper.reset(seed=seed)
    mission = obs["mission"]
    agent = PovPutNextAgent(mission)
    r = 0.0
    for _ in range(800):
        raw = decode(obs["image"])
        pseudo = {"image": raw, "direction": obs["direction"], "mission": mission}
        a = agent.act(pseudo)
        front_ok = agent._front_ok(pseudo)
        pd = int(obs["direction"])
        # preserve carrying across POV own-cell decoding
        if a == 3:
            f = DIRS[pd]; front = (agent.pos[0] + f[0], agent.pos[1] + f[1])
            x = agent._find_obj(agent.xcolor, agent.xtype)
            if x == front:
                col = COLOR_TO_IDX[agent.xcolor] if agent.xcolor is not None else agent.map.get(front, (0, 0, 0))[1]
                agent._known_carry = (OBJECT_TO_IDX[agent.xtype], col, 0)
            else:
                agent._known_carry = (OBJECT_TO_IDX["ball"], 0, 0)
        elif a == 4:
            agent._known_carry = None
        obs, r, term, trunc, info = wrapper.step(ACTIONS[a])
        if a == 2 and front_ok:
            f = DIRS[pd]
            agent.pos = (agent.pos[0] + f[0], agent.pos[1] + f[1])
        if a in (0, 1):
            agent.dir = int(obs["direction"])
        if term or trunc:
            break
    wrapper.close()
    return r > 0, mission


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    wrapper_cls = load_wrapper()
    rows = []
    for seed in range(10):
        ok, mission = run(wrapper_cls, seed)
        rows.append({"seed": seed, "success": ok, "mission": mission})
    out = {"total": len(rows), "success": sum(r["success"] for r in rows), "results": rows}
    (OUT / "pov_putnext_result.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("total", "success")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
