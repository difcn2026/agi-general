# -*- coding: utf-8 -*-
"""GI-181: POV wrapper + learned forward + mission-parsed sequence, no env.instrs."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gi155" / "Minigrid-master"))
import minigrid  # noqa: E402
minigrid.register_minigrid_envs()
for p in (ROOT / "gi69", ROOT / "gi77", ROOT / "gi38", ROOT / "gi131", ROOT / "gi136",
          ROOT / "gi155", ROOT / "gi169", ROOT / "gi170", ROOT / "gi173", ROOT / "gi180", ROOT / "gi86"):
    sys.path.insert(0, str(p))
from run_balrog_pov import decode, load_wrapper, make_env, ACTIONS  # noqa: E402
from run_balrog_babyai import WildMapAgent  # noqa: E402
from pov_putnext import PovPutNextAgent  # noqa: E402
from pov_seq_mission import SeqMissionMapAgent  # noqa: E402
from self_planner import DIRS  # noqa: E402
from learned_forward_agent import _feat  # noqa: E402

MODEL = pickle.load(open(ROOT / "gi87" / "forward_model_all.pkl", "rb"))
OUT = ROOT / "gi181"
TASKS = ["goto", "pickup", "open", "putnext", "pick_up_seq_go_to"]


def front_ok(obs):
    return bool(MODEL.predict([_feat(obs)])[0] == 1)


class FwdWild(WildMapAgent):
    def _front_ok(self, obs):
        return front_ok(obs)


class FwdPutNext(PovPutNextAgent):
    def _front_ok(self, obs):
        return front_ok(obs)


class FwdMissionSeq(SeqMissionMapAgent):
    def _front_ok(self, obs):
        return front_ok(obs)


def run(wrapper_cls, task, seed):
    env = make_env(task, seed)
    wrapper = wrapper_cls(env, num_dists=0)
    obs, info = wrapper.reset(seed=seed)
    mission = obs["mission"]
    if task == "putnext":
        agent = FwdPutNext(mission)
    elif task == "pick_up_seq_go_to":
        agent = FwdMissionSeq(mission)
    else:
        agent = FwdWild(mission)
    r = 0.0
    for _ in range(1600):
        raw = decode(obs["image"])
        pseudo = {"image": raw, "direction": obs["direction"], "mission": mission}
        a = agent.act(pseudo)
        fo = agent._front_ok(pseudo)
        pd = int(obs["direction"])
        if task == "putnext" and a == 3:
            f = DIRS[pd]; front = (agent.pos[0] + f[0], agent.pos[1] + f[1])
            x = agent._find_obj(agent.xcolor, agent.xtype)
            from minigrid.core.constants import OBJECT_TO_IDX, COLOR_TO_IDX
            if x == front:
                col = COLOR_TO_IDX[agent.xcolor] if agent.xcolor is not None else agent.map.get(front, (0, 0, 0))[1]
                agent._known_carry = (OBJECT_TO_IDX[agent.xtype], col, 0)
            else:
                agent._known_carry = (OBJECT_TO_IDX["ball"], 0, 0)
        elif task == "putnext" and a == 4:
            agent._known_carry = None
        obs, r, term, trunc, info = wrapper.step(ACTIONS[a])
        if a == 2 and fo:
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
    for task in TASKS:
        for seed in range(100):
            ok, mission = run(wrapper_cls, task, seed)
            rows.append({"task": task, "seed": seed, "success": ok, "mission": mission})
    out = {"total": len(rows), "success": sum(r["success"] for r in rows),
           "by_task": {t: {"total": sum(1 for r in rows if r["task"] == t),
                            "success": sum(1 for r in rows if r["task"] == t and r["success"])}
                       for t in TASKS},
           "results": rows,
           "protocol": "POV wrapper + learned forward + mission-parsed sequence; no env.instrs; not official evaluator"}
    (OUT / "pov_mission_learned_result.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("total", "success", "by_task")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
