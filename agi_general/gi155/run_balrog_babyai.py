# -*- coding: utf-8 -*-
"""GI-155: evaluate local MapAgent on BALROG BabyAI official task kinds."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import gymnasium as gym

ROOT = Path(__file__).resolve().parents[1]
# Prefer the BALROG MiniGrid fork (BabyAI-MixedTrainLocal-v0).
sys.path.insert(0, str(ROOT / "gi155" / "Minigrid-master"))
import minigrid as fork_minigrid  # noqa: E402
fork_minigrid.register_minigrid_envs()
for p in (ROOT / "gi69", ROOT / "gi77", ROOT / "gi38", ROOT / "gi131", ROOT / "gi136"):
    sys.path.insert(0, str(p))
from map_agent import MapAgent  # noqa: E402
from putnext_map_agent import PutNextMapAgent  # noqa: E402
from seq_agent import SeqGoToMapAgent  # noqa: E402
from run_gotoseq import choose  # noqa: E402
from self_planner import DIRS  # noqa: E402
from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX  # noqa: E402

TASKS = ["goto", "pickup", "open", "putnext", "pick_up_seq_go_to"]
OUT = ROOT / "gi155"


class WildMapAgent(MapAgent):
    def __init__(self, mission):
        m = mission.lower()
        self.op = "goto"
        if "open" in m:
            self.op = "open"
        elif "pick up" in m or "pickup" in m:
            self.op = "pickup"
        self.color = None
        for c in COLOR_TO_IDX:
            if c in m:
                self.color = c
        self.typ = "door" if "door" in m else "ball"
        for t in ("ball", "box", "key", "door"):
            if t in m:
                self.typ = t
        self.pos = (0, 0); self.map = {}; self.dir = 0; self.carrying = None

    def _target(self):
        for p, v in self.map.items():
            if v[0] != OBJECT_TO_IDX[self.typ]:
                continue
            if self.color is not None and v[1] != COLOR_TO_IDX[self.color]:
                continue
            return p
        return None

    def _has_key(self):
        return (self.carrying is not None
                and self.carrying[0] == OBJECT_TO_IDX["key"]
                and (self.color is None or self.carrying[1] == COLOR_TO_IDX[self.color]))

    def _find_key(self):
        for p, v in self.map.items():
            if v[0] == OBJECT_TO_IDX["key"] and (self.color is None or v[1] == COLOR_TO_IDX[self.color]):
                return p
        return None


class SeqMixedMapAgent(SeqGoToMapAgent):
    def set_leaf(self, leaf):
        super().set_desc(leaf.desc)
        name = type(leaf).__name__
        if "Pickup" in name:
            self.op = "pickup"
        elif "Open" in name:
            self.op = "open"
        else:
            self.op = "goto"


def make_env(task, seed):
    for _ in range(200):
        env = gym.make("BabyAI-MixedTrainLocal-v0", num_dists=0)
        env.reset(seed=seed)
        kinds = [str(k).replace(" ", "_") for k in getattr(env.unwrapped, "action_kinds", [])]
        if kinds and kinds[0] == task:
            return env
        env.close()
    raise RuntimeError("could not sample task " + task)


def run(task, seed):
    env = make_env(task, seed)
    obs = env.unwrapped.gen_obs()
    mission = obs["mission"]
    if task == "putnext":
        agent = PutNextMapAgent(mission); seq = False
    elif task == "pick_up_seq_go_to":
        agent = SeqMixedMapAgent(); seq = True
    else:
        agent = WildMapAgent(mission); seq = False
    r = 0.0
    for _ in range(800):
        if seq:
            leaf = choose(env.unwrapped.instrs)
            if leaf is None:
                break
            agent.set_leaf(leaf)
        a = agent.act(obs); front_ok = agent._front_ok(obs); pd = int(obs["direction"])
        obs, r, term, trunc, info = env.step(a)
        if a == 2 and front_ok:
            f = DIRS[pd]
            agent.pos = (agent.pos[0] + f[0], agent.pos[1] + f[1])
        if a in (0, 1):
            agent.dir = int(obs["direction"])
        if term or trunc:
            break
    env.close()
    return r > 0, mission


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in TASKS:
        for seed in range(10):
            ok, mission = run(task, seed)
            rows.append({"task": task, "seed": seed, "success": ok, "mission": mission})
    out = {"total": len(rows), "success": sum(r["success"] for r in rows),
           "by_task": {t: {"total": sum(1 for r in rows if r["task"] == t),
                            "success": sum(1 for r in rows if r["task"] == t and r["success"])}
                       for t in TASKS},
           "results": rows,
           "protocol": "BALROG babyai_tasks kinds x 10 local episodes; internal raw local-obs MapAgent; not BALROG leaderboard"}
    (OUT / "balrog_babyai_result.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("total", "success", "by_task")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
