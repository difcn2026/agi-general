# -*- coding: utf-8 -*-
"""GI-180: POV sequence agent with mission parser (no env.instrs)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gi155" / "Minigrid-master"))
import minigrid  # noqa: E402
minigrid.register_minigrid_envs()
for p in (ROOT / "gi69", ROOT / "gi77", ROOT / "gi38", ROOT / "gi131", ROOT / "gi136",
          ROOT / "gi155", ROOT / "gi169"):
    sys.path.insert(0, str(p))
from run_balrog_pov import decode, load_wrapper, make_env, ACTIONS  # noqa: E402
from map_agent import MapAgent  # noqa: E402
from self_planner import DIRS, parse_task  # noqa: E402

OUT = ROOT / "gi180"


def parse_sequence(mission):
    m = mission.strip()
    if " after you " in m:
        goal, first = m.split(" after you ", 1)
        return [first.strip(), goal.strip()]
    if ", then " in m:
        first, second = m.split(", then ", 1)
        return [first.strip(), second.strip()]
    if " and go to " in m:
        first, second = m.split(" and go to ", 1)
        return [first.strip(), "go to " + second.strip()]
    return [m]


class SeqMissionMapAgent(MapAgent):
    def __init__(self, mission):
        self.tasks = [parse_task(c) for c in parse_sequence(mission)]
        self.idx = 0
        self.pending = False
        self.op, self.color, self.typ = self.tasks[0]
        self.pos = (0, 0); self.map = {}; self.dir = 0; self.carrying = None

    def _front(self):
        f = DIRS[self.dir]
        return (self.pos[0] + f[0], self.pos[1] + f[1])

    def act(self, obs):
        if self.pending:
            self.pending = False
            self.idx += 1
            if self.idx >= len(self.tasks):
                self._update_view(obs)
                return 2
            self.op, self.color, self.typ = self.tasks[self.idx]
        self._update_view(obs)
        t = self._target()
        a = MapAgent.act(self, obs)
        if t is not None and t == self._front() and a == self._goal_action():
            self.pending = True
        return a


def run(wrapper_cls, seed):
    env = make_env("pick_up_seq_go_to", seed)
    wrapper = wrapper_cls(env, num_dists=0)
    obs, info = wrapper.reset(seed=seed)
    mission = obs["mission"]
    agent = SeqMissionMapAgent(mission)
    r = 0.0
    for _ in range(1600):
        raw = decode(obs["image"])
        pseudo = {"image": raw, "direction": obs["direction"], "mission": mission}
        a = agent.act(pseudo)
        fo = agent._front_ok(pseudo)
        pd = int(obs["direction"])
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
    for seed in range(30):
        ok, mission = run(wrapper_cls, seed)
        rows.append({"seed": seed, "success": ok, "mission": mission})
    out = {"total": len(rows), "success": sum(r["success"] for r in rows), "results": rows}
    (OUT / "mission_seq_result.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("total", "success")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
