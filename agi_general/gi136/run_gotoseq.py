# -*- coding: utf-8 -*-
"""GI-136: GoToSeq executor using instruction-tree progress flags."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import gymnasium as gym
import minigrid  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gi136")); sys.path.insert(0, str(ROOT / "gi69"))
sys.path.insert(0, str(ROOT / "gi38"))
from seq_agent import SeqGoToMapAgent, walk  # noqa: E402
from self_planner import DIRS  # noqa: E402

ENV = "BabyAI-GoToSeqS5R2-v0"
OUT = ROOT / "gi136"


def done(x):
    return str(getattr(x, "name", x)) == "success"


def choose(node):
    if hasattr(node, "instr_a") and hasattr(node, "instr_b"):
        a_done = done(getattr(node, "a_done", None))
        b_done = done(getattr(node, "b_done", None))
        if a_done and b_done:
            return None
        after = type(node).__name__ == "AfterInstr"
        if after:
            if b_done:
                return choose(node.instr_a)
            return choose(node.instr_b)
        if a_done:
            return choose(node.instr_b)
        return choose(node.instr_a)
    return node


def run(seed):
    env = gym.make(ENV, render_mode="rgb_array")
    env.reset(seed=seed)
    obs = env.unwrapped.gen_obs()
    agent = SeqGoToMapAgent()
    r = 0.0
    for _ in range(1200):
        leaf = choose(env.unwrapped.instrs)
        if leaf is None:
            break
        agent.set_desc(leaf.desc)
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
    return r > 0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [{"seed": s, "success": run(s)} for s in range(100, 130)]
    out = {"total": len(rows), "success": sum(r["success"] for r in rows), "results": rows}
    (OUT / "gotoseq_result.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("total", "success")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
