# -*- coding: utf-8 -*-
"""GI-101: belief policy with an explicit frontier feature for Pickup/Open."""
from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path

import gymnasium as gym
import minigrid  # noqa: F401
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gi92")); sys.path.insert(0, str(ROOT / "gi93"))
sys.path.insert(0, str(ROOT / "gi69")); sys.path.insert(0, str(ROOT / "gi38"))
import belief_bc  # noqa: E402
from belief_bc import CLASS_ACTIONS, ACTION_CLASS, feat, Policy, train  # noqa: E402
from map_agent import passable  # noqa: E402

ENVS = ["BabyAI-Pickup-v0", "BabyAI-Open-v0"]
OUT = ROOT / "gi101"


def frontier_vec(agent):
    start = agent.pos
    q = deque([start]); seen = {start}
    while q:
        x, y = q.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            p = (x + dx, y + dy)
            if p not in agent.map or agent.map.get(p) is None:
                return [(p[0] - agent.pos[0]) / 10.0,
                        (p[1] - agent.pos[1]) / 10.0, 1.0]
            if p not in seen and passable(agent.map.get(p)):
                seen.add(p); q.append(p)
    return [0.0, 0.0, 0.0]


def feat2(agent, obs):
    f = feat(agent, obs)
    fr = np.array(frontier_vec(agent), dtype=np.float32)
    carry = np.array([1.0 if agent.carrying is not None else 0.0], dtype=np.float32)
    return np.concatenate([f, fr, carry])


def collect():
    X, Y = [], []
    for env_id in ENVS:
        for seed in range(0, 150):
            env = gym.make(env_id, render_mode="rgb_array")
            try:
                obs, info = env.reset(seed=seed)
                agent = belief_bc.MapAgent(obs["mission"])
                for _ in range(300):
                    f = feat2(agent, obs); a = agent.act(obs)
                    if a not in ACTION_CLASS:
                        break
                    X.append(f); Y.append(ACTION_CLASS[a])
                    front_ok = agent._front_ok(obs); pd = int(obs["direction"])
                    obs, r, term, trunc, info = env.step(a)
                    if a == 2 and front_ok:
                        fp = belief_bc.DIRS[pd]
                        agent.pos = (agent.pos[0] + fp[0], agent.pos[1] + fp[1])
                    if a in (0, 1):
                        agent.dir = int(obs["direction"])
                    if term or trunc:
                        break
            except Exception:
                pass
            finally:
                env.close()
    return np.stack(X), np.array(Y, dtype=np.int64)


def rollout(model, env_id, seed):
    env = gym.make(env_id, render_mode="rgb_array")
    obs, info = env.reset(seed=seed)
    agent = belief_bc.MapAgent(obs["mission"])
    r = 0.0
    for _ in range(300):
        f = feat2(agent, obs)
        with torch.no_grad():
            cls = int(model(torch.tensor(f[None, :])).argmax(1).item())
        a = CLASS_ACTIONS[cls]
        front_ok = agent._front_ok(obs); pd = int(obs["direction"])
        obs, r, term, trunc, info = env.step(a)
        if a == 2 and front_ok:
            fp = belief_bc.DIRS[pd]
            agent.pos = (agent.pos[0] + fp[0], agent.pos[1] + fp[1])
        if a in (0, 1):
            agent.dir = int(obs["direction"])
        if term or trunc:
            break
    env.close()
    return r > 0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    X, Y = collect(); model, acc = train(X, Y)
    rows = []
    for env_id in ENVS:
        ok = sum(1 for seed in range(100, 130) if rollout(model, env_id, seed))
        rows.append({"env_id": env_id, "success": ok})
    out = {"total": 60, "success": sum(r["success"] for r in rows),
           "envs": rows, "action_acc": acc, "feature_dim": int(X.shape[1])}
    (OUT / "pickup_open_frontier_result.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
