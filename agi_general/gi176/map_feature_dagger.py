# -*- coding: utf-8 -*-
"""GI-176: behavior cloning / DAgger with local map features on GoTo."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import gymnasium as gym
import minigrid  # noqa: F401
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gi92")); sys.path.insert(0, str(ROOT / "gi69")); sys.path.insert(0, str(ROOT / "gi38"))
import belief_bc  # noqa: E402
from belief_bc import ENVS, CLASS_ACTIONS, ACTION_CLASS, train  # noqa: E402
from map_agent import MapAgent  # noqa: E402
from self_planner import DIRS  # noqa: E402
from minigrid.core.constants import OBJECT_TO_IDX  # noqa: E402

OUT = ROOT / "gi176"


def map_vec(agent):
    arr = np.zeros((7, 7, 7), dtype=np.float32)
    wall = OBJECT_TO_IDX["wall"]; door = OBJECT_TO_IDX["door"]
    key = OBJECT_TO_IDX["key"]; ball = OBJECT_TO_IDX["ball"]; box = OBJECT_TO_IDX["box"]
    t = agent._target()
    for dx in range(-3, 4):
        for dy in range(-3, 4):
            p = (agent.pos[0] + dx, agent.pos[1] + dy)
            v = agent.map.get(p)
            if v is None:
                continue
            ty, co, st = v
            cx, cy = dx + 3, dy + 3
            arr[cx, cy, 0] = 1.0 if ty == wall else 0.0
            arr[cx, cy, 1] = 1.0 if ty == door and st == 0 else 0.0
            arr[cx, cy, 2] = 1.0 if ty == door and st == 1 else 0.0
            arr[cx, cy, 3] = 1.0 if ty == door and st == 2 else 0.0
            arr[cx, cy, 4] = 1.0 if ty in (key, ball, box) else 0.0
            arr[cx, cy, 5] = 1.0 if t is not None and p == t else 0.0
            arr[cx, cy, 6] = 1.0 if ty not in (0, wall) else 0.0
    return arr.reshape(-1)


def feat2(agent, obs):
    base = belief_bc.feat(agent, obs)
    return np.concatenate([base, map_vec(agent)])


def collect():
    X, Y = [], []
    for env_id in ENVS:
        for seed in range(0, 150):
            env = gym.make(env_id, render_mode="rgb_array")
            try:
                obs, _ = env.reset(seed=seed)
                agent = MapAgent(obs["mission"])
                for _ in range(300):
                    f = feat2(agent, obs)
                    a = agent.act(obs)
                    if a not in ACTION_CLASS:
                        break
                    X.append(f); Y.append(ACTION_CLASS[a])
                    front_ok = agent._front_ok(obs); pd = int(obs["direction"])
                    obs, r, term, trunc, info = env.step(a)
                    if a == 2 and front_ok:
                        fp = DIRS[pd]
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


def rollout(model, env_id, seed, collect_labels):
    env = gym.make(env_id, render_mode="rgb_array")
    obs, _ = env.reset(seed=seed)
    agent = MapAgent(obs["mission"])
    extra = []
    r = 0.0
    for _ in range(300):
        f = feat2(agent, obs)
        if collect_labels:
            ea = agent.act(obs)
            if ea in ACTION_CLASS:
                extra.append((f, ACTION_CLASS[ea]))
        with torch.no_grad():
            cls = int(model(torch.tensor(f[None, :])).argmax(1).item())
        a = CLASS_ACTIONS[cls]
        front_ok = agent._front_ok(obs); pd = int(obs["direction"])
        obs, r, term, trunc, info = env.step(a)
        if a == 2 and front_ok:
            fp = DIRS[pd]
            agent.pos = (agent.pos[0] + fp[0], agent.pos[1] + fp[1])
        if a in (0, 1):
            agent.dir = int(obs["direction"])
        if term or trunc:
            break
    env.close()
    return r > 0, extra


def evaluate(model):
    rows = []
    for env_id in ENVS:
        ok = 0
        for seed in range(100, 130):
            s, _ = rollout(model, env_id, seed, False)
            ok += s
        rows.append({"env_id": env_id, "success": ok})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    X, Y = collect()
    print("samples", len(X), flush=True)
    model, acc = train(X, Y)
    history = [{"stage": 0, "samples": len(X), "action_acc": acc}]
    for it in range(1, 3):
        extra_X, extra_Y = [], []
        for env_id in ENVS:
            for seed in range(0, 100):
                _, ex = rollout(model, env_id, seed, True)
                for f, y in ex:
                    extra_X.append(f); extra_Y.append(y)
        X = np.concatenate([X, np.stack(extra_X)]); Y = np.concatenate([Y, np.array(extra_Y)])
        model, acc = train(X, Y)
        history.append({"stage": it, "samples": len(X), "action_acc": acc})
    rows = evaluate(model)
    out = {"total": 150, "success": sum(r["success"] for r in rows),
           "envs": rows, "history": history}
    (OUT / "map_feature_dagger_result.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
