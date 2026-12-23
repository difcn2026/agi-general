# -*- coding: utf-8 -*-
"""GI-307: egocentric (agent-frame) map + target features for clean GoTo.

Motivation from GI-306: clean policy first divergences are dominated by
left/right/forward confusion, suggesting the absolute map/direction coupling
is the bottleneck. This experiment rotates the local map and target relative
vector into the agent frame; the held-out split stays identical to GI-304.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import gymnasium as gym
import minigrid  # noqa: F401
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "gi304", ROOT / "gi176", ROOT / "gi92", ROOT / "gi69", ROOT / "gi38"):
    sys.path.insert(0, str(p))
import belief_bc  # noqa: E402
from belief_bc import ACTION_CLASS, CLASS_ACTIONS, train  # noqa: E402
import map_feature_dagger as MFD  # noqa: E402
from self_planner import DIRS  # noqa: E402
from minigrid.core.constants import OBJECT_TO_IDX  # noqa: E402

OUT = ROOT / "gi307"
OUT.mkdir(parents=True, exist_ok=True)


def ego_map(agent, f, r, target):
    arr = np.zeros((7, 7, 7), dtype=np.float32)
    wall = OBJECT_TO_IDX["wall"]; door = OBJECT_TO_IDX["door"]
    key = OBJECT_TO_IDX["key"]; ball = OBJECT_TO_IDX["ball"]; box = OBJECT_TO_IDX["box"]
    for p, v in agent.map.items():
        dx = p[0] - agent.pos[0]
        dy = p[1] - agent.pos[1]
        fw = dx * f[0] + dy * f[1]
        rt = dx * r[0] + dy * r[1]
        if abs(fw) > 3 or abs(rt) > 3:
            continue
        ty, co, st = v
        cx, cy = rt + 3, fw + 3
        arr[cy, cx, 0] = 1.0 if ty == wall else 0.0
        arr[cy, cx, 1] = 1.0 if ty == door and st == 0 else 0.0
        arr[cy, cx, 2] = 1.0 if ty == door and st == 1 else 0.0
        arr[cy, cx, 3] = 1.0 if ty == door and st == 2 else 0.0
        arr[cy, cx, 4] = 1.0 if ty in (key, ball, box) else 0.0
        arr[cy, cx, 5] = 1.0 if target is not None and p == target else 0.0
        arr[cy, cx, 6] = 1.0 if ty not in (0, wall) else 0.0
    return arr.reshape(-1)


def feat_ego(agent, obs):
    agent._update_view(obs)
    d = int(obs["direction"])
    f = DIRS[d]
    r = DIRS[(d + 1) % 4]
    t = agent._target()
    if t is None:
        rel = [0.0, 0.0, 0.0]
    else:
        dx = t[0] - agent.pos[0]; dy = t[1] - agent.pos[1]
        rel = [(dx * f[0] + dy * f[1]) / 10.0, (dx * r[0] + dy * r[1]) / 10.0, 1.0]
    return np.concatenate([
        belief_bc.img_vec(obs["image"]),
        belief_bc.mission_vec(obs["mission"]),
        np.array(rel, dtype=np.float32),
        ego_map(agent, f, r, t),
    ])


def collect(train_max=100):
    X, Y = [], []
    for env_id in MFD.ENVS:
        for seed in range(0, train_max):
            env = gym.make(env_id, render_mode="rgb_array")
            try:
                obs, _ = env.reset(seed=seed)
                agent = MFD.MapAgent(obs["mission"])
                for _ in range(300):
                    f = feat_ego(agent, obs)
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
    agent = MFD.MapAgent(obs["mission"])
    extra = []
    ok = False
    for _ in range(300):
        f = feat_ego(agent, obs)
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
            ok = r > 0
            break
    env.close()
    return ok, extra


def evaluate(model, eval_start=150):
    rows = []
    for env_id in MFD.ENVS:
        ok = 0
        for seed in range(eval_start, eval_start + 30):
            s, _ = rollout(model, env_id, seed, False)
            ok += int(s)
        rows.append({"env_id": env_id, "success": ok})
    return rows


def main():
    X, Y = collect(150)
    print(f"train_seeds=0-149 train_samples={len(X)}", flush=True)
    model, acc = train(X, Y)
    history = [{"stage": 0, "samples": len(X), "action_acc": acc}]
    for it in range(1, 3):
        ex_X, ex_Y = [], []
        for env_id in MFD.ENVS:
            for seed in range(0, 100):
                _, ex = rollout(model, env_id, seed, True)
                for f, y in ex:
                    ex_X.append(f); ex_Y.append(y)
        X = np.concatenate([X, np.stack(ex_X)])
        Y = np.concatenate([Y, np.array(ex_Y)])
        model, acc = train(X, Y)
        history.append({"stage": it, "samples": len(X), "action_acc": acc})
        print("dagger_stage", it, "samples", len(X), "action_acc", acc, flush=True)
    rows = evaluate(model)
    out = {
        "experiment": "GI-307 egocentric map/target clean GoTo",
        "train_seeds": "0-149 (initial collect), DAgger 0-99",
        "eval_seeds": "150-179",
        "leakage_free": True,
        "baseline_gi304_clean_same_size": {"success": 119, "total": 150},
        "total": 150, "success": sum(r["success"] for r in rows),
        "envs": rows, "history": history,
    }
    (OUT / "ego_goto_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
