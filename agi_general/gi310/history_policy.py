# -*- coding: utf-8 -*-
"""GI-310: map-free GoTo policy from a stack of raw local observations/actions.

This removes the hand-written map, target feature and frontier from the policy
input. The policy sees only:
  - last K raw 7x7x3 observations (current + past),
  - last K-1 action one-hots (including a padding class),
  - mission vector,
  - current direction one-hot.
The teacher is still MapAgent (used only for labels and for DAgger rollouts).
"""
from __future__ import annotations

import json
import re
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

OUT = ROOT / "gi310"
OUT.mkdir(parents=True, exist_ok=True)
K = 20
IMG = 7 * 7 * 3
ACTN = 6


def _parse_task_extended(mission):
    """GI-741: learned-path fallback for color-less/locative single missions.
    The original parser is tried first by mission_vec_safe; this only runs when
    the mission would otherwise raise. Put missions stay unsupported."""
    m = mission.strip().lower()
    for op, prefix in (("goto", "go to"), ("pickup", "pick up"), ("open", "open")):
        if not m.startswith(prefix + " "):
            continue
        rest = m[len(prefix):].strip()
        rest = re.sub(r"^(?:the|a|an)\s+", "", rest)
        tokens = rest.split()
        if not tokens:
            continue
        if op == "open":
            if tokens[0] in belief_bc.COLORS and len(tokens) > 1 and tokens[1] == "door":
                return op, tokens[0], "door"
            if tokens[0] == "door":
                return op, None, "door"
        else:
            if tokens[0] in belief_bc.COLORS and len(tokens) > 1 and tokens[1] in belief_bc.TYPES:
                return op, tokens[0], tokens[1]
            if tokens[0] in belief_bc.TYPES:
                return op, None, tokens[0]
    raise ValueError("unsupported mission: %r" % mission)


def mission_vec_safe(mission):
    try:
        return belief_bc.mission_vec(mission)
    except ValueError:
        op, color, typ = _parse_task_extended(mission)
        vec = (belief_bc.one_hot(op, belief_bc.OPS)
               + belief_bc.one_hot(color, belief_bc.COLORS)
               + belief_bc.one_hot(typ, belief_bc.TYPES))
        return np.array(vec, dtype=np.float32)


def feat_hist(frames, acts, mission, direction):
    f = np.zeros((K, IMG), dtype=np.float32)
    for i, im in enumerate(frames[-K:]):
        f[K - len(frames[-K:]) + i] = im.reshape(-1)
    a = np.zeros((K - 1, ACTN), dtype=np.float32)
    hist = acts[-(K - 1):]
    for i, act in enumerate(hist):
        cls = ACTION_CLASS.get(int(act), ACTN - 1)
        a[(K - 1) - len(hist) + i, cls] = 1.0
    d = np.zeros(4, dtype=np.float32); d[int(direction)] = 1.0
    return np.concatenate([f.reshape(-1), a.reshape(-1),
                           mission_vec_safe(mission), d])


def collect(train_max=100):
    X, Y = [], []
    for env_id in MFD.ENVS:
        for seed in range(0, train_max):
            env = gym.make(env_id, render_mode="rgb_array")
            try:
                obs, _ = env.reset(seed=seed)
                agent = MFD.MapAgent(obs["mission"])
                frames, acts = [], []
                for _ in range(300):
                    img = obs["image"].astype(np.float32) / 5.0
                    frames.append(img)
                    f = feat_hist(frames, acts, obs["mission"], obs["direction"])
                    a = agent.act(obs)
                    if a not in ACTION_CLASS:
                        break
                    X.append(f); Y.append(ACTION_CLASS[a])
                    front_ok = agent._front_ok(obs); pd = int(obs["direction"])
                    obs, r, term, trunc, info = env.step(a)
                    acts.append(a)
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


def rollout(model, env_id, seed, collect_labels=False):
    env = gym.make(env_id, render_mode="rgb_array")
    obs, _ = env.reset(seed=seed)
    agent = MFD.MapAgent(obs["mission"])
    frames, acts, extra = [], [], []
    ok = False
    for _ in range(300):
        frames.append(obs["image"].astype(np.float32) / 5.0)
        f = feat_hist(frames, acts, obs["mission"], obs["direction"])
        if collect_labels:
            ea = agent.act(obs)
            if ea in ACTION_CLASS:
                extra.append((f, ACTION_CLASS[ea]))
        with torch.no_grad():
            cls = int(model(torch.tensor(f[None, :])).argmax(1).item())
        a = CLASS_ACTIONS[cls]
        front_ok = agent._front_ok(obs); pd = int(obs["direction"])
        obs, r, term, trunc, info = env.step(a)
        acts.append(a)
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


def evaluate(model):
    rows = []
    for env_id in MFD.ENVS:
        ok = 0
        for seed in range(150, 180):
            s, _ = rollout(model, env_id, seed)
            ok += int(s)
        rows.append({"env_id": env_id, "success": ok})
    return rows


def main():
    X, Y = collect(150)
    print(f"train_seeds=0-149 train_samples={len(X)} feature_dim={X.shape[1]}", flush=True)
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
        "experiment": "GI-310 map-free raw-history GoTo",
        "K": K,
        "feature_dim": int(X.shape[1]),
        "train_seeds": "0-149 (initial collect), DAgger 0-99",
        "eval_seeds": "150-179",
        "leakage_free": True,
        "baseline_gi307_map": {"success": 133, "total": 150},
        "baseline_gi304_global_map": {"success": 119, "total": 150},
        "total": 150, "success": sum(r["success"] for r in rows),
        "envs": rows, "history": history,
    }
    (OUT / "raw_history_goto_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
