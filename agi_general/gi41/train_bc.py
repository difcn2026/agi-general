# -*- coding: utf-8 -*-
"""GI-41: behavior cloning of self BFS on BabyAI observations (partial view)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import gymnasium as gym
import minigrid  # noqa: F401
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gi38"))
from self_planner import parse_task, plan as expert_plan  # noqa: E402

ENVS = ["BabyAI-GoToLocalS6N3-v0", "BabyAI-GoToObjMazeS4R2-v0",
        "BabyAI-GoToRedBall-v0", "BabyAI-Pickup-v0", "BabyAI-Open-v0"]
COLORS = ["grey", "red", "blue", "green", "yellow", "purple"]
TYPES = ["key", "ball", "box", "door"]
OPS = ["goto", "pickup", "open"]
CLASS_ACTIONS = [0, 1, 2, 3, 5]
ACTION_CLASS = {a: i for i, a in enumerate(CLASS_ACTIONS)}
OUT = ROOT / "gi41"


def one_hot(x, xs):
    v = [0.0] * (len(xs) + 1)
    v[xs.index(x) if x in xs else len(xs)] = 1.0
    return v


def features(obs, mission):
    img = obs["image"].astype(np.float32).reshape(-1) / 5.0
    op, color, typ = parse_task(mission)
    vec = np.array(one_hot(op, OPS) + one_hot(color, COLORS) + one_hot(typ, TYPES),
                   dtype=np.float32)
    return np.concatenate([img, vec])


def collect():
    xs, ys = [], []
    for env_id in ENVS:
        for seed in range(0, 200):
            env = gym.make(env_id, render_mode="rgb_array")
            try:
                obs, info = env.reset(seed=seed)
                mission = obs["mission"]
                actions = expert_plan(env)
                if actions is None:
                    continue
                for a in actions:
                    if a not in ACTION_CLASS:
                        break
                    xs.append(features(obs, mission))
                    ys.append(ACTION_CLASS[a])
                    obs, r, term, trunc, info = env.step(a)
                    if term or trunc:
                        break
            except Exception:
                pass
            finally:
                env.close()
    return np.stack(xs), np.array(ys, dtype=np.int64)


class Policy(nn.Module):
    def __init__(self, in_dim=160):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 5))

    def forward(self, x):
        return self.net(x)


def train(X, y):
    torch.manual_seed(0)
    n = len(X)
    perm = np.random.RandomState(0).permutation(n)
    X, y = X[perm], y[perm]
    split = int(n * 0.9)
    Xtr = torch.tensor(X[:split]); ytr = torch.tensor(y[:split])
    Xte = torch.tensor(X[split:]); yte = torch.tensor(y[split:])
    model = Policy(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss()
    for epoch in range(10):
        model.train()
        for i in range(0, len(Xtr), 256):
            xb, yb = Xtr[i:i+256], ytr[i:i+256]
            opt.zero_grad(); loss = lossf(model(xb), yb); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            acc = (model(Xte).argmax(1) == yte).float().mean().item()
        print(f"epoch {epoch} test_acc {acc:.3f}", flush=True)
    return model, acc


def evaluate(model):
    rows = []
    for env_id in ENVS:
        ok = 0
        for seed in range(1000, 1030):
            env = gym.make(env_id, render_mode="rgb_array")
            try:
                obs, info = env.reset(seed=seed)
                mission = obs["mission"]
                r = 0.0
                for _ in range(100):
                    x = torch.tensor(features(obs, mission)[None, :])
                    with torch.no_grad():
                        cls = int(model(x).argmax(1).item())
                    a = CLASS_ACTIONS[cls]
                    obs, r, term, trunc, info = env.step(a)
                    if term or trunc:
                        break
                ok += r > 0
            except Exception:
                pass
            finally:
                env.close()
        rows.append({"env_id": env_id, "success": ok})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("collecting training data...", flush=True)
    X, y = collect()
    print("samples", len(X), "classes", np.bincount(y), flush=True)
    model, acc = train(X, y)
    torch.save(model.state_dict(), OUT / "bc_model.pt")
    rows = evaluate(model)
    out = {
        "train_samples": int(len(X)),
        "test_split_accuracy": float(acc),
        "closed_loop": rows,
        "total_success": sum(r["success"] for r in rows),
        "total": 150,
        "action_classes": CLASS_ACTIONS,
        "state": "partial observation image + mission text features",
    }
    (OUT / "bc_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
