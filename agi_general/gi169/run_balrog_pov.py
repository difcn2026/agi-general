# -*- coding: utf-8 -*-
"""GI-169d: POV+text wrapper adapter evaluation (4 task kinds)."""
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
for p in (ROOT / "gi69", ROOT / "gi77", ROOT / "gi38", ROOT / "gi131", ROOT / "gi136", ROOT / "gi155"):
    sys.path.insert(0, str(p))
from putnext_map_agent import PutNextMapAgent  # noqa: E402
from run_balrog_babyai import WildMapAgent  # noqa: E402
from self_planner import DIRS  # noqa: E402

MODELS = pickle.load(open(ROOT / "gi169" / "pov_decoder_transpose.pkl", "rb"))
LOOKUP = pickle.load(open(ROOT / "gi169" / "pov_tile_lookup.pkl", "rb"))
ACTIONS = ["turn left", "turn right", "go forward", "pick up", "drop", "toggle"]
TASKS = ["goto", "pickup", "open", "putnext"]
OUT = ROOT / "gi169"


def feat_tile(pil, r, c):
    tile = pil.crop((c * 16, r * 16, (c + 1) * 16, (r + 1) * 16)).resize((8, 8))
    return (np.asarray(tile, dtype=np.float32).reshape(-1) / 255.0)


def decode(pil):
    raw = np.zeros((7, 7, 3), dtype=np.int32)
    for rr in range(7):
        for cc in range(7):
            tile = pil.crop((cc * 16, rr * 16, (cc + 1) * 16, (rr + 1) * 16))
            key = tile.tobytes()
            if key in LOOKUP:
                raw[cc, rr] = list(LOOKUP[key])
            else:
                f = feat_tile(pil, rr, cc)
                raw[cc, rr] = [int(MODELS[k].predict([f])[0]) for k in ("ty", "co", "st")]
    # raw[3,6] is the agent own cell; MapAgent skips it.
    raw[3, 6] = [0, 0, 0]
    return raw


def load_wrapper():
    p = ROOT / "gi150" / "BALROG-main" / "balrog" / "environments" / "babyai_text" / "clean_lang_wrapper.py"
    spec = importlib.util.spec_from_file_location("clw", p)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.BabyAITextCleanLangWrapper


def make_env(task, seed):
    for _ in range(200):
        env = gym.make("BabyAI-MixedTrainLocal-v0", num_dists=0)
        env.reset(seed=seed)
        kinds = [str(k).replace(" ", "_") for k in getattr(env.unwrapped, "action_kinds", [])]
        if kinds and kinds[0] == task:
            return env
        env.close()
    raise RuntimeError("cannot sample " + task)


def run(wrapper_cls, task, seed):
    env = make_env(task, seed)
    wrapper = wrapper_cls(env, num_dists=0)
    obs, info = wrapper.reset(seed=seed)
    mission = obs["mission"]
    agent = PutNextMapAgent(mission) if task == "putnext" else WildMapAgent(mission)
    r = 0.0
    for _ in range(800):
        raw = decode(obs["image"])
        pseudo = {"image": raw, "direction": obs["direction"], "mission": mission}
        a = agent.act(pseudo)
        front_ok = agent._front_ok(pseudo)
        pd = int(obs["direction"])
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
    for task in TASKS:
        for seed in range(10):
            ok, mission = run(wrapper_cls, task, seed)
            rows.append({"task": task, "seed": seed, "success": ok, "mission": mission})
    out = {"total": len(rows), "success": sum(r["success"] for r in rows),
           "by_task": {t: {"total": sum(1 for r in rows if r["task"] == t),
                            "success": sum(1 for r in rows if r["task"] == t and r["success"])}
                       for t in TASKS},
           "results": rows,
           "protocol": "BALROG BabyAI wrapper POV+text obs; internal POV decoder + MapAgent; 4 tasks x10; not official evaluator/leaderboard"}
    (OUT / "balrog_pov_eval_result.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("total", "success", "by_task")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
