# -*- coding: utf-8 -*-
"""GI-761: shared feature/model utilities for a learned B-main sequence BC policy."""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
import torch
import torch.nn as nn

ENV_IDS = ["BabyAI-SynthSeq-v0", "BabyAI-BossLevel-v0", "BabyAI-BossLevelNoUnlock-v0", "BabyAI-MiniBossLevel-v0"]
BUDGETS = {"BabyAI-MiniBossLevel-v0": 300}
HIST = 8
ACTIONS = 6


def tokenize(mission):
    return re.findall(r"[a-z0-9]+", str(mission).lower())


def build_vocab(missions, max_words=64):
    c = Counter()
    for m in missions:
        c.update(tokenize(m))
    words = sorted(c.items(), key=lambda t: (-t[1], t[0]))
    return [w for w, _ in words[:max_words]]


def mission_vec(mission, vocab):
    v = np.zeros(len(vocab), dtype=np.float32)
    words = tokenize(mission)
    for w in words:
        if w in vocab:
            v[vocab.index(w)] += 1.0
    s = v.sum()
    if s > 0:
        v /= s
    return v


class Policy(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.vocab_size = vocab_size
        self.net = nn.Sequential(
            nn.Linear(HIST * 147 + 4 + 7 + vocab_size, 512), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, ACTIONS))

    def forward(self, x):
        return self.net(x)


def episode_inputs(frames, dirs, actions, mvec, hist=HIST):
    """Build per-step policy inputs for one teacher episode."""
    T = len(frames)
    D = hist * 147 + 4 + 7 + len(mvec)
    X = np.zeros((T, D), dtype=np.float32)
    f = frames.astype(np.float32) / 7.0
    for t in range(T):
        start = 0
        win = []
        for k in range(hist):
            j = t - hist + 1 + k
            if j < 0:
                win.append(np.zeros(147, dtype=np.float32))
            else:
                win.append(f[j].reshape(-1))
        base = np.concatenate(win)
        d = np.zeros(4, dtype=np.float32); d[int(dirs[t])] = 1.0
        a = np.zeros(7, dtype=np.float32)
        a[int(actions[t - 1]) if t > 0 else 6] = 1.0
        X[t] = np.concatenate([base, d, a, mvec])
    return X
