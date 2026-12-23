# -*- coding: utf-8 -*-
"""GI-86 MapAgent whose forward-success check is a learned image model."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gi69"))
from map_agent import MapAgent  # noqa: E402

MODEL = ROOT / "gi86" / "forward_model.pkl"


def _feat(obs):
    img = (np.asarray(obs["image"], dtype=np.float32).reshape(-1) / 255.0)
    d = int(obs["direction"])
    one = np.zeros(4, dtype=np.float32); one[d] = 1.0
    return np.concatenate([img, one])


class LearnedForwardMapAgent(MapAgent):
    def __init__(self, mission):
        super().__init__(mission)
        with open(MODEL, "rb") as f:
            self.forward_model = pickle.load(f)

    def _front_ok(self, obs):
        return bool(self.forward_model.predict([_feat(obs)])[0] == 1)
