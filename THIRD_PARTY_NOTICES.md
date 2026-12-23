# Third-party notices

This repository includes or adapts code from:

- **BALROG** (`balrog-ai/BALROG`), MIT License. The files under
  `balrog_agent/custom.py` and `balrog_agent/learned.py` are adapted from the
  project's custom agent wrapper and depend on BALROG's agent interface. The
  BALROG repository itself is not redistributed here; install it separately
  from https://github.com/balrog-ai/BALROG.
- **MiniGrid / BabyAI** fork at `agi_general/gi155/Minigrid-master`; see the
  upstream LICENSE and README in that directory.
- Python dependencies (torch, numpy, gymnasium, Pillow, minigrid, Hydra, etc.)
  are not vendored; install them from their upstream packages.

All other code, model weights, and pickles are AGI General project artifacts.
The MIT License in `LICENSE` applies to the AGI General code in this repository;
third-party components remain under their own licenses.
