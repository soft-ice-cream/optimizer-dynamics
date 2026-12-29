# Phase 6 execution status

- `phase6/math_check.py --test` passed all five required tests.
- CIFAR-10 was prepared under `phase6/data`, using the same source and split
  convention as `train.py`.
- `runner.py`, `fit.py`, and `verify.py` were added under `phase6` only.
- No file under `phase1`–`phase5` was edited.
- No calibration record was retained from the short performance probe. No
  `frozen_config.json` was generated and no blind seed was run.
- A strict FP32 ten-step timing probe measured about 0.9 s per optimizer step
  after startup on the available RTX 5060. This implies roughly one hour per
  6750-step trajectory and more than 140 GPU-hours for the 128-run 6A-0
  matrix, before the state-decoupling and 6A-1 work.

The execution method must be selected before calibration begins. The strict
route is preserved in the scripts and remains the default mathematical
definition.
