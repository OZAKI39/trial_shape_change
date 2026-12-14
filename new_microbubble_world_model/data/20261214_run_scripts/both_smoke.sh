#!/bin/bash
# 2026-12-14：“第二个音调”的试算（两次），和所有新开关关着时与改动前逐位相同的核对（再算一遍 new3_*，和 old_* 比）
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY=/workspace/envs/microbubble/bin/python
OUT=/workspace/scratch/rpy_20261214/smoke_both
$PY -B -m worldmodel.planner.cycle plan configs/loosen_both.json data/20261208_group_16_clumps_2000 data/20261212_cycle_extend_starts $OUT contact_rpyb
$PY -B -m worldmodel.planner.cycle run configs/site_server.json data/20261208_group_16_clumps_2000 $OUT 2 0:g0001,0:g0007
echo BOTH_SMOKE_DONE
W=/workspace/scratch/rpy_20261214/identity
S=data/20261213_size_starts
for law in body each; do
  $PY -B -m worldmodel.planner.cycle plan $W/identity_$law.json $S $S $W/new3_$law > $W/new3_$law.log 2>&1
  $PY -B -m worldmodel.planner.cycle run configs/site_server.json $S $W/new3_$law 1 0:g0000 >> $W/new3_$law.log 2>&1
  $PY -B - <<PYEOF
import numpy as np
old = np.load("$W/old_$law/executions/case_000_g0000/outcome.npz")["positions_m"]
new = np.load("$W/new3_$law/executions/case_000_g0000/outcome.npz")["positions_m"]
print("IDENTITY $law", old.shape, "identical" if np.array_equal(old, new) else f"differ, largest {np.abs(old - new).max():.3e} m")
PYEOF
done
echo IDENTITY_DONE
