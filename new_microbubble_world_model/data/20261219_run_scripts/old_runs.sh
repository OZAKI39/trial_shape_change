#!/bin/bash
# “控制器的改动清单（第一轮）”改动 1 的第一项核对要的“改之前”的结果：生成器还没改的时候（机器上的 worldmodel/datagen/generate.py
# 还是 12-18 那两批用的那一版，md5 记在 $L/old_code.md5），两个种子各算 6 步。要在把改过的代码传上去之前跑。
# 启动：mkdir -p /workspace/scratch/fork_20261219
#       setsid nohup bash data/20261219_run_scripts/old_runs.sh < /dev/null >> /workspace/scratch/fork_20261219/old_runs.log 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
L=/workspace/scratch/fork_20261219
echo OLD_START $(date -u)
md5sum worldmodel/datagen/generate.py > $L/old_code.md5
echo '{"knobs": {"steps_per_run": 6}}' > $L/six_steps.json
for S in 1519 943; do
  $PY -m worldmodel.datagen.generate batch configs/site_server.json $L/old6 $S $((S + 1)) 1 $L/six_steps.json >> $L/old6.log 2>&1
  echo OLD_RUN $S exit $? $(date -u)
done
echo OLD_DONE $(date -u)
