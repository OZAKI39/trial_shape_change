#!/bin/bash
# README 第 51 节：96 个起点的分叉算完以后接着做的三件事，一件接一件（用户 12-20 同意的那一轮里跑）：
#   1. 汇总训练数据（train_data.sh）；“不是分叉的那些行和原来的样本文件相同”这一项没对上就停下，不训练；
#   2. 两个版本各训三个种子、做整段检验、和默认模型成对比较（train_versions.sh；两个版本同时跑，各占 8 个核）；
#   3. 用检验用的那个版本做全部候选都放开的闭环（closed_loop_all.sh，配置 closed_loop_all_candidates_new_actions.json）。
# 启动：setsid nohup bash data/20261220_run_scripts/after_forks.sh < /dev/null >> /workspace/scratch/round4_20261220/after_forks.log 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
L=/workspace/scratch/round4_20261220
until grep -q "BATCH_DONE data/20261220_new_action_forks " $L/new_action_forks.log; do sleep 20; done
echo "FORKS_SEEN_DONE $(date -u +%FT%TZ)"
bash data/20261220_run_scripts/train_data.sh >> $L/train_data.log 2>&1
grep -q "SAME_OLD_ROWS exit 0" $L/train_data.log || { echo "TRAIN_DATA_NOT_VERIFIED, stopping $(date -u +%FT%TZ)"; exit 1; }
echo "TRAIN_DATA_OK $(date -u +%FT%TZ)"
bash data/20261220_run_scripts/train_versions.sh new_actions 0-7 >> $L/train_new_actions.log 2>&1 &
bash data/20261220_run_scripts/train_versions.sh new_actions_all_starts 8-15 >> $L/train_new_actions_all_starts.log 2>&1 &
wait
echo "TRAINED $(date -u +%FT%TZ)"
bash data/20261220_run_scripts/closed_loop_all.sh configs/closed_loop_all_candidates_new_actions.json data/20261220_closed_loop_all_candidates_new_actions 12 >> $L/closed_loop_all_new_actions.log 2>&1
echo "AFTER_FORKS_DONE $(date -u +%FT%TZ)"
