#!/bin/bash
# fork_test score 在机器上三次都被“浮点异常”信号（SIGFPE）停在读样本算旋钮那一行（worldmodel/model/data.py 的 knob_numbers，
# 头一个模型种子算完以后）。这里把同一条命令放在调试器 gdb 下面跑：信号一来就停住，记下是哪一种异常（siginfo 的 si_code）、
# 出在哪个线程、哪个库的哪条指令、当时的浮点控制字（mxcsr）和调用栈，写进 $L/score_gdb.log。没有崩的话照常写出 FORK_TEST.*。
# 启动：setsid nohup bash data/20261219_run_scripts/fork_score_gdb.sh < /dev/null >> /workspace/scratch/fork_20261219/fork_score.log 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
TORCH=/workspace/envs/worldmodel_torch/bin/python
OUT=data/20261219_fork_test
FIG=figures/20261219_fork_test
L=/workspace/scratch/fork_20261219
echo GDB_START $(date -u)
PYTHONPATH=. taskset -c 0-15 gdb -batch -ex "handle SIGFPE stop print nopass" -ex run \
    -ex "echo \n=== siginfo\n" -ex 'p $_siginfo' -ex "echo \n=== mxcsr\n" -ex "info registers mxcsr" \
    -ex "echo \n=== instruction\n" -ex 'x/8i $pc' -ex 'info symbol $pc' -ex "echo \n=== registers\n" -ex "info registers rax rbx rcx rdx rsi rdi" \
    -ex "echo \n=== stack of the faulting thread\n" -ex "bt 30" -ex "echo \n=== threads\n" -ex "info threads" \
    --args $TORCH -B -m worldmodel.planner.fork_test score configs/fork_test.json $OUT/FORK_STATES.json $OUT $FIG > $L/score_gdb.log 2>&1
echo GDB exit $? $(date -u)
echo GDB_DONE $(date -u)
