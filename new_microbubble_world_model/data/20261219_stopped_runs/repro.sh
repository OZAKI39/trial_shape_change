#!/usr/bin/env bash
# 查 2026-12-19 停掉的两条运行（data/20261218_train_runs 的种子 709、785）出事的原因：在复制出来的那一份上，用生成器
# 自己的“从存档接着算”（generate run：同样的代码、配置和这台机器的设置）重算出事的那一步，看会不会再出事、出事时在哪里。
# 不改任何设置；原来的运行文件夹不动。
#
# 种子 709：原来在第 7 步（序号 6，parts/step_06）刚开始时，算它的子程序直接没了，没有留下出错文件。
# 种子 785：原来在第 27 步（序号 26，parts/step_26）里，接触计算的 QPALM 求解一直没交回结果（停掉时存下的 core 文件显示
#           卡在 qpalm_solve → … → ladel_row_add 里）。
#
# 做法：
#   1. 两条运行的文件夹原样复制到 $D/runs/（cp -a，存档 resume.pkl、resume_frames/ 都在里面）；
#   2. 两条各用 8 个慢核（16–23、24–31；同时在跑的训练用的是 0–15），各跑一个 generate run（单个进程，不经进程池，
#      进程没了时这里直接拿到退出码）；开着 PYTHONFAULTHANDLER（崩溃、收到 SIGABRT 时把 Python 调用栈写进日志）和
#      core 文件（崩溃时把内存存成文件，之后用 gdb 看停在哪个函数）；每条一个线程，和成批跑时一样；
#   3. 每 5 秒把两个进程的内存（VmRSS、VmHWM）记进 $D/memory.log；
#   4. 709：第 7 步算完（parts/step_07 出现）就算没有复现，停掉；进程自己没了就记下退出码；启动 30 分钟还在算，也停掉
#      （原来是一开始就没了），停的时候发 SIGABRT，留下 Python 调用栈和 core；
#      785：第 27 步算完（parts/step_27 出现）就算没有复现，停掉；第 27 步开始 20 分钟还没算完（平常一步约 30 秒）就算又
#      卡住了，发 SIGABRT；
#   5. 每个 core 文件用 gdb 取主线程的调用栈，写进 $D/gdb_<core 文件名>.txt。两条都有了结果时写 REPRO_DONE。
#
# 用法（在服务器上，本工程根目录）：
#   mkdir -p /workspace/scratch/debug_20261219/repro
#   setsid nohup bash data/20261219_stopped_runs/repro.sh < /dev/null >> /workspace/scratch/debug_20261219/repro/repro.log 2>&1 &

cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
export PYTHONFAULTHANDLER=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
PYBIN=/workspace/envs/microbubble/bin/python
PY="$PYBIN -B -W error::RuntimeWarning"
SITE=/workspace/new_microbubble_world_model/configs/site_server.json
D=/workspace/scratch/debug_20261219/repro
mkdir -p $D/runs || exit 1
ulimit -c unlimited
echo REPRO_START $(date -u)
for S in 709 785; do cp -a data/20261218_train_runs/runs/$(printf "run_%06d" $S) $D/runs/ || exit 1; done
cd $D || exit 1                                    # core 文件写在进程的当前目录里
taskset -c 16-23 $PY -m worldmodel.datagen.generate run $SITE $D 709 > run_709.log 2>&1 &
P709=$!
taskset -c 24-31 $PY -m worldmodel.datagen.generate run $SITE $D 785 > run_785.log 2>&1 &
P785=$!
echo PIDS 709 $P709 785 $P785

alive() { local s; s=$(ps -o stat= -p $1); [ -n "$s" ] && [ "${s:0:1}" != Z ]; }

T0=$(date +%s)
R709=""; R785=""; S26=""
while [ -z "$R709" ] || [ -z "$R785" ]; do
    sleep 5
    now=$(date +%s)
    for P in $P709 $P785; do
        alive $P && echo "$(date -u +%H:%M:%S) $P $(grep -E '^(VmRSS|VmHWM)' /proc/$P/status | tr -s ' \t' ' ' | tr '\n' ' ')" >> memory.log
    done
    if [ -z "$R709" ]; then
        if ! alive $P709; then wait $P709; R709="709 EXITED code $?"
        elif [ -d runs/run_000709/parts/step_07 ]; then kill -TERM $P709; wait $P709; R709="709 STEP_06_FINISHED_NOT_REPRODUCED"
        elif [ $((now - T0)) -gt 1800 ]; then kill -ABRT $P709; wait $P709; R709="709 STILL_RUNNING_AFTER_30_MIN_ABORTED code $?"
        fi
        [ -n "$R709" ] && echo $R709 $(date -u)
    fi
    if [ -z "$R785" ]; then
        if [ -z "$S26" ] && [ -d runs/run_000785/parts/step_26 ]; then S26=$now; echo 785 STEP_26_STARTED $(date -u); fi
        if ! alive $P785; then wait $P785; R785="785 EXITED code $?"
        elif [ -d runs/run_000785/parts/step_27 ]; then kill -TERM $P785; wait $P785; R785="785 STEP_26_FINISHED_NOT_REPRODUCED"
        elif [ -n "$S26" ] && [ $((now - S26)) -gt 1200 ]; then kill -ABRT $P785; wait $P785; R785="785 STEP_26_NOT_DONE_AFTER_20_MIN_ABORTED code $?"
        fi
        [ -n "$R785" ] && echo $R785 $(date -u)
    fi
done
for C in core.*; do
    [ -e "$C" ] || continue
    gdb -batch -ex "bt 40" $PYBIN $C > gdb_$C.txt 2>&1
    echo GDB $C $(grep -c "^#" gdb_$C.txt) frames
done
ls runs/run_000709/parts runs/run_000785/parts
echo REPRO_DONE $(date -u)
