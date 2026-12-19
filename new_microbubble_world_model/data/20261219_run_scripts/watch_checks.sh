#!/bin/bash
# “控制器的改动清单（第一轮）”改动 1（成批跑的看护）的三项核对。在改过的代码传上去以后跑；“改之前”的结果由 old_runs.sh 先算好。
#   1. 两个种子各算 6 步（经过看护：generate batch），samples、knobs、trajectory、objects、start 和改之前逐位相同（same_run.py）。
#   2. 12-19 停掉的 785 号运行的存档第 27 步必卡（data/20261219_stopped_runs/repro.sh 再现过）。把它的文件夹原样复制一份，
#      卡死的时限临时设成 120 秒（{"watch": {"stall_s": 120}}）接着算：看护应当把它停下，RUN.json 里是 26 步、ended = stopped。
#   3. 算到一半时用 kill -9 结束算这条运行的子进程：看护应当让它从存档续上，结果和不打断时（第 1 项算的）逐位相同。
# 三项的结果各写一个文件 $L/check_{1,2,3}_*.txt，最后一行 CHECKS_DONE 后面是三项各自过没过。
# 启动：setsid nohup bash data/20261219_run_scripts/watch_checks.sh < /dev/null >> /workspace/scratch/fork_20261219/watch_checks.log 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PYBIN=/workspace/envs/microbubble/bin/python
PY="$PYBIN -B -W error::RuntimeWarning"
SITE=configs/site_server.json
L=/workspace/scratch/fork_20261219
echo CHECKS_START $(date -u)
md5sum worldmodel/datagen/generate.py > $L/new_code.md5

# 1
for S in 1519 943; do
  $PY -m worldmodel.datagen.generate batch $SITE $L/new6 $S $((S + 1)) 1 $L/six_steps.json >> $L/new6.log 2>&1
  echo NEW_RUN $S exit $? $(date -u)
done
$PYBIN -B data/20261219_run_scripts/same_run.py $L/old6 $L/new6 1519 943 > $L/check_1_same.txt 2>&1
R1=$?
echo CHECK_1 exit $R1 $(date -u)

# 2
mkdir -p $L/stall/runs
[ -e $L/stall/runs/run_000785 ] || cp -a data/20261218_train_runs/runs/run_000785 $L/stall/runs/
echo '{"watch": {"stall_s": 120}}' > $L/stall_120.json
$PY -m worldmodel.datagen.generate batch $SITE $L/stall 785 786 1 $L/stall_120.json >> $L/stall.log 2>&1
echo STALL_BATCH exit $? $(date -u)
$PYBIN -B - > $L/check_2_stall.txt 2>&1 <<PYEOF
import json, sys
from pathlib import Path
folder = Path("$L/stall/runs/run_000785")
record = json.loads((folder / "RUN.json").read_text())
sim = record["simulation"]
print(json.dumps(dict(steps_done=record["steps_done"], ended=sim["ended"], status=sim["status"], reason=sim["reason"], resumes=sim["resumes"]), ensure_ascii=False, indent=1))
print("STOP:", (folder / "STOP").read_text().strip())
print("ERROR.txt:", (folder / "ERROR.txt").read_text().strip())
print("samples:", __import__("numpy").load(folder / "samples.npz")["before"].shape[0])
sys.exit(0 if record["steps_done"] == 26 and sim["ended"] == "stopped" else 1)
PYEOF
R2=$?
grep -c "Current thread\|Thread 0x\|File \"" $L/stall/logs/run_000785.log | sed 's/^/STACK_LINES_IN_LOG /' >> $L/check_2_stall.txt
echo CHECK_2 exit $R2 $(date -u)

# 3
$PY -m worldmodel.datagen.generate batch $SITE $L/kill 943 944 1 $L/six_steps.json >> $L/kill.log 2>&1 &
B=$!
until [ -e $L/kill/runs/run_000943/resume.pkl ] || ! kill -0 $B 2> /dev/null; do sleep 0.2; done    # 等第一份存档出现（主程序没了就不等）
C=$(pgrep -P $B | head -1)
kill -9 $C
echo KILLED child $C of batch $B $(date -u)
wait $B
echo KILL_BATCH exit $? $(date -u)
$PYBIN -B data/20261219_run_scripts/same_run.py $L/new6 $L/kill 943 > $L/check_3_kill.txt 2>&1
R3=$?
echo "ERROR.txt: $(cat $L/kill/runs/run_000943/ERROR.txt)" >> $L/check_3_kill.txt
$PYBIN -B -c "import json; print('resumes', json.load(open('$L/kill/runs/run_000943/RUN.json'))['simulation']['resumes'])" >> $L/check_3_kill.txt 2>&1
grep -q "SIGKILL" $L/kill/runs/run_000943/ERROR.txt || R3=1                     # 看护要记下子进程是被 SIGKILL 结束的
echo CHECK_3 exit $R3 $(date -u)
echo CHECKS_DONE $R1 $R2 $R3 $(date -u)
