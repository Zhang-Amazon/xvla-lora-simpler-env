#!/usr/bin/env bash
# 正式评测新 Final：T1 + T2，初始状态 0-9，各 10 episodes
# 用法: run_formal_new.sh <name> <lora_path>
set -u
NAME="$1"; LORA="$2"
ROOT=/home/zx/vla_project/X-VLA-main
MODEL=/home/zx/vla_project/models/X-VLA-WidowX
BASE_OUT=$ROOT/results_stage8/$NAME
mkdir -p "$BASE_OUT"

run_one() {
  TASK="$1"; PORT="$2"; CLIENT="$3"
  OUT="$BASE_OUT/$TASK"
  rm -rf "$OUT"; mkdir -p "$OUT/server"
  echo "===== START $NAME $TASK $(date '+%F %T') ====="
  source /home/zx/miniconda3/etc/profile.d/conda.sh
  conda activate XVLA
  cd "$ROOT"
  python deploy.py --model_path "$MODEL" --LoRA_path "$LORA" \
    --host 127.0.0.1 --port "$PORT" --output_dir "$OUT/server" > "$OUT/server.log" 2>&1 &
  SPID=$!
  READY=0
  for i in $(seq 1 240); do
    code=$(curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:${PORT}/docs" || true)
    if [ "$code" = "200" ]; then READY=1; echo "server ready after ${i}s"; break; fi
    sleep 1
  done
  if [ "$READY" != "1" ]; then tail -30 "$OUT/server.log"; kill "$SPID"; return 1; fi
  cd "$ROOT/evaluation/simpler/WidowX"
  python "$CLIENT" --server_ip 127.0.0.1 --server_port "$PORT" \
    --start_id 0 --num_episodes 10 --output_dir "$OUT/client" > "$OUT/client.log" 2>&1
  kill "$SPID" 2>/dev/null || true; sleep 3; kill -9 "$SPID" 2>/dev/null || true
  python - <<PY
import json
p='$OUT/client/widowx_results.txt'
rows=[json.loads(l) for l in open(p) if l.strip()]
ok=sum(bool(r.get('done')) for r in rows)
print('RESULT $NAME $TASK:', ok, '/', len(rows), 'steps=', [r.get('steps') for r in rows])
PY
  echo "===== DONE $NAME $TASK $(date '+%F %T') ====="
}

run_one eggplant 8040 client_eggplant.py
run_one spoon 8041 client_spoon.py
echo "ALL DONE $(date '+%F %T')"
