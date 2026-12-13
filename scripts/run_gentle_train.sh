#!/usr/bin/env bash
# 阶段8：温和 LoRA 重训（低学习率 + 短步数 + 动作头预热），从 Base 出发，保留旧 ckpt 不覆盖
set -u
ROOT=/home/zx/vla_project/X-VLA-main
MODEL=/home/zx/vla_project/models/X-VLA-WidowX
OUT=$ROOT/runnings/bridge_lora_gentle
METAS=$ROOT/BridgeData/bridge_train_meta_v2.json

rm -rf "$OUT"
mkdir -p "$OUT"
source /home/zx/miniconda3/etc/profile.d/conda.sh
conda activate XVLA
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python peft_train.py \
  --models "$MODEL" \
  --output_dir "$OUT" \
  --train_metas_path "$METAS" \
  --batch_size 1 \
  --learning_rate 2e-5 \
  --learning_coef 1.0 \
  --iters 1500 \
  --freeze_steps 500 \
  --warmup_steps 200 \
  --use_cosine_decay \
  --save_interval 250 \
  --log_interval 20 \
  --seed 0 > "$OUT/train.log" 2>&1
echo "TRAIN_EXIT=$?"
tail -30 "$OUT/train.log"
ls -d "$OUT"/ckpt-* 2>/dev/null
