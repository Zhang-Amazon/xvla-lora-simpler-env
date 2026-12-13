#!/usr/bin/env bash
# 阶段8c：仅训练 LoRA（冻结动作头与 soft prompt），验证“保持接口不变、只改主干”的保守微调
set -u
ROOT=/home/zx/vla_project/X-VLA-main
MODEL=/home/zx/vla_project/models/X-VLA-WidowX
OUT=$ROOT/runnings/bridge_lora_only
METAS=$ROOT/BridgeData/bridge_train_meta_v2.json

rm -rf "$OUT"; mkdir -p "$OUT"
source /home/zx/miniconda3/etc/profile.d/conda.sh
conda activate XVLA
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python peft_train.py \
  --models "$MODEL" \
  --output_dir "$OUT" \
  --train_metas_path "$METAS" \
  --batch_size 1 \
  --learning_rate 5e-5 \
  --learning_coef 1.0 \
  --soft_lr_scale 0.0 \
  --head_lr_scale 0.0 \
  --iters 1000 \
  --freeze_steps 0 \
  --warmup_steps 0 \
  --save_interval 100 \
  --log_interval 20 \
  --seed 0 > "$OUT/train.log" 2>&1
echo "TRAIN_EXIT=$?"
tail -20 "$OUT/train.log"
ls -d "$OUT"/ckpt-* 2>/dev/null
