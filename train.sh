#!/usr/bin/env bash
# Final training entry point (R3: LoRA on the backbone, frozen interface).
#
#   MODEL=/path/to/X-VLA-WidowX \
#   META=BridgeData/bridge_train_meta_v2.json \
#   OUT=runnings/bridge_lora_only \
#   bash train.sh
#
# Run inside the X-VLA checkout (this file is an overlay; see README).
set -euo pipefail

MODEL="${MODEL:?set MODEL to the 2toINF/X-VLA-WidowX checkpoint directory}"
META="${META:?set META to bridge_train_meta_v2.json}"
OUT="${OUT:-runnings/bridge_lora_only}"

mkdir -p "$OUT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# When this file is copied into an X-VLA checkout, peft_train.py sits at the
# repository root; when run from this overlay repo, it is under train/.
SCRIPT="${TRAIN_SCRIPT:-train/peft_train.py}"
if [ ! -f "$SCRIPT" ]; then
  SCRIPT="peft_train.py"
fi

python "$SCRIPT" \
  --models "$MODEL" \
  --output_dir "$OUT" \
  --train_metas_path "$META" \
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
  --seed 0 2>&1 | tee "$OUT/train.log"
