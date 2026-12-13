"""Generate the pre-registered initial-state list (eval_seeds.csv)."""
from __future__ import annotations

import csv
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "eval_seeds.csv"
TASKS = ["widowx_spoon_on_towel", "widowx_put_eggplant_in_basket"]

rows = []
for task in TASKS:
    for episode_id in range(24):
        if episode_id <= 9:
            split = "formal"
            used_for = "正式评测（Base / Final / R1）"
        elif episode_id <= 19:
            split = "dev"
            used_for = "开发、调参与 checkpoint 选择"
        else:
            split = "reserve"
            used_for = "预留，未使用"
        rows.append({
            "task": task,
            "episode_id": episode_id,
            "split": split,
            "env_seed": "default",
            "init_id": episode_id,
            "init_options": f'{{"obj_init_options": {{"episode_id": {episode_id}}}}}',
            "max_steps": 1200,
            "control_freq_hz": 5,
            "used_for": used_for,
        })

with OUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print(f"wrote {len(rows)} rows -> {OUT}")
