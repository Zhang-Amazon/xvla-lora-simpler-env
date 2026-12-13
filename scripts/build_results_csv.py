"""Build episodes.csv / results.csv / results_summary.csv from raw evaluation logs.

Raw inputs are the per-episode JSONL files written by the WidowX clients
(`widowx_results.txt`) plus the round-1 Final step list, which was recorded
in the run log because round-1 videos were not retained.

Run from the repository root:
    python scripts/build_results_csv.py
"""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data"

TASKS = {
    "widowx_spoon_on_towel": "T1",
    "widowx_put_eggplant_in_basket": "T2",
}

# Final round 1: only step counts were retained (no videos). Order = episode_id 0..9.
FINAL_ROUND1 = {
    "widowx_spoon_on_towel": [84, 36, 57, 35, 27, 33, 27, 90, 26, 34],
    "widowx_put_eggplant_in_basket": [1200, 29, 1200, 39, 30, 905, 28, 27, 1200, 28],
}

RUNS = [
    ("Base", "formal1", "widowx_spoon_on_towel", "base_spoon.jsonl", "videos/base/spoon"),
    ("Base", "formal1", "widowx_put_eggplant_in_basket", "base_eggplant.jsonl", "videos/base/eggplant"),
    ("Final", "formal2", "widowx_spoon_on_towel", "final_round2_spoon.jsonl", "videos/final/spoon"),
    ("Final", "formal2", "widowx_put_eggplant_in_basket", "final_round2_eggplant.jsonl", "videos/final/eggplant"),
    ("Final-R1", "ablation", "widowx_spoon_on_towel", "r1_spoon.jsonl", "videos/r1/spoon"),
    ("Final-R1", "ablation", "widowx_put_eggplant_in_basket", "r1_eggplant.jsonl", "videos/r1/eggplant"),
]

FIELDS = [
    "model", "run", "task", "episode_id", "init_id", "env_seed", "model_seed",
    "success", "steps", "max_steps", "exception", "duration_sec", "video", "notes",
]


def add_row(rows, model, run, task, episode_id, success, steps, duration="", video="", notes=""):
    rows.append({
        "model": model,
        "run": run,
        "task": task,
        "episode_id": episode_id,
        "init_id": episode_id,
        "env_seed": "default",
        "model_seed": "default",
        "success": int(success),
        "steps": int(steps),
        "max_steps": 1200,
        "exception": "" if success else "timeout(1200)",
        "duration_sec": "" if duration == "" else round(float(duration), 1),
        "video": video,
        "notes": notes,
    })


def main() -> None:
    rows = []

    for model, run, task, fname, video_dir in RUNS:
        with (RAW / fname).open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if "error" in r:
                    # Keep failures of the harness visible rather than dropping them.
                    add_row(rows, model, run, task, r.get("proc_id", ""), False, 1200,
                            notes=f"harness_error: {r['error']}")
                    continue
                video_name = Path(r["output"]).name
                add_row(
                    rows, model, run, task, int(r["proc_id"]),
                    bool(r.get("done")), int(r["steps"]),
                    duration=r.get("duration_sec", ""),
                    video=f"{video_dir}/{video_name}",
                )

    for task, steps_list in FINAL_ROUND1.items():
        for episode_id, steps in enumerate(steps_list):
            add_row(
                rows, "Final", "formal1", task, episode_id,
                steps < 1200, steps,
                notes="round1; video not retained (step count from run log)",
            )

    rows.sort(key=lambda x: (x["model"], x["run"], x["task"], x["episode_id"]))

    with (OUT / "episodes.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    # Per-run / per-task aggregation.
    agg = {}
    for r in rows:
        key = (r["model"], r["run"], r["task"])
        a = agg.setdefault(key, {"n": 0, "succ": 0, "steps": []})
        a["n"] += 1
        a["succ"] += r["success"]
        a["steps"].append(r["steps"])

    with (OUT / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "run", "task", "n_episodes", "n_success",
                         "success_rate", "median_steps", "median_success_steps"])
        order = {"Base": 0, "Final": 1, "Final-R1": 2}
        for (model, run, task), a in sorted(
            agg.items(), key=lambda kv: (order[kv[0][0]], kv[0][1], kv[0][2])
        ):
            succ_steps = [s for s in a["steps"] if s < 1200]
            writer.writerow([
                model, run, task, a["n"], a["succ"],
                f"{a['succ'] / a['n']:.1%}",
                f"{statistics.median(a['steps']):g}",
                f"{statistics.median(succ_steps):g}" if succ_steps else "",
            ])

    # Overall B-SimplerScore table.
    summary = []
    for model, run in [("Base", "formal1"), ("Final", "formal1"),
                       ("Final", "formal2"), ("Final", "combined"),
                       ("Final-R1", "ablation")]:
        line = {"model": model, "run": run}
        for task, short in TASKS.items():
            if run == "combined":
                vals = [r for r in rows if r["model"] == model and r["task"] == task]
            else:
                vals = [r for r in rows if r["model"] == model and r["run"] == run
                        and r["task"] == task]
            n = len(vals)
            k = sum(r["success"] for r in vals)
            line[f"{short}_success"] = k
            line[f"{short}_total"] = n
            line[f"{short}_rate"] = round(100.0 * k / n, 1) if n else ""
        line["B_SimplerScore"] = round(
            (line["T1_rate"] + line["T2_rate"]) / 2, 1
        )
        summary.append(line)

    base_score = next(s["B_SimplerScore"] for s in summary if s["model"] == "Base")
    for s in summary:
        s["delta_vs_Base_pp"] = round(s["B_SimplerScore"] - base_score, 1)

    with (OUT / "results_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    print(f"wrote {len(rows)} episodes")
    for s in summary:
        print(s)


if __name__ == "__main__":
    main()
