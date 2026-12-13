#!/usr/bin/env python3
"""Evaluate a running X-VLA inference server on one WidowX task.

The model server is started separately (see README):
    python deploy.py --model_path MODEL [--LoRA_path CKPT] --port 8000

This wrapper selects the official WidowX client for the task and forwards the
episode range. Each episode uses SimplerEnv's `obj_init_options.episode_id`
as the pre-registered initial state.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

TASKS = {
    "widowx_spoon_on_towel": "client_spoon.py",
    "T1": "client_spoon.py",
    "widowx_put_eggplant_in_basket": "client_eggplant.py",
    "T2": "client_eggplant.py",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="WidowX closed-loop evaluation")
    parser.add_argument("--task", required=True, choices=sorted(TASKS))
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--start-id", type=int, default=0)
    parser.add_argument("--server-ip", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    repo = Path(__file__).resolve().parent
    client = repo / "eval" / TASKS[args.task]
    if not client.exists():
        parser.error(f"client not found: {client}")

    cmd = [
        sys.executable, str(client),
        "--server_ip", args.server_ip,
        "--server_port", str(args.server_port),
        "--start_id", str(args.start_id),
        "--num_episodes", str(args.episodes),
        "--output_dir", args.output_dir,
    ]
    print("running:", " ".join(cmd), flush=True)
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
