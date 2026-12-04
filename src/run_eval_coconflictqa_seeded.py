#!/usr/bin/env python3

import argparse
import os
import random
import runpy
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


DEFAULT_SEED = 42
# 新增四组 每个种子在独立进程评测，模型、数据、lambda 和解码参数沿用原命令。
EXTRA_DECODE_SEEDS = (43, 44, 45, 46)

#新增 --four-extra-seeds 启动评测
def run_extra_seeds(argv):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--four-extra-seeds", action="store_true")
    parser.add_argument("--extra-seeds", nargs="+", type=int, choices=EXTRA_DECODE_SEEDS,
                        default=EXTRA_DECODE_SEEDS, help="Only run the selected additional seeds")
    parser.add_argument("--output_path", required=True, type=Path)
    parser.add_argument("--log_path", required=True, type=Path)
    parser.add_argument("--dkpo-evaluator", type=Path, help="Path to eval_CoConflictQA_dkpo_seeded.py")
    args, forwarded = parser.parse_known_args(argv)
    if args.dkpo_evaluator is not None and not args.dkpo_evaluator.is_file():
        parser.error(f"Cannot find D-KPO evaluator: {args.dkpo_evaluator}")
    if any(arg == "--seed" or arg.startswith("--seed=") for arg in forwarded):
        parser.error("Use --extra-seeds to select seeds in multi-run mode.")
#按顺序为每个种子启动独立子进程
    paths = {}
    for seed in dict.fromkeys(args.extra_seeds):
        prediction = args.output_path.parent / f"seed_{seed}" / args.output_path.name
        log = args.log_path.parent / f"seed_{seed}" / args.log_path.name
        if prediction.resolve() == log.resolve():
            parser.error(f"Prediction and log need different paths: {prediction}")
        if prediction.exists() or log.exists():
            parser.error(f"Outputs already exist for seed {seed}; choose new paths or select other seeds.")
        paths[seed] = (prediction, log)

    for seed, (prediction, log) in paths.items():
        print(f"DECODING SEED {seed}: {prediction}", flush=True)
        prediction.parent.mkdir(parents=True, exist_ok=True)
        log.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "PARAMMUTE_EVAL_SEED": str(seed)}
        if args.dkpo_evaluator is None:
            command = [sys.executable, str(Path(__file__).resolve()), *forwarded]
        else:
            # 新增 D-KPO 调用 
            command = [sys.executable, str(args.dkpo_evaluator.resolve()), *forwarded, "--seed", str(seed)]
        
        with TemporaryDirectory(prefix=".pred_", dir=prediction.parent) as output_dir, \
                TemporaryDirectory(prefix=".log_", dir=log.parent) as log_dir:
            staged_prediction = Path(output_dir) / prediction.name
            staged_log = Path(log_dir) / log.name
            subprocess.run([*command, "--output_path", str(staged_prediction), "--log_path", str(staged_log)],
                           env=env, check=True)
            if not staged_prediction.is_file() or not staged_log.is_file():
                raise RuntimeError(f"Missing prediction or log for seed {seed}")
            staged_prediction.replace(prediction)
            staged_log.replace(log)


# 新增 --four-extra-seeds 启动四次评测。
if __name__ == "__main__" and "--four-extra-seeds" in sys.argv[1:]:
    try:
        run_extra_seeds(sys.argv[1:])
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Extra decoding seed run failed: {error}") from None
    raise SystemExit(0)

import numpy as np
import torch

#  单次评测的种子
# seed = int(os.environ.get("PARAMMUTE_EVAL_SEED", "42"))
# 加入随机种子测试之后的代码
seed = int(os.environ.get("PARAMMUTE_EVAL_SEED", str(DEFAULT_SEED)))

print("=" * 70)
print(f"PARAMMUTE_EVAL_SEED={seed}")
print("=" * 70)

random.seed(seed)
np.random.seed(seed)

torch.manual_seed(seed)

if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# Keep the official evaluator unchanged.
runpy.run_path(
    "src/3_evaluate/eval_CoConflictQA.py",
    run_name="__main__",
)
