"""Kaggle launcher for the v2 pre-flight (PLAN.md phase 3), run once on 2 x T4. No real data.

1. GPU tests (fp16 and torch.compile match the plain path, graph decoding).
2. Speed, memory and MFU of a training step at 1,024 and at 4,096, at several micro-batches
   (131,072 tokens per step in every variant).
3. The real trainer on 2 GPUs: stop at a step, then resume the same run at 4,096.
"""

import glob
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

code = os.path.dirname(sorted(glob.glob("/kaggle/input/**/pyproject.toml", recursive=True))[0])
env = {
    **os.environ,
    "PYTHONPATH": f"{code}/src",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONUNBUFFERED": "1",
    "NCCL_DEBUG": "WARN",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}
py, T0 = sys.executable, time.time()
gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print("code:", code, "| torch", torch.__version__, "| gpus:", gpus, flush=True)
if len(gpus) != 2 or "T4" not in gpus[0]:
    raise SystemExit("this check needs 2 x T4 (push with --accelerator NvidiaTeslaT4)")
ddp = [py, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2"]


def run(title: str, cmd: list[str], timeout: int) -> None:
    print(f"\n===== {title} =====", flush=True)
    try:
        r = subprocess.run(cmd, cwd=code, env=env, timeout=timeout)
        print(f"----- exit code {r.returncode}  ({(time.time() - T0) / 60:.1f} min in)", flush=True)
    except subprocess.TimeoutExpired:
        print(f"----- TIMEOUT after {timeout}s", flush=True)


def bench(config: str, *variants: str) -> list[str]:
    cmd = [*ddp, "scripts/bench.py", config, "--steps", "10", "--warmup", "3"]
    for v in variants:
        cmd += ["--variant", v]
    return cmd


run(
    "GPU tests",
    [py, "-m", "pytest", "tests/test_gpu.py", "tests/test_graph_decode.py", "-k", "not moe",
     "-q", "-s", "-p", "no:cacheprovider"],
    900,
)  # fmt: skip
run(
    "1,024 context, 2 GPUs (baseline = micro-batch 16)",
    bench(
        "configs/v2.yaml",
        "mb32:train.micro_batch_size=32,train.grad_accum_steps=4",
        "mb8:train.micro_batch_size=8,train.grad_accum_steps=16",
        "mb16_chunked_ce:model.ce_chunk_tokens=4096",
    ),
    1500,
)
run(
    "4,096 context, 2 GPUs (baseline = micro-batch 4)",
    bench(
        "configs/v2_long.yaml",
        "mb2:train.micro_batch_size=2,train.grad_accum_steps=16",
        "mb8:train.micro_batch_size=8,train.grad_accum_steps=4",
        "mb4_checkpoint:model.checkpoint_blocks=true",
    ),
    1500,
)

# Random tokens: the loss cannot fall below ln(16384) = 9.7; this checks the machinery only.
rng = np.random.default_rng(0)
for name in ("mix_v2", "mix_v2_long"):
    os.makedirs(f"/tmp/data/{name}", exist_ok=True)
    meta = {"vocab_size": 16384, "bytes_per_token": 4.2, "tokenizer_fingerprint": "synthetic"}
    for split, n in (("train", 3_000_000), ("val", 200_000)):
        rng.integers(0, 16000, n, dtype=np.uint16).tofile(f"/tmp/data/{name}/{split}_0000.bin")
        meta[split] = {"tokens": n, "shards": [{"file": f"{split}_0000.bin", "tokens": n}]}
    with open(f"/tmp/data/{name}/meta.json", "w") as f:
        json.dump(meta, f)

common = [
    "data.data_dir=/tmp/data", "train.out_dir=/tmp/runs", "train.max_steps=60",
    "train.log_interval=10", "train.eval_interval=20", "train.eval_steps=4",
    "train.ckpt_interval=20", "train.snapshot_steps=[]",
]  # fmt: skip
run(
    "trainer: 1,024, stop at step 40",
    [*ddp, "scripts/train.py", "configs/v2.yaml", *common, "train.stop_step=40"],
    1200,
)
run(
    "trainer: resume at 4,096 to step 60",
    [*ddp, "scripts/train.py", "configs/v2_long.yaml", *common],
    1200,
)
run("checkpoint size", ["ls", "-l", "/tmp/runs/v2"], 60)
