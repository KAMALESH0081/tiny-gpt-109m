"""Kaggle launcher for the one v2 pre-training run (PLAN.md phase 4), 2 x T4.

Inputs: the code dataset, the output of the data kernel (mix_v2, mix_v2_long, tokenizer) and, from
the second session on, this kernel's own previous output (runs/v2/last.pt).

Each session trains for MAX_MINUTES and stops with a checkpoint; pushing again continues. Until
step train.stop_step it uses configs/v2.yaml, after that configs/v2_long.yaml (4,096 context).

Push (from the project folder):
    kaggle kernels push -p notebooks/kaggle_train --accelerator NvidiaTeslaT4
FIRST session: MAX_MINUTES = 90 (step 1,000 = 131M tokens is about 77 min in), then check the log
against the stop rule (PLAN.md section 5).
LATER sessions: add "kamal2026/tinygpt-v2-train" to kernel_sources, set RESUME = True and raise
MAX_MINUTES: at most 690 (Kaggle stops a session at 12 h), and at least 30 minutes less than the
GPU quota left (`kaggle quota`).
"""

import glob
import os
import shutil
import subprocess
import sys

MAX_MINUTES = 90  # training time of THIS session; edit before every push
RESUME = False  # True from the second session on: then a missing checkpoint is an error
RUN = "v2"
INPUT, WORK = "/kaggle/input", "/kaggle/working"


def find_one(pattern: str) -> str:
    hits = sorted(glob.glob(f"{INPUT}/**/{pattern}", recursive=True))
    if not hits:
        raise SystemExit(f"{pattern} not found under {INPUT}; attach it in kernel-metadata.json")
    return hits[0]


code = os.path.dirname(find_one("pyproject.toml"))
sys.path.insert(0, f"{code}/src")
import torch  # noqa: E402

from tinygpt.config import load_config  # noqa: E402

# Restore the previous session's run.
runs = f"{WORK}/runs/{RUN}"
for ck in glob.glob(f"{INPUT}/**/runs/{RUN}/last.pt", recursive=True):
    if not os.path.exists(runs):
        shutil.copytree(os.path.dirname(ck), runs)
        print("restored:", ck, flush=True)
if os.path.exists(f"{runs}/last.pt") != RESUME:
    found = "was not" if RESUME else "was"
    raise SystemExit(f"RESUME is {RESUME} but a previous checkpoint {found} found")

step = 0
if os.path.exists(f"{runs}/last.pt"):
    step = torch.load(f"{runs}/last.pt", map_location="cpu", weights_only=True, mmap=True)["step"]
stage1 = load_config(f"{code}/configs/v2.yaml")
config = "v2.yaml" if step < stage1.train.stop_step else "v2_long.yaml"
cfg = load_config(f"{code}/configs/{config}")
dataset = cfg.data.dataset
print(f"step {step:,} -> configs/{config}, data {dataset}", flush=True)

# Shards read from the input mount are slow (v1: 4k tok/s): copy them to local disk first.
src = os.path.dirname(find_one(f"{dataset}/meta.json"))
if not os.path.exists(f"/tmp/{dataset}"):
    shutil.copytree(src, f"/tmp/{dataset}")

n_gpu = torch.cuda.device_count()
if n_gpu == 0:
    raise SystemExit("No GPU in this session.")
args = [
    f"{code}/scripts/train.py", f"{code}/configs/{config}", "data.data_dir=/tmp",
    f"train.out_dir={WORK}/runs", f"train.max_minutes={MAX_MINUTES}",
]  # fmt: skip
ddp = ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={n_gpu}"]
env = {
    **os.environ,
    "PYTHONPATH": f"{code}/src",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONUNBUFFERED": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}
cmd = [sys.executable, *(ddp if n_gpu > 1 else []), *args]
print("running:", " ".join(cmd), flush=True)
sys.exit(subprocess.run(cmd, env=env).returncode)
