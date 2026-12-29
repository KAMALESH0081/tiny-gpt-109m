"""Kaggle launcher (CPU, internet on): builds the v2 shards with scripts/build_v2_data.py.

The tokenizer comes with the code dataset, so the shards match the ones built anywhere else. The
output (mix_v2, mix_v2_long) is attached to the training kernels, so nothing is uploaded from home.
"""

import glob
import os
import shutil
import subprocess
import sys

code = os.path.dirname(sorted(glob.glob("/kaggle/input/**/pyproject.toml", recursive=True))[0])
root = "/kaggle/working/v2"
os.makedirs(f"{root}/tokenizer", exist_ok=True)
shutil.copy(f"{code}/tok16k_v2.json", f"{root}/tokenizer/tok16k_v2.json")
env = {
    **os.environ,
    "PYTHONPATH": f"{code}/src",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONUNBUFFERED": "1",
}
cmd = [sys.executable, f"{code}/scripts/build_v2_data.py", "--root", root, "--workers", "4"]
subprocess.run(cmd, env=env, check=True)
# The mixes are hard links of the parts: drop the second names, or the output would hold both.
shutil.rmtree(f"{root}/parts")
shutil.rmtree(f"{root}/raw", ignore_errors=True)
subprocess.run(["du", "-sh", f"{root}/mix_v2", f"{root}/mix_v2_long"])
