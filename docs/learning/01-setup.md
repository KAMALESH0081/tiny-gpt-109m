# Phase 1: code and config

## What was done
- Copied `src/`, `tests/`, `scripts/`, `configs/` and project files from v1 (commit 0a41f9d).
- Added `configs/v2.yaml` (1,024 context) and `configs/v2_long.yaml` (4,096), one run in two stages.
- Added `train.stop_step`, `prepare_data.py --max-chars`, and a fix so `metrics.csv` stays aligned when a resumed run has
  other validation sets.

## Measured (CPU)
| | |
|---|---|
| Parameters | 108.94M (embedding 12.58M, attention 22.02M, SwiGLU 74.32M) |
| Tests | 402 passed, 11 skipped (need a GPU) |
| KV cache, fp16 | 14 KiB per token, 56 MiB for 4,096 tokens |

Not measured: speed, GPU memory, MFU, anything at full size beyond building the model.

## To understand
- **Why 4,096 needs no new weights:** RoPE rotates q and k by an angle that depends on position. The table is computed from
  the config and is not in the checkpoint, so a checkpoint trained at 1,024 loads into a 4,096 model.
- **Why the RoPE base goes up:** a higher base makes the rotations slower, so far positions look less unfamiliar to what was
  learned at 1,024.
- **Why context costs compute:** every token attends to all earlier ones. Per token, training costs about 6N for the weights
  (654 MFLOPs) plus about 132 MFLOPs of attention at 1,024, and four times that attention at 4,096.
- **Why tokens per step stay fixed:** the schedule and the learning rate were chosen per step of 131,072 tokens.

## Run it
With v1's environment and `src` on the path (Git Bash, from the project folder):

    export PYTHONPATH="$PWD/src"
    ../nano_gpt/.venv/Scripts/python.exe -m pytest
    ../nano_gpt/.venv/Scripts/python.exe scripts/model_summary.py configs/v2.yaml
