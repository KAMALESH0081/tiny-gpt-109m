# Phase 3: GPU pre-flight

One Kaggle session on 2 x T4, 27 minutes of quota, random tokens in place of data (torch 2.11, fp16, `torch.compile`).
`notebooks/kaggle_preflight/preflight_kaggle.py`.

## Measured
GPU tests: 9 passed (2 MoE tests left out). fp16 and the compiled loss match the plain path; Muon's GPU path matches.

| Context | Micro-batch per GPU | Tokens/s | MFU | Peak memory |
|---|---|---|---|---|
| 1,024 | **16** | **28,483** | 17.2% | 9.75 GB |
| 1,024 | 8 | 27,601 | 16.7% | 5.63 GB |
| 1,024 | 16, chunked loss | 26,903 | 16.3% | 9.73 GB |
| 1,024 | 32 | out of memory | | |
| 4,096 | **4** | **20,635** | 18.8% | 9.75 GB |
| 4,096 | 2 | 20,812 | 18.9% | 5.63 GB |
| 4,096 | 4, block checkpointing | 17,564 | 16.0% | 3.93 GB |
| 4,096 | 8 | out of memory | | |

- The real trainer stopped at step 40 and resumed the same run at 4,096 up to step 60.
- A checkpoint is 922 MB.
- Not tested: a real loss (the data was random), a long session, resuming from a previous kernel's output.

## What it means
| | Steps | Tokens | Hours |
|---|---|---|---|
| Stage 1, 1,024 | 42,000 | 5.51B | ~54 |
| Stage 2, 4,096 | 3,800 | 0.50B | ~7 |

About 60 hours of training, plus a few minutes of setup per session: two weeks of the 30-hour quota. PLAN.md had hoped for
25% MFU (about 41 h); bigger matrices gave only one point over v1's 16%.

## To understand
- **MFU** is the share of the card's peak arithmetic that training uses. About two thirds of a step is the backward pass.
- **Why a bigger context is slower per token:** each token attends to four times as many others, so there is more arithmetic
  per token. The MFU even rises, because attention is one large matrix operation.
- **Why memory does not depend on tokens per step:** gradients are accumulated. Only one micro-batch is in memory at a time.
