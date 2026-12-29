# What v1 measured, and what v2 does about it

Source: [EXPERIMENTS](https://github.com/KAMALESH0081/tiny-gpt/blob/main/docs/EXPERIMENTS.md) and
[DECISIONS](https://github.com/KAMALESH0081/tiny-gpt/blob/main/docs/DECISIONS.md). Mostly one or two seeds, small models.

## Keep
| v1 result | v2 |
|---|---|
| Muon beat tuned AdamW by 0.016 bits per byte at 18.9M (1.3x to 1.5x fewer tokens for the same loss) | Muon + AdamW for embedding and norms |
| Muon's best rate barely moved with width (0.0082 to 0.0064 from width 128 to 384); it rose about batch^0.33 | set the rate by extrapolation, no sweep |
| Warmup-stable-decay matched cosine, and one stable run serves any length | one run; choose when to decay from the quota left |
| The final decay was worth 8% to 13% of the loss | never skip the decay; keep a snapshot where it starts |
| z-loss, logit cap, ReLU², untied head: no effect | none of them |
| MoE: better per token, 1.2x to 1.55x slower, not better at equal time | dense SwiGLU |
| 8k, 16k, 32k vocabularies tied on stories (not measured on web text) | 16k byte-level BPE |
| `torch.compile` 1.7x to 1.9x faster; micro-batch 16 was best at 18.9M | compile; re-measure micro-batch once |
| Checkpoint and resume across Kaggle sessions worked | same |
| GRPO beat DPO and kept plain replies better | GRPO only |
| int8 weights lost nothing measurable, but gave no speed in PyTorch | int8 kernels belong in the C++/Rust engine |
| A CUDA graph decoded 3.7x faster at batch 1 | reuse for GPU serving |

## Fix
| What went wrong in v1 | v2 |
|---|---|
| Tool calls: 99% right on seen wordings, 67% on new ones | thousands of random tools and many wordings in SFT |
| Tool use broke after a story: no mixed conversations in the data | mixed conversations from the first SFT run |
| GRPO made the model call tools when text was right | reward correct plain replies too |
| DPO without an anchor destroyed the model | not used |
| GRPO crashed on the GPU after a CPU-only smoke test | a short GPU test before every long job |
| The logged validation number was stories only, not the mix | one validation set per source, checked in the first hour |
| Llama-written chat data carries licence questions | no Llama-generated data |
| Stories seemed to cost about 0.05 bits per byte when mixed with web text | accepted: web text is the bulk, stories a small share |

## Not known (v2 takes the risk)
- Whether the learning rate holds at width 768. It was measured up to 384.
- Whether a ~109M model can use tools it never saw.
- MFU at this size. v1 reached about 16% on two T4s.
