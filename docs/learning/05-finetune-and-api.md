# Phases 5 and 7: what is ready before there is a model

## What was done
- `posttrain/toolgen.py` writes the training conversations, `scripts/prepare_sft_v2.py` turns them into shards.
- `eval/v2_eval.py` and `scripts/eval_sft_v2.py` score a checkpoint on held-out and long conversations.
- `api/openai.py` and `scripts/serve_api.py` speak the OpenAI protocol.

No v2 model exists yet. Everything below was run on CPU with a tiny untrained model, so it shows that the parts
connect, **not** that anything is accurate.

## Checked
| | |
|---|---|
| SFT data, small trial | 2,298 conversations, 453 rows, 99.7% full, longest 4,096 |
| SFT training, 4 steps | loss, four validation sets and checkpoint work |
| Scoring and serving that checkpoint | both run; scores are 0, as expected |
| LangChain `ChatOpenAI` against the server, scripted writer | tool call, result, answer; plain and streaming |

## To understand
- **The model never runs a tool.** It writes a JSON call; the client runs the function and sends the result back.
- **Why one definition of `tools_text`:** the model only knows the exact text it was trained on. A server that formats the
  definitions differently gets worse calls with no error message.
- **Why the call is greedy:** sampling is for variety in prose. An argument has one right value.

## Run it
    python scripts/prepare_sft_v2.py --tokenizer <tok.json> --raw <raw_sft> --out <sft_v2>
    python scripts/train.py configs/sft_v2.yaml train.init_from=runs/v2/last.pt data.data_dir=<parent of sft_v2>
    python scripts/eval_sft_v2.py --checkpoint runs/sft_v2/last.pt --data <sft_v2>
    python scripts/serve_api.py --checkpoint runs/sft_v2/last.pt --tokenizer <sft_v2>/tokenizer.json

## The full SFT data set
105,730 conversations in 16,957 rows of 4,097 tokens (69.5M tokens, of which 23.2M are assistant turns that are trained).
Median length 546 tokens; 10,589 are over 1,024 and 3,890 over 2,048. Two epochs are 4,240 steps, about 2 GPU hours at the
pre-flight's 4,096 speed *(estimate)*.
