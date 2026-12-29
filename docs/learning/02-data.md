# Phase 2: tokenizer and data

`scripts/build_v2_data.py`: one raw file at a time, download, clean, tokenize, delete. It ran on Kaggle (CPU, about
1 h 40 min) with the tokenizer trained locally.

## Measured
| Mix | Source | Train tokens | Val tokens | Documents | Bytes/token |
|---|---|---|---|---|---|
| `mix_v2` | FineWeb-Edu, files 000 to 006 | 5,509,519,661 | 27,406,308 | 5,112,672 | 4.242 |
| `mix_v2` | TinyStories | 391,699,351 | 1,992,630 | 1,799,240 | 4.052 |
| `mix_v2_long` | FineWeb-Edu long pages, files 007 and 008 | 690,741,981 | 3,521,684 | 168,868 | 4.147 |
| `mix_v2_long` | books | 112,320,524 | 2,886,836 | 1,176 | 3.945 |

- 1,024 stage: 5.90B tokens for 5.51B needed, so no document repeats.
- 4,096 stage: 803M tokens for 498M needed.
- Long pages (8,000 characters or more) are 12% of the documents.
- Exact duplicates within a file are dropped. Duplicates **across** files are not looked for.

## To understand
- **Bytes per token** is how much text one token covers. Books are harder than web pages for this tokenizer.
- **Why separate validation sets:** stories compress far better than web text; one mixed number would hide either.
- **Why bits per byte and not loss:** v1 and v2 have different tokenizers, so only a per-byte number compares them.
- **Why books were reflowed:** Gutenberg text breaks lines every 70 characters or so. A model trained on it would learn
  to break lines there too.

## Checked on the real shards (CPU)
A second, local run of the build gave the same token counts. A 0.75M-parameter model ran 6 steps on `mix_v2`, stopped,
and resumed with `configs/v2_long.yaml` on `mix_v2_long` at 4,096; all four validation sets were logged.
