# tiny-gpt v2

A ~109M-parameter language model built from scratch, served through an OpenAI-style API so that **LangChain** can use it
with tools you define. Trained once, fully, on Kaggle GPUs.

**Status:** code, data and a GPU pre-flight are done; the long pre-training run is next. No v2 model has been trained yet.

**Builds on [tiny-gpt v1](https://github.com/KAMALESH0081/tiny-gpt)** (18.9M parameters):
[model](https://huggingface.co/Kamalesh0081/tiny-gpt) ·
[Kaggle](https://www.kaggle.com/models/kamal2026/tinygpt) ·
[SFT data](https://www.kaggle.com/datasets/kamal2026/tinygpt-sft-conversations).
v1 did the experiments; v2 uses the winners and does not repeat them.

| Read | For |
|---|---|
| [PLAN.md](PLAN.md) | architecture, hyperparameters, data, phases, GPU hours, risks |
| [LESSONS.md](LESSONS.md) | what v1 measured and what each result means for v2 |

## Goals, in order
1. Call **tools the user defines**, with the right names and arguments.
2. Work with LangChain: `ChatOpenAI(base_url=...)`, `bind_tools`, an agent loop.
3. Handle mixed conversations (a story, then a sum, then a story).
4. **Long context (4,096 tokens), a firm requirement:** room for tool definitions, results and a long history without
   summarizing, and measured to show the model really uses it.
5. Later: fast inference in C++ and Rust.

It will not be a general assistant: expect fluent text and simple tool use, and wrong facts.
