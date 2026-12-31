# DFlash2 drafter for Qwen4-35B-A3B, trained further for long reasoning

A speculative-decoding drafter for [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). It is [RadixArk's DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) with the weights trained further on text the model wrote itself, most of it long reasoning. It only proposes tokens; the target model accepts or rejects each one, so it changes the speed and not what the model writes.

- **Same architecture, size and format** as RadixArk's drafter (`config.json` is unchanged), so it can take its place. We used it with vLLM in the two recipes below; other engines were not tested.
- **Download:** [nw1212/Qwen4-35B-A3B-DFlash2-long-reasoning](https://huggingface.co/nw1212/Qwen4-35B-A3B-DFlash2-long-reasoning) on Hugging Face; commands in [recipes/](../README.md).
- **For long reasoning.** On general answers it is as fast as the original, not faster.
- **Do not measure its speed on the 21 VRB-100 problems it was trained on** (listed below). It has memorized those texts.

## Speed

One DGX Spark, one request at a time, temperature 1.0, top_p 0.95, top_k 20, thinking at `xhigh`. All texts are ones it was not trained on. VRB-100 is our own set of 100 hard reasoning problems, 40 of them public.

| Where | Against | Result |
|---|---|---|
| [Alssndr0's vLLM recipe](https://github.com/Alssndr0/qwen4-35b-a3b-spark-vllm) of 2026-12-22, 28 contexts from 14 public VRB-100 problems, two server starts each | the drafter and settings the recipe ships with | **1.033 times the tokens per second** (95% interval 1.013-1.054), 12 of 14 problems faster |
| B2-opt (the same author's recipe of 2026-12-11 with a faster output head and read-ahead), the same 14 problems | RadixArk's drafter with its best settings | 1.043 times (1.034-1.052), 14 of 14; simulated steps times the measured time per step |
| B2-opt, general answers on 25 topics | the same | 1.004 times (1.001-1.007) |

On all 100 problems the first recipe with this drafter wrote about 180 tokens per second, 3.9 times the official FP8 checkpoint on vLLM: [this part](../../README.md).

## Use

Patches and instructions for both recipes: [recipes/](../README.md). The settings we chose on separate validation texts:

| Setting | Recipe of 2026-12-22 | Recipe of 2026-12-11 / B2-opt |
|---|---|---|
| `MBX_DFLASH_DRAFT_SCALE` | 1 | 1.2 |
| `VP_CUT_TAU` | `0.12,4:0.15` | `0.18,4:0.15` |
| `VP_DRAFT_PAIR` | 0.7 | - |
| `VP_DRAFT_TOP_P` | 0.92 | - |

## Training

- **Base:** `RadixArk/Qwen4-35B-A3B-Dflash2` at `cb9d9b21` (`model.safetensors` sha256 `50dd263e...`). All weights but `fc.weight` were trained; this file is 15% base and 85% trained, BF16.
- **Text:** written by Qwen4-35B-A3B itself: 126 replies to 21 public VRB-100 problems (7.2 million tokens) and 219 replies to general prompts in English and Chinese (0.68 million tokens: code, debugging, explanations, mathematics, writing, text work, planning, logic).
- **Inputs:** the five target layers the drafter reads and the target's 20 best tokens at every position, recorded while the NVFP4 target of B2-opt read the texts.
- **Objective:** the expected number of verification steps of a whole text under block verification at temperature 1.0, top_k 20, top_p 0.95. Training with cross-entropy made the drafter slower.
- 3,700 steps of 4,096 start positions, AdamW, learning rate 1e-4, 1 h 57 min on one DGX Spark. One run, one seed.

## Limits

- **Trained on these VRB-100 problems:** VRB-P001, 002, 004, 005, 009, 011, 012, 013, 016, 017, 018, 021, 022, 025, 026, 027, 029, 033, 034, 035, 037. On them it looks 1.115 times faster instead of 1.043.
- Only 21 different reasoning problems: more varied training text would probably help.
- Not measured: greedy decoding, two or more requests at once, long documents in the prompt, code.

`model.safetensors`: 790,326,352 bytes, sha256 `6b3c8798cad72f1a8221a54057aa36436d8a3cb155cb66e31eb6ef3c68d3c17b`.

Licence: Apache-2.0, like the base drafter by RadixArk. Changes: the weights were trained further as described above.
