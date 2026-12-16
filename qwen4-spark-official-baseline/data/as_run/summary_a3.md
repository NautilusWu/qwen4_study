# Spark baseline: VRB-100 on official checkpoints and official settings

- **Qwen3.8-Flash-Next (NVIDIA FP4-Local, vLLM + MTP 4, xhigh): not run** (stage 0 did not pass)
## Accuracy (locked)

| model | clients | correct | Wilson 95% | public /40 | dev /20 | holdout /40 | wrong | invalid | missing |
|---|---|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B (official FP8, vLLM + MTP 3, xhigh) | 22 | **62/100** | 52–71% | 26 | 13 | 23 | 34 | 4 | 0 |
| Inkling 2 Mini (official, vLLM + DSpark 7, effort 0.99) | 32 | **72/100** | 63–80% | 29 | 15 | 28 | 23 | 5 | 0 |
| Qwen3.8-27B (official BF16, vLLM + MTP 3, xhigh) | 32 | **71/100** | 61–79% | 24 | 16 | 31 | 24 | 5 | 0 |

## Pairs (locked: exact McNemar, Holm over the pairs run; bootstrap 95% of the difference)

| pair | only first / only second | p | Holm p | difference, points (95%) |
|---|---|---|---|---|
| q4 vs inkling | 8 / 18 | 0.0755 | 0.1510 | -10 (-20, +0) |
| q4 vs q27 | 8 / 17 | 0.1078 | 0.1510 | -9 (-19, +0) |

## Time to finish the set (reported)

| model | set wall time h | min per correct | correct per hour | queue empty at h | tail after that h | sum of item times / correct, min | median item time min | max item time h |
|---|---|---|---|---|---|---|---|---|
| q4 | 9.41 | 9.10 | 6.59 | 7.03 | 2.37 | 171.5 | 101.7 | 5.69 |
| inkling | 9.81 | 8.17 | 7.34 | 5.72 | 4.09 | 195.6 | 120.1 | 7.18 |
| q27 | 49.81 | 42.09 | 1.43 | 35.44 | 14.37 | 1168.3 | 849.2 | 30.50 |

## Tokens, speed, energy, memory (reported)

| model | output tokens total | median per item | thinking tokens median | aggregate tok/s | median TTFT s | median TTFO s | per-stream tok/s median | spec. acceptance | tokens/step | GPU kJ per correct | mean W | MemAvailable after load / min GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| q4 | 6,021,471 | 47449 | 46952 | 177.8 | 44.4 | 6081 | 9.9 | 0.462 | 2.39 | 20.3 | 37 | 22.5 / 21.4 |
| inkling | 7,659,735 | 55912 | 54762 | 217.0 | 3.1 | 6882 | 9.4 | 0.452 | 4.17 | 16.2 | 33 | 22.2 / 19.1 |
| q27 | 5,468,116 | 39558 | 38845 | 30.5 | 19962.8 | 50581 | 2.0 | 0.636 | 2.91 | 95.9 | 38 | 17.1 / 15.3 |

Per-stream generation speed by position in the reply (median over 2,048-token steps, tok/s):

| model | 0K–16K | 16K–64K | 64K–128K | 128K–end |
|---|---|---|---|---|
| q4 | 9.7 | 10.9 | 13.0 | 15.6 |
| inkling | 9.8 | 9.8 | 9.9 | 11.8 |
| q27 | 2.7 | 2.8 | 3.3 | 3.4 |

## Budget curves (reported; derived from this run, approximate on vLLM)

Correct answers whose reply used at most B tokens / finished within T minutes (at the run's concurrency).

| model | ≤4K tok | ≤16K tok | ≤32K tok | ≤64K tok | ≤128K tok | all | ≤5 min | ≤15 min | ≤30 min | ≤60 min | ≤120 min | ≤240 min | ≤480 min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| q4 | 6 | 17 | 32 | 42 | 59 | 62 | 2 | 6 | 13 | 26 | 43 | 60 | 62 |
| inkling | 3 | 17 | 33 | 48 | 63 | 72 | 1 | 8 | 14 | 27 | 44 | 64 | 72 |
| q27 | 6 | 20 | 39 | 61 | 70 | 71 | 1 | 2 | 3 | 6 | 9 | 15 | 19 |

## How the others ended (reported)

| model | F01 wrong | F02 window | F03 timeout | F04 empty | F05 format | F06 error | F08 loop tag (on F02) | window hits: zlib tail ratio median |
|---|---|---|---|---|---|---|---|---|
| q4 | 34 | 3 | 0 | 0 | 1 | 0 | 1 | 0.274 |
| inkling | 23 | 3 | 0 | 0 | 2 | 0 | 0 | 0.350 |
| q27 | 24 | 0 | 0 | 4 | 1 | 0 | 0 | - |

## By category and difficulty (reported)

| model | algorithm | error_insufficiency | logic | math | novel_rules | expert | extreme | hard | very_hard |
|---|---|---|---|---|---|---|---|---|---|
| q4 | 13/20 | 18/20 | 13/20 | 12/20 | 6/20 | 22/35 | 5/10 | 10/15 | 25/40 |
| inkling | 14/20 | 20/20 | 14/20 | 17/20 | 7/20 | 24/35 | 7/10 | 11/15 | 30/40 |
| q27 | 15/20 | 20/20 | 15/20 | 16/20 | 5/20 | 28/35 | 8/10 | 9/15 | 26/40 |

## Reference: Part 2 rows (different engine, precision and budget; reported, not compared by test)

- Qwen3.8-27B NVFP4, TensorFold + DFlash2, cap 65,536: 57/100
- Flash Next NVFP4 (local-inference-lab), TensorFold, low effort, cap 65,536: 38/100
- q27 here vs Part 2 Q: only here 19, only Part 2 5

## Runs

- q4: config q4_fp8_nightly_l1; attempts [{"dir": "block", "started": true, "start_error": null, "items_done": 100, "errors": 0, "guard_fired": false, "alive_after": true}]; problems []
  server start 129.4 s; image ['vllm/vllm-openai@sha256:88e0b17b1e873f6a14b69af9977a8ccf7da3e1ed8910c4f15b74b0cde4c308e4']; guard False; container at end true 0
- inkling: config inkling_vllm_l1; attempts [{"dir": "block", "started": true, "start_error": null, "items_done": 100, "errors": 0, "guard_fired": false, "alive_after": true}]; problems []
  server start 183.4 s; image ['vllm/vllm-openai@sha256:88e0b17b1e873f6a14b69af9977a8ccf7da3e1ed8910c4f15b74b0cde4c308e4']; guard False; container at end true 0
- fn: config None; attempts null; problems None
- q27: config q27_bf16_vllm_l1; attempts [{"dir": "block", "started": true, "start_error": null, "items_done": 100, "errors": 0, "guard_fired": false, "alive_after": true}]; problems []
  server start 121.4 s; image ['vllm/vllm-openai@sha256:88e0b17b1e873f6a14b69af9977a8ccf7da3e1ed8910c4f15b74b0cde4c308e4']; guard False; container at end true 0

## A3 report-only references (not tested)

- Qwen4 here 62/100 vs Part 1 E3 vLLM (effort high, cap 65,536, 4 clients, MTP 1, fp8 KV) 47/100: on 100 items only here 25, only E3 10
- 27B main run (32 clients) 71/100 vs A2 (12 clients) 69/100: on 100 items only main 11, only A2 9 (same model and settings run twice: a reference for single-run noise)
