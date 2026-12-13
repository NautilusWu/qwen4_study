# Part 1: Qwen4-35B-A3B (FP8) on one DGX Spark: SGLang generates 1.6 times faster, but on hard problems vLLM and SGLang tie per correct answer

Qwen4-35B-A3B came out on 2026-12-03, and vLLM and SGLang both shipped day-0 images for it. This part runs the official FP8 checkpoint on one DGX Spark (GB10, 128 GB unified memory) and asks two questions:
1. Which engine, with which speculative-decoding setting, generates fastest for one user? (**E2**, short public prompts.)
2. Does the faster one also reach **correct answers** faster on hard problems? (**E3**, the 100 problems of VRB-100.)

Both tests were locked before they ran (sha256, [PREREGISTRATION.md](PREREGISTRATION.md)). The main measure of E3 is **minutes per correct answer**: all time, wrong answers included, divided by the number of correct answers.

This is the first part of a new series on Qwen4; the earlier series on Qwen3.8 is at https://github.com/NautilusWu/qwen3.8_study.

## Results

**E2: generation speed, one request at a time** (30 public test prompts x 3 passes, 2026-12-05/06):

| Engine and setting | Generation speed (tok/s) |
|---|---|
| **SGLang + DFlash2 drafter** | **72.4** |
| vLLM + MTP, 1 draft token | 44.8 |
| *reference: Qwen3.8-27B NVFP4 with its DFlash2 drafter on TensorFold 0.6.0 (the Qwen3.8 series' setup)* | *56.9* |

**E3: the 100 VRB-100 problems, 4 requests at a time, the model card's sampling** (2026-12-06/07):

| Engine and setting | Correct | Answered wrong | No valid answer | Hours of item time | Minutes per correct answer |
|---|---|---|---|---|---|
| vLLM + MTP 1 | 47/100 | 16 | 37 | 42.55 | 54.3 |
| SGLang + DFlash2 | 44/100 | 12 | 44 | 37.62 | 51.3 |

| Claim (locked before the run) | Result | Verdict |
|---|---|---|
| E2: one engine generates faster (ratio >= 1.05 and 95% interval above 1) | SGLang / vLLM = 1.616 (1.457-1.800, 29 prompts) | **SGLang first** |
| E3: the two differ in accuracy (exact McNemar, p < 0.05) | 9 problems only vLLM got right, 6 only SGLang; p = 0.61; SGLang - vLLM = -3.0 points (-11.0 to +5.0) | not confirmed |
| E3: one is faster per correct answer (same rule as E2) | vLLM / SGLang = 1.059 (0.868-1.280) | not confirmed |
| E3: recommendation (the faster one, unless significantly less accurate) | neither is faster, neither is more accurate | **tie** |

![Generation speed per request in three situations](figures/speed_by_situation.png)

*The first group is E2's locked score and ratio (per prompt, then the geometric mean). The other two groups count only requests with at least 3 streamed chunks (see "Measurement problems"), and their ratios are ratios of the two engines' geometric means.*

![Correct answers against minutes per correct answer](figures/e3_accuracy_vs_time.png)

## Why the speed lead did not carry over

Per correct answer, the time ratio of 1.059 splits into three parts (computed after the run, not a tested result):
- **SGLang was only 20% faster per output token** in E3 (item time per output token, ratio 1.202; its streaming speed per request was 1.27 times vLLM's), against 46% at 4 requests on E2's short prompts and 62% one request at a time. DFlash2 drafts 7 tokens per step; on these long answers each verification step produced 3.2 tokens (3.3-3.5 on E2's prompts). vLLM's single MTP draft gave 1.8.
- **SGLang wrote 6% more tokens** (4.19 against 3.94 million) and hit the 65,536-token cap on 43 problems against 37.
- **SGLang got 3 fewer problems right** (44 against 47; not a significant difference).

1.131 (item time) / 1.068 (correct answers) = 1.059. With wide intervals both ways, the two setups are a tie on this kind of work.

![How the replies ended](figures/e3_outcomes.png)

**Most misses were not wrong answers.** Of the problems without a correct answer, 37 of 53 (vLLM) and 43 of 56 (SGLang) were still reasoning when they reached the 65,536-token cap. The loop detector of the Qwen3.8 series (Part 7) fired on none of them, and the last 8,000 characters compress like ordinary text (zlib ratio 0.20-0.45), so these replies were not stuck repeating. The model card suggests up to 262,144 reasoning tokens; we did not test that.

## Practical settings

Both setups on the day-0 images, one command each in [REPRODUCE.md](REPRODUCE.md):
- **One user, interactive, short tasks:** SGLang with the DFlash2 drafter. It is 1.6 times faster per request, prefills long prompts faster (128K tokens: 29 s to the first token against 40 s) and leaves more memory free (about 31 GiB against 23 GiB).
- **Several requests at once on long, hard reasoning:** no measured difference per correct answer. vLLM starts in about 2-3 minutes against about 5, and its FP8 KV cache holds about 1.1 million tokens against about 0.3 million for SGLang's BF16 cache in this setup.

## Other findings (reported only, not tested)

- **Speculative-decoding settings (E2a, 10 tuning prompts, one pass each).**
  - vLLM: MTP off 29.7 tok/s, 1 draft 45.7, 2 drafts 46.0, 3 (the recipe's value) 42.2, 4 drafts 36.4; 5 drafts did not start (assertion "QSA ring capacity 12 must divide the attention block size 2176"). The locked rule picked MTP 1 (within 2% of the best, fewer drafts). Turning on FlashInfer autotuning changed nothing measurable (0.987 times).
  - SGLang: NEXTN off 28.4, 1 step 48.7, 2 steps 49.1, 3 (the cookbook's value) 45.6, 4: 40.4, 5: 35.6; **DFlash2 71.9**. DFlash2 worked on the day-0 image although the cookbook said it needed a change not yet in that image.
- **KV cache precision differs by setup, as the engines chose it:** vLLM FP8 (the recipe says GB10 does not support NVFP4 KV); SGLang FP4 by default, but **BF16 with DFlash2**. So E2 and E3 compare whole setups, not engines alone.
- **Long context (E2, one request, 3 passes):** prefill about 3,200 tok/s on vLLM and 4,300-4,700 on SGLang, against 1,200-1,900 for the 27B reference. Generation stayed level from 8K to 128K tokens on both.
- **Four requests at once (E2, short prompts):** total throughput 94 tok/s (vLLM), 121 (SGLang), 136 (27B reference, whose replies were about three times longer, so this number is not comparable).
- **Against the Qwen3.8-27B reference on VRB-100** (greedy decoding, another engine, 40-minute limit; [data/e3_reference_27b_items.csv](data/e3_reference_27b_items.csv)): the 27B got 56/100. Both Qwen4 setups got fewer, most of all on the "novel rules" category (vLLM 2/20, SGLang 1/20, 27B 7/20). Different model, different decoding, one run each: a hint, not a result.
- **MTP is not text-identical under greedy decoding (E1).** On 10 prompts, MTP on and off gave different text 10/10 on both engines, with the same checker results. A repeat control showed why it is hard to say more: SGLang's greedy output already differs between two runs on the same server; vLLM's reruns differ rarely and late, while MTP on/off differs early, at the same positions every time.
- **Energy per correct answer (E3):** 26.1 kJ (vLLM) and 23.6 kJ (SGLang).

## Measurement problems we found

- **Tool-call replies without streamed thinking** arrive in 1-2 chunks, so their generation speed is meaningless (none, or 600,000+ tok/s). The locked E2 ranking was safe (it takes the median of 3 passes per prompt): counting only requests with at least 3 chunks gives the same 1.616. Two locked side tables were inflated; this README uses the corrected values (vLLM 4-request per-stream speed 24.6, not 34.7). E3 used the 3-chunk rule from the start.
- **vLLM's three E2 passes differed:** 45.1, 37.8 and 45.0 tok/s at the same GPU clock. We did not find out why. SGLang's were 69.9, 73.2, 73.6.

## Conditions

- **Machine:** one DGX Spark (GB10), kernel 7.0.0-1019-nvidia, driver 580.178.04, single user. Display off (no active monitor in every check), no other model server on the GPU.
- **Model:** `Qwen/Qwen4-35B-A3B-FP8` @`7e689cc8aa1658cac9c3186dacd502852f312385`, context 163,840.
- **vLLM:** day-0 image `vllm/vllm-openai@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67` (0.1.dev26393+gf247de72b), the recipe's DGX Spark flags, MTP 1.
- **SGLang:** day-0 image `lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf` (0.5.24.dev1+gcd1dc28), the cookbook's DGX Spark FP8 flags, drafter `RadixArk/Qwen4-35B-A3B-Dflash2` @`cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` (block 8, block verification, memory fraction 0.65).
- **Sampling:** the model card's thinking settings (temperature 1.0, top_p 0.95, top_k 20), `reasoning_effort` high. Same seed per prompt on both engines.
- **E2:** output cap 32,768 tokens, 40 minutes per request, a random line at the top of every request so no prefix is reused. Three passes in a Latin-square order (vLLM, SGLang, reference), one fresh server per block, 9 hours in one session.
- **E3:** VRB-100 v1.0.0: 40 public problems (in [tasks/vrb100_public/](tasks/vrb100_public/)) and 60 private ones. System prompt and strict scoring of VRB: one final line `FINAL: <JSON>`, compared exactly. Cap 65,536 tokens, 90 minutes per problem (never reached; the longest took 48 minutes), 4 requests at a time. Blocks in ABBA order (vLLM, SGLang, SGLang, vLLM; 50 problems each), 21 hours in one session.

## Limitations

- **Day-0 images.** Neither engine had a mainline release with Qwen4 support yet. Released versions may be faster or slower. A short recheck is planned once they ship.
- **Two engines only.** TensorFold and TokenSpeed also announced Qwen4 support; they were left for a later part.
- **One E3 run with random sampling, 100 problems.** The accuracy interval spans -11 to +5 points and the time ratio 0.87 to 1.28. Only large differences could be detected: with 20 discordant problems, 15:5 would be needed for p < 0.05.
- **Whole setups, not engines:** the KV cache precision (FP8 against BF16) and the speculative method (MTP against DFlash2) differ.
- **Times are measured with 4 requests sharing the GPU,** and which problems ran side by side differs between the engines.
- **The 65,536-token cap cut off about 40% of the replies,** far below the 262,144 tokens the model card suggests. Scores at a higher cap could differ.
- **Not VRB's registered protocol** (greedy, 8,192 tokens, 300 s, one at a time). VRB's 40 public problems may be in training data; public and private scores were similar here (vLLM 16/40 and 31/60, SGLang 19/40 and 25/60).

## The task sets

- **Speed prompts ([prompts/](prompts/)):** 40 short prompts (code, math, English writing, Chinese, tool calls; 10 for tuning, 30 for testing) and 12 long-context prompts (log, code base, table, meeting notes at about 8K, 32K and 128K tokens), all public, with program-computed answers and checks. The checks only catch broken output; they are not a quality score.
- **VRB-100 v1.0.0:** the author's own set of 100 verifiable reasoning problems in five categories (math, logic, algorithms, novel rules, error and sufficiency). The 40 public problems are adapted from openly licensed sources and are included here with their licences ([tasks/vrb100_public/LICENSES.md](tasks/vrb100_public/LICENSES.md)). The 60 private problems (dev 20, holdout 40) were never sent to any cloud model; this repository has only their ids and per-problem results, no text, no model output and no hash of either.

## Files

| Path | Content |
|---|---|
| [PREREGISTRATION.md](PREREGISTRATION.md) | the six locked plans (E0, E0b, E1, its repeat control, E2, E3): hashes, rules, results, deviations |
| [REPRODUCE.md](REPRODUCE.md) | recompute every number without a GPU; start both setups; rerun E2 and the public part of E3 |
| [data/e2_requests.csv](data/e2_requests.csv) | every E2 request (tuning and test): engine, pass, prompt id, tokens, timings, speed, check result |
| [data/e2_blocks.csv](data/e2_blocks.csv), [data/e2a_selection.json](data/e2a_selection.json), [data/e2b_run.json](data/e2b_run.json) | E2 blocks (start-up, memory, acceptance, concurrency runs), the setting selection, the run order |
| [data/e3_items.csv](data/e3_items.csv) | every E3 problem on both engines by VRB id: result, tokens, times, finish reason, loop flag and zlib ratio for capped replies |
| [data/e3_blocks.csv](data/e3_blocks.csv), [data/e3_run.json](data/e3_run.json) | E3 blocks and the problem order |
| [data/e3_reference_27b_items.csv](data/e3_reference_27b_items.csv) | the Qwen3.8-27B reference run on VRB-100 |
| [data/e1_compat.json](data/e1_compat.json) | the day-0 compatibility check and the greedy repeat control |
| [data/tests_preregistered.json](data/tests_preregistered.json), [data/reported_only.json](data/reported_only.json) | the locked tests; every other number in this README |
| [tasks/vrb100_public/](tasks/vrb100_public/) | the 40 public VRB-100 problems, keys, system prompt, licences |
| [prompts/](prompts/) | the public speed prompts and the scripts that built and verified them |
| [code/](code/) | the measuring harness, the E1-E3 runners and analyses as run ([differences](code/AS_RUN_DIFFERENCES.md): local paths only); written for this repository: `tables.py`, the public VRB runner and scorer, `e2_speed/speed_3chunks.py` |
| [figures/](figures/) | the three figures and the script that draws them |
| [scripts/recheck.sh](scripts/recheck.sh) | recompute every table and test and compare with `data/` |

Code: MIT ([LICENSE](LICENSE)). The VRB problems keep their own licences (CC BY-SA 4.0, CC BY 4.0, Apache 2.0; see [LICENSES.md](tasks/vrb100_public/LICENSES.md)).

**Next:** [Part 2](../qwen4-spark-vs-qwen38/) runs Qwen3.8-27B and Qwen3.8-Flash-Next under E3's conditions on VRB-100 and compares them problem by problem with this part's two Qwen4 rows.
