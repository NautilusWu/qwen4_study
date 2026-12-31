# Part 3: Each model as its makers ship it, on one DGX Spark: Inkling 2 Mini 72, Qwen3.8-27B 71 and Qwen4-35B-A3B 62 of 100 hard problems; no difference confirmed, and the two mixture-of-experts models finish about five times faster

[Part 2](../qwen4-spark-vs-qwen38/) compared setups at a 65,536-token cap. This part removes the limits and asks what each model does on one DGX Spark (GB10, 128 GB unified memory) when it is run the way its makers publish it:

- the official checkpoint, at the highest precision that fits in memory;
- the official serving recipe, all on one engine (the same vLLM nightly image);
- the highest thinking level;
- no output cap: the whole 262,144-token window;
- as many requests at once as the machine sustains (the time measure is the time to finish the whole set).

The problems are VRB-100, as in Parts 1 and 2. A main plan and three addenda were locked before their runs (sha256, [PREREGISTRATION.md](PREREGISTRATION.md)). The main measure is **correct answers**; the **time to finish the set** and the **minutes per correct answer** (wall time divided by correct answers) are reported.

## Results

**VRB-100, one run per row, the model cards' sampling, highest thinking level, 262,144-token window** (2026-12-11 to 12-16):

| Model and setup | Clients | Correct (Wilson 95%) | Set finished in | Minutes per correct answer | Output tokens per correct answer |
|---|---|---|---|---|---|
| **Inkling 2 Mini**, official NVFP4 + MXFP8, vLLM + DSpark 7 drafts, effort 0.99 | 32 | **72/100** (63–80%) | 9.81 h | **8.2** | 106,385 |
| **Qwen3.8-27B**, official BF16, vLLM + MTP 3 drafts, `xhigh` | 32 | **71/100** (61–79%) | 49.81 h | 42.1 | 77,016 |
| Qwen3.8-27B, the same setup again with 12 clients (addendum A2) | 12 | 69/100 (59–77%) | 47.57 h | 41.4 | 76,352 |
| **Qwen4-35B-A3B**, official FP8, vLLM + MTP 3 drafts, `xhigh` (addendum A3) | 22 | **62/100** (52–71%) | 9.41 h | 9.1 | 97,121 |
| Qwen3.8-Flash-Next, NVIDIA FP4-Local (addendum A1) | – | **not run**: the server never started ([FLASH_NEXT.md](FLASH_NEXT.md)) | | | |

The last column was computed after the runs (all output tokens divided by correct answers); it was not in the plans.

| Claim (locked before the run) | Result | Verdict |
|---|---|---|
| Inkling and the 27B differ in accuracy (main plan: exact McNemar test, Holm correction over the pairs run; with Flash Next missing, one pair) | 10 problems only Inkling got right, 9 only the 27B; p = 1.00. Difference +1 point (95% paired bootstrap: −8 to +10) | **not confirmed** |
| Qwen4 differs from Inkling, or from the 27B (addendum A3: the same test, Holm over the two pairs run) | Against Inkling: 8 only Qwen4, 18 only Inkling, p = 0.076 (Holm 0.15), −10 points (−20 to 0). Against the 27B: 8 against 17, p = 0.108 (Holm 0.15), −9 points (−19 to 0) | **not confirmed** |
| 12 clients instead of 32 change the 27B's time to finish the set (addendum A2: faster if wall time ≤ 0.90× and throughput ≥ 1.10×, slower if the reverse) | Wall time 0.955×, throughput 1.009× (30.8 against 30.5 tok/s) | **neither**: one run each cannot tell |

![Correct answers against minutes per correct answer](figures/accuracy_vs_time.png)

## What this means

- **No accuracy difference is confirmed.** The same 27B setup, run twice, differed on 20 problems (11 solved only by the first run, 9 only by the second). With 100 problems and one run per setup, gaps of about 10 points cannot be separated from that noise; Qwen4's −9 to −10 points is the largest gap here and still does not pass.
- **Time is where the setups differ.** The two mixture-of-experts models (3.4B and 3B active parameters per token) finished the 100 problems in 9.4–9.8 hours. The dense 27B in BF16 took 49.8 hours. Per correct answer: 8.2 minutes (Inkling), 9.1 (Qwen4), 42.1 (27B).
- **The 27B needs the fewest tokens, Inkling the most:** 77,016 output tokens per correct answer against 106,385 (Qwen4 97,121). The 27B loses on speed, not on token count: with 32 clients (about 10 requests generating at a time), each of its streams generated about 2-3 tokens per second, against about 10 for the other two.
- **Long thinking pays off on these problems.** Correct answers that needed more than 65,536 output tokens: Inkling 24, Qwen4 20, the 27B 10 ([figure](figures/budget_curves.png)). For Qwen4, Part 1 measured 47/100 at its default thinking level with a 65,536-token cap; here it scored 62 (25 problems only here, 10 only in Part 1; several conditions differ, so this was not tested).

![Correct answers by reply length](figures/budget_curves.png)

## Qwen4: 22 clients were more than this start's KV cache could hold (found after the run)

- **The client rule** (written in advance for this model): the smaller of the stage-0 scan's choice (32) and the KV cache size divided by 65,536 tokens per problem. At stage 0, vLLM reported 1,495,657 tokens of KV cache, so 22 clients.
- **The KV cache was smaller at the next start.** The same config reported 1,402,290 tokens (smoke test), 1,495,657 (stage 0) and 1,353,812 (the VRB run). With 1,353,812 the rule would have given 20.
- **Each request held a fixed share of the cache from its first token.** Qwen4 mixes 30 linear-attention (Gated DeltaNet) layers with 10 sparse-attention layers. The warm-up's single request used 2.4% of the KV cache; the first 22 short requests together used 52.6% (22 × 2.4%), about 32,000 token-equivalents each, before their replies grew.
- **So on average only 15.4 of the 22 requests were generating.** vLLM preempted and later recomputed requests 627 times, the cache was at least 95% full during 69.7% of the run, and 47 of the 100 problems waited more than a minute for their first token (Inkling at 32 clients: 21.8 of 32 generating, 37 preemptions, 19 problems).
- **What it changes:** accuracy should not change (a preempted request is recomputed and continues). The per-problem times and the time budgets include queueing. How much the set time suffered is not known: the recomputation is not in vLLM's prompt-throughput counters, and for the 27B, cutting clients from 32 to 12 left the throughput unchanged (A2).

![Requests generating at once](figures/generating_at_once.png)

## Flash Next did not start (details in [FLASH_NEXT.md](FLASH_NEXT.md))

- vLLM nightly does not have the flags of NVIDIA's command for this checkpoint. The community image NVIDIA's model card names started, but Docker's default seccomp profile blocked its `io_uring` disk reader.
- With the profile extended by exactly the three `io_uring` calls (the user did not allow `seccomp=unconfined`), all four starts got through weight loading (the one start log we kept shows 71.74 GB loaded after 140 s; the four memory curves have the same shape), and then, about 35 seconds after the load finished and with no new log line, the machine's available memory fell from about 35 GiB to below our 12 GiB guard within a few seconds. The guard stopped the server each time. Lowering the GPU memory fraction from 0.8 to 0.7 changed nothing.
- **Our explanation**, from two public reports on the same checkpoint and the code in the image (not reproduced on our machine): during loading, vLLM limits PyTorch's allocator block splitting (`max_split_size_mb:20`). The step that rearranges the experts' NVFP4 scales after loading then makes PyTorch's cache grow by tens of GiB before the driver refuses an allocation and the cache is released. On a GB10, that cache is the machine's own memory. The public fix (an allocator setting) was not tried: the user stopped the Flash Next attempts here.

![Flash Next memory at start-up](figures/flash_next_memory.png)

## Other findings (reported only, not tested)

- **By category** (20 problems each):

  | | algorithms | error and sufficiency | logic | math | novel rules |
  |---|---|---|---|---|---|
  | Inkling | 14 | 20 | 14 | **17** | 7 |
  | Qwen3.8-27B | 15 | 20 | 15 | 16 | 5 |
  | Qwen4 | 13 | 18 | 13 | 12 | 6 |

  Math holds the largest single gap (Qwen4 12, Inkling 17). One run, 20 problems per category: a description, not a finding.
- **Public against private problems:** Inkling 29/40 and 43/60, the 27B 24/40 and 47/60, Qwen4 26/40 and 36/60. The public problems may be in training data.
- **How the misses ended:** wrong answers 23 (Inkling), 24 (27B), 34 (Qwen4); replies that filled the whole window 3, 0 and 3 (one of Qwen4's three tripped the Qwen3.8 series' loop detector); an answer line in the wrong form 2, 1 and 1; empty answers 0, 4 and 0. No request failed and none timed out.
- **Speculative decoding** (vLLM's counters over the 100 problems): acceptance 0.452 for Inkling's DSpark (4.17 tokens per step with 7 drafts), 0.636 for the 27B's MTP (2.91 with 3), 0.462 for Qwen4's MTP (2.39 with 3).
- **Energy (GPU power only) per correct answer:** 16.2 kJ (Inkling), 20.3 (Qwen4), 95.9 (27B); mean GPU power 33, 37 and 38 W.
- **Memory available after loading** (whole machine, 121.7 GiB total): Inkling 22.2 GiB, the 27B 17.1, Qwen4 22.5; lowest during the run 19.1, 15.3 and 21.4.
- **Compared with Part 2** (reported only; other engine, NVFP4 weights, 65,536-token cap): the 27B scored 57/100 there and 71/100 here (19 problems only here, 5 only there).

## Conditions

- **Machine:** one DGX Spark (GB10), kernel 7.0.0-1019-nvidia, driver 580.178.04, desktop session open but idle, no active monitor (`xrandr`) in any check. No other model on the GPU. Two small unrelated web front-ends (about 0.25 GiB together) ran during every run until 2 h 45 min into Qwen4's VRB run, when the user had them stopped.
- **Engine:** `vllm/vllm-openai` nightly of 2026-12-10, image digest `sha256:88e0b17b1e873f6a14b69af9977a8ccf7da3e1ed8910c4f15b74b0cde4c308e4` (vLLM main `a7969e711`), for all three models that ran.
- **Checkpoints, by commit:**
  - `thinkingmachines/Inkling-2-Mini` @`fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` (NVFP4 + MXFP8, the only release);
  - `Qwen/Qwen3.8-27B` @`1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` (BF16);
  - `Qwen/Qwen4-35B-A3B-FP8` @`7e689cc8aa1658cac9c3186dacd502852f312385` (the BF16 release, 113.6 GB, does not fit);
  - `nvidia/Qwen3.8-Flash-Next-FP4-Local` @`b9ce18a6887e18c089fdea8509a33e63429a3300` (the official BF16 and FP8 releases do not fit).
- **Server settings:** each model's official vLLM recipe, its speculative decoding as published (Inkling: its DSpark head, 7 drafts, probabilistic; the two Qwen models: their MTP heads, 3 drafts), plus three changes for all: `--max-model-len 262144`, `--max-num-seqs 32`, and `--gpu-memory-utilization 0.8` (vLLM's default of 0.9 would have left less than our 12 GiB guard) except Qwen4, which uses its recipe's 0.75 for DGX Spark. Qwen4 also runs with `--language-model-only` (its vision encoder needs a newer driver), FP8 KV cache and an FP8 indexer cache. Full commands: [code/configs/](code/configs/).
- **Requests:** VRB's system prompt and the problem, nothing else; the model cards' thinking-mode sampling (Qwen: temperature 1.0, top_p 0.95, top_k 20; Inkling: temperature 1.0); thinking level `xhigh` (Qwen) or `reasoning_effort` 0.99 (Inkling); no `max_tokens`; 7 days per problem (never reached). Problems in Part 1's E3 order (seed 7919), seed per problem as in Parts 1-2.
- **Clients:** chosen by a stage-0 scan for Inkling and the 27B (32 each). The scan was too short for long replies (it rated 32 clients at short context; the 27B's KV cache held about 10 long requests); addendum A2 reran the 27B with 12 clients, and the rule for Qwen4 added the KV-cache cap described above.
- **Memory guard:** the server is stopped if the machine's available memory falls below 12 GiB (it never fired in a VRB run).

## Limitations

- **One run per setup, 100 problems:** only differences of more than about 10 points can be confirmed, and none was.
- **Setups, not models at equal precision:** Inkling runs its NVFP4 + MXFP8 release, the 27B BF16, Qwen4 FP8.
- **Client counts differ by design.** The time measure is the whole set on this machine. Per-problem times include queueing and are not comparable between rows.
- **Qwen4's MTP head is from the checkpoint as downloaded on 2026-12-04;** Qwen updated the MTP weights of the FP8 release on 12-07 and 12-08. Speculative decoding does not change the distribution of the replies, so this affects speed only; by how much was not measured.
- **vLLM does not reproduce text across runs,** even with the same seed (found in Part 1).
- **Flash Next is missing,** and the explanation for its failure is ours, from public reports and code reading, not a reproduction.
- **VRB's 40 public problems may be in training data.**

## The task set

VRB-100 v1.0.0, as in Parts 1 and 2: the author's own set of 100 verifiable reasoning problems in five categories. The 40 public problems are in [Part 1's folder](../qwen4-spark-fp8-engines/tasks/vrb100_public/), with their licences. The 60 private problems (dev 20, holdout 40) were never sent to any cloud model; this repository has only their ids and per-problem results, no text, no model output and no hash of either.

## Files

| Path | Content |
|---|---|
| [PREREGISTRATION.md](PREREGISTRATION.md) | the main plan and the three addenda: hashes, rules, deviations, results |
| [FLASH_NEXT.md](FLASH_NEXT.md) | every Flash Next start, the memory curves, the evidence and our explanation, with links to trace each step |
| [REPRODUCE.md](REPRODUCE.md) | rebuild every number without a GPU; start each setup; rerun the 40 public problems |
| [data/items.csv](data/items.csv) | every problem of the four VRB runs by VRB id: result, how it ended, tokens, times, speed |
| [data/timelines.csv](data/timelines.csv), [data/sched_lines.csv](data/sched_lines.csv) | token count over time per reply; vLLM's scheduler stats lines (about every 10 s) |
| [data/runs.json](data/runs.json), [data/stage0.json](data/stage0.json), [data/smoke_q4.json](data/smoke_q4.json) | per run: problem order, start-up, KV cache, memory, energy, counters, display checks; the stage-0 checks and scans; Qwen4's smoke test |
| [data/flash_next_memory.csv](data/flash_next_memory.csv), [data/flash_next_r2_l3_start_log.txt](data/flash_next_r2_l3_start_log.txt), [data/flash_next_seccomp_check.json](data/flash_next_seccomp_check.json) | Flash Next: memory once a second at every start, the one start log we kept, the seccomp probe results |
| [data/as_run/](data/as_run/), [data/posthoc.json](data/posthoc.json) | the summaries the locked analysis wrote during the study; the after-the-run numbers |
| [code/](code/) | the runners, stage 0, the analysis and every server config as run ([differences](code/AS_RUN_DIFFERENCES.md): local paths only); written for this repository: `tables.py`, `run_vrb_public_p3.py` |
| [figures/](figures/) | the four figures and the script that draws them |
| [scripts/recheck.sh](scripts/recheck.sh) | rebuild the as-run summaries and the after-the-run numbers from `data/` and compare |

The code uses Part 1's harness and runner, and the checks use Part 1's and Part 2's data, from their folders next to this one.

Code: MIT ([LICENSE](LICENSE)).

**Next:** [Part 4](../qwen4-spark-optimized-inference/), what faster setups cost in accuracy.
