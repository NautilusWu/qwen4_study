# Pre-registration

Part 3 has one main plan and three addenda. This file is an English summary of the Chinese originals; the hashes are of the original files as locked.

How the locks worked:
- Before a run, the plan and every file the run used (code, server configs, Part 1's harness, runner and analysis, VRB's scorer, protocol and all task files, the public prompts of stage 0, and Part 2's results used for reference rows) were listed with their sha256 in a lock file, and the plan was copied as a locked copy.
- Each run script checked its locks at the start (`verify`: every listed file still has its hash) and that the plan still begins with its locked copy (`verify-prefix`). The check was repeated at the end. All checks passed.
- Results were appended to the plans only after the runs, below the locked text. The locked text was never edited.
- When a plan had to change before its run, the old lock and locked copy were kept under a version suffix and the plan was locked again. Each such change is listed under "Deviations" with its reason.

| Plan | Locked (2026, local time) | Lock file sha256 | Locked plan sha256 | Files in the lock |
|---|---|---|---|---|
| Main plan, version 1 | 12-11 02:13 | `490c090e5798586245b0649aa3bd34657705b23d241c88939bb2194da6ca7851` | `04ec734d0f40dee17f604d428d1560fd3f84cc8298d7107457196f947bff5b22` | 46 |
| Main plan, version 2 (deviations 1-2) | 12-11 02:36 | `c22945d40f1a2175cc1457ea36d3be6d0c43927396f11bcf519c0a9cc4487dd9` | same | 47 |
| **Main plan, version 3** (deviation 3; the one that ran) | 12-11 03:02 | `b187e45351ae5df3a263c8c14772fd01387261ca8de702f6ced1175b15c2ed80` | same | 47 |
| A1 Flash Next, version 1 (`seccomp=unconfined`; never ran) | 12-11 11:15 | `0a9c3b254ada9942a3a676d0fc9a81d8bb19318f659f81425b22f9deb98f5bda` | `b86521198f78e735fdfbfbb3447eecdd705472178bf8184950dc3ab1313cf858` | 12 |
| A1 revision 1 (narrow seccomp profile) | 12-12 12:11 | `f7716dd6cdb327a493f5e42cf5a8a042155a94642a441a37428e11fc08548498` | `1181dd290486086b7cdac456cfd11731b71259aadd6bf20a9ebca2ea496791f4` | 17 |
| A1 revision 2 (memory fraction 0.7) | 12-13 18:48 | `8d02e10902ea7c3898fe39304073722566f7f2537f73dcf24dbf062e12bf5d7a` | `8df7cbe7a7f90ec4df18a77f13d136b21b5e20683fa4ea034ebb332ac291adde` | 19 |
| A2 27B with 12 clients | 12-13 02:29 | `23c320af859c0364c8e4960e5a4da1aef74d292666cde030d4b10ef64ff96c57` | `e91014d23c8216e2eb882cefb1b129a59831a4e9a1e5fb49c9ce66c71a7556b3` | 12 |
| A3 Qwen4-35B-A3B | 12-14 23:38 | `72791906c8b05ce3672f25e3a5902fd651e2700e9de52551e14614adcbd02b30` | `822a1e9be59a07f206858980cd6da396f62bc4fd36ebf3630bab24c1e469beae` | 17 |

VRB-100's public questions and keys in the locks have the sha256 listed in Part 1's [tasks/vrb100_public/LICENSES.md](../qwen4-spark-fp8-engines/tasks/vrb100_public/LICENSES.md). The main lock also covered VRB's private questions and keys, its scorer and protocol.

## Main plan (locked 12-11)

**Question.** What does each model do on one DGX Spark when run with its official checkpoint and its official settings? The aim is a baseline that later work (other engines, quantization, speculative decoding) is compared with.

**The user's decisions before locking (12-11):**
- Models: Qwen3.8-27B, Qwen3.8-Flash-Next and Inkling 2 Mini. Larger models that do not fit on one Spark are not tested. Qwen4-35B-A3B was left out at first as "too new" (added by A3).
- Memory rule: the official precision if it fits. If not, the most precise version that still keeps a single 262,144-token window and the 12 GiB memory guard, from the model's makers or a well-established project.
- One engine for all: vLLM nightly. Flash Next could fall back to the community container NVIDIA's model card names.
- Highest thinking level: `xhigh`, and 0.99 for Inkling. Window 262,144.
- Speculative decoding as officially configured.
- Concurrency "to the limit": the time measure is the time to finish the set, and the limit is the Spark. The limit is chosen by a scan (below).
- VRB-100 with no limits.
- After stage 0 passes, run VRB-100 without pausing.

**Setups.** See README "Conditions". Three changes from the official recipes for all models:
- `--gpu-memory-utilization 0.8` (vLLM's default of 0.9 would leave less than the guard);
- `--max-num-seqs 32` (room for the scan);
- `--max-model-len 262144`.

Deliberately not used: NVIDIA's `seccomp=unconfined` and `apparmor=unconfined`, and a Hugging Face token (offline loading).

**Stage 0 (public prompts only)**, per model, one server:

| Check | How | Pass |
|---|---|---|
| a. load | start; time and memory after loading | it starts |
| t. template | render a public message with `/tokenize`, read it back | the thinking-level line is in the prompt |
| warm-up | Part 1's W01 and T01, 8,192 tokens | – |
| b. examples | the 5 public examples of the Qwen3.8 series' Part 4, at once, 32,768 tokens; graded offline | no request error, at least 3/5 finish with an answer |
| f. long input | Part 1's 4 public 128K texts at once, 8,192 tokens | all 4 without error and with output |
| w. full window | two public 128K texts cut to about 254,000 tokens, plus a public question, 4,096 tokens | no error, prompt ≥ 250,000 tokens |
| r. repeat | two public prompts twice with one seed, one also 4 times at once | recorded only |
| g. stable | the whole stage | container alive, guard silent |

- **Fallbacks (fixed in advance).** Inkling and the 27B: one more start if level 1 does not start, with memory fraction 0.7 after a guard stop or OOM kill, else `--enforce-eager`. Flash Next: level 1 vLLM nightly, then level 2 the community image, then level 3 the community image exactly as NVIDIA's command (8 sequences). A model that fails does not run VRB.
- **Concurrency scan.** On the same server: 1, 2, 4, 8, 16, 32 clients, a 300-second window each, Part 1's public test prompts at 32,768 tokens. Going up, stop at the first level whose throughput is under 1.05 times the previous one; 32 if it still grows. The plan notes that the scan uses short replies, and that a full KV cache in VRB would show up as preemption and recomputation in the time.

**VRB-100 run.** Order Inkling → Flash Next → 27B (slowest last). For each model:
- the passing config; E3's warm-up;
- the 100 problems with VRB's system prompt, E3's order (seed 7919), seed per problem `seed_for(id, 1)`;
- closed-loop clients = the scan's choice; no `max_tokens`; 7 days per problem;
- one retry if the server does not start; nothing rerun;
- a passive log of other clients on the server port.

**Tests (locked).**
- Per model: correct answers xx/100 with Wilson 95%.
- Three pairs (Inkling–Flash Next, Inkling–27B, Flash Next–27B): exact two-sided McNemar per pair, Holm over the pairs actually run. "The two differ" needs Holm-adjusted p < 0.05.
- The difference with a 95% interval from 10,000 paired bootstrap resamples (seed 2026, ids sorted), either way.

**Report only.**
- Time to finish the set, minutes per correct answer, correct answers per hour, the tail after the last problem was sent.
- Tokens, speeds (also by position in the reply), TTFT, time to first answer token, speculative acceptance.
- GPU energy per correct answer, power, memory.
- Budget curves by tokens and by minutes.
- How the misses ended (F01-F06, and the loop detector on window hits).
- Results by split, category and difficulty.
- Part 2's rows as a reference.

## Addendum A1: Flash Next (locked 12-11; revisions 12-12 and 12-13)

All three Flash Next levels failed at stage 0 of the main run ([FLASH_NEXT.md](FLASH_NEXT.md)). The main run and its locks were not touched; A1 runs after it, with the main plan's stage 0 and VRB code unchanged.
- **Version 1** (user, 12-11): add `--security-opt seccomp=unconfined` to the Flash Next container only, everything else as NVIDIA's command. Never ran.
- **Revision 1** (user, 12-12, before version 1 ran): instead of `unconfined`, Docker 29.6.2's default profile plus a rule for `io_uring_setup`, `io_uring_enter` and `io_uring_register`.
  - A probe in three small containers had to show three things before the start: the default profile refuses the three calls; the new profile allows them; every other probed call gives the same result under both.
  - If anything else blocks the start, record it and stop, with no further loosening.
- **Revision 2** (user, 12-13, after revision 1's two starts were stopped by the memory guard): keep the guard, lower the memory fraction from 0.8 to 0.7 (the main plan's own memory fallback). The image was pinned by ID (no new pull), and nothing else changed. If it still fails: record and stop.
- **Combined summary:** Inkling and the 27B from the main run, Flash Next from the last revision, analysed with the main plan's locked code and tests.

## Addendum A2: the 27B with 12 clients (locked 12-13, report only)

- **Why.** During the 27B's main run, vLLM's scheduler logs showed that the scan's 32 clients far exceeded what the KV cache (594,925 tokens) could hold: on average 10.9 requests generating, 21.0 waiting, 732 preemptions by then. Looked at before locking: Inkling's final result and the 27B's progress and scheduler statistics; not the 27B's correct answers.
- **One change:** 12 clients instead of 32. Same config file, image, checkpoint, problems, order, seeds and code. 12 is just above the average number of requests generating at 32 clients; it was fixed before the main run ended.
- **Rule (locked):** with R_wall = wall time(12) / wall time(32) and R_tput = output throughput(12) / throughput(32):
  - 12 is faster if R_wall ≤ 0.90 and R_tput ≥ 1.10;
  - slower if R_wall ≥ 1.10 and R_tput ≤ 0.91;
  - otherwise a single run cannot tell.
  - Time per correct answer and accuracy (McNemar) are reference only.
- **Expectations written in advance:** far fewer preemptions; almost no queueing inside vLLM; throughput direction unclear.
- **Also reported:** the scheduler statistics of all VRB runs, decided after the finding and marked as such.

## Addendum A3: Qwen4-35B-A3B (locked 12-14)

**User decisions (12-14):**
- add Qwen4 to the baseline: the official FP8 checkpoint (the BF16 one does not fit), `xhigh`, window 262,144;
- use the vLLM nightly if public reports show it works (they did), the same image as the others;
- memory fraction 0.75 from the recipe for DGX Spark;
- FP8 KV cache (NVFP4 KV is a later, separate experiment);
- `--language-model-only` (this machine's driver is older than the vision encoder needs);
- no fallback to the Qwen4-specific image;
- client count = the smaller of the scan's choice and ⌊KV cache tokens / 65,536⌋ (the user's option "b");
- "do the tests".

**Before the run:** a smoke test on public prompts only. It checked that the server starts, that `xhigh` reaches real requests (token ids compared with the rendered `xhigh` prompt), that a request without `max_tokens` ends normally, and that a tool call works. Any problem stops the run. It passed.

**Tests (locked):**
- Qwen4's correct answers with Wilson 95%.
- Exact McNemar against Inkling, against the 27B (main run) and against Flash Next (revision 2) if it ran. Holm over the pairs run; "differ" needs Holm p < 0.05. Bootstrap interval of the difference as in the main plan.

**Report only:**
- as in the main plan;
- the scheduler statistics;
- Qwen4 against Part 1's E3 vLLM row (47/100; other effort, cap, clients and drafts);
- the 27B's main run against A2 as a reference for single-run noise;
- completion times against the other models, not interpreted within 10%.

## Results (appended after the runs)

- **Main run** (stage 0 on 12-11 from 03:05; VRB: Inkling 12-11 05:41 to 15:33, the 27B 12-11 15:39 to 12-13 17:37; locks passed at start and end):
  - Inkling and the 27B passed stage 0 and their scans chose 32 clients.
  - Flash Next failed all three levels.
  - Inkling 72/100 and the 27B 71/100, no request errors.
  - Pair Inkling–27B: 10:9, p = 1.00, difference +1 (−8 to +10). **Not confirmed.**
- **A1:**
  - Revision 1 (12-13): the seccomp probe passed; both starts were stopped by the memory guard about three minutes in, at 7.92 and 7.53 GiB.
  - Revision 2 (12-15): the probe passed again; both starts stopped at the same point, at 8.10 and 5.86 GiB.
  - Flash Next did not run VRB, and the attempts stopped there. The later explanation is in [FLASH_NEXT.md](FLASH_NEXT.md).
- **A2** (12-13 17:57 to 12-15 17:41):
  - 69/100 at 12 clients against 71/100 at 32.
  - R_wall 0.955, R_tput 1.009: **a single run cannot tell.**
  - Preemptions 357 against 976; mean waiting 1.42 against 17.33; mean generating 9.91 against 10.35.
- **A3:**
  - Smoke test passed (12-15). Stage 0 passed at level 1; the scan chose 32; the KV cache was 1,495,657 tokens, so 22 clients.
  - VRB-100 ran 12-15 18:59 to 12-16 04:27: 62/100, no request errors, 3 window hits.
  - Qwen4–Inkling 8:18, p = 0.076, Holm 0.151, −10 (−20 to 0). Qwen4–27B 8:17, p = 0.108, Holm 0.151, −9 (−19 to 0). **Not confirmed for either pair.**
  - Reference: 25 problems only here and 10 only in Part 1's E3; 27B main against A2: 11 and 9.
- The as-run summaries are in [data/as_run/](data/as_run/); `scripts/recheck.sh` rebuilds them from the published data.

## Deviations and notes

1. **Stage 0's full-window prompt was assembled wrongly** (my code, main plan, before any VRB problem).
   - The first version joined only two public 128K texts. With Inkling's tokenizer they were only 224,249 tokens, under the 250,000 threshold.
   - The run was stopped while Inkling's stage 0 was at check r.
   - The prompt is now joined in a fixed order and calibrated with the server's own tokenizer to about 254,000 tokens (Inkling: 254,008). Stage 0 restarted from Inkling.
2. **The runner counted warm-up errors as problem errors.** Inkling's official config has no tool-call parser, so warm-up T01 returns HTTP 400. Only problem errors are counted now; warm-up errors are recorded separately. With 1-2, the lock went to version 2.
3. **The scan prompts included 6 tool-call prompts**, which failed Inkling's scan at 1 client (HTTP 400 on the first tool prompt).
   - The rest of Inkling's stage 0 had passed.
   - All models now scan with the 24 prompts of Part 1's 30 that call no tool, and the lock went to version 3.
   - Stage 0 restarted from Inkling. No VRB problem had been sent.
4. **The scan rule over-estimated usable concurrency for long replies** (found during the 27B's main run, report only; A2 tested it). The main run was not interrupted and is reported with 32 clients.
5. **A3: the KV cache size differed between starts of the same config** (1,402,290 / 1,495,657 / 1,353,812 tokens). Each request also held a fixed share of about 2.4% of the cache. So 22 clients were more than the VRB start could hold (README).
6. **A3: two small unrelated web front-ends were stopped** at the user's request at 2026-12-15 21:44, 2 h 45 min into the VRB run. They had run during every earlier run too (about 0.25 GiB together).
7. **A3: we read the server log during the run** (`docker logs -f`, read-only) for a one-hour health check and a progress question from the user.
8. **A3: Qwen updated the MTP weights** of the FP8 checkpoint on 12-07 and 12-08, after our download (12-04). The run used the older head. Accuracy is unaffected by design; the effect on speed was not measured.
9. **A1 revision 2 rested on a wrong diagnosis**: the memory fraction does not act before the point where the memory fell. Recorded in the addendum after the runs, with the explanation.
