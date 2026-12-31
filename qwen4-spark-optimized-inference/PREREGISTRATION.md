# Pre-registration

This part grew in four steps, each with its own plan. This file is an English summary of the Chinese originals; the hashes are of the original files as locked.

How the locks worked: before a run, the plan and every file the run used (code, configs, scorer, problems, the reference results it is compared with) were listed with their sha256. The run script checked the list at the start, before every block of 25 problems and at the end. All checks passed. Results were appended to the plans only afterwards, below the locked text, which was never edited. When a plan had to change, the old version was kept and the change written down with its reason.

| Plan | Locked (2026, local time) | Lock file sha256 | Locked plan sha256 | Files in the lock |
|---|---|---|---|---|
| A. Four setups, version 1 (plan and sources only) | 12-16 18:13 | `eb1dcc02621a9ce3ee52b0acd23e6a46efd5b36fb0022574f3f93b77dab907f3` | `4bf3cc87361ea2d0c0c1d6046bfba75c41b7e83329efbac90bac7378f8625c75` | 3 |
| A, version 2 (all code; the run on 100 problems started) | 12-17 12:19 | `e676745e1d986169ba60c6a033df5a1329c7fa72b2fc6d5a4acc9634a7948dd8` | `213adb4710a658605be222bfd9e48a5c6d025c0cbae9ae31caf71ddd5ef0acbe` | 113 |
| **A, version 2b** (after a crash, see below; the run finished) | 12-19 00:29 | `d85b8d8306ebb2304419104c20777f2547ab0cfc27b639338448cb6cf85607f7` | `5e6ef22b4323ca0630071a58bdd3987a74074e5106bed8fc6f7b632911ac87f1` | 208 |
| **B. B2-opt on 100 problems** | 12-25 15:33 | `6560b81c422439459453969160e68e29120b83ff8de3cbfde0460b5038b9adbf` | `8f73f69d12f1b4b8dfd6708df6cc272ce3a05603819c8dbcd86571adfa927649` | 11, plus the locks of A and of B2-opt |
| **C. Dec 22 recipe on 14 problems: speed and distance** | 12-26 06:10 | `52af72ea99894c0e4624d356b50aea58f371a45a21cc03348a1d74ce16941a30` | `3f2e03ce2f5f4c01897c584f7e3131d4867b656a5550c3bc4d2ea4ca44b86883` | 73 |
| **D. Dec 22 recipe + our drafter on 100 problems** | 12-26 13:56 | `5f518a269a6f2b0f5f3e0b4e702f7d7108ec1451215c348ac2daedbece569c02` | `a899dd28ceadde1773890bd99bd821ca1ac4b714129d9c0dbae4575f99301d43` | 17, plus the locks of A, B2-opt and C, and 85 reference files |
| **E. The same, second run** | 12-27 04:00 | `2a8842c744786c4fee61b7ae9cb7d1423ba41a5cfa773e4bd858c009e1b8afbf` | `6d53bc705511f1a201b4c266266533950b5cd3ca853118286ed7e506cc6ed3b1` | 13, plus 19 records of D's run and every lock of D |

## Common to every run on the 100 problems

One request at a time. VRB's system prompt and the problem, Part 1's order (seed 7919), seed per problem `seed_for(id, 1)`; temperature 1.0, top_p 0.95, top_k 20, `reasoning_effort` `xhigh`; `max_tokens` = 262,144 minus the prompt; 7 days per problem. Four blocks of 25 problems, each on a freshly started server on a network without a route out (checked), after two warm-up requests that do not count. Only confirmed infrastructure failures are retried, once, with the same seed, and the lost time counts. The server is stopped if less than 12 GiB of memory is available. Scoring with VRB's strict rules after everything is finished.

**Minutes per correct answer** = the time of all problems, wrong ones included, divided by the correct answers.

## A. Four setups

**Question.** How do three public high-performance setups compare with the official one in accuracy and in minutes per correct answer?

**Before the run on 100 problems:** reproduce each author's own benchmark (target: 90% of the published number; a miss is recorded, not a stop), then check each setup on public prompts (it starts; the thinking level arrives; no network; long prompts and a full window work; no hidden output limit).

| Reproduction | Ours | Author's | |
|---|---|---|---|
| Official FP8, old and new draft weights | 40.95 and 50.56 tok/s | – | the new draft weights are 1.235 times as fast |
| NInfer, 75 requests | 128.9 tok/s | 143.5 | 89.8%, target missed by 0.3 tok/s |
| Alssndr0's Dec 11 recipe, code and prose | 262.8 and 146.5 tok/s | 245 and 139 | 107% and 105% |
| Hibana fast mode, agent turns (median) | 177.7 tok/s | 195.8 | 90.7% |

**Schedule.** 16 blocks in a 4 × 4 Latin square, so that every setup runs once in every position.

**Tests (locked).** Each of the three against the official setup: exact two-sided McNemar test, Holm correction over the three; 95% interval of the accuracy difference and of E = minutes per correct (official) / minutes per correct (setup) from 20,000 paired bootstrap resamples (seed 2026).

**Screening table (locked, by point estimate and interval).** Accuracy change of −2 points or better and E ≥ 1.10 with its lower bound above 1: first choice for further work. −5 to −2 points: keep, check quality. Below −5 points, or E < 1.10: not first choice. The plan states that this is a screen, not a proof of "no loss".

| Setup | Only it right / only the official one | p | Holm p | Accuracy change, points | E | Screening |
|---|---|---|---|---|---|---|
| NInfer | 16 / 10 | 0.327 | 0.654 | +6 (−4 to +16) | 2.88 (2.26–3.69) | first choice |
| Dec 11 recipe | 17 / 14 | 0.720 | 0.720 | +3 (−8 to +14) | 2.86 (2.16–3.79) | first choice |
| Hibana | 5 / 20 | 0.0041 | **0.0122** | **−15 (−25 to −6)** | 2.63 (2.00–3.36) | not first choice |

**Deviations.**
- **Crash of the Dec 11 recipe (12-18).** For a uniform window we had started it with `--max-model-len 262144` instead of the author's 300000. With that value this vLLM build stops near 260,730 tokens ("exceeds row capacity", reproduced three times on a public text). It crashed twice on VRB-P038, and the rule stopped the run. Version 2b: the author's value again, the window still limited by `max_tokens`; the block continued from that problem with the same seeds. The table counts the rerun; with the two failed attempts and the restart (52.4 minutes) added, its E is 2.70 (1.97–3.66) and the screening result the same.
- A log of other clients on the server ports was planned but not implemented. The servers were on an internal network without published ports, and the logs that show it never had more than one request running.

**After the run (reported only).** The official setup solved 51 here and 62 in Part 3 with the same main weights, sampling, seeds and prompts (8 problems only here, 19 only there, p = 0.052). Different: newer draft weights, and 1 request at a time instead of 22. A first test of next-token distributions could not decide (its control, the same setting twice, differed as well). A second look compared the probabilities the server reports with the tokens it draws, 187,000 tokens: no bias with the old or the new draft weights, and the probabilities drift equally at 1 and 22 requests. Chance is the most likely cause; that is not proven.

## B. B2-opt on 100 problems

**Question.** B2-opt's speed had been put together from three separate tests (1.17 times the Dec 11 recipe). Is that what the whole problem set shows?

**Rules (locked).** Speed per problem = tokens per second from the first to the last token; geometric mean of the ratios, 95% t interval, **only the 79 problems the drafter was not trained on**. Faster if the lower bound is above 1. Agrees with the estimate if 1.17 lies in the interval. Short runs of the Dec 11 recipe before and after must be within 1% of the step time measured in A. The score is reported but not used to claim equal accuracy; alarm if it is lower than the Dec 11 recipe's with p < 0.05.

**Result.** 1.175 times (1.146–1.206), 75 of 79 faster; the estimate agrees. Machine checks +0.09% and +0.20%. Score 61, the Dec 11 recipe 54 (15 against 8 problems, p = 0.21): no alarm, and not a gain in accuracy.

## C. The Dec 22 recipe on 14 public problems

**Question.** How fast is it on long reasoning next to B2-opt, does our drafter help, and is it farther from the official FP8?

**Rules (locked).** 28 contexts from 14 public problems the drafter was not trained on, up to 3,072 new tokens, two server starts per arm in the order B2-opt, shipped, ours, ours, shipped, B2-opt. Worth an accuracy test if the lower bound of the speed ratio is above 1.05. Distance: KL divergence from the official FP8 over 1.1 million positions, all read with the same BF16 output head; "not farther" if the upper bound of the difference to B2-opt is at most 0.005.

**Result.** As shipped 1.108 times B2-opt (1.079–1.138), with our drafter 1.145 (1.118–1.172), all 14 problems faster in both. KL 0.0243 against 0.0248 for B2-opt (difference −0.0005, −0.0008 to −0.0003; restarting alone changes it by 0.00003): not farther. The two differ from each other by 0.032, so they are different errors of the same size, and B2-opt's score does not carry over.

## D. The Dec 22 recipe with our drafter on 100 problems

**Rules (locked).**
- **Accuracy** against the Dec 11 recipe and B2-opt together (115 of 200, i.e. 57.5): 53 or more correct = passed, a candidate for further validation; 50 to 52 = undecided; 49 or fewer = failed. By simulation, a setup that is truly equal fails in 3% of runs; one that is truly 10 points worse fails in 74% and passes in 8%; one that is 5 points worse passes in 45%. The plan states that "passed" is no proof of equal accuracy.
- **Speed** as in B, against B2-opt; 1.145 in the interval = agrees with C.

**Result.** 55: passed. Difference −2.5 points (−11.3 to +6.3); if both were equally accurate, a score this low or lower would come up in 34% of runs. Speed 1.253 times B2-opt (1.209–1.298), 77 of 79 faster, more than C had shown. Machine checks +0.20% and +0.14%. No deviations.

**After the run (reported only).** Nine replies filled the window. Without them the ratio is 1.223 (1.183–1.264). C wrote only 3,072 tokens per request; in the first 3,072 tokens of the replies here, the tokens per step are not higher either (0.99 times), only later (1.00–1.07 times). The two checks of possible causes are described in the README.

## E. Second run of the same setup

**Why.** The nine filled windows were noticed after the results of D were seen, so D cannot confirm them. Same command, problems, order and rules; only the seeds differ (`seed_for(id, 2)`).

**Rules (locked).**
- **Filled windows, the second run alone,** against 3 of 200 for the Dec 11 recipe and B2-opt: 6 or more = confirmed that this setup fills the window more often (exact one-sided p = 0.042 at 6); 3 to 5 = undecided; 2 or fewer = not reproduced. If the true rate were 9%, 6 or more would come up in 90% of runs; at the Dec 11 recipe's 1.5%, in 0.4%.
- **Accuracy, both runs together,** against 115 of 200: 105 or more = passed (on average no more than 5 points lower), otherwise failed.
- **What the README may say** was fixed for each outcome before the run: if accuracy fails, this setup is not recommended; if it passes, the recommended one of the two is the one with fewer minutes per correct answer, all time of both runs divided by their correct answers here, and 12.3 minutes for B2-opt (the tokens per correct answer of the two runs that write its distribution, at its own speed); within 5% they count as equally fast. If filled windows are confirmed, the README says so next to the speed. Both runs are published whatever they show.

**Result.** 100 of 100 problems, no restart, machine checks −0.11% and +0.31%.

| Rule | Second run | Outcome |
|---|---|---|
| Filled windows, second run alone | 6 of 100 against 3 of 200, one-sided p = 0.042 | **confirmed: more often than the Dec 11 recipe and B2-opt** |
| Accuracy, both runs | 55 + 55 = 110 of 200 against 115; −2.5 points (−10.1 to +5.1) | **passed** |
| Minutes per correct answer | 11.78 (21.60 hours, 110 correct) against 12.29 for B2-opt: 4% apart | **equally fast** |

**Deviation.** During the first minutes of the speed check before the run, a few text files were edited on the same machine. Nothing else ran while the 100 problems did.

**After the run (reported only).** Speed over both runs 1.258 times B2-opt (1.214–1.302); 1.220 (1.183–1.257) without the 9 of the 79 problems where one of the three replies filled the window. Against the official setup's 8 of 200 filled windows the difference is not confirmed (p = 0.31 for the second run, 0.11 for both). The setup needs 139,121 output tokens per correct answer, the Dec 11 recipe and B2-opt together 111,872.
