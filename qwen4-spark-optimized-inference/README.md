# Part 4: Qwen4-35B-A3B at 2.4 to 3.9 times the official speed on one DGX Spark: what happens to the answers

[Part 3](../qwen4-spark-official-baseline/) ran the official FP8 checkpoint the way Qwen ships it. It writes about 50 tokens per second for a single user, and a hard problem at the highest thinking level takes about 23 minutes. This part asks what faster setups cost in accuracy, and which one gives the most correct answers per hour.

- **Six setups on the same 100 hard problems** (VRB-100): the official one, three public recipes, and two of our own versions built on one of those recipes.
- **One request at a time**, thinking at `xhigh`, the model card's sampling, no output limit except the 262,144-token window.
- The plans and rules were locked before each run (sha256, [PREREGISTRATION.md](PREREGISTRATION.md)).

## Results

| Setup | Correct (Wilson 95%) | Tokens per second | Without replies that filled the window | Hours for the 100 problems | **Minutes per correct answer** | Replies that filled the window |
|---|---|---|---|---|---|---|
| Official FP8, vLLM nightly, MTP 3 | 51/100 (41–61%) | 49.9 | 47.7 | 37.85 | 44.5 | 5 |
| NInfer (experts at 4 bits, the rest FP8) | 57/100 (47–66%) | 112.8 | 111.9 | 14.67 | 15.4 | 1 |
| Alssndr0's vLLM recipe of Dec 11 (NVFP4 experts, the rest INT8) | 54/100 (44–63%) | 129.8 | 126.4 | 14.00 | 15.6 | 2 |
| Hibana fast mode (3-bit experts, low-ranked experts skipped) | **36/100** (27–46%) | 180.7 | 178.7 | 10.17 | 17.0 | 2 |
| **Dec 11 recipe + our changes** ("B2-opt") | 61/100 (51–70%) | 151.9 | 149.6 | 11.62 | **11.4** | 1 |
| **Alssndr0's recipe of Dec 22 + our drafter** | 55/100 (45–64%) | **195.6** | **179.5** | 10.68 | 11.7 | **9** |
| the same, second run with new seeds | 55/100 (45–64%) | **200.9** | **186.1** | 10.92 | 11.9 | **6** |

Tokens per second: all output tokens divided by all seconds from the first to the last token, over the 79 problems our drafter was not trained on. The other columns use all 100.

**Read the minutes with the luck of a single run in mind.** The official setup scored 62/100 in Part 3 with the same main weights (22 requests at once, older draft weights). With the answers of both runs (113 of 200) it needs about 38 minutes per correct answer at this part's speed, not 44.5. The Dec 11 recipe and B2-opt write the same distribution; with the answers of both (115 of 200) they need about 14.4 and 12.3 minutes. The two runs of the Dec 22 setup together: 110 of 200, 11.8 minutes.

![Correct answers against minutes per correct answer](figures/accuracy_vs_time.png)

**What was tested, and the outcome:**

| Question (rule locked before the run) | Result |
|---|---|
| Does a public recipe change accuracy against the official run? Exact McNemar test, Holm correction over the three | **Hibana: yes, −15 points** (95% −25 to −6), Holm p = 0.012. NInfer +6 (−4 to +16), p = 0.65; Dec 11 recipe +3 (−8 to +14), p = 0.72: no difference confirmed |
| Is B2-opt faster than the recipe it is built on? | **Yes, 1.175 times** (1.146–1.206), 75 of 79 problems faster |
| Is the Dec 22 recipe with our drafter good enough to go on? At least 53 correct; the Dec 11 recipe and B2-opt, which write the same distribution, average 57.5 | **Passed, 55.** Difference −2.5 points (−11.3 to +6.3) |
| Is it faster than B2-opt? | **Yes, 1.253 times** (1.209–1.298), 77 of 79 problems faster. Second run: 1.263 (1.206–1.322), again 77 of 79. Both runs without the problems where a reply filled the window: 1.220 (1.183–1.257) |
| Second run: does it fill the window more often than the Dec 11 recipe and B2-opt (3 of 200)? At least 6 of 100 | **Yes, 6** (exact one-sided p = 0.042) |
| Both runs together: at least 105 of 200 correct? | **Passed, 110.** Difference −2.5 points (−10.1 to +5.1) |
| Which of our two setups needs less time per correct answer? Under 5% apart counts as equal | **Equal:** 11.8 minutes (Dec 22, both runs) against 12.3 (B2-opt, with the answers of both runs of its distribution) |

## What this means

- **Four of the five faster setups show no accuracy loss that we could measure.** That is not proof of "no loss": with one or two runs of 100 problems, a drop of up to about 10 points cannot be ruled out ([figure](figures/accuracy_change.png)).
- **The setup with 3-bit experts lost accuracy.** Hibana writes about as fast as the Dec 22 recipe with our drafter (the ratio is 1.03, 0.98–1.08), but solved 36 instead of 55. It needed more minutes per correct answer than NInfer, which writes 38% fewer tokens per second.
- **Tokens per second are a poor guide on their own.** A reply that wanders until the window is full repeats itself more and more, which makes speculative decoding faster: the 15 such replies in the two runs of the Dec 22 setup ran at 258 tokens per second, the other 185 at 182. They are 26% of its tokens and 4.2 of its 21.6 hours, and none has an answer. This setup writes 1.26 times as many tokens per second as B2-opt, but spends 1.24 times as many per correct answer, so the two end up equal.
- **What to use for long reasoning, one request at a time:** one of the two setups we changed. Per correct answer they are equally fast, about 12 minutes; the official setup needs 38 to 45.
  - **The Dec 22 recipe with our drafter** writes the most tokens per second of the setups without a measured accuracy loss (about 180 without the full-window replies). But about 1 reply in 13 ended in a full window, after 17 minutes and without an answer.
  - **B2-opt** writes about 150. It and the Dec 11 recipe did that in 3 of 200 replies. It is the safer choice when nobody is watching, or when a missing answer costs more than a slower one.

![Times faster than the official setup](figures/speedup.png)

## Replies that fill the window

The Dec 22 recipe with our drafter thought until the 262,144-token window was full on 9 of 100 problems in its first run and on 6 in the second. The Dec 11 recipe and B2-opt did that on 3 of 200, the official setup on 8 of 200 (3 in Part 3, 5 here).

- **More often than the Dec 11 recipe and B2-opt: confirmed, but only just.** We noticed the 9 after seeing the results, so the second run was the test, with its line of 6 fixed before it started. It reached exactly 6 (p = 0.042). Both runs together give p = 0.004, which is not a test of its own.
- **More often than the official setup: not confirmed** (p = 0.31 for the second run, 0.11 for both).
- **It costs mostly time:** a fifth of the hours. On the problems of those 15 replies, the five other runs without a confirmed loss got 16 of 75 right, so they also cost about 3 correct answers in 200. Four problems filled the window in both runs.
- **We ran only the version with our drafter on the 100 problems,** not the author's recipe as shipped. A drafter only proposes tokens, so the shipped recipe should do the same, but we did not measure it.
- **We do not know the cause.** Two possible ones were checked on public texts, and neither showed up. Reading the same 14 replies, the model with the Dec 22 weights is as ready to end its thinking as with the Dec 11 weights (the sampled probabilities of the end-of-thinking token add up to 11.6–11.9 and 11.2–11.6; official FP8: 13.4). And the recipe's shortened output head does not lose that token (12.225 against 12.224 with the full head, at the 250 places where it had a chance of at least 0.1%).

![How the 100 replies ended](figures/outcomes.png)

## The two setups we changed

Both start from [Alssndr0's recipe](https://github.com/Alssndr0/qwen4-35b-a3b-spark-vllm) for RadixArk's NVFP4 checkpoint on vLLM. **Most of the speed is Alssndr0's work and that of the projects it builds on.** Files and instructions: [recipes/](recipes/).

- **Alssndr0's recipe of Dec 22 + our drafter** (`recipes/new-version-our-drafter`). The author re-quantized the dense layers to 5–6 bits and the experts to 4 bits. We only replaced the drafter by one trained further, and set three draft settings. On 14 public problems the recipe as shipped ran at 1.108 times B2-opt's speed (1.079–1.138), with our drafter at 1.145 (1.118–1.172): our part is about 3%.
- **B2-opt** (`recipes/b2-opt`): the Dec 11 recipe plus
  1. an output head in two stages: a 2-bit estimate of all 248,320 logits, then the recipe's own INT8 logits for the tokens that can matter;
  2. reading the next weights into the L2 cache while the small kernels run, at a limited rate;
  3. the same trained drafter with its settings.

  These changes are meant to leave the output distribution as it is. In 46,823 verification steps compared with the original head, the accepted drafts and the sampled tokens were identical every time. That is a measurement, not a proof.
- **The drafter** is [RadixArk's DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) trained further on 7.9 million tokens Qwen4 wrote itself (long reasoning and general answers), on the expected number of verification steps. A drafter only proposes; it changes the speed, not what the model writes. Weights (790 MB): [on Hugging Face](https://huggingface.co/nw1212/Qwen4-35B-A3B-DFlash2-long-reasoning).
- **It has memorized the 21 public VRB problems it was trained on.** Every speed ratio and every number of tokens per second here uses the other 79. The hours and minutes per correct answer include the 21; that flatters the two setups that use it by about 1%.

Closed source: both versions of the recipe, and so both of ours, use a draft-length controller (`mbx_depth`) that ships compiled in the myllmbox Docker image without source.

## Speed inside long replies

![Speed by position in the reply](figures/speed_by_position.png)

No setup slows down in long replies. A longer context makes each step a little slower, but later text is easier to predict, so each step yields more tokens.

## Against other public numbers

Checked on 2026-12-27: we do not claim the fastest setup in public. Tokens per second depend on the text, thinking and temperature, and the engines change weekly. On a DGX Spark, one request, as reported by their authors: Alssndr0's Dec 22 recipe 184 (prose) and 314 (code), thinking off, temperature 0; Hibana 196 on agent turns; [Basalt 0.10](https://github.com/QuattroSparks/Qwen4-35B-A3B-DGX-Spark) 121 (prose) and 220 (code), thinking on; [DGXER](https://dgxer.com/benchmarks) 156 on recorded coding and tool conversations; [VeloEngine 0.9](https://veloengine.ai/bench/) 64–69 (prose) and 171–193 (code). We measured none of the last three.

Another test of quality and speed is [Victor's Werkbank](https://forums.developer.nvidia.com/t/391526): 57 agent tasks at the same thinking level and sampling. There too, the two faster setups, veloGB10 0.8.3 (now VeloEngine) and Infernix, scored clearly below plain vLLM with NVFP4: 58.0 and 56.2 against 70.9 points.

## Conditions

- **Machine:** one DGX Spark (GB10, 128 GB), kernel 7.0.0-1019-nvidia, driver 580.178.04, no active monitor, nothing else on the GPU. Room for other programs: the lowest available memory in a VRB run was 16 GiB (both recipes by Alssndr0 and B2-opt), 20 GiB (official), 22 GiB (NInfer) and 33 GiB (Hibana).
- **Requests:** VRB's system prompt and the problem; temperature 1.0, top_p 0.95, top_k 20; `reasoning_effort` `xhigh`; the same problem order and seeds for every setup (new seeds in the second run of the Dec 22 recipe); `max_tokens` = 262,144 minus the prompt.
- **Order:** the official setup and the three public recipes ran interleaved in 16 blocks of 25 problems (12-17 to 12-21), each block on a freshly started server. B2-opt ran on 12-25, the Dec 22 recipe with our drafter on 12-26 and again on 12-27. Short runs of the Dec 11 recipe before and after each of the later runs showed the machine within 0.3% of the first week's step time.
- **Isolation:** all servers ran in containers on a Docker network without a route out, checked at every start. No `--privileged`.
- **Versions, by commit and digest:** [REPRODUCE.md](REPRODUCE.md).
- **Changes from the authors' environments:** Alssndr0 measures with `vm.compaction_proactiveness` 0, we kept 20; Hibana's author runs it on the host, we used a container and skipped the script that clears the page cache with `--privileged`; NInfer was built with CUDA 13.4 but runs on a CUDA 13.0 driver. On the authors' own benchmarks we got 90% (NInfer), 105–107% (Dec 11 recipe) and 91% (Hibana) of their numbers.

## Limitations

- **100 problems, one run per setup** (two for the official one and for the Dec 22 recipe with our drafter). The official setup scored 62 and 51 with the same main weights; 27 problems changed sides. Differences under about 10 points cannot be confirmed.
- **One user at a time.** With several requests the order may differ.
- **Long reasoning only.** No tools, no agents, no short chat.
- **The later runs were not interleaved with the earlier ones;** the machine checks cover the speed, nothing covers a change we did not think of.
- **The Dec 11 recipe crashed once** near the end of the window, because we had lowered its context setting. With the author's setting it finished; the table counts the rerun. Counting the failed attempts too, it needs 16.5 minutes per correct answer.
- **VRB's 40 public problems may be in training data.**

## The task set

VRB-100 v1.0.0, as in Parts 1 to 3: the author's own set of 100 verifiable reasoning problems in five categories. The 40 public problems are in [Part 1's folder](../qwen4-spark-fp8-engines/tasks/vrb100_public/), with their licences. The 60 private ones were never sent to a cloud model; this repository has only their ids and per-problem results.

## Files

| Path | Content |
|---|---|
| [recipes/](recipes/) | the two patches for Alssndr0's repository and the drafter's model card |
| [PREREGISTRATION.md](PREREGISTRATION.md) | every plan: hashes, rules, deviations, results |
| [REPRODUCE.md](REPRODUCE.md) | rebuild every number without a GPU; start each setup; run the 40 public problems |
| [THIRD_PARTY.md](THIRD_PARTY.md) | whose code and weights are used, and their licences |
| [data/items.csv](data/items.csv) | every reply by problem id: result, how it ended, tokens, times, steps, repetition |
| [data/timelines.csv](data/timelines.csv), [data/server_lines.csv](data/server_lines.csv), [data/segments.json](data/segments.json) | tokens over time; the servers' speculative-decoding lines (about every 10 s); start-up, memory and restarts per block |
| [data/new_version_speed_14.csv](data/new_version_speed_14.csv), [data/new_version_distance_14.json](data/new_version_distance_14.json) | the 14-problem test of the Dec 22 recipe: speed, and distance to the official FP8 |
| [data/as_run/](data/as_run/), [data/readme_numbers.json](data/readme_numbers.json) | the summaries the locked analysis wrote (the later ones in Chinese); the numbers of the tables above |
| [code/](code/) | the runners and analyses as run ([differences](code/AS_RUN_DIFFERENCES.md): local paths only), `tables.py`, `run_vrb_public_p4.py` |
| [figures/](figures/), [scripts/recheck.sh](scripts/recheck.sh) | the figures and their script; rebuild everything from `data/` and compare |

The next part gives the same setups an offline Python tool. How the kernels and the drafter were made, and what did not work, comes later.

Code: MIT ([LICENSE](LICENSE)); the patches in `recipes/` are Apache-2.0, like the repository they change.

**Next:** [Part 5](../qwen4-spark-python-tool/), the same setups with an offline Python tool.
