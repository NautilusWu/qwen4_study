# What B2-opt changes

B2-opt is [Alssndr0/qwen4-35b-a3b-spark-vllm](https://github.com/Alssndr0/qwen4-35b-a3b-spark-vllm) at `dceb73b` (the recipe of Dec 11, "B2" below) plus two
changes to the verify step of a single stream (2026-12-23), two draft settings (2026-12-24) and a drafter trained further (2026-12-25).
All are meant to leave the model's output distribution as it is. The target model, its weights, scheduler, sampling and every other flag
of `run.sh` are B2's.

The author's mechanism is kept: `files/manifest.json` lists every engine file with its sha256, `files/apply.py` installs them at start
and refuses anything else. `b2-opt.patch` (next to this file) is the whole difference.

## 1. Two-stage output head (`B2OPT_HEAD=1`)

`files/modules/vllm/b2opt_head.py`, `b2opt.py`, `files/kernels/ts-head/two_stage.cu`; four small edits in `model_runner.py`.

B2 multiplies the last hidden states of every step by its INT8 head (248,320 x 2,048, 509 MB). The sampler then keeps the 20 best tokens
of each row. B2-opt first estimates every logit from a 2-bit copy of the same head (127 MB) and gives only the tokens that can matter
B2's own INT8 dot product; the others are -inf.

1. **Estimate.** Hidden state and head rows are rotated (random sign flip, Hadamard transform), rows are stored with 2 bits per weight and
   one scale. The scan is integer arithmetic on tensor cores.
2. **First list.** About 512 tokens per row get their exact logit. The 20th best of them, one BF16 step lower, is the row's floor.
3. **Second list.** Every other token whose estimate plus 7 standard deviations of its error reaches the floor gets its exact logit too,
   however many there are. A flat distribution widens the list by itself.

What is guaranteed, and how:

| Statement | Basis |
|---|---|
| If the list holds B2's top 20 (ties included) with B2's logits, everything after the top-k filter is identical, so are the accepted drafts and the tokens | follows from the code: the filter keeps exactly the k best tokens (ties by index), what follows is deterministic |
| The list holds the top 20 | probabilistic: fails only if an estimate is more than 7 standard deviations too low. The error's deviation is RaBitQ's (arXiv 2405.12497, theorem 3.2), which is proven for uniformly random rotations; a sign flip plus Hadamard is the fast stand-in, so the margin is calibrated, not proven |
| Listed logits equal B2's bit for bit | measured. Same tiles, same instructions, same order as B2's kernel, but NVIDIA leaves the accumulation order and rounding of matrix instructions unspecified |

**When it runs.** `b2opt.SampleHead` checks every step: at most 8 rows, every request greedy or with top-k <= 20, and nothing that reads or
raises a logit outside the top 20 (log-probabilities, penalties, min-p, logit bias, allowed tokens, bad words, minimum length, grammar,
thinking budget). It is a whitelist over all sampling parameters: an unknown one turns the shortcut off. Everything else runs B2's INT8
head as before, so do prompt log-probabilities and two or more streams (more than 8 rows).

Rows of withdrawn drafts (input token -1) are never sampled from; they get no list of their own.

At start the head is compared with B2's on 32 random batches; a mismatch stops the start.

## 2. Throttled read-ahead (`B2OPT_WARM=1`)

`files/modules/vllm/b2opt_warm.py`; one or two lines each in `campaign_w8_gemv.py`, `campaign_hc_chain.py`, `qsa.py`,
`breakable_cudagraph.py`.

While the small kernels after a layer's input projection run (GDN state, sparse attention), the memory bus is mostly idle. A side stream
uses that time to read the weights that come next into the 24 MB L2 cache: the output projection, in attention layers also the next
hyper-connection. It only reads, so it cannot change a result. It is limited to about 190 GB/s; without the limit it slows the small
kernels down by as much as it saves.

Used for steps of up to 16 rows. Captured CUDA graphs end with the side stream joined.

## 3. Sharper drafts (`MBX_DFLASH_DRAFT_SCALE=1.2`, `VP_CUT_TAU=0.18,4:0.15`)

Two settings the engine and B2 already have; no code is changed. B2 runs them at 1.0 and `0.09,4:0.15`. With RadixArk's drafter the best
values were 1.5 and 0.21 (B2-opt from 2026-12-24 to 2026-12-25), with the trained drafter (section 4) they are 1.2 and 0.18.

- **Scale.** The drafter's own candidate scores are multiplied by it before drafts are drawn (the scores between neighbouring drafts
  are not). The target samples from its 20 best tokens, cut at 95% of the mass; the drafter has no such cut, so its proposals are too
  spread out.
- **Cutoff.** A draft is verified only if its predicted chance of being reached and accepted is at least this value. From four running
  requests on it is 0.15, as in B2.

Verification is untouched. Block verification is exact for any proposal distribution, so these settings change how many drafts are
accepted, not what the model writes.

Measured with RadixArk's drafter at 1.5 and 0.21, on 22 newly written texts: 1.041x (95% interval
1.034-1.047) over B2's settings, tokens per step 2.904 -> 3.025, drafts per step 3.634 -> 3.673. The ratio is simulated steps times the
measured time per step; the simulated steps match the server's own (29,672 and 29,681). Not measured: greedy decoding, two or more streams.

## 4. Drafter trained further (`DRAFTER=trained`; since 2026-12-25)

The same architecture and size as RadixArk's DFlash2 drafter, so nothing else changes in the engine. The weights were trained further on
text written by Qwen4-35B-A3B itself (replies to 21 public VRB-100 items and to 219 general prompts), 85% of the change is kept. The
training objective is the expected number of verification steps of a whole text under block verification, not cross-entropy; with
cross-entropy the drafter became slower. The [model card](../drafter/README.md) has the details.

Measured on texts it was not trained on, against B2-opt of 2026-12-24 (simulated steps times the measured
time per step; the server's own steps agree, 21,880 and 21,859):

| Texts | Speed | Tokens per step |
|---|---|---|
| 14 VRB-100 items, long reasoning | 1.043x (95% interval 1.034-1.052), 14 of 14 faster | 3.018 -> 3.172 |
| general replies, 25 topics | 1.004x (1.001-1.007) | 2.649 -> 2.653 |

It has memorized its training texts: on them it is 1.115x. Speed must not be reported on the 21 items it was trained on (listed in
[its model card](../drafter/README.md)). Accuracy is not affected by this: the drafter only proposes.

## Switches

| Variable | Default | |
|---|---|---|
| `B2OPT_HEAD` | 1 | 0 = B2's head for every step |
| `B2OPT_WARM` | 1 | 0 = no read-ahead |
| `DRAFTER` | trained | radixark = B2's drafter; the two settings below then default to 1.5 and 0.21,4:0.15 (B2-opt of 2026-12-24) |
| `MBX_DFLASH_DRAFT_SCALE` | 1.2 | 1 = B2 |
| `VP_CUT_TAU` | 0.18,4:0.15 | 0.09,4:0.15 = B2 |
| `B2OPT_HEAD_WANT` | 32 | first list: 16 x this many tokens per row |
| `B2OPT_HEAD_T` | 7 | margin of the second list in standard deviations |
| `B2OPT_WARM_PROGRAMS` | 32 | throttle: programs x 128 reads of 32 bytes in flight |
| `B2OPT_STATS=<file>` | unset | step counts of both paths, every 2 s |
| `B2OPT_AUDIT=1` | unset | measurements only: repeats every step with B2's head and sampler and compares (`b2opt_audit.py`) |

`DRAFTER=radixark` alone is B2-opt of 2026-12-24. `DRAFTER=radixark MBX_DFLASH_DRAFT_SCALE=1 VP_CUT_TAU=0.09,4:0.15` is the version
validated step by step on 2026-12-23; with `B2OPT_HEAD=0 B2OPT_WARM=0` as well the engine runs B2's code paths.

## Cost and limits

- 130 MB of GPU memory for the 2-bit copy and its tables; about 3 s at start.
- The kernels are built for the GB10 (`sm_121a`) and this head's shape.
- One stream only: with two or more streams the head is B2's.
