# Reproduce

This folder uses Part 1's folder next to it (`../qwen4-spark-fp8-engines/`): its data for the Qwen4 rows and the 27B greedy reference, its 40 public VRB-100 problems, and its harness and E3 runner, which this part's runner imports. Keep both folders side by side, as in the repository.

## What can and cannot be reproduced

| | How |
|---|---|
| Every number and test in the README, from the published data | step 1, `scripts/recheck.sh` (no GPU) |
| The figures | `figures/make_figures.py` (needs matplotlib) |
| Starting either Qwen3.8 setup by hand | step 2 |
| P2-E1 on the 40 public VRB-100 problems | step 3 (GPU, about 3-4 hours per model) |
| Our scores on all 100 problems | **not possible from this repository**: 60 problems are private (kept unseen for future model comparisons) |
| The same text as ours | not to be expected elsewhere: Part 1 found that vLLM and SGLang do not reproduce even greedy text exactly. TensorFold 0.6.0 did reproduce our text with the same seeds, but only on our machine ([our check](#our-check-2026-12-10)) |

## 0. Prerequisites

- **Recomputing:** Python 3.10 or later, standard library only. No GPU, no task files.
- **Running:**
  - a DGX Spark (GB10) with Docker and the NVIDIA Container Toolkit; nothing else on the GPU;
  - Python 3.10+ on the host (the harness is standard library only);
  - for times comparable to ours: the display off and the desktop idle.
- **Engine image:** `qwen38-tensorfold-repro:0.6.0-trace` (TensorFold 0.6.0 with timing fields in the stream), built by `scripts/setup.sh` of the Qwen3.8 series' [Part 4](https://github.com/NautilusWu/qwen3.8_study/blob/main/qwen38-spark-test-time-strategies/REPRODUCE.md). That script also downloads the 27B and its drafter at the pinned revisions.
- **Checkpoints, by commit, into a Hugging Face cache** (`$HF_DIR`, which gets a `hub/` folder):

```bash
export HF_DIR=~/.cache/huggingface TF_CACHE_DIR=~/.cache/tensorfold-kernels
HF_HOME=$HF_DIR hf download nvidia/Qwen3.8-27B-NVFP4 --revision 482ca0f3832238542f8f5295dde86b5f22711d80
HF_HOME=$HF_DIR hf download z-lab/Qwen3.8-27B-DFlash2 --revision 50307d4c4cde6860d4eee73e2547cd786fe8e8a4
HF_HOME=$HF_DIR hf download local-inference-lab/Qwen3.8-Flash-Next-NVFP4 --revision 7c4f1bc1a2d6847e0cbc01ac6b823f00251de8dd
mkdir -p $TF_CACHE_DIR
```

- `TF_CACHE_DIR` holds TensorFold's compiled kernels; the first start of each model compiles them and takes longer.
- The configs mount `$HF_DIR` at `/hf` and `$TF_CACHE_DIR` at `/cache`; Part 1's `code/harness/engines.py` expands both when it starts a container.

## 1. Recompute everything

```bash
scripts/recheck.sh
```

Expected last lines:

```
tests_preregistered.json: all match
reported_only.json: all match
```

- `code/tables.py` recomputes, from `data/` and Part 1's `data/`: the locked tests (both McNemar p values per pair, Holm, the bootstrap intervals of the accuracy difference and of the time ratio, the faster-per-correct-answer verdicts) and every reported-only number, including the after-the-run counts of how the replies ended.
- The bootstrap intervals match to the last bit: same seed, a fresh generator per pair, problems in sorted id order.
- Loop flags, zlib ratios and the two answer-format flags (`answer_empty`, `last_line_final`) need the reply text, which is not published for private problems; they are read from `data/p2_items.csv` as recorded.
- `python3 code/tables.py` alone prints the main tables.

## 2. Start a setup by hand

The two configs, exactly as run (port 8120 on localhost; ready when `GET /v1/models` answers):

**Qwen3.8-27B + DFlash2** (about 20 s to start once the kernels are compiled):

```bash
docker run -d --name q4-bench-server --gpus all --ipc host --network host --cpuset-cpus 5-9,15-19 \
  --memory 80g --memory-swap 80g --ulimit memlock=-1 --ulimit stack=67108864 \
  -e TENSORFOLD_KV_DTYPE=fp8 -e TENSORFOLD_MEMORY_RESERVE_GIB=40 -e TENSORFOLD_KV_POOL_GIB=0 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v "${HF_DIR}:/hf:ro" -v "${TF_CACHE_DIR}:/cache" \
  qwen38-tensorfold-repro:0.6.0-trace \
  tensorfold serve /hf/hub/models--nvidia--Qwen3.8-27B-NVFP4/snapshots/482ca0f3832238542f8f5295dde86b5f22711d80 \
  --drafter /hf/hub/models--z-lab--Qwen3.8-27B-DFlash2/snapshots/50307d4c4cde6860d4eee73e2547cd786fe8e8a4 \
  --backend cuda --name Qwen3.8-27B --host 127.0.0.1 --port 8120 --parallel 4 --context 163840 \
  --temperature 1.0 --top-p 0.95 --top-k 20 --thinking --prefill-fp8
```

**Qwen3.8-Flash-Next** (about 70 s to start):

```bash
docker run -d --name q4-bench-server --gpus all --ipc host --network host --cpuset-cpus 5-9,15-19 \
  --ulimit memlock=-1 --ulimit stack=67108864 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v "${HF_DIR}:/hf:ro" -v "${TF_CACHE_DIR}:/cache" \
  qwen38-tensorfold-repro:0.6.0-trace \
  tensorfold serve /hf/hub/models--local-inference-lab--Qwen3.8-Flash-Next-NVFP4/snapshots/7c4f1bc1a2d6847e0cbc01ac6b823f00251de8dd \
  --backend cuda --name Qwen3.8-Flash-Next --host 127.0.0.1 --port 8120 --parallel 4 --context 81920 \
  --temperature 0 --top-p 1 --top-k 0 --thinking --prefill-fp8 --mtp-confidence 0.6 --mtp-drafts 6
```

- `--cpuset-cpus` and `--memory` are our container limits, not engine requirements.
- The server-side sampling flags are defaults only; every request carries its own: `temperature` 1.0, `top_p` 0.95, `top_k` 20, and `chat_template_kwargs: {"enable_thinking": true}`. Flash Next's requests also carry `reasoning_effort: "low"`; the 27B's carry no effort, so its chat template's default applies.
- **Flash Next with several requests at once:** on TensorFold 0.6.0, a prompt of 245-248 tokens on a stream slot that has not grown yet fails every running request ([Qwen3.8 Part 12](https://github.com/NautilusWu/qwen3.8_study/tree/main/qwen38-spark-four-streams#flash-next-at-2-and-8-streams-not-run)). Step 3's runner grows all 4 slots first; if you send requests by hand, send 4 prompts of more than 256 tokens at once after each start.
- Stop with `docker rm -f q4-bench-server`.

## 3. P2-E1 on the 40 public VRB-100 problems

```bash
python3 code/run_vrb_public_p2.py --config code/configs/q27_tf060_p4.json --out results/vrb_Q
python3 code/run_vrb_public_p2.py --config code/configs/fn_tf060_p4_low.json --out results/vrb_F
```

- This runs P2-E1's block code unchanged (`run_p2e1.block`) on the 40 public problems in P2-E1's order: start the server; for Flash Next the prewarm and the probe wave (if any probe request fails, the problems are not sent); warm-up; VRB's system prompt, no extra line, the same seeds, 4 requests at a time, cap 65,536 tokens, 90 minutes per problem; stop.
- It writes `predictions.jsonl` in VRB's format and prints the score, the cap hits and the replies that stopped with no text.
- Expect about 3-4 hours per model (P2-E1's blocks of 50 took 4.6 h for the 27B and 3.8-4.0 h for Flash Next).
- Compare with our per-problem results in `data/p2_items.csv` (rows with `split` = public): 24/40 (27B) and 16/40 (Flash Next). With random sampling, expect your score to differ by a few problems.
- `--ids VRB-P013,VRB-P009` runs a subset (the order is kept).
- To score replies from any other setup: `python3 ../qwen4-spark-fp8-engines/code/e3_quality/score_vrb.py <predictions.jsonl>`.
- The whole P2-E1 as run is `code/run_p2e1.py` (all 100 problems; it needs the full VRB-100 folder with its private parts, `VRB_DIR`), summarized by `code/analyze_p2e1.py`.

### Our check (2026-12-10)

- **Setup:** a fresh copy of the repository (Part 1 as published plus this folder), the two commands above with `--ids VRB-P013,VRB-P009,VRB-P010,VRB-P012`, the GPU otherwise idle.
- **Qwen3.8-27B:** the server was ready in 22.7 s with 92.0 GiB of memory available; 4/4 correct, 0 cap hits.
- **Qwen3.8-Flash-Next:**
  - the server was ready in 77.4 s with 37.1 GiB available;
  - prewarm 0 errors; the probe wave of 246, 247, 248 and 247 tokens all succeeded;
  - 4/4 correct, 0 cap hits.
- **The same text as in P2-E1:** all 8 replies had the same output token count and the same reasoning and answer text as in P2-E1 (same seeds).
- **Times:** about 4 minutes per model, including start-up. Per-request speed was higher than in P2-E1, because here the GPU emptied as the four short problems finished.

## Versions

| Component | Version |
|---|---|
| Engine | TensorFold 0.6.0, image `qwen38-tensorfold-repro:0.6.0-trace` (`sha256:75d748c5ad605502eaa632ba1e7d82f42292deda13b0b77c575a62ee3ee1b93a`), Qwen3.8 series Part 4 |
| Qwen3.8-27B | `nvidia/Qwen3.8-27B-NVFP4` @`482ca0f3832238542f8f5295dde86b5f22711d80`; drafter `z-lab/Qwen3.8-27B-DFlash2` @`50307d4c4cde6860d4eee73e2547cd786fe8e8a4` |
| Qwen3.8-Flash-Next | `local-inference-lab/Qwen3.8-Flash-Next-NVFP4` @`7c4f1bc1a2d6847e0cbc01ac6b823f00251de8dd` |
| Qwen4 rows | Part 1 ([versions](../qwen4-spark-fp8-engines/REPRODUCE.md#versions)) |
| VRB-100 | v1.0.0; public questions and keys sha256 in [Part 1's LICENSES.md](../qwen4-spark-fp8-engines/tasks/vrb100_public/LICENSES.md) |
| Machine | DGX Spark (GB10), kernel 7.0.0-1019-nvidia, driver 580.178.04, Python 3.12.3 |
