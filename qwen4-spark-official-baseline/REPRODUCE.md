# Reproduce

This folder uses Part 1's and Part 2's folders next to it:
- `../qwen4-spark-fp8-engines/`: its harness and E3 runner (imported by this part's code), its 40 public VRB-100 problems, its E3 data;
- `../qwen4-spark-vs-qwen38/`: its per-problem data, for one reference line.

Keep the three folders side by side, as in the repository.

## What can and cannot be reproduced

| | How |
|---|---|
| Every number in the README and the three summaries the analysis wrote during the study, from the published data | step 1, `scripts/recheck.sh` (no GPU) |
| The figures | `figures/make_figures.py` (needs matplotlib) |
| Starting each setup by hand | step 2 |
| The VRB-100 runs on the 40 public problems | step 3 (GPU; hours per model) |
| Our scores on all 100 problems | **not possible from this repository**: 60 problems are private (kept unseen for future model comparisons) |
| The same text as ours | not to be expected: vLLM does not reproduce text even with the same seed (Part 1) |
| Flash Next | step 4 (it did not start for us; [FLASH_NEXT.md](FLASH_NEXT.md)) |

## 0. Prerequisites

- **Recomputing:** Python 3.10 or later, standard library only. No GPU, no task files.
- **Running:**
  - a DGX Spark (GB10) with Docker and the NVIDIA Container Toolkit, nothing else on the GPU;
  - Python 3.10+ on the host (the harness is standard library only).
  - For times comparable to ours: the display off and the desktop idle.
- **Engine image** (the same for the three models that ran), pulled by digest and tagged with the name the configs use:

```bash
docker pull vllm/vllm-openai@sha256:88e0b17b1e873f6a14b69af9977a8ccf7da3e1ed8910c4f15b74b0cde4c308e4
docker tag vllm/vllm-openai@sha256:88e0b17b1e873f6a14b69af9977a8ccf7da3e1ed8910c4f15b74b0cde4c308e4 vllm-openai:nightly-20261210
```

- **Checkpoints, by commit.** The configs mount `$HF_DIR` at `/hf` and expect this layout: two in a Hugging Face cache (`hub/` and `extra/hub/`), two as plain folders under `extra/`.

```bash
export HF_DIR=~/.cache/sb-hf SB_CACHE_DIR=~/.cache/sb-cache
HF_HOME=$HF_DIR hf download Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
HF_HOME=$HF_DIR/extra hf download Qwen/Qwen4-35B-A3B-FP8 --revision 7e689cc8aa1658cac9c3186dacd502852f312385
hf download thinkingmachines/Inkling-2-Mini --revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 --local-dir $HF_DIR/extra/thinkingmachines/Inkling-2-Mini-fcd43a42
hf download nvidia/Qwen3.8-Flash-Next-FP4-Local --revision b9ce18a6887e18c089fdea8509a33e63429a3300 --local-dir $HF_DIR/extra/nvidia/Qwen3.8-Flash-Next-FP4-Local-b9ce18a6
mkdir -p $SB_CACHE_DIR/{inkling,q27,q4,fn}/{vllm,flashinfer,triton,b12x}
```

- The caches under `$SB_CACHE_DIR` keep compiled kernels between starts. The first start of each model compiles them and takes longer.
- Part 1's `code/harness/engines.py` expands `${HF_DIR}`, `${SB_CACHE_DIR}` and `${SECCOMP_PROFILE}` in the configs when it starts a container.

## 1. Recompute everything

```bash
scripts/recheck.sh
```

Expected last lines:

```
summary_main_r2.md: all match
summary_a3.md: all match
summary_a2.md: all match
posthoc.json: all match
```

- `code/tables.py` rebuilds, from `data/`, the folders that the locked analysis code reads: run records, score files, block records, per-problem records without text, the Prometheus counters and the scheduler stats lines.
- It runs that code unchanged (`code/vrb/analyze_vrb.py`, `code/addendum_q4/analyze_q4.py`, `code/addendum_conc/analyze_conc.py`) and compares the output line by line with the summaries the code wrote during the study (`data/as_run/`). That covers the locked tests, the bootstrap intervals (same seed, so the same bits) and every reported table.
- Two cells need the reply text: the loop-detector count and the median zlib ratio of replies that filled the window. They are filled from `data/items.csv`, where they were recorded with the same code at build time.
- It also recomputes the after-the-run numbers of the README and FLASH_NEXT.md and compares them with `data/posthoc.json`.
- `python3 code/tables.py` alone prints everything.

## 2. Start a setup by hand

The configs as run are in `code/configs/`: level 1 of each model, its two fallbacks, and every Flash Next attempt. The three that ran VRB, as `docker run` commands (port 8120 on localhost; ready when `GET /v1/models` answers):

**Qwen4-35B-A3B FP8** (about 2-3 minutes to start):

```bash
docker run -d --name sb-server --gpus all --ipc host --network host --cpuset-cpus 5-9,15-19 --shm-size 16g --ulimit memlock=-1 --ulimit stack=67108864 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_ENGINE_READY_TIMEOUT_S=1800 -v ${HF_DIR}:/hf:ro -v ${SB_CACHE_DIR}/q4/vllm:/root/.cache/vllm -v ${SB_CACHE_DIR}/q4/flashinfer:/root/.cache/flashinfer -v ${SB_CACHE_DIR}/q4/triton:/root/.triton -v ${SB_CACHE_DIR}/q4/b12x:/root/.cache/b12x -e VLLM_USE_RUST_FRONTEND=1 vllm-openai:nightly-20261210 /hf/extra/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/7e689cc8aa1658cac9c3186dacd502852f312385 --served-model-name Qwen4-35B-A3B-FP8 --host 127.0.0.1 --port 8120 --trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 --max-model-len 262144 --disable-flashinfer-autotune --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' --max-num-seqs 32 --language-model-only --gpu-memory-utilization 0.75
```

**Inkling 2 Mini** (about 3-5 minutes):

```bash
docker run -d --name sb-server --gpus all --ipc host --network host --cpuset-cpus 5-9,15-19 --shm-size 16g --ulimit memlock=-1 --ulimit stack=67108864 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_ENGINE_READY_TIMEOUT_S=1800 -v ${HF_DIR}:/hf:ro -v ${SB_CACHE_DIR}/inkling/vllm:/root/.cache/vllm -v ${SB_CACHE_DIR}/inkling/flashinfer:/root/.cache/flashinfer -v ${SB_CACHE_DIR}/inkling/triton:/root/.triton -v ${SB_CACHE_DIR}/inkling/b12x:/root/.cache/b12x vllm-openai:nightly-20261210 /hf/extra/thinkingmachines/Inkling-2-Mini-fcd43a42 --served-model-name Inkling-2-Mini --host 127.0.0.1 --port 8120 --tensor-parallel-size 1 --reasoning-parser inkling --speculative-config '{"method": "dspark", "num_speculative_tokens": 7, "draft_sample_method": "probabilistic"}' --max-model-len 262144 --max-num-seqs 32 --gpu-memory-utilization 0.8
```

**Qwen3.8-27B BF16** (about 2 minutes):

```bash
docker run -d --name sb-server --gpus all --ipc host --network host --cpuset-cpus 5-9,15-19 --shm-size 16g --ulimit memlock=-1 --ulimit stack=67108864 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_ENGINE_READY_TIMEOUT_S=1800 -v ${HF_DIR}:/hf:ro -v ${SB_CACHE_DIR}/q27/vllm:/root/.cache/vllm -v ${SB_CACHE_DIR}/q27/flashinfer:/root/.cache/flashinfer -v ${SB_CACHE_DIR}/q27/triton:/root/.triton -v ${SB_CACHE_DIR}/q27/b12x:/root/.cache/b12x -e VLLM_USE_RUST_FRONTEND=1 vllm-openai:nightly-20261210 /hf/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 --served-model-name Qwen3.8-27B --host 127.0.0.1 --port 8120 --tensor-parallel-size 1 --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 --mm-encoder-tp-mode data --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' --max-model-len 262144 --max-num-seqs 32 --gpu-memory-utilization 0.8
```

- `--cpuset-cpus` is our container limit, not an engine requirement.
- `--gpu-memory-utilization` 0.8 (0.75 for Qwen4) left 17-23 GiB available after loading on our machine. vLLM's default of 0.9 would leave less.
- **Requests** carry the model cards' thinking-mode sampling and the thinking level (each config's `sampling` and `request_extra`):
  - Qwen: `temperature` 1.0, `top_p` 0.95, `top_k` 20, `chat_template_kwargs: {"reasoning_effort": "xhigh"}`; the 27B also `"enable_thinking": true`.
  - Inkling: `temperature` 1.0, `chat_template_kwargs: {"reasoning_effort": 0.99}`.
  - No `max_tokens`.
- Inkling's official config has no tool-call parser, so the warm-up's tool-call prompt (T01) returns HTTP 400 on it. Its runs record that as a warm-up error, which is not counted.
- Stop with `docker rm -f sb-server`.

## 3. The VRB-100 runs on the 40 public problems

```bash
python3 code/run_vrb_public_p3.py --config code/configs/q4_fp8_nightly_l1.json --out results/q4
python3 code/run_vrb_public_p3.py --config code/configs/inkling_vllm_l1.json --out results/inkling
python3 code/run_vrb_public_p3.py --config code/configs/q27_bf16_vllm_l1.json --out results/q27
```

- This runs Part 3's block code unchanged (`code/vrb/run_vrb.py`'s `block`) on the 40 public problems in Part 3's order:
  - start the server; warm-up;
  - VRB's system prompt and the problem, the same seeds, no `max_tokens`, 4 clients by default (`--clients`);
  - stop.
- It writes `predictions.jsonl` in VRB's format and prints the score and the window hits.
- **Our public scores:** Qwen4 26/40, Inkling 29/40, the 27B 24/40 and 25/40 (two runs); per problem in `data/items.csv`, rows with `split` = public. With sampling, expect yours to differ by a few problems.
- **Time:** expect several hours per model at 4 clients. Replies run to tens of thousands of tokens. The 27B in BF16 generates about 2-3 tokens per second per stream when many requests share the GPU, about 8 alone.
- `--ids VRB-P013,VRB-P009` runs a subset (the order is kept). To score replies from any other setup: `python3 ../qwen4-spark-fp8-engines/code/e3_quality/score_vrb.py <predictions.jsonl>`.
- **The runs as made:**
  - `code/run_all.sh` (stage 0 and VRB for the main plan), `code/addendum_conc/run_conc.sh` (A2), `code/addendum_q4/run_smoke_q4.sh` and `run_q4.sh` (A3), `code/addendum_fn/run_fn.sh` and `run_fn_r2.sh` (A1).
  - They need the full VRB-100 folder with its private parts (`VRB_DIR`) and the lock files, which are not published.
  - Stage 0 alone (public prompts only) is `code/s0/s0.py --model <model> --out <dir>`.

### Our check (2026-12-16)

- **Setup:** a fresh copy of the repository (Parts 1 and 2 as published plus this folder). For each of the three setups we ran the command above with `--ids VRB-P013,VRB-P009,VRB-P012,VRB-P010` (the four shortest public problems in our runs) and 4 clients, with the GPU otherwise idle.
- **Results:**

  | Setup | Server ready | Available after loading | Correct | Output tokens | Per-stream speed | Time for the 4 problems |
  |---|---|---|---|---|---|---|
  | Qwen4-35B-A3B FP8 | 189.9 s | 22.1 GiB | 4/4 | 10,397 | 23-30 tok/s | 2.3 min |
  | Inkling 2 Mini | 197.8 s | 21.3 GiB | 4/4 | 13,624 | 36-45 tok/s | 2.0 min |
  | Qwen3.8-27B BF16 | 117.4 s | 17.9 GiB | 4/4 | 14,072 | 9-11 tok/s | 16.2 min |

- **Status:** no request errors, no window hits, the memory guard stayed silent, and every server was alive at the end and then stopped.
- **Inkling's warm-up tool call** returned HTTP 400, as in our runs (its official config has no tool-call parser). It is recorded as a warm-up error, not counted.
- **Comparison with our runs:** all four problems were solved in all four of our VRB runs as well. The text differs from our runs, as expected with vLLM.

## 4. Flash Next

- **The seccomp profile:** `python3 code/addendum_fn/seccomp/make_profile.py` regenerates it from the upstream Docker profile (checked by size and hash). `code/addendum_fn/seccomp/check_profile.py` runs the probe in three small containers.
- **The configs** `code/configs/fn_r2_b12x_l2.json` and `fn_r2_b12x_l3.json` are revision 2. The community image is `eugr/spark-vllm-b12x@sha256:19ab778dd57f019c44caf5df91a671cf688923d1ca9fa8ce92be0c9acb46d215`; tag it as `eugr/spark-vllm-b12x:latest`. Set `SECCOMP_PROFILE` to the generated profile's path.
- **Run them with a memory guard** (the harness's monitor stops the server below 12 GiB available).
- What to expect, and an untested fix, are in [FLASH_NEXT.md](FLASH_NEXT.md).

## Versions

| Component | Version |
|---|---|
| Engine (Inkling, 27B, Qwen4) | `vllm/vllm-openai` nightly 2026-12-10, `sha256:88e0b17b1e873f6a14b69af9977a8ccf7da3e1ed8910c4f15b74b0cde4c308e4` (vLLM main `a7969e711`) |
| Engine (Flash Next, levels 2-3) | `eugr/spark-vllm-b12x`, image ID `sha256:c34501ebfa793ce49408a72e559e70b765fd1e28e1f6012370a744635340cc02`, digest `sha256:19ab778dd57f019c44caf5df91a671cf688923d1ca9fa8ce92be0c9acb46d215` |
| Inkling 2 Mini | `thinkingmachines/Inkling-2-Mini` @`fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` |
| Qwen3.8-27B | `Qwen/Qwen3.8-27B` @`1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` |
| Qwen4-35B-A3B FP8 | `Qwen/Qwen4-35B-A3B-FP8` @`7e689cc8aa1658cac9c3186dacd502852f312385` |
| Qwen3.8-Flash-Next | `nvidia/Qwen3.8-Flash-Next-FP4-Local` @`b9ce18a6887e18c089fdea8509a33e63429a3300` |
| Seccomp base profile | moby `docker-v29.6.2` (commit `3d80467678f6e36325fa9ae3dd486fe91e5652e3`), `vendor/github.com/moby/profiles/seccomp/default.json` |
| VRB-100 | v1.0.0; public questions and keys sha256 in [Part 1's LICENSES.md](../qwen4-spark-fp8-engines/tasks/vrb100_public/LICENSES.md) |
| Machine | DGX Spark (GB10), kernel 7.0.0-1019-nvidia, driver 580.178.04, Docker Engine 29.6.2, Python 3.12.3 |
