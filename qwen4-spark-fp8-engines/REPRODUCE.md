# Reproduce

## What can and cannot be reproduced

| | How |
|---|---|
| Every number and test in the README, from the published data | step 1, `scripts/recheck.sh` (no GPU) |
| The figures | `figures/make_figures.py` (needs matplotlib) |
| Starting either setup by hand | step 2 |
| E2's measurements (speed on the public prompts) | step 3 (GPU) |
| E3 on the 40 public VRB-100 problems | step 4 (GPU, about 4-5 hours per engine) |
| Our E3 scores on all 100 problems | **not possible from this repository**: 60 problems are private (kept unseen for future model comparisons) |
| The same text as ours | not possible: sampling is random, and E1 found that neither engine reproduces even greedy text exactly |

## 0. Prerequisites

- **Recomputing:** Python 3.10 or later, standard library only. No GPU, no task files.
- **Running:**
  - a DGX Spark (GB10) with Docker and the NVIDIA Container Toolkit; nothing else on the GPU;
  - Python 3.10+ on the host (the harness is standard library only);
  - for times comparable to ours: the display off and the desktop idle (the Qwen3.8 series, Part 13, found that a running display slows the GPU).

**Images, by digest, tagged with the names the configs use:**

```bash
docker pull vllm/vllm-openai@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67
docker tag vllm/vllm-openai@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67 vllm-openai:qwen4-d835af2c
docker pull lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf
docker tag lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf sglang:qwen4-arm64-ee7b5f2e
```

**Checkpoints, by commit, into a Hugging Face cache** (`$HF_DIR`, which gets a `hub/` folder; about 61 GB):

```bash
export HF_DIR=~/.cache/huggingface CACHE_DIR=~/.cache/qwen4-engines
HF_HOME=$HF_DIR hf download Qwen/Qwen4-35B-A3B-FP8 --revision 7e689cc8aa1658cac9c3186dacd502852f312385
HF_HOME=$HF_DIR hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7
mkdir -p $CACHE_DIR/vllm $CACHE_DIR/sglang
```

- The FP8 checkpoint has 55 files (60.2 GB). The DFlash2 drafter is one `model.safetensors` of 790,326,352 bytes (sha256 `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`); its model card names no licence.
- The checkpoint runs remote code (`--trust-remote-code`, its tokenizer). We read it before the first start: no network, subprocess or eval/exec calls.
- **Only for the checks on E2's code prompts** (`analyze.py grade`): the sandbox image `qwen38-study:0.1.0` of the Qwen3.8 series, built as in its [Part 4 REPRODUCE.md](https://github.com/NautilusWu/qwen3.8_study/blob/main/qwen38-spark-test-time-strategies/REPRODUCE.md). The checks only catch broken output.
- **Only for E2's reference row:** that Part 4 setup (TensorFold 0.6.0 image, Qwen3.8-27B NVFP4 and its DFlash2 drafter) and `TF_CACHE_DIR`.

## 1. Recompute everything

```bash
scripts/recheck.sh
```

Expected last lines:

```
tests_preregistered.json: all match
reported_only.json: all match
positive control: 40/40
```

- `code/tables.py` recomputes, from `data/`:
  - E2a's scores, prefill speeds and both picks, with the locked selection rule;
  - E2's locked ranking and its bootstrap intervals, the post-hoc 3-chunk version, every side table;
  - E3's locked tests (McNemar, both bootstrap intervals, the recommendation) and every reported-only number.

  The bootstrap intervals match to the last bit: same seeds, same order. The loop flags and zlib ratios of capped E3 replies need the reply text, which is not published for private problems; they are read from `data/e3_items.csv` as recorded.
- The last check scores VRB's public keys as replies with `code/e3_quality/score_vrb.py`: all 40 must be correct.
- `python3 code/tables.py` alone prints the main tables.

## 2. Start a setup by hand

The two E2 picks, exactly as run (port 8120 on localhost, the model served as `Qwen4-35B-A3B-FP8`; ready when `GET /v1/models` answers):

**vLLM + MTP 1** (about 2-3 minutes to start):

```bash
docker run -d --name q4-bench-server --gpus all --ipc host --network host --cpuset-cpus 5-9,15-19 \
  --memory 80g --memory-swap 80g --ulimit memlock=-1 --ulimit stack=67108864 \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_USE_RUST_FRONTEND=1 -e VLLM_ENGINE_READY_TIMEOUT_S=1800 \
  -v "${HF_DIR}:/hf:ro" -v "${CACHE_DIR}/vllm:/root/.cache" \
  vllm-openai:qwen4-d835af2c \
  /hf/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/7e689cc8aa1658cac9c3186dacd502852f312385 \
  --served-model-name Qwen4-35B-A3B-FP8 --host 127.0.0.1 --port 8120 --trust-remote-code \
  --enable-prefix-caching --tensor-parallel-size 1 --max-model-len 163840 --disable-flashinfer-autotune \
  --attention-config.indexer_kv_dtype fp8 --kv-cache-dtype fp8 --gpu-memory-utilization 0.75 \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}'
```

**SGLang + DFlash2** (about 5 minutes to start):

```bash
docker run -d --name q4-bench-server --gpus all --ipc host --network host --cpuset-cpus 5-9,15-19 \
  --memory 80g --memory-swap 80g --ulimit memlock=-1 --ulimit stack=67108864 \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -v "${HF_DIR}:/hf:ro" -v "${CACHE_DIR}/sglang:/root/.cache" \
  sglang:qwen4-arm64-ee7b5f2e \
  python3 -m sglang.launch_server \
  --model-path /hf/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/7e689cc8aa1658cac9c3186dacd502852f312385 \
  --served-model-name Qwen4-35B-A3B-FP8 --host 127.0.0.1 --port 8120 --trust-remote-code \
  --context-length 163840 --reasoning-parser qwen4 --tool-call-parser qwen4 --mem-fraction-static 0.65 \
  --qsa-indexer-dtype fp8_e4m3 --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16 --enable-metrics \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path /hf/hub/models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 \
  --speculative-dflash-block-size 8 --speculative-draft-kv-cache-dtype bf16 --speculative-use-block-verification
```

- `--cpuset-cpus` and `--memory` are our container limits, not engine requirements.
- Send requests with the model card's thinking sampling: `temperature` 1.0, `top_p` 0.95, `top_k` 20, `reasoning_effort` "high".
- Stop with `docker rm -f q4-bench-server`.

The configs in `code/*/configs/` hold the same arguments; the harness starts and stops the containers itself (steps 3 and 4).

## 3. E2: speed on the public prompts

One block like E2b's, with the same requests (start the server, warm up, the 30 test prompts one at a time, the 12 long-context prompts, the 30 prompts at 2 and 4 requests, stop). E2's own runner, `code/e2_speed/e2_block.py`, also saved `/metrics` snapshots for the acceptance numbers:

```bash
python3 code/harness/run_block.py --config code/e2_speed/configs/e2_sglang_dflash2.json --out results/speed_S \
  --sections warmup,S1,S3,S4 --s4-mode closed
python3 code/harness/analyze.py grade results/speed_S      # needs the sandbox image (step 0)
python3 code/harness/analyze.py summary results/speed_S
python3 code/e2_speed/speed_3chunks.py results/speed_S
```

- Use `code/e2_speed/configs/e2_vllm_mtp1.json` for vLLM. Other settings of the selection are in the same folder.
- **Read the speed from `speed_3chunks.py`.** `analyze.py summary` (as run) averages every request. A tool-call reply that arrives in 1-2 chunks then inflates the tool category and the overall mean (in our check, 243 tok/s for vLLM's tool category and 62.1 overall, against 44.9 with the 3-chunk rule).
- The whole E2 as run: `code/e2_speed/e2a.py` (the selection) and `code/e2_speed/e2b.py` (three passes with the reference row), summarized by `code/e2_speed/analyze_e2.py`. About 9 hours.

## 4. E3: the 40 public VRB-100 problems

```bash
python3 code/e3_quality/run_vrb_public.py --config code/e3_quality/configs/e2_sglang_dflash2.json --out results/vrb_S
python3 code/e3_quality/run_vrb_public.py --config code/e3_quality/configs/e2_vllm_mtp1.json --out results/vrb_V
```

- This runs E3's block code unchanged (`run_e3.block`) on the 40 public problems in E3's order: VRB's system prompt, no extra line, E3's seeds, 4 requests at a time, cap 65,536 tokens, 90 minutes per problem.
- It writes `predictions.jsonl` in VRB's format and prints the score.
- Expect about 4-5 hours per engine (E3's blocks of 50 took 4.8 h on SGLang and 5.5 h on vLLM).
- Compare with our per-problem results in `data/e3_items.csv` (rows with `split` = public): 16/40 (vLLM) and 19/40 (SGLang). With random sampling, expect your score to differ by a few problems.
- To score replies from any other setup: `python3 code/e3_quality/score_vrb.py <predictions.jsonl>`, one `{"id": ..., "response": ...}` per line.

**Ours.** We ran steps 1, 3 (warm-up and the 30 test prompts only) and 4 (4 short public problems: `--ids VRB-P013,VRB-P009,VRB-P010,VRB-P012`) on a clean copy of this folder, 2026-12-07 17:40-18:20. GPU free, no other model server, display off, engine caches already warm.

| | vLLM + MTP 1 | SGLang + DFlash2 |
|---|---|---|
| server start (speed block / VRB block) | 137 s / 126 s | 312 s / 294 s |
| memory available after loading | 22.8 GiB | 31.8 GiB |
| 30 test prompts, generation speed (>= 3 chunks) | 44.9 tok/s (29 of 30; T08 arrived in 2 chunks) | 72.8 tok/s (29 of 30; T08 in 1 chunk) |
| E2's three passes, for comparison | 45.1, 37.8, 45.0 | 69.9, 73.2, 73.6 |
| checks on the 30 prompts | 28/30 (C03, C06) | 28/30 (C03, Z06) |
| 4 VRB public problems | 4/4, no cap hit, 2.5 min of item time | 4/4, no cap hit, 2.2 min |
| errors, time-outs, memory guard | none | none |

The 4 problems were picked as the shortest public ones in E3; both engines got all 4 right there too. Step 1 printed the three expected lines. After the run the GPU had no process left.

## Versions

| Component | Version |
|---|---|
| vLLM | day-0 image `vllm/vllm-openai@sha256:d835af2c…` (0.1.dev26393+gf247de72b) |
| SGLang | day-0 image `lmsysorg/sglang@sha256:ee7b5f2e…` (0.5.24.dev1+gcd1dc28) |
| Model | `Qwen/Qwen4-35B-A3B-FP8` @`7e689cc8aa1658cac9c3186dacd502852f312385` |
| Drafter (SGLang) | `RadixArk/Qwen4-35B-A3B-Dflash2` @`cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` |
| Reference row | TensorFold 0.6.0 (`qwen38-tensorfold-repro:0.6.0-trace`), `nvidia/Qwen3.8-27B-NVFP4` @`482ca0f3`, `z-lab/Qwen3.8-27B-DFlash2` @`50307d4c` (Qwen3.8 series, Part 4) |
| VRB-100 | v1.0.0; public questions and keys sha256 in [tasks/vrb100_public/LICENSES.md](tasks/vrb100_public/LICENSES.md) |
| Machine | DGX Spark (GB10), kernel 7.0.0-1019-nvidia, driver 580.178.04, Python 3.12.3 |
