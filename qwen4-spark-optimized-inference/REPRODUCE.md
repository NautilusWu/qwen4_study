# Reproduce

This folder uses Part 1's and Part 3's folders next to it (`../qwen4-spark-fp8-engines/`: harness, runner, scorer, the 40 public problems; `../qwen4-spark-official-baseline/`: its Qwen4 run and helper code). Keep them side by side, as in the repository.

## What can and cannot be reproduced

| | How |
|---|---|
| Every table of the README and every summary the analysis wrote, from the published data | step 1 (no GPU) |
| The figures | `python3 figures/make_figures.py` (needs matplotlib) |
| Starting each of the six setups | step 2 |
| The 40 public problems on any of them | step 3 (hours per setup) |
| Our scores on all 100 problems | **not from this repository:** 60 problems are private, kept unseen for later comparisons |
| The same text as ours | not to be expected: these engines do not repeat a text exactly, even with the same seed |

## 1. Recompute everything

```bash
scripts/recheck.sh
```

Python 3.10 or later, standard library only. It rebuilds the run folders from `data/`, runs the locked analysis code unchanged on them and compares every line with what that code wrote during the study. Expected: eight lines ending in `all match`. `python3 code/tables.py` prints the summaries (the later ones are in Chinese, as run).

Three kinds of numbers need the replies, which are not published: the loop detector, the share of repeated 12-word sequences, and a compression ratio of replies that filled the window. They were computed with the same code when `data/` was built.

## 2. Start a setup

A DGX Spark (GB10) with Docker and the NVIDIA runtime, nothing else on the GPU. One setup at a time. For times comparable to ours, keep the desktop idle and the display off.

### The two setups we changed

[recipes/README.md](recipes/README.md): clone Alssndr0's repository, apply our patch, download the drafter, `./run.sh`. They serve `qwen4-35b-a3b` on port 8000.

### Alssndr0's recipe of Dec 11, as shipped

```bash
git clone https://github.com/Alssndr0/qwen4-35b-a3b-spark-vllm.git && cd qwen4-35b-a3b-spark-vllm && git checkout dceb73b35085 && ./run.sh
```

### Official FP8 on vLLM

The checkpoint goes into a Hugging Face cache, as in Part 3 but at the newer commit (new draft weights, same main weights):

```bash
export HF_DIR=~/.cache/sb-hf SB_CACHE_DIR=~/.cache/sb-cache
HF_HOME=$HF_DIR/extra hf download Qwen/Qwen4-35B-A3B-FP8 --revision 96ea0a8503cae69ab63ba4710bce595e50d2998e
docker pull vllm/vllm-openai@sha256:88e0b17b1e873f6a14b69af9977a8ccf7da3e1ed8910c4f15b74b0cde4c308e4
mkdir -p $SB_CACHE_DIR/q4/{vllm,flashinfer,triton,b12x}
docker run -d --name q4-official --gpus all --ipc host --network host --cpuset-cpus 5-9,15-19 --shm-size 16g --ulimit memlock=-1 --ulimit stack=67108864 \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_ENGINE_READY_TIMEOUT_S=1800 -e VLLM_USE_RUST_FRONTEND=1 -v $HF_DIR:/hf:ro \
  -v $SB_CACHE_DIR/q4/vllm:/root/.cache/vllm -v $SB_CACHE_DIR/q4/flashinfer:/root/.cache/flashinfer -v $SB_CACHE_DIR/q4/triton:/root/.triton -v $SB_CACHE_DIR/q4/b12x:/root/.cache/b12x \
  vllm/vllm-openai@sha256:88e0b17b1e873f6a14b69af9977a8ccf7da3e1ed8910c4f15b74b0cde4c308e4 \
  /hf/extra/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/96ea0a8503cae69ab63ba4710bce595e50d2998e --served-model-name Qwen4-35B-A3B-FP8 --host 127.0.0.1 --port 8120 \
  --trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 --max-model-len 262144 --disable-flashinfer-autotune --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
  --max-num-seqs 32 --language-model-only --gpu-memory-utilization 0.75
```

Ready after 3 to 4 minutes, port 8120. Stop with `docker rm -f q4-official`.

### NInfer

From `code/optimized_inference/` (the build downloads a CUDA 13.4 image and Ubuntu packages, then compiles without network):

```bash
git clone https://github.com/Neroued/ninfer.git src/ninfer && git -C src/ninfer checkout c64a4600f9603ab41c2455845907d754b33c495b
engines/ninfer/build.sh
hf download neroued/Qwen4-35B-A3B-NInfer qwen4_35b_a3b.ninfer --revision 3250bca609af3575a8f22f775171453effb5d897 --local-dir $HF_DIR/extra/p4-localdirs/ninfer
docker run -d --name q4-ninfer --gpus all -p 127.0.0.1:8080:8080 --user $(id -u):$(id -g) -e HOME=/tmp -v $PWD/src/ninfer:/src:ro -v $HF_DIR/extra:/hf:ro -v $PWD/p2:/cfg:ro \
  ninfer-build:13.4.3 /src/build/dgx-spark-release/apps/ninfer-serve --config /cfg/b1.toml
```

`p2/b1.toml` is the author's Spark example with our model path and 20 GiB of memory kept free. Model name `qwen4-35b-a3b`, port 8080.

### Hibana, fast mode

From `code/optimized_inference/`:

```bash
git clone https://github.com/prestonlogan/hibana.git src/hibana && git -C src/hibana checkout 4073e1ff7abb5bf0632420f66b09fe9a9e75f5a0
git clone https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark.git src/preston && git -C src/preston checkout 19cd9d2997538137d60901b408e5b387dab63521
mkdir -p engines/hibana/uvcache && engines/hibana/setup.sh
HF_HOME=$HF_DIR/extra hf download prestonlogan/Qwen4-35B-A3B-Experts-W3-GPTQ-Hibana --revision 4c786e3ed901beeb9f6b9c5f6fcf13f19f45fb68
HF_HOME=$HF_DIR/extra hf download RadixArk/Qwen4-35B-A3B-NVFP4 --revision 7d83fac3c8f038eebf69d6373e332853fb5001a7
HF_HOME=$HF_DIR/extra hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7
docker run -d --name q4-hibana --gpus all --shm-size 16g -p 127.0.0.1:8001:8000 --user $(id -u):$(id -g) -e HOME=/tmp -e UV_CACHE_DIR=/uvcache/cache -e UV_PYTHON_INSTALL_DIR=/uvcache/python -e UV_OFFLINE=1 \
  -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 -e HIBANA_CONFIG_FILE=/recipe/tools/hibana-fast.env -e HIBANA_W3_CHECKPOINT=/hf/hub/models--prestonlogan--Qwen4-35B-A3B-Experts-W3-GPTQ-Hibana/snapshots/4c786e3ed901beeb9f6b9c5f6fcf13f19f45fb68 \
  -e HIBANA_MODEL_ALIAS=Qwen4-35B-A3B -e TRITON_CACHE_DIR=/uvcache/triton -e HIBANA_HOST_FLOOR_GIB=16 -v $PWD/engines/hibana/uvcache:/uvcache -v $PWD/src/hibana:/hibana -v $HF_DIR/extra:/hf:ro -v $PWD/src/preston:/recipe:ro \
  -w /hibana hibana-env:13.0.1 uv run --frozen hibana serve qwen4 --host 0.0.0.0 --port 8000
```

Model name `Qwen4-35B-A3B`, port 8001. The author runs Hibana directly on the host; the container is ours.

**In our runs** every server was on a Docker network without a route out (`docker network create --internal`), reached by its container address, with a check at every start that it could not resolve or open anything outside. The commands above publish a port on 127.0.0.1 instead, which does not stop a container from reaching the internet.

## 3. The 40 public problems

With a server running:

```bash
python3 code/run_vrb_public_p4.py --url http://127.0.0.1:8000 --model qwen4-35b-a3b --out results/new
```

- It sends the same requests as our runs (messages, order, seeds, sampling, `max_tokens`), one at a time, and scores them with VRB's rules. `--ids VRB-P013,VRB-P009` runs a subset. It works with any OpenAI-compatible server of this model.
- Our public scores: official FP8 21/40, NInfer 21, Dec 11 recipe 23, Hibana 14, B2-opt 26, Dec 22 recipe with our drafter 22 (second run 19). Expect yours to differ by a few problems.
- **For speed, leave out the 21 public problems our drafter was trained on** (list in [recipes/drafter/README.md](recipes/drafter/README.md)) if you test a setup that uses it.
- Expect 4 to 15 hours for all 40, depending on the setup.

### Our check

On 2026-12-27 we followed these instructions in a fresh copy of the repository, with the two recipes cloned from GitHub again, and ran `--ids VRB-P010,VRB-P023,VRB-P007` (short problems, not among the drafter's training problems). Model files and the two engines we had to build were already on the machine.

| Setup | First start | Available after loading | Correct | Output tokens | Tokens per second | Our run on these three |
|---|---|---|---|---|---|---|
| Dec 22 recipe + our drafter | 335 s, checksums and kernel builds included | 17.3 GiB | 3/3 | 22,232 | 194.7 | 191.8 |
| B2-opt | 366 s, checksums and kernel builds included | 18.3 GiB | 2/3 | 32,465 | 160.3 | 163.0 |
| Official FP8 | 206 s | 22.3 GiB | 3/3 | 26,751 | 49.4 | 49.2 |
| NInfer | 22 s | 22.4 GiB | 3/3 | 23,427 | 122.6 | 118.2 |
| Hibana fast mode | 95 s | 35.9 GiB | 3/3 | 19,696 | 210.8 | 210.4 |

No request failed and no reply filled the window. In our runs every setup had solved all three problems; replies are sampled, so one miss is nothing unusual. The first try with B2-opt failed because our patch lacked a file; the patch here is the corrected one.

## 4. The runs as made

- `code/optimized_inference/`: the four public setups. `r0/` to `r3/` reproduce the authors' own numbers, `p2/` checks each setup, `p3/run_all.sh` is the run on all 100 problems, `p3/score_p4.sh` and `p3/analyze_p4.py` the analysis.
- `code/b2_opt/vrb100/`: B2-opt. `code/speed_research/b2_new/`: the Dec 22 recipe on 14 problems (speed, distance to the official FP8); `vrb100/` its first run on all 100; `vrb100_s2/` the second.
- They need the whole VRB-100 with its private parts (`VRB_DIR`), recorded texts and lock files, which are not published. They are here so that the exact procedure can be read.

## Versions

| Component | Version |
|---|---|
| Official FP8 | `Qwen/Qwen4-35B-A3B-FP8` @`96ea0a8503cae69ab63ba4710bce595e50d2998e`; `vllm/vllm-openai@sha256:88e0b17b1e873f6a14b69af9977a8ccf7da3e1ed8910c4f15b74b0cde4c308e4` |
| NInfer | `c64a4600f9603ab41c2455845907d754b33c495b`; weights @`3250bca609af3575a8f22f775171453effb5d897`; CUDA 13.4.3 toolchain |
| Alssndr0's recipes | Dec 11: `dceb73b35085095518456a5ab4f68568d9447fc2`; Dec 22: `44dfead59616`, weights release `weights-1`; image `myllmbox/qwen4-35b-a3b-vllm:v1@sha256:0ce8fa44f839e35f36d061eac777957f6a6a112efb13aace53304572237e6b34` |
| NVFP4 checkpoint, drafter | `RadixArk/Qwen4-35B-A3B-NVFP4` @`7d83fac3c8f038eebf69d6373e332853fb5001a7`; `RadixArk/Qwen4-35B-A3B-Dflash2` @`cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` |
| Our drafter | sha256 `6b3c8798cad72f1a8221a54057aa36436d8a3cb155cb66e31eb6ef3c68d3c17b` |
| Hibana | `4073e1ff7abb5bf0632420f66b09fe9a9e75f5a0`; recipe v1.8.0 `19cd9d2997538137d60901b408e5b387dab63521`; experts @`4c786e3ed901beeb9f6b9c5f6fcf13f19f45fb68` |
| VRB-100 | v1.0.0; sha256 of the public files in [Part 1's LICENSES.md](../qwen4-spark-fp8-engines/tasks/vrb100_public/LICENSES.md) |
| Machine | DGX Spark (GB10), kernel 7.0.0-1019-nvidia, driver 580.178.04, Python 3.12.3 |
