# Qwen3.8-Flash-Next on one DGX Spark: why the server never started

**Short version.** Seven starts, three causes:
1. vLLM nightly does not know two flags of NVIDIA's command;
2. Docker's default seccomp profile blocks the disk reader of the community image NVIDIA names;
3. once that was allowed, all four remaining starts were stopped by our memory guard about 35 seconds after the weights had loaded.

For the third, our explanation is a PyTorch allocator effect during model loading, not the model needing that much memory. It rests on two public reports about the same checkpoint and on the code in the image. **It was not reproduced on our machine, and the fix was not tried:** the user stopped the Flash Next attempts after the fourth guard stop.

Everything below can be checked against the files in this folder or the links given.

## What was run

- **Checkpoint:** `nvidia/Qwen3.8-Flash-Next-FP4-Local` @`b9ce18a6887e18c089fdea8509a33e63429a3300`, NVIDIA's quantization-aware distilled NVFP4 release, 71.74 GB as loaded. The official BF16 (360 GB) and FP8 (185.6 GB) releases do not fit in 128 GB.
- **Server command:** NVIDIA's model card command for DGX Spark, every environment variable and flag. The full command as run is in [code/configs/](code/configs/) (`fn_*.json`). Our changes:
  - host, port, served name, local paths, offline mode, no Hugging Face token;
  - `--max-model-len 262144` (all models in this study);
  - `--max-num-seqs 32` on level 2 (level 3 keeps NVIDIA's 8);
  - `--gpu-memory-utilization` 0.8 (NVIDIA's value) or 0.7 (revision 2);
  - no `--security-opt seccomp=unconfined` and no `apparmor=unconfined`: we do not weaken container security without the user's decision (see below).
- **Engines:**
  - level 1: the vLLM nightly used for the other models;
  - levels 2 and 3: the community image the model card names, `eugr/spark-vllm-b12x:latest`, pulled 2026-12-11 and 2026-12-13 (the same image both times):
    - image ID `sha256:c34501ebfa793ce49408a72e559e70b765fd1e28e1f6012370a744635340cc02`;
    - repository digest `sha256:19ab778dd57f019c44caf5df91a671cf688923d1ca9fa8ce92be0c9acb46d215`;
    - created 2026-11-02;
    - vLLM `0.1.dev21830+g8244d1c44.d20261102` (from its start log), PyTorch 2.13.0+cu130.
- **Memory guard:** a monitor reads the machine's `MemAvailable` once a second and stops the server below 12 GiB. On GB10 the GPU's memory is the machine's memory, and GPU allocations do not show in any process's resident memory. Without a guard, the kernel's OOM killer may pick other processes (see the reports below).

| Plan | Start (2026) | Config | What changed | Outcome | Seconds | MemAvailable at the stop |
|---|---|---|---|---|---|---|
| main | 12-11 | `fn_fp4l_vllm_l1` | vLLM nightly | `vllm: error: unrecognized arguments: --mamba-cache-mode align --gdn-decode-kernel b12x` | 9 | – |
| main | 12-11 | `fn_fp4l_b12x_l2` | community image, 32 seqs | `RuntimeError: io_uring initialization failed: Operation not permitted` | about 15 | – |
| main | 12-11 | `fn_fp4l_b12x_l3` | same, 8 seqs | same | about 15 | – |
| A1 rev. 1 | 12-13 | `fn_fp4l_b12x_l2_iou` | seccomp: Docker default + 3 `io_uring` calls; fraction 0.8 | memory guard | 186.1 | 7.92 GiB |
| A1 rev. 1 | 12-13 | `fn_fp4l_b12x_l3_iou` | same, 8 seqs | memory guard | 175.1 | 7.53 GiB |
| A1 rev. 2 | 12-15 | `fn_r2_b12x_l2` | fraction 0.7 | memory guard | 176.1 | 8.10 GiB |
| A1 rev. 2 | 12-15 | `fn_r2_b12x_l3` | fraction 0.7, 8 seqs | memory guard | 177.1 | 5.86 GiB |

Sources: [data/stage0.json](data/stage0.json) (start times, errors, guard), [data/flash_next_memory.csv](data/flash_next_memory.csv) (memory once a second, seconds since the container start), [data/posthoc.json](data/posthoc.json) (the numbers in this table).

**The seccomp step.** The community image keeps a large lookup table on disk (`VLLM_PLE_TABLE_MEMORY=disk`) and reads it with `io_uring` (`B12X_DISK_BACKEND=io_uring`). Docker 29.6.2's default seccomp profile refuses `io_uring_setup`, `io_uring_enter` and `io_uring_register`. NVIDIA's command uses `seccomp=unconfined`. The user chose the narrower option: Docker's own default profile plus one rule allowing exactly those three calls.
- **The profile:** [code/addendum_fn/seccomp/](code/addendum_fn/seccomp/). It contains the upstream profile from moby `docker-v29.6.2`, its licence, the generator and the generated profile.
- **A probe in three small containers** confirmed it:
  - default profile: the three `io_uring` calls refused;
  - our profile: allowed;
  - every other probed call: the same result under both.

  Results in [data/flash_next_seccomp_check.json](data/flash_next_seccomp_check.json). After this change the `io_uring` error was gone.

## What the memory did

![Flash Next memory at start-up](figures/flash_next_memory.png)

All four starts that got past the `io_uring` step look the same:

1. **About 25 to 40 s:** available memory drops from about 115 GiB to about 44 GiB. The engine reserves room for the weights before reading most of them (the log shows 8.6 GB read at that point).
2. **About 40 to 140 s:** a slow decline to about 38 GiB while the weights are read, then to about 35 GiB. The one start log we kept, [data/flash_next_r2_l3_start_log.txt](data/flash_next_r2_l3_start_log.txt) (revision 2, 8 seqs), shows:
   - the b12x loader routing 21 shards;
   - `Loading weights took 113.20 seconds`, 71.74 GB, at 139.7 s after the container started.
3. **About 34 s later, with no new log line,** available memory falls from about 35 GiB to below 12 GiB within 2 to 6 seconds. Two details:
   - The line vLLM prints next, `Model loading took ...`, never appeared, so the KV cache had not been allocated yet.
   - In the first revision-1 start the fall came in two waves (down to about 18 GiB, back to about 29, then down again). This is what a cache that is released and then refilled looks like.
4. The guard stops the server at the first sample below 12 GiB. The true minimum is unknown: the curve was still falling by 6 to 7 GiB per second.

**The memory fraction made no difference:** 0.8 and 0.7 failed at the same point, at 7.92/7.53 and 8.10/5.86 GiB. This was the only change of revision 2, chosen before we had the start log. The fall happens before vLLM sizes the KV cache, which is the only thing that fraction controls. Revision 2 was therefore based on a wrong diagnosis.

**Our own logs stop there.** The guard stops and removes the container, so the runner could not save the server log of the four starts it stopped (`No such container`). We kept the one above by reading `docker logs -f -t` while that start ran; this does not affect the run.

## Our explanation

**Step 1: vLLM limits block splitting while it loads the model.** In this image:
- `vllm/v1/worker/gpu_worker.py` wraps model loading (`load_model`, lines 542-547) in `_scoped_allocator_max_split(max_split_size_mb=20)`.
- That function (lines 369-395) appends `max_split_size_mb:20` to the existing `PYTORCH_CUDA_ALLOC_CONF`. It skips this only when `expandable_segments:True` is set.

**Step 2: after reading the weights, the b12x path reworks the expert scales layer by layer.**
- `vllm/model_executor/layers/quantization/nvfp4_csf.py`, `process_weights_after_loading` (line 289), calls the NVFP4 preparation for each MoE layer.
- With NVIDIA's `VLLM_B12X_MOE_FP4_FORCE_A16=1`, this runs `prepare_w4a16_modelopt_nvfp4_weights`, in `b12x/moe/_shared/kernels/w4a16/prepare.py` (line 899).
- In revision 1, the Triton kernels compiled during that window came from b12x's `_lib/quant/_csf_prepare.py`.

**Step 3: what the two together do.**
- With the split limit, large freed blocks are reused only by requests of nearly the same size, so PyTorch's caching allocator keeps asking the driver for more memory.
- On a discrete GPU, that cache sits in GPU memory and costs nothing visible. On GB10 it is the machine's memory.
- The cache grows by tens of GiB until the driver refuses an allocation. PyTorch then frees its cache and retries, which is the rebound seen in the curve.

**Evidence from other people (same checkpoint revision `b9ce18a`, the same kind of image):**

- [eugr/spark-vllm-docker issue #388](https://github.com/eugr/spark-vllm-docker/issues/388):
  - the same fall of about 28 GiB, about 30 seconds after the weights finished;
  - without a guard, the kernel's OOM killer spent about 18 minutes killing other processes of the user's session; the original reporter rebooted;
  - another commenter sampled the process with `py-spy` at the bottom of the fall and found `prepare_w4a16_modelopt_nvfp4_weights` under `process_weights_after_loading`;
  - a later comment explains the allocator mechanism and links the measurements below.
- [Hugging Face discussion #13 on the model](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local/discussions/13):
  - memory fractions 0.8, 0.72 and 0.65 were all stopped by a memory guard;
  - with `PYTORCH_ALLOC_CONF=per_process_memory_fraction:0.72` the fall stopped, but the window had to be cut to 131,072 tokens.
- [hasso5703/dgx-spark-qwen38, `docs/flash-local-lane.md`, section "Memory"](https://github.com/hasso5703/dgx-spark-qwen38/blob/main/docs/flash-local-lane.md#memory), sampling every 0.2 s:
  - without the fix: available memory fell from 37 to 1.05 GiB in 8 seconds, the driver logged `NV_ERR_NO_MEMORY`, and memory was back at 42 GiB within a second;
  - with `PYTORCH_CUDA_ALLOC_CONF=per_process_memory_fraction:0.95,garbage_collection_threshold:0.8`: two starts kept 18.7 and 19.1 GiB free at their lowest, with the same KV cache and the same decode speed;
  - the page also reports five more starts with lows of at least 11.7 GiB.
- The `eugr/spark-vllm-docker` recipe later added `PYTORCH_ALLOC_CONF: per_process_memory_fraction:0.8` (commit `8ce8c5a`, cited in issue #388).

**Why the proposed fix should work:**
- In this image's PyTorch, `per_process_memory_fraction` sets a ceiling: 0.95 × 121.7 GiB is about 115.6 GiB, which nothing reaches.
- With a ceiling set, `garbage_collection_threshold:0.8` makes PyTorch reclaim its own cached blocks once its usage passes about 92.5 GiB, before it asks the driver for more.
- vLLM appends its split limit to these settings rather than replacing them, so both stay in force during loading.

**What we did not check:**
- we did not run the fix;
- we did not profile the fall ourselves;
- we do not know the true minimum without the guard.

The explanation fits:
- all four of our curves;
- the timing in our start log;
- the code in the image;
- the external measurements.

It remains an explanation, not a reproduction.

## How to check it yourself

The code lines, straight from the image (no GPU, no network):

```bash
IMG=eugr/spark-vllm-b12x@sha256:19ab778dd57f019c44caf5df91a671cf688923d1ca9fa8ce92be0c9acb46d215
PKG=/usr/local/lib/python3.12/dist-packages
docker run --rm --network none --entrypoint sed "$IMG" -n '369,395p;542,550p' $PKG/vllm/v1/worker/gpu_worker.py
docker run --rm --network none --entrypoint sed "$IMG" -n '289,320p' $PKG/vllm/model_executor/layers/quantization/nvfp4_csf.py
docker run --rm --network none --entrypoint grep "$IMG" -n 'def prepare_w4a16_modelopt_nvfp4_weights' $PKG/b12x/moe/_shared/kernels/w4a16/prepare.py
```

Our measurements:
- **Memory:** [data/flash_next_memory.csv](data/flash_next_memory.csv). Columns: attempt (config name), seconds since the container start, MemAvailable in GiB, sampled once a second.
- **Start log:** [data/flash_next_r2_l3_start_log.txt](data/flash_next_r2_l3_start_log.txt).
- **Start records:** [data/stage0.json](data/stage0.json), entries `results/fn`, `results_fn_sec/fn` and `results_fn_r2/fn`.
- **Recompute the table above:** `python3 code/tables.py` (section `flash_next_memory` of its output).

To try the fix (not tested by us): add `-e PYTORCH_CUDA_ALLOC_CONF=per_process_memory_fraction:0.95,garbage_collection_threshold:0.8` to the container in `code/configs/fn_r2_b12x_l3.json`, keep a memory guard, and watch `MemAvailable` once a second (or faster) during the first five minutes.

## The decisions along the way

All were the user's, written into the addendum before the next start:
- **12-11:** allow `seccomp=unconfined` for this container only.
- **12-12**, before that ran: replace it with the narrower profile above. The user: "safer, and others can use the same config".
- **12-13**, after the first two guard stops: keep the 12 GiB guard and lower the memory fraction to 0.7, the same fallback the main plan gave the other models. Not chosen: lowering the guard, or running without the desktop, which would save about 3 GiB.
- **12-15**, after the second two guard stops and after we had found the explanation above: no revision 3. Flash Next stays "not run" in this baseline.
