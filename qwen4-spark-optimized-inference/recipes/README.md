# Recipes: the two setups we changed

Both are patches for [Alssndr0/qwen4-35b-a3b-spark-vllm](https://github.com/Alssndr0/qwen4-35b-a3b-spark-vllm) (Apache-2.0) and need a DGX Spark, Docker with the NVIDIA runtime, and nothing else on the GPU. Read that repository's README first; its options work unchanged.

**First, the drafter** (790 MB, both setups use it), [from Hugging Face](https://huggingface.co/nw1212/Qwen4-35B-A3B-DFlash2-long-reasoning):

```bash
hf download nw1212/Qwen4-35B-A3B-DFlash2-long-reasoning --local-dir ~/drafter-long-reasoning
sha256sum ~/drafter-long-reasoning/model.safetensors   # 6b3c8798cad72f1a8221a54057aa36436d8a3cb155cb66e31eb6ef3c68d3c17b
```

Its model card: [drafter/README.md](drafter/README.md).

**Which one?** On 100 hard problems they need the same time per correct answer, about 12 minutes ([README](../README.md)). The Dec 22 recipe writes 1.26 times as many tokens per second, but 15 of its 200 replies filled the whole window without an answer; B2-opt and the Dec 11 recipe did that in 3 of 200.

## Recipe of Dec 22 + our drafter (the most tokens per second)

```bash
git clone https://github.com/Alssndr0/qwen4-35b-a3b-spark-vllm.git spark-new && cd spark-new
git checkout 44dfead59616
git apply <this repository>/qwen4-spark-optimized-inference/recipes/new-version-our-drafter/our_drafter.patch
DRAFT_DIR=~/drafter-long-reasoning ./run.sh
```

The patch replaces the drafter's checksum and sets `VP_CUT_TAU=0.12,4:0.15`, `MBX_DFLASH_DRAFT_SCALE=1`, `VP_DRAFT_PAIR=0.7`. With it, `run.sh` prints exactly the server command we measured (apart from the network, the container name and local paths). The settings were chosen for long reasoning, one request at a time. For code and short chat the author's own drafter settings may be better; we did not measure that.

## Recipe of Dec 11 + our changes (B2-opt; fewer replies that fill the window)

```bash
git clone https://github.com/Alssndr0/qwen4-35b-a3b-spark-vllm.git spark-b2opt && cd spark-b2opt
git checkout dceb73b35085
git apply <this repository>/qwen4-spark-optimized-inference/recipes/b2-opt/b2-opt.patch
DRAFT_DIR=~/drafter-long-reasoning ./run.sh
```

[b2-opt/CHANGES.md](b2-opt/CHANGES.md) says what it changes and how each part can be switched off.

Both listen on `http://127.0.0.1:8000/v1` and serve `qwen4-35b-a3b`. The first start downloads the image (27 GB) and the checkpoint (47 GB; the Dec 22 recipe another 18.5 GB), builds the kernels and takes several minutes; later starts take 1.5 to 2.5 minutes. `./stop.sh` stops the server.
