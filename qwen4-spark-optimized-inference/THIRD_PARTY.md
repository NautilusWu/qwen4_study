# Third-party code and weights

This folder contains no model weights and no third-party engine. It contains our measurements, our scripts, and two patches.

| What | Whose | Version used | Licence (as stated by its page on 2026-12-27) |
|---|---|---|---|
| Qwen4-35B-A3B, FP8 | Qwen | `Qwen/Qwen4-35B-A3B-FP8` @`96ea0a85` | Apache-2.0 |
| vLLM nightly | vLLM project | `vllm/vllm-openai`, `sha256:88e0b17b1e87…c308e4` | Apache-2.0 |
| NInfer | Neroued | `Neroued/ninfer` @`c64a4600f`, weights `neroued/Qwen4-35B-A3B-NInfer` @`3250bca6` | Apache-2.0, both |
| Recipes of Dec 11 and Dec 22 | Alssndr0 | `Alssndr0/qwen4-35b-a3b-spark-vllm` @`dceb73b` and @`44dfead`, weights release `weights-1` | Apache-2.0 |
| vLLM image under both recipes | myllmbox | `myllmbox/qwen4-35b-a3b-vllm:v1`, `sha256:0ce8fa44…6b34` | none stated in its repository (`myllmbox/qwen4-35B-A3B-recipe`) |
| NVFP4 checkpoint | RadixArk | `RadixArk/Qwen4-35B-A3B-NVFP4` @`7d83fac3` | Apache-2.0 |
| DFlash2 drafter | RadixArk | `RadixArk/Qwen4-35B-A3B-Dflash2` @`cb9d9b21` | Apache-2.0 since `e2d57346` (2026-12-07); the weights file did not change |
| Hibana | prestonlogan (fork) | `prestonlogan/hibana` @`4073e1f` | Apache-2.0 |
| Recipe for Hibana's fast mode | prestonlogan | `prestonlogan/Qwen4-35B-Single-DGX-Spark` @`19cd9d2` (v1.8.0) | MIT (added 2026-12-16) |
| 3-bit experts | prestonlogan | `prestonlogan/Qwen4-35B-A3B-Experts-W3-GPTQ-Hibana` @`4c786e3e` | Apache-2.0 |

**Closed source.** The myllmbox image contains the controller that decides how many drafts are verified per step (`mbx_depth`) as compiled code without source. Both of Alssndr0's recipes use it, and so do both setups we changed. We ran every engine in a container without a route to the internet.

**Our patches** (`recipes/b2-opt/b2-opt.patch`, `recipes/new-version-our-drafter/our_drafter.patch`) change files of Alssndr0's repository and are published under its licence, Apache-2.0. Each states which commit it applies to; new files carry a notice. The two-stage output head uses the error bound of RaBitQ (arXiv 2405.12497); no code of it is copied.

**The drafter trained further** is a derivative of RadixArk's DFlash2 drafter, published under Apache-2.0 [on Hugging Face](https://huggingface.co/nw1212/Qwen4-35B-A3B-DFlash2-long-reasoning); the same model card is in [recipes/drafter/README.md](recipes/drafter/README.md).
