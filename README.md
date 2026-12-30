# moss-image-fast-train

High-throughput full fine-tuning engine for **[OpenMOSS-Team/MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base)** (`5.082B` dense single-stream DiT + frozen `Qwen3.5-9B` + frozen `AutoencoderKLFlux2`) with **zero architecture changes, zero objective changes, and zero token dropping (no TREAD)**.

Engineered for maximum FP8 MFU on **AMD Instinct MI325X / MI300X (ROCm / CDNA3)** with full fallback portability to **NVIDIA Hopper / Ada / Blackwell (CUDA)** via `torch._scaled_mm`.

---

## Key Optimizations

| Component | Optimization | Impact (2× MI325X @ 512px) |
|---|---|---|
| **FP8 GEMMs (`hipBLASLt` `COL16_4R16`)** | Custom C++ dispatcher ([`hblt_swiz_fp8.cpp`](src/moss_train/csrc/hblt_swiz_fp8.cpp)) with `HIPBLASLT_ORDER_COL16_4R16` preshuffled weights & disk-cached top-64 heuristic autotuning; zero-overhead Triton swizzle baked into weight-refresh and `dW` rescale-transpose kernels | All 11 MOSS GEMMs hit **`1,406–1,564 TF/s`** on real data (`+7.6%` full block) |
| **1-Node Fused Transformer Block** | [`TritonMOSSBlockFP8Fn`](src/moss_train/moss_triton_kernels.py) fuses all 42 layers per block: single-pass `RMSNorm+AdaLN+RowFP8` fwd, fused `ResAddGate1+RMSNorm2+AdaLN2` fwd **and** bwd (`0.490 → 0.374 ms`, `-390 MB` HBM traffic/block, `112 GB/step`), single-`exp2` `SiTU` V4 fwd/bwd with direct RowFP8 quant, row-resident zero-atomic `QKNorm+4D RoPE` bwd | Cuts 1-block fwd+bwd from `26.00 → 23.97 ms/blk` (`955 TF/s`) and eliminates `~2.4 GB` BF16 roundtrips/block |
| **Varlen FP8 FlashAttention-2** | Custom zero-sync, zero-atomic Triton varlen FP8 FA2 with per-head scaling and no-transpose `dK/dV` backward (`nk=16` fwd/`dKdV`, `nk=32` `dQ` on CDNA3) | **`~2.8×`** faster than PyTorch AOTriton varlen attention |
| **Unpadded Sequence-Packed `Qwen3.5-9B`** | [`PackedTritonQwen35Encoder`](src/moss_train/qwen35_packed_triton.py) drops the unused ViT tower, quantizes frozen linears to rowwise FP8 (`9.9 GB` VRAM), and runs zero-padding Triton GDN/conv1d/RMSNorm | **`1.77 ms / prompt`** (`cos = 0.996` vs BF16 reference) |
| **Static-Compiled FP16 `FLUX.2 VAE`** | Per-AR-bucket static `torch.compile(dynamic=False)` `channels_last` FP16 VAE encoder | **`3.19 ms / img`** (`39%` faster & `71×` lower MSE vs FP32 than BF16) |
| **Mixed-AR Packing & Token Balancing** | Packs multiple aspect-ratio groups + variable-length prompts into a single 128-aligned 1D packed sequence with 2-step sorted cross-rank token balancing (`--m_pad_align 128 --balance_tokens`) | Cuts pad waste and reduces peak VRAM by **`-10.2 GB`** |
| **Async 2-Stream Overlap** | Background CPU prefetch/tokenization + secondary CUDA stream overlapping frozen VAE & Qwen3.5 encoding with optimizer/ZeRO-2 communication | **`t(data) = 0.00s`**, **`t(enc) = 0.00s`** |
| **ZeRO-2 Hybrid Muon–AdamW + EMA** | Official MOSS-Image Stage-3 optimizer (batched 5-step quintic Newton–Schulz Muon on split `Q/K/V` & `up/gate` matrices + AdamW on norms/embeddings + QK-norm decay-to-1 + sharded FP32 master weights & EMA) | Zero DDP wrapper overhead, fits `global_bs = 504` with `ckpt_every = 0` in `209 GB` VRAM |

---

## Verified Benchmarks (2× AMD Instinct MI325X, `512px`, `global_bs = 504`)

Measured live on streaming **Danbooru2026 + VLM NL captions**, `7` aspect-ratio buckets (`384×704` .. `704×384`), `28` images/GPU microbatch (`2×14`), `grad_accum = 9`, `ckpt_every = 0`, 100% of tokens through all 42 blocks:

| Configuration | Throughput | DiT FP8 MFU | All-Models E2E FP8 MFU | DiT Time / Step | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| PyTorch BF16 + SDPA baseline | `~14 img/s` | — | — | `~31 s` | — |
| V5 Triton FP8 Block + Packed Qwen + FP16 VAE | `42.5 img/s` | `35.7%` (`933 TF/s/GPU`) | `29.8%` | `9.00 s` | `219.1 GB` |
| **V6 (`COL16_4R16` `hipBLASLt` + `m_pad=128` + Token Balance)** | **`44.9 img/s`** | **`38.1%` (`996 TF/s/GPU`)** | **`31.5%`** | **`8.40 s`** | **`208.9 GB`** |

*(Note: Real random-data `8192³` `hipBLASLt` FP8 ceiling on MI325X under 1000W TDP is `~1,283–1,426 TF/s` (`49–54.5%` of `2,614.9 TF/s` nominal peak). With `COL16_4R16`, all 11 MOSS GEMMs reach `1,406–1,564 TF/s`.)*

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
pip install -e . --no-build-isolation
```

### 2. (AMD ROCm MI300X / MI325X only) Build the `COL16_4R16` `hipBLASLt` FP8 library
```bash
bash scripts/build_hblt_swiz.sh
```
On the first run, the library autotunes the top-64 `hipBLASLt` solutions once (~4s total across all 11 MOSS GEMM shapes) and caches them to `~/.cache/hblt_swiz_fp8_gfx942.txt`. On NVIDIA CUDA (or if unbuilt), `--swiz_fp8` automatically falls back to `torch._scaled_mm`.

### 3. Train on a local folder of image + `.txt` caption pairs
```bash
DATASET_DIR=/path/to/images_and_txt \
OUTPUT_DIR=./outputs/moss_local_512 \
NUM_GPUS=1 \
bash scripts/launch_local_folder.sh
```

### 4. Train on streaming Danbooru2026 (+ optional VLM natural-language captions)
```bash
DANBOORU_INDEX_DIR=/path/to/danbooru2026_index \
NL_INDEX_DIR=/path/to/vlm_nl_index \
FAD_STATS_PATH=/path/to/fad_stats.pt \
bash scripts/launch_mi325x_512px.sh
```

---

## Training Recipe & Diagnostics Options

- **Official MOSS Stage-3 Eq. 4 Timestep Schedule:**
  `--noise_mode moss_stage3 --moss_mu -1.09 --moss_s 0.95 --moss_cutoff 0.95 --moss_uniform 0.01`
- **Optional Resolution-Aware Timestep Shift (`--moss_res_shift`):**
  Anchors `mu` at `1024px` (`4096` latent tokens) and shifts each aspect-ratio bucket dynamically:
  `mu_eff = mu - 0.5 * log((H_lat * W_lat) / 4096)`
- **Deterministic Fixed-Sigma Held-Out Validation Loss:**
  `--val_loss_sigmas 0.25,0.50,0.75 --val_loss_samples 16` (optionally `--val_dir /path/to/heldout_val`) evaluates equal-per-image flow MSE in exact BF16 on fixed `(x0, caption, eps)` tuples at each validation cycle and logs `val_loss/mean` and per-sigma curves to console and W&B without disturbing training RNG.
- **Checkpoint Export Format (`--qkv_format`):**
  - `--qkv_format separated` *(default)*: exports exact official OpenMOSS / Diffusers / ComfyUI keys (`layers.{i}.proj.{q,k,v}.weight`).
  - `--qkv_format fused`: exports fused QKV weights (`layers.{i}.proj.qkv.weight`) for Forge / ComfyUI fused loaders.
  - Resuming (`--auto_resume` / `--resume`) transparently loads both separated and fused checkpoints.

---

## Hardware & ROCm Notes

- On AMD ROCm / MIOpen, keep `MIOPEN_FIND_MODE=FAST` (`torch.backends.cudnn.benchmark` is forced `False` inside the trainer to prevent multi-minute MIOpen Find stalls).
- For smaller GPUs (e.g. 80 GB H100 / A100), reduce `--vae_batch_size` (e.g. `4–8`), enable activation checkpointing (`--ckpt_every 1` or `2`), and adjust `--grad_accum` to preserve global batch size.

---

## Acknowledgments & License

- Built for [OpenMOSS-Team/MOSS-Image-Base](https://github.com/OpenMOSS/MOSS-Image) (Apache-2.0).
- Inspired in part by MOSS training diagnostics and kernel fusion insights from [KohakuBlueleaf](https://github.com/KohakuBlueleaf) and [BluFlow-Trainer](https://github.com/bluvoll/BluFlow-Trainer).
- Released under the [Apache 2.0 License](LICENSE).
