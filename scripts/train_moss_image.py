#!/usr/bin/env python3
"""
Ultra-High-Throughput MOSS-Image-Base (5.08B Dense Single-Stream DiT) Full Fine-Tuning
on Streaming Danbooru2026 with Mixed-AR Sequence Packing & Custom MI325X Triton Kernels.

Zero model/objective modifications & ZERO TREAD (100% of tokens through all 42 layers):
  - Mixed-AR 1D Sequence Packing: encodes small homogeneous AR micro-batches (`--vae_batch_size 8`)
    through compiled BF16 `channels_last` FLUX.2 VAE, then packs `--pack_groups` (default 4 -> 32
    mixed-AR images!) + variable-length captions into a SINGLE 128-aligned 1D packed sequence
    `[M_pad, 3072]` with exact per-sample 4D RoPE and zero padded text tokens.
  - Custom MI325X Triton V2 FP8 Kernels (`src/moss_train/moss_triton_kernels.py`):
      * Zero-sync, zero-atomic Varlen FP8 FlashAttention-2 (`~1.6-1.8x` faster than PyTorch SDPA)
      * Single-pass fused `RMSNorm + AdaLN + Rowwise FP8 -> _scaled_mm` + 8-way split bwd
      * Fused `TritonFFNFP8Fn` (`RMSNorm2 + AdaLN2 + FFN_up + SiTU + FFN_down`, zero BF16 `d_up_gate`)
      * Zero-atomic 8-way split `TritonResAddGateFn` & coalesced `BLOCK_M=8` `QKNorm+4DRoPE`
      * Pre-fused `QKV` weight packing (unpacked to exact official `proj.{q,k,v}` keys on save)
  - Live BF16 weights + exact `FP32MasterAdamW` (half DDP bytes, zero per-microbatch casts).
  - Frozen rowwise-FP8 `Qwen3.5-9B` (9.9 GB VRAM, zero compile wait, mega-batched & length-sorted).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import queue
import random
import shutil
import sys
import tarfile
import threading
import time
from collections import Counter
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKLFlux2
from PIL import Image
from safetensors.torch import load_file, save_file
from torch.nn.attention.varlen import varlen_attn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, IterableDataset
from transformers import AutoModel, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from moss_train.moss_triton_kernels import (  # noqa: E402
    FP8_DT,
    HBLT_SWIZ_AVAILABLE,
    TritonFFNFP8Fn,
    TritonFP8Linear2DFn,
    TritonMOSSBlockFP8Fn,
    TritonQKNormRoPEPackedFn,
    TritonRMSNormAdaLNLinearFP8Fn,
    TritonResAddGateFn,
    TritonVarlenFP8FA2Fn,
    allocate_fp8_weight_pair,
    prepare_fp8_weight_pair,
    quantize_frozen_linears_fp8,
    refresh_fp8_weight_pair_inplace,
)
from moss_train.qwen35_packed_triton import PackedTritonQwen35Encoder  # noqa: E402
from moss_train.flux2_vae_triton import TritonFlux2Encoder  # noqa: E402
from moss_train.data_helpers import (  # noqa: E402
    POST_ID_RE,
    VAL_PROMPTS,
    CompactDanbooruIndex,
    cleanup_cached_tar,
    composite_rgb,
    download_tar_xet,
    format_mixed_anima_nl_caption,
    list_danbooru_shards,
    load_fad_stats,
    normalize_anima_caption,
)

Image.MAX_IMAGE_PIXELS = 200_000_000


def parse_args():
    p = argparse.ArgumentParser(description="High-throughput MOSS-Image-Base Danbooru2026 mixed-AR packed trainer.")
    p.add_argument(
        "--model_path",
        type=str,
        default="OpenMOSS-Team/MOSS-Image-Base",
        help="Local snapshot directory or HF repo ID for OpenMOSS-Team/MOSS-Image-Base.",
    )
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--dataset_dir", type=str, default="", help="Optional local directory of image + matching .txt caption pairs (uses LocalImageFolderDataset instead of Danbooru2026 streaming).")
    p.add_argument("--danbooru_repo", type=str, default="nyanko-devs/danbooru2026")
    p.add_argument("--danbooru_index_dir", type=str, default="")
    p.add_argument("--nl_index_dir", type=str, default="", help="Optional mmap CompactDanbooruIndex directory for VLM natural-language captions (e.g. Shio-Koube/animetimm-Danbooru-VLM).")
    p.add_argument("--fad_stats_path", type=str, default="")
    p.add_argument("--hf_token", type=str, default=None)

    # Aspect Ratio Bucketing + Mixed-AR Sequence Packing
    p.add_argument("--base_res", type=int, default=448, help="Target square-equivalent resolution (area ~ base_res^2).")
    p.add_argument("--bucket_step", type=int, default=64, help="Bucket width/height divisibility step (multiple of 16).")
    p.add_argument("--min_dim", type=int, default=320, help="Minimum bucket side length.")
    p.add_argument("--max_dim", type=int, default=640, help="Maximum bucket side length.")
    p.add_argument("--max_ar", type=float, default=2.0, help="Maximum bucket aspect ratio.")
    p.add_argument("--min_src_side", type=int, default=256, help="Skip source images with min(W, H) < this.")
    p.add_argument("--max_src_ar", type=float, default=3.0, help="Skip extreme comic strips with AR > this.")
    p.add_argument("--vae_batch_size", type=int, default=16, help="Fixed homogeneous AR micro-batch size for fast VAE encoding.")
    p.add_argument("--pack_groups", type=int, default=2, help="Number of AR micro-batches packed into 1 DiT forward (per_gpu_bs = vae_batch_size * pack_groups).")

    # Text & Conditioning
    p.add_argument("--max_txt_len", type=int, default=256)
    p.add_argument("--cfg_drop_prob", type=float, default=0.10)
    p.add_argument("--tag_dropout", type=float, default=0.10)
    p.add_argument("--short_prompt_prob", type=float, default=0.10, help="Short-prompt exposure prob inside FAD tag branch.")
    p.add_argument("--nl_hybrid_prob", type=float, default=0.40, help="When VLM NL caption exists, prob of Hybrid (triggers + NL).")
    p.add_argument("--nl_pure_prob", type=float, default=0.25, help="When VLM NL caption exists, prob of Pure NL (remainder = FAD tags).")
    p.add_argument("--nl_long_prob", type=float, default=0.70, help="In Pure NL branch, prob of <long> vs <short>.")

    # Optimization & Precision (MOSS-Image Official Recipe: Appendix A.2, Tables 6 & 7)
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--grad_accum", type=int, default=2, help="Packed microbatches per optimizer step.")
    p.add_argument("--optimizer", type=str, default="muon_adamw", choices=["muon_adamw", "adamw"])
    p.add_argument("--zero_stage", type=int, default=2, choices=[1, 2], help="1=ZeRO-1 (DDP+sharded optim), 2=True ZeRO-2 (overlapped ReduceScatter+sharded FP32 grad/optim).")
    p.add_argument("--lr", type=float, default=5e-5, help="Base LR for AdamW and RMS-matched Muon (Table 7: 5e-5).")
    p.add_argument("--muon_lr", type=float, default=0.0, help="Override Muon LR (0 = match --lr, RMS-matched per Table 7).")
    p.add_argument("--muon_momentum", type=float, default=0.95, help="Muon Nesterov momentum (Table 7: 0.95).")
    p.add_argument("--muon_ns_steps", type=int, default=5, help="Newton-Schulz orthogonalization steps (Table 7: 5).")
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--qk_norm_decay_to_one", type=float, default=0.01, help="Decay-to-one coeff on final block q/k norm weights (Appendix A.2: 0.01).")
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95, help="AdamW beta2 (Table 7: 0.95).")
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--lr_schedule", type=str, default="constant", choices=["constant", "cosine"])
    p.add_argument("--min_lr_ratio", type=float, default=0.1)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--ema_decay", type=float, default=0.9999, help="Sharded FP32 EMA decay (Table 7: 0.9999; 0 disables EMA).")
    p.add_argument("--ema_warmup", action="store_true", default=True, help="Warm up EMA decay via min(d, (1+t)/(10+t)).")
    p.add_argument("--no_ema_warmup", dest="ema_warmup", action="store_false")
    p.add_argument("--val_use_ema", action="store_true", default=True, help="Validate using EMA weights when EMA is enabled.")
    p.add_argument("--no_val_use_ema", dest="val_use_ema", action="store_false")
    p.add_argument("--save_ema_weights", action="store_true", default=True, help="Export EMA weights to official diffusion_pytorch_model.safetensors.")
    p.add_argument("--no_save_ema_weights", dest="save_ema_weights", action="store_false")

    # Noise / Timestep Distribution (MOSS-Image Official Stage-3 Eq. 4 & Table 6)
    p.add_argument("--noise_mode", type=str, default="moss_stage3", choices=["moss_stage3", "logit_normal"])
    p.add_argument("--moss_mu", type=float, default=-1.09, help="Eq. 4 mu for S = 1 - sigmoid(Z), Z ~ N(mu, s^2) (Table 6 final: -1.09).")
    p.add_argument("--moss_s", type=float, default=0.95, help="Eq. 4 std s (Table 6 final: 0.95).")
    p.add_argument("--moss_cutoff", type=float, default=0.95, help="Eq. 4 truncation cutoff a before rescaling onto {0.001..1.000} (Table 6: 0.95).")
    p.add_argument("--moss_uniform", type=float, default=0.01, help="Eq. 4 uniform-mixture weight rho (Table 6: 0.01).")
    p.add_argument("--moss_res_shift", action="store_true", default=False, help="Resolution-aware MOSS Eq.4 mu anchored at 1024px (4096 latent tokens): mu_eff = mu - 0.5 * log(tokens / 4096).")
    p.add_argument("--ln_mean", type=float, default=0.0)
    p.add_argument("--ln_std", type=float, default=1.0)
    p.add_argument("--train_shift", type=float, default=1.0)

    # Engine Controls
    p.add_argument("--fp8", action="store_true", default=True, help="Enable Triton V3 fused FP8 block + FP8 FA2.")
    p.add_argument("--no_fp8", dest="fp8", action="store_false")
    p.add_argument("--v3_block", action="store_true", default=True, help="Use 1-node TritonMOSSBlockFP8Fn + in-place FP8 weight refresh.")
    p.add_argument("--no_v3_block", dest="v3_block", action="store_false")
    p.add_argument("--swiz_fp8", action="store_true", default=True, help="Use tuned MI325X hipBLASLt COL16_4R16 preshuffled FP8 GEMMs (requires libhblt_swiz_fp8.so).")
    p.add_argument("--no_swiz_fp8", dest="swiz_fp8", action="store_false")
    p.add_argument("--fp8_te", action="store_true", default=True, help="Quantize frozen Qwen3.5-9B linears to rowwise FP8.")
    p.add_argument("--no_fp8_te", dest="fp8_te", action="store_false")
    p.add_argument("--packed_te", action="store_true", default=True, help="Use unpadded sequence-packed Triton Qwen3.5-9B encoder (zero padding, Triton GDN/conv1d).")
    p.add_argument("--no_packed_te", dest="packed_te", action="store_false")
    p.add_argument("--triton_vae", action="store_true", default=False, help="Use NHWC Triton GroupNorm+SiLU FLUX.2 VAE encoder (slower than static torch.compile on MI325X).")
    p.add_argument("--no_triton_vae", dest="triton_vae", action="store_false")
    p.add_argument("--compile_vae", action="store_true", default=True, help="Static per-bucket torch.compile(dynamic=False) channels_last FLUX.2 VAE encoder (3.19ms/img @ 512px in fp16).")
    p.add_argument("--no_compile_vae", dest="compile_vae", action="store_false")
    p.add_argument("--vae_dtype", type=str, default="fp16", choices=["fp16", "bf16"], help="Frozen VAE encoder dtype (fp16 is 39%% faster and 71x lower MSE vs fp32 on MI325X).")
    p.add_argument("--tunableop_csv", type=str, default="", help="Optional ROCm PyTorch TunableOp CSV cache for MI325X hipBLASLt FP8 GEMMs.")
    p.add_argument("--tunableop_tune", action="store_true", default=False, help="Allow online TunableOp GEMM tuning and write results to --tunableop_csv.")
    p.add_argument("--async_overlap", action="store_true", default=True, help="Prefetch/tokenize next step on CPU thread & overlap frozen encoders with optimizer/AllGather on a 2nd CUDA stream.")
    p.add_argument("--no_async_overlap", dest="async_overlap", action="store_false")
    p.add_argument("--zero2_sync_last", action="store_true", default=False, help="Run ZeRO-2 ReduceScatter only on final grad_accum microbatch (faster when VRAM headroom >= 20 GB).")
    p.add_argument("--ckpt_every", type=int, default=0, help="Checkpoint every N-th block (0=disabled).")
    p.add_argument("--m_pad_align", type=int, default=128, help="Round packed token count M_pad to this multiple (128 = exact hipBLASLt & mask-free rescale_T alignment with minimal pad waste).")
    p.add_argument("--balance_tokens", action="store_true", default=True, help="Use a 2-step prefetch pool to balance per-step and per-microbatch token counts across DP ranks.")
    p.add_argument("--no_balance_tokens", dest="balance_tokens", action="store_false")
    p.add_argument("--te_chunk_size", type=int, default=32, help="Length-sorted chunk size for fallback padded Qwen3.5.")
    p.add_argument("--num_workers", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)

    # Validation, Checkpointing & Logging
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--auto_resume", action="store_true")
    p.add_argument("--save_optim", action="store_true")
    p.add_argument("--val_at_step0", action="store_true")
    p.add_argument("--val_every_mins", type=float, default=30.0)
    p.add_argument("--save_every_mins", type=float, default=30.0)
    p.add_argument("--val_steps", type=int, default=28)
    p.add_argument("--val_cfg", type=float, default=3.0)
    p.add_argument("--val_shift", type=float, default=5.0)
    p.add_argument("--val_loss_sigmas", type=str, default="0.25,0.50,0.75", help="Comma-separated literal sigmas for fixed-seed held-out validation flow MSE (empty to disable).")
    p.add_argument("--val_loss_samples", type=int, default=16, help="Number of fixed held-out images for deterministic fixed-sigma val loss (0 to disable).")
    p.add_argument("--val_dir", type=str, default="", help="Optional local folder of held-out validation image+caption pairs for fixed-sigma val loss.")
    p.add_argument("--qkv_format", type=str, default="separated", choices=["separated", "fused"], help="Checkpoint Q/K/V export format: 'separated' (official Diffusers/ComfyUI) or 'fused' (Forge/ComfyUI fused QKV).")
    p.add_argument("--keep_last_n", type=int, default=3)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--wandb_project", type=str, default="")
    p.add_argument("--wandb_run_name", type=str, default="")
    p.add_argument("--benchmark_steps", type=int, default=0)
    return p.parse_args()


# ---------------------------------------------------------------------------
# 1. Aspect Ratio Bucketing & Mixed-AR Micro-Batcher
# ---------------------------------------------------------------------------
def build_ar_buckets(
    base_res: int = 448,
    step: int = 64,
    min_dim: int = 320,
    max_dim: int = 640,
    max_ar: float = 2.0,
) -> list[tuple[int, int]]:
    assert step % 16 == 0 and step > 0, f"bucket_step must be a positive multiple of 16, got {step}"
    target_area = float(base_res * base_res)
    cand: set[tuple[int, int]] = set()
    for w in range(min_dim, max_dim + 1, step):
        h_raw = target_area / float(w)
        h = int(round(h_raw / step)) * step
        h = max(min_dim, min(max_dim, h))
        ar = max(w / h, h / w)
        if ar <= max_ar + 1e-6:
            cand.add((w, h))
            cand.add((h, w))
    sq = int(round(base_res / step)) * step
    sq = max(min_dim, min(max_dim, sq))
    cand.add((sq, sq))
    return sorted(cand, key=lambda wh: (wh[0] / wh[1], wh[0]))


def assign_bucket(w: int, h: int, log_ars: list[float]) -> int:
    img_log_ar = math.log(float(w) / float(h))
    best_i = 0
    best_d = abs(img_log_ar - log_ars[0])
    for i in range(1, len(log_ars)):
        d = abs(img_log_ar - log_ars[i])
        if d < best_d:
            best_d = d
            best_i = i
    return best_i


def aspect_resize_and_crop(img: Image.Image, bw: int, bh: int, rng: random.Random) -> torch.Tensor:
    if img.mode != "RGB":
        img = composite_rgb(img)
    w, h = img.size
    scale = max(float(bw) / float(w), float(bh) / float(h))
    nw = max(bw, int(round(w * scale)))
    nh = max(bh, int(round(h * scale)))
    if nw != w or nh != h:
        img = img.resize((nw, nh), Image.Resampling.BILINEAR, reducing_gap=3.0)
    dx = nw - bw
    dy = nh - bh
    x0 = rng.randint(0, dx) if dx > 0 else 0
    y0 = min(rng.randint(0, max(1, dy // 2)), dy) if dy > 0 else 0
    if dx > 0 or dy > 0:
        img = img.crop((x0, y0, x0 + bw, y0 + bh))
    arr = np.asarray(img, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


class LocalImageFolderDataset(IterableDataset):
    """Infinite shuffled multi-rank local folder dataset of image + matching .txt caption pairs."""

    _EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

    def __init__(
        self,
        dataset_dir: str | Path,
        buckets: list[tuple[int, int]],
        tag_dropout: float = 0.10,
        cfg_drop_prob: float = 0.10,
        short_prompt_prob: float = 0.10,
        min_src_side: int = 256,
        max_src_ar: float = 3.0,
        seed: int = 42,
    ):
        super().__init__()
        self.root = Path(dataset_dir)
        self.files = sorted(
            [p for p in self.root.rglob("*") if p.is_file() and p.suffix.lower() in self._EXTS]
        )
        assert self.files, f"No images found under --dataset_dir {self.root}"
        self.buckets = buckets
        self.log_ars = [math.log(float(w) / float(h)) for w, h in buckets]
        self.tag_dropout = float(tag_dropout)
        self.cfg_drop_prob = float(cfg_drop_prob)
        self.short_prompt_prob = float(short_prompt_prob)
        self.min_src_side = int(min_src_side)
        self.max_src_ar = float(max_src_ar)
        self.seed = int(seed)

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        nw = wi.num_workers if wi is not None else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        world = dist.get_world_size() if dist.is_initialized() else 1
        g_id = rank * nw + wid
        g_total = max(1, world * nw)

        rng = random.Random(self.seed + 104729 * (g_id + 1))
        epoch = 0
        while True:
            order = list(range(len(self.files)))
            rng.shuffle(order)
            my_indices = order[g_id::g_total]
            if not my_indices:
                my_indices = order
            for idx in my_indices:
                fp = self.files[idx]
                try:
                    img = Image.open(fp)
                    img.load()
                    w, h = img.size
                    if min(w, h) < self.min_src_side or max(w / max(1, h), h / max(1, w)) > self.max_src_ar:
                        continue
                    bi = assign_bucket(w, h, self.log_ars)
                    bw, bh = self.buckets[bi]
                    u8 = aspect_resize_and_crop(img, bw, bh, rng)
                except Exception:
                    continue

                if rng.random() < self.cfg_drop_prob:
                    cap = ""
                else:
                    txt_p = fp.with_suffix(".txt")
                    raw = txt_p.read_text(encoding="utf-8", errors="ignore").strip() if txt_p.is_file() else ""
                    if raw and "," in raw and (self.tag_dropout > 0.0 or self.short_prompt_prob > 0.0):
                        tags = [t.strip() for t in raw.split(",") if t.strip()]
                        if len(tags) > 2 and rng.random() < self.short_prompt_prob:
                            k = rng.randint(1, min(4, len(tags)))
                            tags = rng.sample(tags, k)
                        elif self.tag_dropout > 0.0 and len(tags) > 1:
                            kept = [t for t in tags if rng.random() >= self.tag_dropout]
                            tags = kept if kept else [rng.choice(tags)]
                        cap = ", ".join(tags)
                    else:
                        cap = raw
                yield bi, u8, cap
            epoch += 1


class AspectRatioDanbooruDataset(IterableDataset):
    """Streams Danbooru2026 tar shards and yields (bucket_id, uint8[3, bh, bw], caption)."""

    def __init__(
        self,
        danbooru_repo: str,
        index_dir: str | Path,
        buckets: list[tuple[int, int]],
        tag_dropout: float = 0.10,
        cfg_drop_prob: float = 0.10,
        short_prompt_prob: float = 0.10,
        min_src_side: int = 256,
        max_src_ar: float = 3.0,
        hf_token: str | None = None,
        seed: int = 42,
        fad_stats_path: str = "",
        nl_index_dir: str = "",
        nl_hybrid_prob: float = 0.40,
        nl_pure_prob: float = 0.25,
        nl_long_prob: float = 0.70,
        shards: list[str] | None = None,
    ):
        super().__init__()
        self.danbooru_repo = danbooru_repo
        self.index_dir = Path(index_dir)
        self.buckets = list(buckets)
        self.log_ars = [math.log(float(w) / float(h)) for w, h in self.buckets]
        self.tag_dropout = float(tag_dropout)
        self.cfg_drop_prob = float(cfg_drop_prob)
        self.short_prompt_prob = float(short_prompt_prob)
        self.min_src_side = int(min_src_side)
        self.max_src_ar = float(max_src_ar)
        self.hf_token = hf_token or None
        self.seed = int(seed)
        self.fad_stats_path = fad_stats_path
        self.nl_index_dir = Path(nl_index_dir) if nl_index_dir else None
        self.nl_hybrid_prob = float(nl_hybrid_prob)
        self.nl_pure_prob = float(nl_pure_prob)
        self.nl_long_prob = float(nl_long_prob)
        self.shards = list(shards) if shards is not None else list_danbooru_shards(danbooru_repo, hf_token=self.hf_token)
        if not self.shards:
            raise FileNotFoundError(f"No shards found in {danbooru_repo}!")

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        nw = wi.num_workers if wi is not None else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        world = dist.get_world_size() if dist.is_initialized() else 1
        global_wid = rank * nw + wid
        total_workers = world * nw
        rng = random.Random(self.seed + global_wid * 10007 + 17)

        if (self.index_dir / "ids.npy").is_file() and (self.index_dir / "captions.bin").is_file():
            index = CompactDanbooruIndex(self.index_dir)
        else:
            index = CompactDanbooruIndex.load_or_build(
                self.index_dir, danbooru_repo=self.danbooru_repo, hf_token=self.hf_token
            )
        nl_index = None
        if self.nl_index_dir is not None and (self.nl_index_dir / "ids.npy").is_file() and (self.nl_index_dir / "captions.bin").is_file():
            nl_index = CompactDanbooruIndex(self.nl_index_dir)
        fad_stats = load_fad_stats(self.fad_stats_path) if self.fad_stats_path else None
        img_exts = (".jpg", ".jpeg", ".png", ".webp")

        epoch = 0
        while True:
            shard_list = list(self.shards)
            random.Random(self.seed + epoch * 997).shuffle(shard_list)
            epoch += 1
            my_shards = shard_list[global_wid::total_workers] if len(shard_list) >= total_workers else shard_list
            for rel_shard in my_shards:
                local_tar = None
                entries: list[tuple[bytes, str, str | None]] = []
                try:
                    local_tar = download_tar_xet(self.danbooru_repo, rel_shard, self.hf_token)
                    with tarfile.open(local_tar, "r") as tf:
                        for member in tf:
                            if not member.isfile() or not member.name.lower().endswith(img_exts):
                                continue
                            m = POST_ID_RE.search(Path(member.name).stem)
                            if not m:
                                continue
                            pid = int(m.group(1))
                            raw_cap = index.get(pid)
                            if not raw_cap:
                                continue
                            nl_cap = nl_index.get(pid) if nl_index is not None else None
                            f_obj = tf.extractfile(member)
                            if f_obj is not None:
                                entries.append((f_obj.read(), raw_cap, nl_cap))
                except Exception:
                    entries = []
                finally:
                    if local_tar is not None:
                        cleanup_cached_tar(local_tar)

                rng.shuffle(entries)
                for raw_bytes, raw_cap, nl_cap in entries:
                    try:
                        with Image.open(io.BytesIO(raw_bytes)) as img:
                            w, h = img.size
                            if min(w, h) < self.min_src_side or max(w / h, h / w) > self.max_src_ar:
                                continue
                            img.load()
                            bid = assign_bucket(w, h, self.log_ars)
                            bw, bh = self.buckets[bid]
                            u8_chw = aspect_resize_and_crop(img, bw, bh, rng)
                    except Exception:
                        continue
                    if rng.random() < self.cfg_drop_prob:
                        cap = ""
                    elif nl_cap is not None:
                        cap = format_mixed_anima_nl_caption(
                            raw_cap,
                            nl_cap,
                            fad_stats=fad_stats,
                            tag_dropout=self.tag_dropout,
                            short_prompt_prob=self.short_prompt_prob,
                            nl_hybrid_prob=self.nl_hybrid_prob,
                            nl_pure_prob=self.nl_pure_prob,
                            nl_long_prob=self.nl_long_prob,
                            rng=rng,
                        )
                    else:
                        cap = normalize_anima_caption(
                            raw_cap,
                            tag_shuffle=True,
                            tag_dropout=self.tag_dropout,
                            fad_stats=fad_stats,
                            short_prompt_prob=self.short_prompt_prob,
                        )
                    yield bid, u8_chw, cap
                del entries


class BucketBatcher:
    """Groups streaming (bucket_id, img_u8, caption) items into small homogeneous VAE micro-batches."""

    def __init__(self, loader, batch_size: int, buckets: list[tuple[int, int]]):
        self.loader = loader
        self.batch_size = int(batch_size)
        self.buckets = list(buckets)
        self._iter = iter(loader)
        self._bufs: list[list[tuple[torch.Tensor, str]]] = [[] for _ in buckets]

    def __iter__(self):
        return self

    def __next__(self) -> tuple[torch.Tensor, list[str], int, tuple[int, int]]:
        bs = self.batch_size
        while True:
            bid, img_u8, cap = next(self._iter)
            buf = self._bufs[bid]
            buf.append((img_u8, cap))
            if len(buf) >= bs:
                batch_items = buf[:bs]
                del buf[:bs]
                imgs = torch.stack([x[0] for x in batch_items], dim=0).pin_memory()
                caps = [x[1] for x in batch_items]
                return imgs, caps, bid, self.buckets[bid]


class AsyncStepPrefetcher:
    """
    Background CPU thread that pre-fetches `n_grps` AR micro-batches AND pre-tokenizes
    all non-empty captions into packed 1D pinned tensors while the GPU runs DiT + optimizer!

    When `balance_tokens=True`, maintains a 2-step pool (`2 * n_grps` AR micro-batches) and
    selects alternating heaviest/lightest groups each step (then pairs heaviest+lightest
    within each `pack_groups` microbatch). This drives both DP ranks toward the exact same
    per-step token total (~±0.3% vs ±4% random AR variance) with zero extra comm and shrinks
    per-microbatch VRAM spikes.
    """

    def __init__(
        self,
        batcher: BucketBatcher,
        n_grps: int,
        te_helper=None,
        queue_size: int = 2,
        pack_groups: int = 2,
        balance_tokens: bool = True,
    ):
        self.batcher = batcher
        self.n_grps = int(n_grps)
        self.pack_groups = max(1, int(pack_groups))
        self.balance_tokens = bool(balance_tokens)
        self.te_helper = te_helper
        self._q: queue.Queue = queue.Queue(maxsize=max(1, int(queue_size)))
        self._stop = threading.Event()
        self._err: BaseException | None = None
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    @staticmethod
    def _est_group_tokens(grp) -> int:
        imgs, caps, _bid, (bw, bh) = grp
        bs = int(imgs.shape[0])
        img_toks = bs * (bw // 16) * (bh // 16)
        # Fast exact-enough char->token estimate (~3.7 chars/tok + 14 chat template overhead)
        txt_toks = sum(14 + (len(c) >> 2) if c else 14 for c in caps)
        return img_toks + txt_toks

    def _pair_for_microbatches(self, chosen: list) -> list:
        """Order `chosen` (`grad_accum * pack_groups`) so each microbatch gets balanced (heavy + light) groups."""
        n = len(chosen)
        pg = self.pack_groups
        if pg <= 1 or n % pg != 0:
            return chosen
        # `chosen` is sorted ascending by token count; interleave from ends into each microbatch!
        n_mb = n // pg
        buckets_mb: list[list] = [[] for _ in range(n_mb)]
        # Snake-draft assignment: round 0 forward (0..n_mb-1), round 1 backward (n_mb-1..0), etc.
        for idx, item in enumerate(chosen):
            rnd = idx // n_mb
            pos = idx % n_mb
            mb = pos if (rnd % 2 == 0) else (n_mb - 1 - pos)
            buckets_mb[mb].append(item)
        return [g for mb in buckets_mb for g in mb]

    def _worker(self):
        pool: list[tuple[int, tuple]] = []
        pool_target = 2 * self.n_grps
        try:
            while not self._stop.is_set():
                if self.balance_tokens:
                    while len(pool) < pool_target:
                        g = next(self.batcher)
                        pool.append((self._est_group_tokens(g), g))
                    pool.sort(key=lambda x: x[0])
                    # Pick every even index (0, 2, 4, ...) -> exact balanced sample across the full pool distribution!
                    chosen_items = [pool[i][1] for i in range(0, pool_target, 2)]
                    pool = [pool[i] for i in range(1, pool_target, 2)]
                    raw_grps = self._pair_for_microbatches(chosen_items)
                else:
                    raw_grps = [next(self.batcher) for _ in range(self.n_grps)]
                all_caps = [c for grp in raw_grps for c in grp[1]]
                tok_pack = self.te_helper.prepare_packed_cpu(all_caps) if (self.te_helper is not None and self.te_helper.use_packed) else None
                self._q.put((raw_grps, all_caps, tok_pack))
        except BaseException as e:
            self._err = e
            try:
                self._q.put(None, timeout=1.0)
            except Exception:
                pass

    def next_step(self):
        item = self._q.get()
        if item is None:
            if self._err is not None:
                raise self._err
            raise StopIteration
        return item

    def close(self):
        self._stop.set()


# ---------------------------------------------------------------------------
# 2. Mixed-AR 1D Sequence-Packed MOSSPackedWrapper (Triton V3 Fused Block, Zero TREAD)
# ---------------------------------------------------------------------------
def import_moss_components(model_path: str):
    p = Path(model_path)
    if p.is_dir() and (p / "pipeline_moss_image.py").is_file():
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    else:
        from huggingface_hub import hf_hub_download

        local_py = hf_hub_download(repo_id=model_path, filename="pipeline_moss_image.py")
        parent = str(Path(local_py).parent)
        if parent not in sys.path:
            sys.path.insert(0, parent)
    import pipeline_moss_image as pmi

    return pmi


class MOSSPackedWrapper(nn.Module):
    """
    Exact MOSSImageTransformer wrapped for Mixed-AR 1D Sequence Packing + Triton V2 FP8 kernels.
    100% of tokens pass through all 42 layers (NO TREAD). Saves exact official state_dict keys.
    """

    def __init__(self, transformer: nn.Module, rotate_fn, situ_fn, use_fp8: bool = True, ckpt_every: int = 0, m_pad_align: int = 128, use_v3_block: bool = True, use_swiz_fp8: bool = True):
        super().__init__()
        self.official_keys = frozenset(transformer.state_dict().keys())
        self.transformer = transformer
        self._rotate = rotate_fn
        self._situ = situ_fn
        self.use_fp8 = bool(use_fp8)
        self.use_v3_block = bool(use_v3_block)
        self.use_swiz_fp8 = bool(use_swiz_fp8) and self.use_v3_block and HBLT_SWIZ_AVAILABLE
        self.ckpt_every = int(ckpt_every)
        self.m_pad_align = max(128, int(m_pad_align))

        qkv_list = []
        for layer in self.transformer.layers:
            wqkv = torch.cat(
                (layer.proj["q"].weight.data, layer.proj["k"].weight.data, layer.proj["v"].weight.data), dim=0
            ).contiguous()
            qkv_list.append(nn.Parameter(wqkv))
            del layer.proj["q"]
            del layer.proj["k"]
            del layer.proj["v"]
        self.qkv_weights = nn.ParameterList(qkv_list)

        self._grid_cache: dict[tuple[int, int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}
        self._fp8_cache: list[tuple] = []
        self._fp8_refresh_scratch: torch.Tensor | None = None
        if self.use_fp8:
            self.refresh_fp8_weights()

    @torch.no_grad()
    def refresh_fp8_weights(self):
        if not self.use_fp8:
            return
        if not self._fp8_cache:
            # Allocate FP8 cache ONCE at init (~9.6 GB) and refresh IN-PLACE forever (~15ms vs ~800ms)!
            cache = []
            for idx, layer in enumerate(self.transformer.layers):
                cache.append(
                    (
                        allocate_fp8_weight_pair(self.qkv_weights[idx].data, swizzle=self.use_swiz_fp8),
                        allocate_fp8_weight_pair(layer.proj["o"].weight.data, swizzle=self.use_swiz_fp8),
                        allocate_fp8_weight_pair(layer.proj["ffn_up_gate"].weight.data, swizzle=self.use_swiz_fp8),
                        allocate_fp8_weight_pair(layer.proj["ffn_down"].weight.data, swizzle=self.use_swiz_fp8),
                    )
                )
            self._fp8_cache = cache
            # Max partial col amax scratch: cdiv(16384, 128) * 8192 = 128 * 8192 = 1M floats (4 MB)
            self._fp8_refresh_scratch = torch.empty(128 * 8192, device=self.qkv_weights[0].device, dtype=torch.float32)
            return

        for idx, layer in enumerate(self.transformer.layers):
            c_qkv, c_o, c_up, c_dn = self._fp8_cache[idx]
            refresh_fp8_weight_pair_inplace(self.qkv_weights[idx].data, c_qkv, self._fp8_refresh_scratch, swizzle=self.use_swiz_fp8)
            refresh_fp8_weight_pair_inplace(layer.proj["o"].weight.data, c_o, self._fp8_refresh_scratch, swizzle=self.use_swiz_fp8)
            refresh_fp8_weight_pair_inplace(layer.proj["ffn_up_gate"].weight.data, c_up, self._fp8_refresh_scratch, swizzle=self.use_swiz_fp8)
            refresh_fp8_weight_pair_inplace(layer.proj["ffn_down"].weight.data, c_dn, self._fp8_refresh_scratch, swizzle=self.use_swiz_fp8)

    def export_official_state_dict(
        self, dtype: torch.dtype = torch.bfloat16, qkv_format: str = "separated"
    ) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for k, v in self.transformer.state_dict().items():
            out[k] = v.detach().to(device="cpu", dtype=dtype) if v.is_floating_point() else v.detach().cpu()
        if qkv_format == "fused":
            for idx, wqkv in enumerate(self.qkv_weights):
                out[f"layers.{idx}.proj.qkv.weight"] = wqkv.detach().to(device="cpu", dtype=dtype).contiguous()
            return out
        for idx, wqkv in enumerate(self.qkv_weights):
            wq, wk, wv = wqkv.detach().to(device="cpu", dtype=dtype).chunk(3, dim=0)
            out[f"layers.{idx}.proj.q.weight"] = wq.contiguous()
            out[f"layers.{idx}.proj.k.weight"] = wk.contiguous()
            out[f"layers.{idx}.proj.v.weight"] = wv.contiguous()
        assert frozenset(out.keys()) == self.official_keys, (
            f"Exported state_dict keys mismatch! diff={frozenset(out.keys()) ^ self.official_keys}"
        )
        return out

    def _get_hw_grid(self, height: int, width: int, device: torch.device):
        key = (height, width, device)
        cached = self._grid_cache.get(key)
        if cached is not None:
            return cached
        gh, gw = torch.meshgrid(
            torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij"
        )
        gh_f = gh.flatten().float() - (height - 1) / 2.0
        gw_f = gw.flatten().float() - (width - 1) / 2.0
        self._grid_cache[key] = (gh_f, gw_f)
        return gh_f, gw_f

    def _run_text_embedder_packed(self, ctx_list: list[torch.Tensor], device: torch.device) -> tuple[torch.Tensor, list[int]]:
        """Run 2-layer `_TextProjection` across all `B` variable-length prompts in 1 packed varlen pass!"""
        model = self.transformer
        te_proj = model.text_embedder
        bands = model.rope.bands.to(device=device, dtype=torch.float32)

        txt_lens = [int(r.shape[0]) for r in ctx_list]
        tot_t = sum(txt_lens)
        max_tl = max(txt_lens)
        cu_t = torch.tensor([0] + [sum(txt_lens[: i + 1]) for i in range(len(txt_lens))], device=device, dtype=torch.int32)

        # Build packed text RoPE coordinates: f = 0..L_b-1
        pos_parts = [torch.arange(L, device=device, dtype=torch.float32) for L in txt_lens]
        txt_coords = torch.zeros((tot_t, 4), device=device, dtype=torch.float32)
        txt_coords[:, 1] = torch.cat(pos_parts, dim=0)
        ph = txt_coords.unsqueeze(-1) * bands
        rope_txt = torch.cat((ph.sin(), ph.cos()), dim=-2).flatten(-2).to(te_proj.proj.weight.dtype)

        x_txt = torch.cat(ctx_list, dim=0).to(te_proj.proj.weight.dtype)
        text = te_proj.proj(x_txt)
        for tb in te_proj.blocks:
            q, k, v = tb.qkv(tb.norm1(text)).chunk(3, dim=-1)
            q4 = tb.q_norm(q.view(tot_t, tb.heads, -1))
            k4 = tb.k_norm(k.view(tot_t, tb.heads, -1))
            v4 = v.view(tot_t, tb.heads, -1)
            q4 = self._rotate(q4.unsqueeze(0), rope_txt.unsqueeze(0))[0].to(v4.dtype)
            k4 = self._rotate(k4.unsqueeze(0), rope_txt.unsqueeze(0))[0].to(v4.dtype)
            attn_t = varlen_attn(q4, k4, v4, cu_t, cu_t, max_tl, max_tl).reshape(tot_t, -1)
            text = text + tb.proj(attn_t)
            y = tb.norm2(text)
            text = text + tb.ffn_down(self._situ(tb.ffn_up(y), tb.ffn_gate(y)))
        return text, txt_lens, rope_txt

    def _run_block_fp8(
        self, idx: int, x, rope, shift_a, scale_a, gate_a, shift_f, scale_f, gate_f,
        sid, offsets, cu, tot: int, M_pad: int, max_l: int,
    ):
        layer = self.transformer.layers[idx]
        c_qkv, c_o, c_up, c_dn = self._fp8_cache[idx]
        if self.use_v3_block:
            return TritonMOSSBlockFP8Fn.apply(
                x, rope, shift_a, scale_a, gate_a, shift_f, scale_f, gate_f,
                sid, offsets, cu, tot, M_pad, max_l, layer.heads,
                layer.norm1.weight, layer.q_norm.weight, layer.k_norm.weight, layer.norm2.weight,
                self.qkv_weights[idx], *c_qkv,
                layer.proj["o"].weight, *c_o,
                layer.proj["ffn_up_gate"].weight, *c_up,
                layer.proj["ffn_down"].weight, *c_dn,
                self.use_swiz_fp8,
            )
        D = x.shape[1]
        qkv = TritonRMSNormAdaLNLinearFP8Fn.apply(
            x, layer.norm1.weight, scale_a, shift_a, sid, offsets, tot, self.qkv_weights[idx], *c_qkv
        )
        q4, k4, v4 = TritonQKNormRoPEPackedFn.apply(
            qkv, layer.q_norm.weight, layer.k_norm.weight, rope, layer.heads, tot
        )
        attn_v = TritonVarlenFP8FA2Fn.apply(q4, k4, v4, cu, max_l).reshape(tot, D)
        attn = F.pad(attn_v, (0, 0, 0, M_pad - tot)) if M_pad > tot else attn_v
        o = TritonFP8Linear2DFn.apply(attn, layer.proj["o"].weight, *c_o)
        x = TritonResAddGateFn.apply(x, o, gate_a, sid, offsets, tot)
        dn = TritonFFNFP8Fn.apply(
            x, layer.norm2.weight, scale_f, shift_f, sid, offsets, tot,
            layer.proj["ffn_up_gate"].weight, *c_up, layer.proj["ffn_down"].weight, *c_dn,
        )
        return TritonResAddGateFn.apply(x, dn, gate_f, sid, offsets, tot)

    def _run_block_bf16(
        self, idx: int, x, rope, shift_a, scale_a, gate_a, shift_f, scale_f, gate_f,
        sid_l, cu, tot: int, max_l: int,
    ):
        layer = self.transformer.layers[idx]
        D = x.shape[1]
        y = layer.norm1(x) * (1.0 + scale_a[sid_l]) + shift_a[sid_l]
        qkv = F.linear(y.to(self.qkv_weights[idx].dtype), self.qkv_weights[idx])
        q, k, v = qkv.chunk(3, dim=-1)
        q4 = layer.q_norm(q.view(tot, layer.heads, -1))
        k4 = layer.k_norm(k.view(tot, layer.heads, -1))
        v4 = v.view(tot, layer.heads, -1)
        q4 = self._rotate(q4.unsqueeze(0), rope.unsqueeze(0))[0].to(v4.dtype)
        k4 = self._rotate(k4.unsqueeze(0), rope.unsqueeze(0))[0].to(v4.dtype)
        attn = varlen_attn(q4, k4, v4, cu, cu, max_l, max_l).reshape(tot, D)
        x = x + layer.proj["o"](attn) * gate_a[sid_l]
        y2 = layer.norm2(x) * (1.0 + scale_f[sid_l]) + shift_f[sid_l]
        h, g = layer.proj["ffn_up_gate"](y2.to(layer.proj["ffn_up_gate"].weight.dtype)).chunk(2, dim=-1)
        return x + layer.proj["ffn_down"](self._situ(h, g)) * gate_f[sid_l]

    def forward(
        self,
        zt_list: list[torch.Tensor],
        timesteps: torch.Tensor,
        ctx_rows: list[torch.Tensor],
        skip_layers: tuple[int, ...] = (),
    ) -> torch.Tensor:
        """
        Mixed-AR 1D sequence-packed forward:
          - `zt_list`: list of `K` tensors `[b_k, 128, H_k, W_k]` (total `B = sum(b_k)` images, mixed ARs!).
          - `timesteps`: `[B]` float32 timesteps (`sigma * 1000.0`).
          - `ctx_rows`: list of `B` unpadded text tensors `[L_b, 4096]`.
        Returns packed predicted image velocities `[total_img_tokens, 128]`.
        """
        model = self.transformer
        device = timesteps.device
        B = len(ctx_rows)
        act_dtype = model.video_embedder.weight.dtype

        # 1. Sinusoidal timestep embeddings for all B samples
        half = model.config.freq_dim // 2
        freq = 10000 ** (-torch.arange(half, device=device, dtype=torch.float64) / half)
        phase = timesteps.double()[:, None] * freq
        emb = torch.cat((phase.cos(), phase.sin()), -1).float()
        time_emb = model.time_embedding(emb.to(model.time_embedding[0].weight.dtype)).float()
        mod = model.shared_block_modulation(time_emb.to(model.shared_block_modulation.weight.dtype)).view(B, 6, -1)
        head = model.video_head_modulation(time_emb.to(model.video_head_modulation.weight.dtype)).view(B, 2, -1)
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = [t.contiguous() for t in mod.unbind(1)]

        # 2. Text refinement (packed varlen across all B prompts!)
        text_packed, txt_lens, rope_txt_packed = self._run_text_embedder_packed(ctx_rows, device)

        # 3. Project all mixed-AR image groups & pack [img_0, txt_0, img_1, txt_1, ...] into 1D tensor!
        bands = model.rope.bands.to(device=device, dtype=torch.float32)
        x_parts: list[torch.Tensor] = []
        rope_parts: list[torch.Tensor] = []
        seq_lens: list[int] = []
        img_tok_indices: list[torch.Tensor] = []
        img_sample_ids: list[torch.Tensor] = []

        b_idx = 0
        txt_off = 0
        tok_off = 0
        for z_grp in zt_list:
            bk, _, H_k, W_k = z_grp.shape
            n_img = H_k * W_k
            vid_grp = model.video_embedder(z_grp.flatten(2).transpose(1, 2).to(act_dtype).contiguous())
            gh_f, gw_f = self._get_hw_grid(H_k, W_k, device)

            # Vectorized 4D RoPE for all bk images in this AR group
            tl_grp = torch.tensor(txt_lens[b_idx : b_idx + bk], device=device, dtype=torch.float32)
            ic = torch.zeros((bk, n_img, 4), device=device, dtype=torch.float32)
            ic[:, :, 1] = tl_grp[:, None]
            ic[:, :, 2] = gh_f[None, :]
            ic[:, :, 3] = gw_f[None, :]
            ph_i = ic.unsqueeze(-1) * bands
            r_img_grp = torch.cat((ph_i.sin(), ph_i.cos()), dim=-2).flatten(-2).to(act_dtype)

            for j in range(bk):
                L_t = txt_lens[b_idx]
                x_parts.append(vid_grp[j])
                x_parts.append(text_packed[txt_off : txt_off + L_t])
                rope_parts.append(r_img_grp[j])
                rope_parts.append(rope_txt_packed[txt_off : txt_off + L_t])

                img_tok_indices.append(torch.arange(tok_off, tok_off + n_img, device=device, dtype=torch.long))
                img_sample_ids.append(torch.full((n_img,), b_idx, device=device, dtype=torch.long))

                seq_lens.append(n_img + L_t)
                txt_off += L_t
                tok_off += n_img + L_t
                b_idx += 1

        tot = tok_off
        max_l = max(seq_lens)
        use_fp8_now = self.use_fp8 and self.training and bool(self._fp8_cache)
        align = self.m_pad_align
        M_pad = ((tot + align - 1) // align) * align if use_fp8_now else tot

        x = torch.cat(x_parts, dim=0)
        rope = torch.cat(rope_parts, dim=0)
        if M_pad > tot:
            x = F.pad(x, (0, 0, 0, M_pad - tot))
            rope = F.pad(rope, (0, 0, 0, M_pad - tot))

        offsets = torch.tensor([0] + [sum(seq_lens[: i + 1]) for i in range(B)], device=device, dtype=torch.int64)
        cu = offsets.to(torch.int32)
        sid_parts = [torch.full((ll,), i, device=device, dtype=torch.int32) for i, ll in enumerate(seq_lens)]
        if M_pad > tot:
            sid_parts.append(torch.zeros(M_pad - tot, device=device, dtype=torch.int32))
        sid = torch.cat(sid_parts, dim=0)
        sid_l = None if use_fp8_now else sid.long()

        # 4. Run ALL 42 blocks (ZERO TREAD!)
        skip_set = frozenset(skip_layers) if skip_layers else None
        can_ckpt = self.ckpt_every > 0 and self.training and torch.is_grad_enabled()
        for idx in range(len(model.layers)):
            if skip_set is not None and idx in skip_set:
                continue
            if use_fp8_now:
                if can_ckpt and (idx % self.ckpt_every == 0):
                    x = torch.utils.checkpoint.checkpoint(
                        self._run_block_fp8,
                        idx, x, rope, shift_a, scale_a, gate_a, shift_f, scale_f, gate_f,
                        sid, offsets, cu, tot, M_pad, max_l, use_reentrant=False,
                    )
                else:
                    x = self._run_block_fp8(
                        idx, x, rope, shift_a, scale_a, gate_a, shift_f, scale_f, gate_f,
                        sid, offsets, cu, tot, M_pad, max_l,
                    )
            else:
                x = self._run_block_bf16(
                    idx, x, rope, shift_a, scale_a, gate_a, shift_f, scale_f, gate_f,
                    sid_l, cu, tot, max_l,
                )

        # 5. Gather ONLY image tokens -> final norm + modulation + linear head
        img_idx = torch.cat(img_tok_indices, dim=0)
        img_sid = torch.cat(img_sample_ids, dim=0)
        x_img = model.final_norm_video(x[img_idx].to(model.final_norm_video.weight.dtype))
        x_img = x_img * (1.0 + head[img_sid, 1]) + head[img_sid, 0]
        return model.final_linear_video(x_img.to(model.final_linear_video.weight.dtype))


# ---------------------------------------------------------------------------
# 3. Official MOSS-Image Eq. 4 Noise Sampler + ZeRO-2 Hybrid Muon-AdamW + EMA
# ---------------------------------------------------------------------------
def effective_moss_mu(mu: float, latent_h: int, latent_w: int, res_shift: bool = False) -> float:
    """Anchor MOSS Eq.4 normal mean at 1024px (4096 latent tokens): mu_eff = mu - 0.5 * log(tokens / 4096)."""
    if not res_shift:
        return float(mu)
    tokens = float(latent_h) * float(latent_w)
    if not math.isfinite(tokens) or tokens <= 0.0:
        raise ValueError(f"Invalid latent grid {latent_h}x{latent_w} for resolution-aware MOSS shift")
    return round(float(mu) - 0.5 * math.log(tokens / 4096.0), 8)


def build_moss_stage3_noise_pmf(
    T: int = 1000,
    mu: float = -1.09,
    s: float = 0.95,
    cutoff: float = 0.95,
    uniform_weight: float = 0.01,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact MOSS-Image Stage-3 final noise distribution (Technical Report Appendix A.2, Eq. 4 & Table 6):
      Z ~ N(mu, s^2), S = 1 - sigmoid(Z), F(x) = Pr(S <= x) = 1 - Phi((log((1-x)/x) - mu) / s)
      sigma_j = j / T, p_j = (1 - rho) * (F(a*j/T) - F(a*(j-1)/T)) / F(a) + rho / T,  j = 1..T.
    """
    sqrt2 = math.sqrt(2.0)

    def _cdf(x: float) -> float:
        if x <= 0.0:
            return 0.0
        if x >= 1.0:
            return 1.0
        z = (math.log((1.0 - x) / x) - mu) / s
        return 1.0 - 0.5 * (1.0 + math.erf(z / sqrt2))

    fa = _cdf(cutoff)
    probs = []
    for j in range(1, T + 1):
        p_j = (1.0 - uniform_weight) * (_cdf(cutoff * j / T) - _cdf(cutoff * (j - 1) / T)) / fa + uniform_weight / T
        probs.append(max(0.0, p_j))
    pmf = torch.tensor(probs, dtype=torch.float64, device=device)
    pmf = (pmf / pmf.sum()).to(dtype=torch.float32)
    sigmas = (torch.arange(1, T + 1, dtype=torch.float32, device=device) / float(T))
    return pmf, sigmas


def _batched_newton_schulz_5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """
    Fast batched quintic Newton-Schulz orthogonalization in BF16 on [K, rows, cols] (rows <= cols).
    Matches MOSS-Image Appendix A.2 / Appendix E (5 N-S steps, standard Moonlight/Kimi coefficients).
    """
    assert G.ndim == 3 and G.shape[1] <= G.shape[2], f"Expected [K, r, c] with r <= c, got {tuple(G.shape)}"
    a, b, c = 3.4445, -4.7750, 2.0315
    norms = G.float().flatten(1).norm(dim=1).clamp_min(1e-7).view(-1, 1, 1)
    X = (G.float() / norms).to(torch.bfloat16)
    for _ in range(steps):
        A = torch.bmm(X, X.transpose(1, 2))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)
    return X


class ZeRO2MuonAdamW:
    """
    Official MOSS-Image Hybrid Muon-AdamW Optimizer + True ZeRO-2 Gradient Sharding + Sharded FP32 EMA:
      - Muon (Appendix A.2, Table 7): eligible 2D matrices (with fused QKV split into 3x [3072,3072]
        and fused ffn_up_gate split into 2x [8192,3072] BEFORE Newton-Schulz!), mu=0.95, Nesterov,
        5 batched torch.bmm Newton-Schulz steps, RMS-matched 0.2*sqrt(max(m,n)), decoupled wd=0.01.
      - AdamW (Table 7): remaining params (embeddings, modulations, output head, biases, norms),
        betas=(0.9, 0.95), eps=1e-8, wd=0.01 on non-embedding 2D weights, wd=0 on biases/norms/1D/embeddings.
      - Final-block Q/K norm decay-to-one (Appendix A.2): coeff=0.01 on layers.{last}.{q,k}_norm.weight.
      - True ZeRO-2 (zero_stage=2): assigns alternating layers evenly across DP ranks; during EVERY
        microbatch backward, post-accumulate grad hooks pack each layer-group into a 2-slot ping-pong
        BF16 buffer, launch overlapped `reduce_scatter_tensor(SUM)` -> accumulate into owned FP32 grad
        shard, and immediately free `p.grad = None`! Eliminates DDP wrapper & cuts grad comm in half.
      - Sharded FP32 EMA (Table 7: 0.9999): kept on GPU alongside owned FP32 masters (zero net VRAM
        vs AdamW because Muon drops the 2nd moment!). Swaps EMA <-> master in 1 `all_gather_into_tensor`.
    """

    def __init__(
        self,
        wrapper: MOSSPackedWrapper,
        lr: float = 5e-5,
        muon_lr: float = 0.0,
        muon_momentum: float = 0.95,
        muon_ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        qk_norm_decay_to_one: float = 0.01,
        ema_decay: float = 0.9999,
        ema_warmup: bool = True,
        optimizer_kind: str = "muon_adamw",
        zero_stage: int = 2,
        sync_last_only: bool = False,
    ):
        self.wrapper = wrapper
        self.world = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.device = next(wrapper.parameters()).device

        self.lr = float(lr)
        self.muon_lr_ratio = (float(muon_lr) / float(lr)) if (muon_lr and muon_lr > 0.0) else 1.0
        self.muon_momentum = float(muon_momentum)
        self.muon_ns_steps = int(muon_ns_steps)
        self.weight_decay = float(weight_decay)
        self.qk_norm_decay_to_one = float(qk_norm_decay_to_one)
        self.ema_decay = float(ema_decay)
        self.ema_warmup = bool(ema_warmup)
        self.optimizer_kind = str(optimizer_kind)
        self.zero_stage = int(zero_stage)
        self.sync_last_only = bool(sync_last_only)
        self.opt_step = 0
        self.ema_step = 0

        num_layers = len(wrapper.transformer.layers)
        last_layer_idx = num_layers - 1
        qk_d2o_names = {
            f"transformer.layers.{last_layer_idx}.q_norm.weight",
            f"transformer.layers.{last_layer_idx}.k_norm.weight",
        }

        # 1. Build balanced parameter ownership + ZeRO-2 gradient buckets aligned to reverse backward order!
        named_params = [(n, p) for n, p in wrapper.named_parameters() if p.requires_grad]
        name_to_param = dict(named_params)

        # Group main layers & text_embedder blocks into world-sized tuples so each rank owns exact equal layers
        layer_buckets: list[list[list[tuple[str, nn.Parameter]]]] = []
        assigned: set[str] = set()

        def _collect_layer(idx: int) -> list[tuple[str, nn.Parameter]]:
            pref = f"transformer.layers.{idx}."
            items = [(n, p) for n, p in named_params if n.startswith(pref)]
            qkv_n = f"qkv_weights.{idx}"
            if qkv_n in name_to_param:
                items.append((qkv_n, name_to_param[qkv_n]))
            for n, _ in items:
                assigned.add(n)
            return items

        def _collect_text_block(idx: int) -> list[tuple[str, nn.Parameter]]:
            pref = f"transformer.text_embedder.blocks.{idx}."
            items = [(n, p) for n, p in named_params if n.startswith(pref)]
            for n, _ in items:
                assigned.add(n)
            return items

        # Main DiT layers grouped in `world`-sized buckets (for world=2: (0,1), (2,3), ..., (40,41))
        for g0 in range(0, num_layers, self.world):
            if g0 + self.world <= num_layers:
                grp = [_collect_layer(g0 + r) for r in range(self.world)]
                layer_buckets.append(grp)

        # Text adapter blocks (2 blocks -> 1 exact bucket for world=2)
        n_tb = len(wrapper.transformer.text_embedder.blocks)
        for g0 in range(0, n_tb, self.world):
            if g0 + self.world <= n_tb:
                grp = [_collect_text_block(g0 + r) for r in range(self.world)]
                layer_buckets.append(grp)

        # Remaining misc params (embedders, modulations, output head, any leftover layers): greedy balanced across ranks
        misc_by_rank: list[list[tuple[str, nn.Parameter]]] = [[] for _ in range(self.world)]
        misc_loads = [0] * self.world
        for n, p in named_params:
            if n in assigned:
                continue
            owner = min(range(self.world), key=lambda r: misc_loads[r])
            misc_by_rank[owner].append((n, p))
            misc_loads[owner] += p.numel()
            assigned.add(n)
        assert len(assigned) == len(named_params), "Missed trainable parameters during ZeRO-2 partitioning!"

        # Order buckets in EXACT backward completion order: main layers high->low, text blocks, misc!
        # Wait: in MOSS forward, text_embedder runs BEFORE layers.0..41, so backward finishes:
        #   layers (40,41) -> (38,39) -> ... -> (0,1) -> text_embedder (0,1) -> misc (time_emb/mod/embedders).
        self._rs_buckets: list[dict] = []
        # Reverse the main-layer buckets so bucket index 0 is the LAST layer pair (40, 41) that finishes FIRST!
        n_main_buckets = num_layers // self.world
        ordered_groups = list(reversed(layer_buckets[:n_main_buckets])) + list(reversed(layer_buckets[n_main_buckets:])) + [misc_by_rank]

        self.owner_params: list[list[tuple[str, nn.Parameter]]] = [[] for _ in range(self.world)]
        my_grad_off = 0
        for b_id, grp_by_rank in enumerate(ordered_groups):
            half_numel = max(sum(p.numel() for _, p in plist) for plist in grp_by_rank)
            # Align to 16 elements for clean vector ops
            half_numel = ((half_numel + 15) // 16) * 16
            all_b_params: list[tuple[int, str, nn.Parameter]] = []
            for r, plist in enumerate(grp_by_rank):
                self.owner_params[r].extend(plist)
                for n, p in plist:
                    all_b_params.append((r, n, p))
            self._rs_buckets.append(
                {
                    "id": b_id,
                    "by_rank": grp_by_rank,
                    "half_numel": half_numel,
                    "my_grad_off": my_grad_off,
                    "total_params": len(all_b_params),
                    "is_misc": (b_id == len(ordered_groups) - 1),
                }
            )
            my_grad_off += half_numel

        self._my_grad_total_numel = my_grad_off

        # 2. Allocate owned FP32 masters, FP32 EMA, flat owned BF16 grad shard (5.08 GB), and Muon/AdamW groups
        self.my_names: list[str] = []
        self.my_bf16: list[nn.Parameter] = []
        self.my_master: list[torch.Tensor] = []
        self.my_ema: list[torch.Tensor] | None = [] if self.ema_decay > 0.0 else None
        self.my_grad_bf16 = torch.zeros(self._my_grad_total_numel, device=self.device, dtype=torch.bfloat16)
        self.my_grad_views: list[torch.Tensor] = []
        self._my_name_to_idx: dict[str, int] = {}

        # Build zero-copy parameter grad views matching each bucket's exact ReduceScatter output slice!
        name_to_grad_view: dict[str, torch.Tensor] = {}
        for b in self._rs_buckets:
            off = b["my_grad_off"]
            for n, p in b["by_rank"][self.rank]:
                n_el = p.numel()
                name_to_grad_view[n] = self.my_grad_bf16[off : off + n_el].view_as(p)
                off += n_el

        # Muon sub-matrix descriptors: grouped by canonical wide shape (rows, cols) with rows <= cols!
        # Each entry: dict(idx, slice_start, slice_end, transpose, rms_scale, buf_fp32)
        self.muon_groups: dict[tuple[int, int], list[dict]] = {}
        self.adamw_decay_params: list[nn.Parameter] = []
        self.adamw_nodecay_params: list[nn.Parameter] = []
        self.adamw_indices: list[tuple[int, nn.Parameter]] = []
        self.qk_d2o_indices: list[int] = []

        def _classify_param(name: str, p: nn.Parameter) -> tuple[str, int]:
            """Returns (kind, split_chunks): kind in {'muon', 'adamw_decay', 'adamw_nodecay', 'adamw_qk_d2o'}."""
            if name in qk_d2o_names:
                return "adamw_qk_d2o", 1
            if self.optimizer_kind == "muon_adamw" and p.ndim == 2:
                # Eligible 2D transformer block matrices (split fused QKV & ffn_up_gate!)
                if name.startswith("qkv_weights."):
                    return "muon", 3
                if name.startswith("transformer.layers.") and name.endswith(".proj.ffn_up_gate.weight"):
                    return "muon", 2
                if name.startswith("transformer.layers.") and (
                    name.endswith(".proj.o.weight") or name.endswith(".proj.ffn_down.weight")
                ):
                    return "muon", 1
                if name.startswith("transformer.text_embedder.blocks.") and name.endswith(".qkv.weight"):
                    return "muon", 3
                if name.startswith("transformer.text_embedder.blocks.") and name.endswith(".weight"):
                    return "muon", 1
            # Non-Muon parameters -> AdamW
            # Disable weight decay for bias, normalization, 1D/scalar, and embedding parameter groups (Appendix A.2)
            lname = name.lower()
            is_embed = (
                "video_embedder" in lname
                or "text_embedder.proj" in lname
                or "time_embedding" in lname
            )
            if p.ndim >= 2 and ("norm" not in lname) and (not is_embed):
                return "adamw_decay", 1
            return "adamw_nodecay", 1

        for local_i, (n, p) in enumerate(self.owner_params[self.rank]):
            self.my_names.append(n)
            self.my_bf16.append(p)
            m_t = p.detach().float().clone()
            self.my_master.append(m_t)
            if self.my_ema is not None:
                self.my_ema.append(m_t.clone())
            self.my_grad_views.append(name_to_grad_view[n])
            self._my_name_to_idx[n] = local_i

            kind, split_chunks = _classify_param(n, p)
            if kind == "muon":
                rows_tot, cols = m_t.shape
                assert rows_tot % split_chunks == 0, f"Cannot split {n} shape {tuple(m_t.shape)} into {split_chunks}"
                sub_rows = rows_tot // split_chunks
                transpose = sub_rows > cols
                canon_shape = (cols, sub_rows) if transpose else (sub_rows, cols)
                rms_scale = 0.2 * math.sqrt(float(max(sub_rows, cols)))
                grp = self.muon_groups.setdefault(canon_shape, [])
                for c_idx in range(split_chunks):
                    r0 = c_idx * sub_rows
                    r1 = r0 + sub_rows
                    grp.append(
                        {
                            "idx": local_i,
                            "r0": r0,
                            "r1": r1,
                            "transpose": transpose,
                            "rms_scale": rms_scale,
                            "buf": torch.zeros((sub_rows, cols), device=self.device, dtype=torch.float32),
                        }
                    )
            else:
                ap = nn.Parameter(m_t, requires_grad=True)
                self.adamw_indices.append((local_i, ap))
                if kind == "adamw_decay":
                    self.adamw_decay_params.append(ap)
                else:
                    self.adamw_nodecay_params.append(ap)
                    if kind == "adamw_qk_d2o":
                        self.qk_d2o_indices.append(local_i)

        adamw_groups = []
        if self.adamw_decay_params:
            adamw_groups.append({"params": self.adamw_decay_params, "weight_decay": self.weight_decay})
        if self.adamw_nodecay_params:
            adamw_groups.append({"params": self.adamw_nodecay_params, "weight_decay": 0.0})
        self.adamw = (
            torch.optim.AdamW(adamw_groups, lr=self.lr, betas=betas, eps=eps, fused=True)
            if adamw_groups
            else None
        )

        # 3. ZeRO-2 overlapped ReduceScatter hooks (per-microbatch by default, or final-accum only with sync_last_only!)
        self._hooks: list = []
        self._hook_lock = threading.Lock()
        self._zero2_active = (self.zero_stage == 2)
        self._sync_this_microbatch = True
        self._is_first_microbatch = True
        self._bucket_fired: list[int] = [0] * len(self._rs_buckets)
        self._bucket_ready: list[bool] = [False] * len(self._rs_buckets)
        self._next_rs_bucket: int = 0
        self._pending_rs: list[tuple[int, int, object]] = []  # (slot, b_id_to_add_or_-1, work_handle)
        self._ping_pong_slot: int = 0
        self._max_rs_half = max(b["half_numel"] for b in self._rs_buckets)
        if self.world > 1:
            # 2-slot ping-pong BF16 staging buffers (~1.36 GB total; shared across ReduceScatter & bucketed AllGather!)
            self._rs_in_bufs = [
                torch.empty(self.world * self._max_rs_half, device=self.device, dtype=torch.bfloat16)
                for _ in range(2)
            ]
            self._ag_my_bufs = [
                torch.empty(self._max_rs_half, device=self.device, dtype=torch.bfloat16)
                for _ in range(2)
            ]
        else:
            self._rs_in_bufs = []
            self._ag_my_bufs = []

        if self._zero2_active:
            self._register_zero2_hooks()

    def _register_zero2_hooks(self):
        for b in self._rs_buckets:
            if b["is_misc"]:
                continue
            b_id = b["id"]
            for plist in b["by_rank"]:
                for _, p in plist:
                    h = p.register_post_accumulate_grad_hook(self._make_hook(b_id))
                    self._hooks.append(h)

    def _make_hook(self, b_id: int):
        def _hook(_p: nn.Parameter):
            if not self._sync_this_microbatch:
                return
            with self._hook_lock:
                self._bucket_fired[b_id] += 1
                if self._bucket_fired[b_id] == self._rs_buckets[b_id]["total_params"]:
                    self._bucket_ready[b_id] = True
                    self._drain_ready_buckets()

        return _hook

    def _finish_pending_slot(self, target_slot: int | None = None):
        keep = []
        for slot, add_b_id, work in self._pending_rs:
            if target_slot is not None and slot != target_slot:
                keep.append((slot, add_b_id, work))
                continue
            work.wait()
            if add_b_id >= 0:
                b = self._rs_buckets[add_b_id]
                half_n = b["half_numel"]
                off = b["my_grad_off"]
                # Single fused flat BF16 add for the entire bucket (zero Python param loop!)
                self.my_grad_bf16[off : off + half_n].add_(self._ag_my_bufs[slot][:half_n])
        self._pending_rs = keep

    def _launch_bucket_rs(self, b_id: int):
        b = self._rs_buckets[b_id]
        if self.world == 1:
            for n, p in b["by_rank"][0]:
                idx = self._my_name_to_idx[n]
                if p.grad is not None:
                    if self._is_first_microbatch:
                        self.my_grad_views[idx].copy_(p.grad)
                    else:
                        self.my_grad_views[idx].add_(p.grad)
                    p.grad = None
                elif self._is_first_microbatch:
                    self.my_grad_views[idx].zero_()
            return

        slot = self._ping_pong_slot
        self._ping_pong_slot ^= 1
        self._finish_pending_slot(target_slot=slot)

        half_n = b["half_numel"]
        in_flat = self._rs_in_bufs[slot][: self.world * half_n]
        for r, plist in enumerate(b["by_rank"]):
            off = r * half_n
            for _, p in plist:
                n_el = p.numel()
                if p.grad is not None:
                    in_flat[off : off + n_el].copy_(p.grad.reshape(-1))
                    p.grad = None
                else:
                    in_flat[off : off + n_el].zero_()
                off += n_el
            if off < (r + 1) * half_n:
                in_flat[off : (r + 1) * half_n].zero_()

        if self._is_first_microbatch:
            # First microbatch writes DIRECTLY into self.my_grad_bf16 -> zero copy/add!
            out_flat = self.my_grad_bf16[b["my_grad_off"] : b["my_grad_off"] + half_n]
            work = dist.reduce_scatter_tensor(out_flat, in_flat, op=dist.ReduceOp.SUM, async_op=True)
            self._pending_rs.append((slot, -1, work))
        else:
            out_flat = self._ag_my_bufs[slot][:half_n]
            work = dist.reduce_scatter_tensor(out_flat, in_flat, op=dist.ReduceOp.SUM, async_op=True)
            self._pending_rs.append((slot, b_id, work))

    def _drain_ready_buckets(self):
        n_hook_buckets = len(self._rs_buckets) - 1
        while self._next_rs_bucket < n_hook_buckets and self._bucket_ready[self._next_rs_bucket]:
            self._launch_bucket_rs(self._next_rs_bucket)
            self._next_rs_bucket += 1

    def begin_microbatch(self, is_first: bool = True, is_last: bool = True):
        if not self._zero2_active:
            return
        self._sync_this_microbatch = bool(is_last) if self.sync_last_only else True
        self._is_first_microbatch = True if self.sync_last_only else bool(is_first)
        if self._sync_this_microbatch:
            self._bucket_fired = [0] * len(self._rs_buckets)
            self._bucket_ready = [False] * len(self._rs_buckets)
            self._next_rs_bucket = 0

    def finish_microbatch(self):
        if not self._zero2_active or not self._sync_this_microbatch:
            return
        for b_id in range(self._next_rs_bucket, len(self._rs_buckets)):
            self._launch_bucket_rs(b_id)
        self._next_rs_bucket = len(self._rs_buckets)
        self._finish_pending_slot(target_slot=None)
        if self.sync_last_only:
            self._sync_this_microbatch = False

    def set_lr(self, lr: float):
        self.lr = float(lr)
        if self.adamw is not None:
            for pg in self.adamw.param_groups:
                pg["lr"] = self.lr

    def zero_grad(self):
        self.my_grad_bf16.zero_()
        for plist in self.owner_params:
            for _, p in plist:
                p.grad = None

    @torch.no_grad()
    def _all_gather_to_model(self, source_tensors: list[torch.Tensor]):
        """Copy sharded FP32 source_tensors (masters or EMA) into live BF16 weights via zero-alloc ping-pong bucketed AllGather."""
        if self.world == 1:
            for p, src in zip(self.my_bf16, source_tensors):
                p.data.copy_(src)
            return

        # Reuses self._rs_in_bufs / self._ag_my_bufs -> 0 bytes allocated, overlapped pack/comm/unpack!
        pending: list[tuple[int, dict, object]] = []
        slot = 0

        def _unpack_slot(target_slot: int | None):
            nonlocal pending
            keep = []
            for s, b, work in pending:
                if target_slot is not None and s != target_slot:
                    keep.append((s, b, work))
                    continue
                work.wait()
                half_n = b["half_numel"]
                all_flat = self._rs_in_bufs[s][: self.world * half_n]
                for r, plist in enumerate(b["by_rank"]):
                    off = r * half_n
                    for _, p in plist:
                        n_el = p.numel()
                        p.data.copy_(all_flat[off : off + n_el].view_as(p))
                        off += n_el
            pending = keep

        for b in self._rs_buckets:
            cur_slot = slot
            slot ^= 1
            _unpack_slot(cur_slot)
            half_n = b["half_numel"]
            my_flat = self._ag_my_bufs[cur_slot][:half_n]
            all_flat = self._rs_in_bufs[cur_slot][: self.world * half_n]
            off = 0
            for n, p in b["by_rank"][self.rank]:
                n_el = p.numel()
                src = source_tensors[self._my_name_to_idx[n]]
                my_flat[off : off + n_el].copy_(src.reshape(-1))
                off += n_el
            if off < half_n:
                my_flat[off:half_n].zero_()
            work = dist.all_gather_into_tensor(all_flat, my_flat, async_op=True)
            pending.append((cur_slot, b, work))

        _unpack_slot(None)

    @torch.no_grad()
    def load_ema_to_model(self):
        if self.my_ema is not None:
            self._all_gather_to_model(self.my_ema)

    @torch.no_grad()
    def load_master_to_model(self):
        self._all_gather_to_model(self.my_master)

    @torch.no_grad()
    def step(self, max_grad_norm: float = 1.0) -> float:
        # For ZeRO-1 (DDP), copy already-averaged live BF16 grads into flat owned grad buffer
        inv_world = (1.0 / float(self.world)) if (self._zero2_active and self.world > 1) else 1.0
        if not self._zero2_active:
            self.my_grad_bf16.zero_()
            for idx, p in enumerate(self.my_bf16):
                if p.grad is not None:
                    self.my_grad_views[idx].copy_(p.grad)

        # 1. Exact global FP32 L2 grad norm across all ranks (chunked over flat my_grad_bf16 -> ~2ms!)
        local_sq = torch.zeros(1, device=self.device, dtype=torch.float32)
        chunk_el = 256 * 1024 * 1024  # 256M bf16 -> 1 GB fp32 temp
        tot_el = self.my_grad_bf16.numel()
        for off in range(0, tot_el, chunk_el):
            sl = self.my_grad_bf16[off : min(tot_el, off + chunk_el)].float()
            local_sq += sl.square().sum()
        if inv_world != 1.0:
            local_sq.mul_(inv_world * inv_world)
        if self.world > 1:
            dist.all_reduce(local_sq, op=dist.ReduceOp.SUM)
        gn = float(local_sq.sqrt().item())

        if not math.isfinite(gn):
            return gn

        clip_coef = (max_grad_norm / (gn + 1e-6)) if (max_grad_norm > 0.0 and gn > max_grad_norm) else 1.0
        grad_scale = clip_coef * inv_world

        # 2. Batched Muon updates (exact split QKV / split ffn_up_gate + foreach momentum + 5-step bmm NS + RMS-match)
        muon_lr = self.lr * self.muon_lr_ratio
        mu = self.muon_momentum
        wd_mul = 1.0 - muon_lr * self.weight_decay
        for canon_shape, entries in self.muon_groups.items():
            chunk_sz = 42 if canon_shape[1] <= 4096 else 22
            rms_scale = entries[0]["rms_scale"]
            for s0 in range(0, len(entries), chunk_sz):
                sub = entries[s0 : s0 + chunk_sz]
                bufs = [e["buf"] for e in sub]
                g_list = [self.my_grad_views[e["idx"]][e["r0"] : e["r1"]].float() for e in sub]
                torch._foreach_mul_(bufs, mu)
                torch._foreach_add_(bufs, g_list, alpha=grad_scale)
                torch._foreach_mul_(g_list, grad_scale)
                torch._foreach_add_(g_list, bufs, alpha=mu)
                u_batch = torch.stack([u.transpose(0, 1) if e["transpose"] else u for u, e in zip(g_list, sub)], dim=0)
                del g_list

                orth_batch = _batched_newton_schulz_5(u_batch, steps=self.muon_ns_steps)
                del u_batch

                w_slices = [self.my_master[e["idx"]][e["r0"] : e["r1"]] for e in sub]
                if self.weight_decay > 0.0:
                    torch._foreach_mul_(w_slices, wd_mul)
                o_list = [(orth_batch[j].transpose(0, 1) if e["transpose"] else orth_batch[j]).float() for j, e in enumerate(sub)]
                torch._foreach_add_(w_slices, o_list, alpha=-muon_lr * rms_scale)
                del orth_batch, o_list

        # 3. Fused FP32 AdamW updates on remaining parameters
        if self.adamw is not None:
            for idx, ap in self.adamw_indices:
                ap.grad = self.my_grad_views[idx].float().mul_(grad_scale)
            self.adamw.step()
            for _, ap in self.adamw_indices:
                ap.grad = None

        # 4. Final-block Q/K norm decay-to-one rule (Appendix A.2: coeff=0.01)
        if self.qk_norm_decay_to_one > 0.0 and self.qk_d2o_indices:
            d2o_alpha = -self.lr * self.qk_norm_decay_to_one
            for idx in self.qk_d2o_indices:
                w = self.my_master[idx]
                w.add_(w - 1.0, alpha=d2o_alpha)

        self.opt_step += 1

        # 5. Fused Sharded FP32 EMA update (Table 7: 0.9999 with warmup)
        if self.my_ema is not None:
            self.ema_step += 1
            d = min(self.ema_decay, (1.0 + self.ema_step) / (10.0 + self.ema_step)) if self.ema_warmup else self.ema_decay
            torch._foreach_mul_(self.my_ema, d)
            torch._foreach_add_(self.my_ema, self.my_master, alpha=1.0 - d)

        # 6. Sync updated BF16 live params across DP ranks (zero-alloc ping-pong bucketed AllGather!)
        self._all_gather_to_model(self.my_master)
        return gn

    def summary_str(self) -> str:
        n_muon_mats = sum(len(v) for v in self.muon_groups.values())
        n_muon_p = sum(e["buf"].numel() for v in self.muon_groups.values() for e in v)
        n_adam_p = sum(ap.numel() for _, ap in self.adamw_indices)
        return (
            f"ZeRO-{self.zero_stage} {self.optimizer_kind} (rank {self.rank}: "
            f"{n_muon_p/1e9:.3f}B Muon [{n_muon_mats} split mats] + {n_adam_p/1e6:.1f}M AdamW, "
            f"ema={self.ema_decay}, qk_d2o={self.qk_norm_decay_to_one})"
        )

    def state_dict(self) -> dict:
        muon_bufs = {}
        for canon_shape, entries in self.muon_groups.items():
            muon_bufs[str(canon_shape)] = [e["buf"].detach().cpu() for e in entries]
        return {
            "format": "zero2_muon_adamw_v1",
            "optimizer_kind": self.optimizer_kind,
            "rank": self.rank,
            "world": self.world,
            "opt_step": int(self.opt_step),
            "ema_step": int(self.ema_step),
            "my_names": list(self.my_names),
            "adamw": self.adamw.state_dict() if self.adamw is not None else None,
            "muon_bufs": muon_bufs,
            "fp32_masters": [m.detach().cpu() for m in self.my_master],
            "fp32_ema": [e.detach().cpu() for e in self.my_ema] if self.my_ema is not None else None,
        }

    @torch.no_grad()
    def load_state_dict(self, sd: dict):
        if sd.get("format") != "zero2_muon_adamw_v1":
            raise ValueError(f"Optimizer checkpoint format mismatch: got {sd.get('format')!r}, expected 'zero2_muon_adamw_v1'")
        if sd.get("world", 1) != self.world or sd.get("optimizer_kind") != self.optimizer_kind:
            raise ValueError(f"Optimizer world/kind mismatch: {sd.get('world')}/{sd.get('optimizer_kind')}")
        if sd.get("my_names") != self.my_names:
            raise ValueError("Optimizer parameter shard layout mismatch!")
        if self.adamw is not None and sd.get("adamw") is not None:
            self.adamw.load_state_dict(sd["adamw"])
        muon_bufs = sd.get("muon_bufs", {})
        for canon_shape, entries in self.muon_groups.items():
            saved_list = muon_bufs.get(str(canon_shape), [])
            if len(saved_list) != len(entries):
                raise ValueError(f"Muon buffer count mismatch for {canon_shape}")
            for e, sb in zip(entries, saved_list):
                e["buf"].copy_(sb.to(device=self.device, dtype=torch.float32))
        for m, sm in zip(self.my_master, sd["fp32_masters"]):
            m.copy_(sm.to(device=self.device, dtype=torch.float32))
        if self.my_ema is not None and sd.get("fp32_ema") is not None:
            for e_t, se in zip(self.my_ema, sd["fp32_ema"]):
                e_t.copy_(se.to(device=self.device, dtype=torch.float32))
        self.opt_step = int(sd.get("opt_step", 0))
        self.ema_step = int(sd.get("ema_step", 0))
        self._all_gather_to_model(self.my_master)


# ---------------------------------------------------------------------------
# 4. Unpadded Packed Triton FP8 Qwen3.5-9B & NHWC Triton FLUX.2 VAE
# ---------------------------------------------------------------------------
class Qwen35EncoderHelper:
    """
    Unpadded 1D Sequence-Packed Triton FP8 Qwen3.5-9B (or padded HF fallback) returning exact unpadded rows.
    Supports CPU-thread pre-tokenization (`prepare_packed_cpu` -> `encode_from_packed_cpu`) for async overlap!
    """

    def __init__(
        self,
        tokenizer,
        text_encoder,
        device: torch.device,
        max_len: int = 256,
        chunk_size: int = 32,
        packed_engine: PackedTritonQwen35Encoder | None = None,
    ):
        self.tokenizer = tokenizer
        self.tokenizer.padding_side = "left"
        self.text_encoder = text_encoder
        self.packed_engine = packed_engine
        self.use_packed = packed_engine is not None
        self.device = device
        self.max_len = int(max_len)
        self.chunk_size = int(chunk_size)
        self.empty_emb = self._encode_single("")

    def _format(self, prompt: str) -> str:
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )

    @torch.no_grad()
    def _encode_single(self, prompt: str) -> torch.Tensor:
        fmt = self._format(prompt)
        ids = self.tokenizer(fmt, truncation=True, max_length=self.max_len, add_special_tokens=False)["input_ids"]
        if self.use_packed:
            ids_t = torch.tensor(ids, device=self.device, dtype=torch.long)
            cu = torch.tensor([0, len(ids)], device=self.device, dtype=torch.int32)
            return self.packed_engine.forward_packed(ids_t, cu, len(ids)).detach()
        inp = self.tokenizer(fmt, return_tensors="pt", truncation=True, max_length=self.max_len).to(self.device)
        return self.text_encoder(**inp, use_cache=False, return_dict=True).last_hidden_state[0].detach()

    def prepare_packed_cpu(self, prompts: list[str]):
        """CPU-only pre-tokenization into 1D packed pinned tensors (runs in background prefetch thread!)."""
        non_empty_idx: list[int] = []
        fmts: list[str] = []
        for i, p in enumerate(prompts):
            if p != "":
                non_empty_idx.append(i)
                fmts.append(self._format(p))
        if not fmts:
            return None
        enc = self.tokenizer(fmts, truncation=True, max_length=self.max_len, padding=False, add_special_tokens=False)
        id_lists = enc["input_ids"]
        flat_ids: list[int] = []
        cu: list[int] = [0]
        max_l = 0
        for seq in id_lists:
            L = len(seq)
            if L > max_l:
                max_l = L
            flat_ids.extend(seq)
            cu.append(cu[-1] + L)
        ids_cpu = torch.tensor(flat_ids, dtype=torch.long).pin_memory()
        cu_cpu = torch.tensor(cu, dtype=torch.int32).pin_memory()
        return non_empty_idx, ids_cpu, cu_cpu, cu, max_l

    @torch.no_grad()
    def encode_from_packed_cpu(self, prompts: list[str], tok_pack) -> list[torch.Tensor]:
        out_rows: list[torch.Tensor | None] = [self.empty_emb if p == "" else None for p in prompts]
        if tok_pack is None:
            return out_rows  # type: ignore
        non_empty_idx, ids_cpu, cu_cpu, cu_list, max_l = tok_pack
        ids_gpu = ids_cpu.to(self.device, non_blocking=True)
        cu_gpu = cu_cpu.to(self.device, non_blocking=True)
        packed_hidden = self.packed_engine.forward_packed(ids_gpu, cu_gpu, max_l)
        for j, orig_i in enumerate(non_empty_idx):
            out_rows[orig_i] = packed_hidden[cu_list[j] : cu_list[j + 1]]
        return out_rows  # type: ignore

    @torch.no_grad()
    def encode_flat_unpadded(self, prompts: list[str]) -> list[torch.Tensor]:
        """Returns list of exact unpadded `[L_i, 4096]` bf16 tensors (zero wasted pad tokens!)."""
        if self.use_packed:
            tok_pack = self.prepare_packed_cpu(prompts)
            return self.encode_from_packed_cpu(prompts, tok_pack)

        non_empty = [(i, p) for i, p in enumerate(prompts) if p != ""]
        out_rows: list[torch.Tensor | None] = [self.empty_emb if p == "" else None for p in prompts]
        if not non_empty:
            return out_rows  # type: ignore

        non_empty.sort(key=lambda x: len(x[1]))
        cs = max(1, self.chunk_size)
        for s0 in range(0, len(non_empty), cs):
            chunk = non_empty[s0 : s0 + cs]
            fmts = [self._format(p) for _, p in chunk]
            n_real = len(fmts)
            if n_real < cs and len(non_empty) >= cs:
                fmts = fmts + [fmts[-1]] * (cs - n_real)
            inp = self.tokenizer(
                fmts, return_tensors="pt", padding=True, truncation=True,
                max_length=self.max_len, pad_to_multiple_of=64,
            ).to(self.device)
            hidden = self.text_encoder(**inp, use_cache=False, return_dict=True).last_hidden_state
            lens = inp["attention_mask"][:n_real].sum(dim=1).tolist()
            for j in range(n_real):
                L = int(lens[j])
                out_rows[chunk[j][0]] = hidden[j, -L:].contiguous()
        return out_rows  # type: ignore


class FastFlux2VAE:
    """Static-compiled FP16/BF16 channels_last (or Triton) FLUX.2 encoder for training + exact FP32 decoder for validation."""

    def __init__(self, model_path: str, device: torch.device, local_only: bool = True, compile_enc: bool = True, use_triton_vae: bool = False, enc_dtype: str = "fp16"):
        self.device = device
        self.use_triton_vae = bool(use_triton_vae)
        self.enc_dtype = torch.float16 if (enc_dtype == "fp16" and not self.use_triton_vae) else torch.bfloat16
        vae_fp32 = AutoencoderKLFlux2.from_pretrained(
            model_path, subfolder="vae", torch_dtype=torch.float32, local_files_only=local_only
        ).to(device).eval()
        vae_fp32.requires_grad_(False)
        self.vae_dec = vae_fp32
        self.bn_mean = vae_fp32.bn.running_mean.to(device=device, dtype=torch.float32).view(1, -1, 1, 1)
        self.bn_std = (vae_fp32.bn.running_var.to(device=device, dtype=torch.float32) + vae_fp32.config.batch_norm_eps).sqrt().view(1, -1, 1, 1)

        vae_fast = AutoencoderKLFlux2.from_pretrained(
            model_path, subfolder="vae", torch_dtype=self.enc_dtype, local_files_only=local_only
        ).to(device).eval()
        vae_fast.requires_grad_(False)
        del vae_fast.decoder, vae_fast.post_quant_conv

        if self.use_triton_vae:
            self.triton_enc = TritonFlux2Encoder(vae_fast.encoder, vae_fast.quant_conv).to(device)
            self._enc_fn = self.triton_enc
        else:
            self.enc_net = vae_fast.encoder.to(memory_format=torch.channels_last)
            self.q_conv = vae_fast.quant_conv.to(memory_format=torch.channels_last) if vae_fast.quant_conv is not None else None

            def _enc_raw(x_in: torch.Tensor) -> torch.Tensor:
                h = self.enc_net(x_in)
                if self.q_conv is not None:
                    h = self.q_conv(h)
                return h.chunk(2, dim=1)[0]

            self._enc_fn = torch.compile(_enc_raw, dynamic=False) if compile_enc else _enc_raw

    @torch.no_grad()
    def encode_u8(self, imgs_u8: torch.Tensor) -> torch.Tensor:
        x = imgs_u8.to(device=self.device, dtype=self.enc_dtype, non_blocking=True).div_(127.5).sub_(1.0)
        x = x.to(memory_format=torch.channels_last)
        z32 = self._enc_fn(x).float()
        b, c, h2, w2 = z32.shape
        z128 = z32.reshape(b, c, h2 // 2, 2, w2 // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h2 // 2, w2 // 2)
        return ((z128 - self.bn_mean) / self.bn_std).float()

    @torch.no_grad()
    def decode_to_pil(self, latents: torch.Tensor) -> list[Image.Image]:
        z = latents.float() * self.bn_std + self.bn_mean
        b, c, h, w = z.shape
        z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
        imgs = self.vae_dec.decode(z.to(self.vae_dec.dtype), return_dict=False)[0].float().clamp(-1.0, 1.0)
        imgs_u8 = ((imgs + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        return [Image.fromarray(imgs_u8[i]) for i in range(b)]


def make_grid_2x2(images: list[Image.Image]) -> Image.Image:
    w, h = images[0].size
    grid = Image.new("RGB", (w * 2, h * 2))
    grid.paste(images[0], (0, 0))
    grid.paste(images[1], (w, 0))
    grid.paste(images[2], (0, h))
    grid.paste(images[3], (w, h))
    return grid


# ---------------------------------------------------------------------------
# 5. Multi-AR High-Res Validation & Official Checkpointing
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_multi_ar_validation(
    wrapper: MOSSPackedWrapper,
    scheduler_cls,
    te_helper: Qwen35EncoderHelper,
    vae_helper: FastFlux2VAE,
    device: torch.device,
    out_dir: Path,
    step: int,
    num_steps: int = 28,
    guidance_scale: float = 3.0,
    shift: float = 5.0,
    seed: int = 42,
) -> dict[str, Path]:
    was_training = wrapper.training
    wrapper.eval()
    val_dir = out_dir / "val"
    val_dir.mkdir(parents=True, exist_ok=True)

    ar_configs = [
        ("portrait", 640, 896, VAL_PROMPTS[0:4]),
        ("square", 768, 768, VAL_PROMPTS[4:8]),
        ("landscape", 896, 640, VAL_PROMPTS[8:12]),
    ]
    scheduler = scheduler_cls(num_train_timesteps=1000, shift=shift, training_shift=1.0)
    saved: dict[str, Path] = {}
    t_val0 = time.perf_counter()

    for ar_idx, (ar_name, width, height, prompts) in enumerate(ar_configs):
        B = len(prompts)
        H_l, W_l = height // 16, width // 16
        pos_rows = te_helper.encode_flat_unpadded(prompts)
        neg_rows = [te_helper.empty_emb] * B

        gen = torch.Generator(device=device).manual_seed(seed + ar_idx * 1000)
        latents = torch.randn((B, 128, H_l, W_l), generator=gen, device=device, dtype=torch.float32)

        scheduler.set_timesteps(num_steps, device=device)
        for timestep in scheduler.timesteps:
            t_vec = torch.full((B,), float(timestep.item()), device=device, dtype=torch.float32)
            cond = wrapper([latents], t_vec, pos_rows).float().view(B, H_l * W_l, 128).transpose(1, 2).reshape(B, 128, H_l, W_l)
            if guidance_scale != 1.0:
                uncond = wrapper([latents], t_vec, neg_rows, skip_layers=(22,)).float().view(B, H_l * W_l, 128).transpose(1, 2).reshape(B, 128, H_l, W_l)
                pred = uncond + guidance_scale * (cond - uncond)
            else:
                pred = cond
            latents = scheduler.step(pred, timestep, latents, return_dict=False)[0]

        pil_imgs = vae_helper.decode_to_pil(latents)
        grid = make_grid_2x2(pil_imgs)
        out_path = val_dir / f"val_step_{step:07d}_{ar_name}.png"
        grid.save(out_path)
        saved[ar_name] = out_path

    if was_training:
        wrapper.train()
    dt = time.perf_counter() - t_val0
    print(f"[val step {step}] Saved 3 multi-AR grids (portrait/square/landscape) in {dt:.1f}s -> {val_dir}", flush=True)
    return saved


def parse_val_sigmas(spec: str) -> list[float]:
    if not spec or not spec.strip():
        return []
    out: list[float] = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        v = float(tok)
        if not (0.0 < v < 1.0):
            raise ValueError(f"--val_loss_sigmas values must be in (0, 1), got {v}")
        out.append(v)
    return out


@torch.no_grad()
def build_fixed_val_cache(
    *,
    val_dir: str,
    batcher,
    buckets: list[tuple[int, int]],
    vae_helper: Flux2VAEHelper,
    te_helper: Qwen35EncoderHelper,
    num_samples: int,
    seed: int,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """
    Build a deterministic held-out CPU cache of `(x0_fp32 [1,128,Hl,Wl], ctx_bf16 [L,4096], eps_fp32 [1,128,Hl,Wl])`
    for fixed-sigma validation loss. Zero RNG interference with training; zero extra HF egress.
    """
    if num_samples <= 0:
        return []
    items_img_cap: list[tuple[torch.Tensor, str]] = []
    log_ars = [math.log(float(w) / float(h)) for w, h in buckets]

    if val_dir:
        vp = Path(val_dir)
        exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        files = sorted([p for p in vp.iterdir() if p.is_file() and p.suffix.lower() in exts])
        rng = random.Random(seed + 77773)
        for fp in files:
            if len(items_img_cap) >= num_samples:
                break
            try:
                img = Image.open(fp)
                img.load()
                if img.mode != "RGB":
                    img = composite_rgb(img)
                bi = assign_bucket(img.width, img.height, log_ars)
                bw, bh = buckets[bi]
                u8 = aspect_resize_and_crop(img, bw, bh, rng)
                txt_p = fp.with_suffix(".txt")
                cap = txt_p.read_text(encoding="utf-8").strip() if txt_p.is_file() else ""
                items_img_cap.append((u8, cap))
            except Exception:
                continue
    elif batcher is not None:
        while len(items_img_cap) < num_samples:
            imgs_u8, caps, _, _ = next(batcher)
            for i in range(imgs_u8.shape[0]):
                if len(items_img_cap) >= num_samples:
                    break
                items_img_cap.append((imgs_u8[i].clone(), caps[i]))

    if not items_img_cap:
        return []

    caps_all = [c for _, c in items_img_cap]
    ctx_list = te_helper.encode_flat_unpadded(caps_all)
    by_shape: dict[tuple[int, int], list[int]] = {}
    for idx, (u8, _) in enumerate(items_img_cap):
        by_shape.setdefault((int(u8.shape[1]), int(u8.shape[2])), []).append(idx)

    x0_by_idx: dict[int, torch.Tensor] = {}
    for _, idxs in by_shape.items():
        batch_u8 = torch.stack([items_img_cap[i][0] for i in idxs], dim=0)
        lat = vae_helper.encode_u8(batch_u8).float().cpu()
        for k, idx in enumerate(idxs):
            x0_by_idx[idx] = lat[k : k + 1].contiguous()

    cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for i in range(len(items_img_cap)):
        x0_i = x0_by_idx[i]
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 99991 + i)
        eps_i = torch.randn(x0_i.shape, generator=gen, dtype=torch.float32)
        cache.append((x0_i, ctx_list[i].detach().cpu().contiguous(), eps_i))
    return cache


@torch.no_grad()
def run_fixed_sigma_val_loss(
    wrapper: MOSSPackedWrapper,
    fixed_val_cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    sigmas: list[float],
    device: torch.device,
    step: int,
    chunk_size: int = 8,
) -> dict[str, float]:
    """
    Evaluate equal-per-image flow MSE on fixed held-out (x0, ctx, eps) samples at literal sigmas
    in exact BF16 (without touching FP8 weight caches or training RNG state).
    """
    if not fixed_val_cache or not sigmas:
        return {}
    t0 = time.perf_counter()
    was_training = wrapper.training
    prev_fp8 = wrapper.use_fp8
    wrapper.eval()
    wrapper.use_fp8 = False
    metrics: dict[str, float] = {}
    try:
        sigma_means: list[float] = []
        for s_val in sigmas:
            img_losses: list[float] = []
            for start in range(0, len(fixed_val_cache), chunk_size):
                sub = fixed_val_cache[start : start + chunk_size]
                zt_list: list[torch.Tensor] = []
                vt_list: list[torch.Tensor] = []
                ctx_rows: list[torch.Tensor] = []
                img_toks: list[int] = []
                for x0_cpu, ctx_cpu, eps_cpu in sub:
                    x0 = x0_cpu.to(device=device, dtype=torch.float32)
                    eps = eps_cpu.to(device=device, dtype=torch.float32)
                    zt_list.append((1.0 - s_val) * x0 + s_val * eps)
                    vt_list.append((eps - x0).flatten(2).transpose(1, 2).reshape(-1, 128))
                    ctx_rows.append(ctx_cpu.to(device=device))
                    img_toks.append(int(x0.shape[2] * x0.shape[3]))
                ts = torch.full((len(sub),), s_val * 1000.0, device=device, dtype=torch.float32)
                v_pred = wrapper(zt_list, ts, ctx_rows).float()
                off = 0
                for vt_i, n_tok in zip(vt_list, img_toks):
                    vp_i = v_pred[off : off + n_tok]
                    img_losses.append(float(F.mse_loss(vp_i, vt_i).item()))
                    off += n_tok
            s_mean = sum(img_losses) / max(1, len(img_losses))
            metrics[f"val_loss/sigma_{s_val:.2f}"] = s_mean
            sigma_means.append(s_mean)
        mean_all = sum(sigma_means) / max(1, len(sigma_means))
        metrics["val_loss/mean"] = mean_all
        parts = " | ".join(f"s={s:.2f}: {metrics[f'val_loss/sigma_{s:.2f}']:.4f}" for s in sigmas)
        print(
            f"[val_loss step {step}] mean={mean_all:.4f} | {parts} (N={len(fixed_val_cache)}, {time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
    finally:
        wrapper.use_fp8 = prev_fp8
        if was_training:
            wrapper.train()
    return metrics


def load_moss_transformer_any_qkv(
    pmi, model_or_ckpt_dir: str, device: torch.device, *, subfolder: str | None = None, local_files_only: bool = False
):
    """Load MOSSImageTransformer transparently supporting both separated (`q/k/v`) and fused (`qkv`) safetensors."""
    ckpt_p = Path(model_or_ckpt_dir)
    sf_path = (ckpt_p / subfolder / "diffusion_pytorch_model.safetensors") if subfolder else (ckpt_p / "diffusion_pytorch_model.safetensors")
    cfg_path = (ckpt_p / subfolder / "config.json") if subfolder else (ckpt_p / "config.json")
    if sf_path.is_file() and cfg_path.is_file():
        sd = load_file(str(sf_path), device="cpu")
        has_fused = any(k.endswith(".proj.qkv.weight") for k in sd)
        if has_fused:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
            model = pmi.MOSSImageTransformer(**cfg)
            unpacked = {}
            for k, v in sd.items():
                if k.endswith(".proj.qkv.weight"):
                    prefix = k[: -len("qkv.weight")]
                    wq, wk, wv = v.chunk(3, dim=0)
                    unpacked[prefix + "q.weight"] = wq.contiguous()
                    unpacked[prefix + "k.weight"] = wk.contiguous()
                    unpacked[prefix + "v.weight"] = wv.contiguous()
                else:
                    unpacked[k] = v
            model.load_state_dict(unpacked, strict=True)
            return model.to(device=device, dtype=torch.bfloat16)
    kwargs = {"torch_dtype": torch.bfloat16, "local_files_only": local_files_only}
    if subfolder:
        kwargs["subfolder"] = subfolder
    return pmi.MOSSImageTransformer.from_pretrained(model_or_ckpt_dir, **kwargs).to(device)


def save_checkpoint(
    out_dir: Path,
    wrapper: MOSSPackedWrapper,
    optimizer: ZeRO2MuonAdamW,
    step: int,
    seen_images: int,
    bucket_counts: Counter,
    args,
    keep_last_n: int = 3,
    save_optim: bool = True,
):
    t0 = time.perf_counter()
    ckpt_dir = out_dir / f"step_{step:07d}"
    tmp_dir = out_dir / f".tmp_step_{step:07d}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    wrapper.transformer.save_config(str(tmp_dir))
    sd_bf16 = wrapper.export_official_state_dict(dtype=torch.bfloat16, qkv_format=getattr(args, "qkv_format", "separated"))
    save_file(sd_bf16, str(tmp_dir / "diffusion_pytorch_model.safetensors"))
    del sd_bf16

    state = {
        "step": int(step),
        "seen_images": int(seen_images),
        "bucket_counts": {str(k): int(v) for k, v in bucket_counts.items()},
        "args": vars(args),
    }
    (tmp_dir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")

    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    os.replace(tmp_dir, ckpt_dir)

    latest_tmp = out_dir / "latest.json.tmp"
    latest_tmp.write_text(json.dumps({"latest_dir": ckpt_dir.name, "step": int(step)}, indent=2), encoding="utf-8")
    os.replace(latest_tmp, out_dir / "latest.json")

    if save_optim:
        # Per-rank ZeRO-1 shard save (called by all ranks when save_optim=True, or handled via save_optim_shard)
        opt_tmp = out_dir / f"latest_optim_r{optimizer.rank}.pt.tmp"
        torch.save({"step": int(step), "optimizer": optimizer.state_dict()}, opt_tmp)
        os.replace(opt_tmp, out_dir / f"latest_optim_r{optimizer.rank}.pt")

    all_ckpts = sorted(
        [d for d in out_dir.iterdir() if d.is_dir() and d.name.startswith("step_")],
        key=lambda p: p.name,
    )
    if keep_last_n > 0 and len(all_ckpts) > keep_last_n:
        for old in all_ckpts[:-keep_last_n]:
            shutil.rmtree(old, ignore_errors=True)

    print(
        f"[ckpt step {step}] Saved official-format bf16 MOSSImageTransformer "
        f"({'EMA' if (optimizer.my_ema is not None and args.save_ema_weights) else 'raw'}, "
        f"{'with' if save_optim else 'no'} optim) in {time.perf_counter() - t0:.1f}s -> {ckpt_dir}",
        flush=True,
    )


def find_resume_dir(out_dir: Path, resume_arg: str, auto_resume: bool) -> Path | None:
    if resume_arg:
        p = Path(resume_arg)
        if p.is_dir():
            return p
        raise FileNotFoundError(f"--resume directory not found: {p}")
    if not auto_resume:
        return None
    latest_json = out_dir / "latest.json"
    if latest_json.is_file():
        try:
            info = json.loads(latest_json.read_text(encoding="utf-8"))
            cand = out_dir / info["latest_dir"]
            if (cand / "diffusion_pytorch_model.safetensors").is_file():
                return cand
        except Exception:
            pass
    all_ckpts = sorted(
        [d for d in out_dir.iterdir() if d.is_dir() and d.name.startswith("step_") and (d / "diffusion_pytorch_model.safetensors").is_file()],
        key=lambda p: p.name,
    )
    return all_ckpts[-1] if all_ckpts else None


def compute_lr(step: int, base_lr: float, warmup_steps: int, total_steps: int, schedule: str, min_lr_ratio: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    if schedule == "constant":
        return base_lr
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
    cos_val = 0.5 * (1.0 + math.cos(math.pi * prog))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cos_val)


# ---------------------------------------------------------------------------
# 6. Main Training Loop
# ---------------------------------------------------------------------------
def main():
    args = parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    # Guarantee ~8 GB physical HBM free for ROCm/RCCL runtime without causing caching-allocator thrashing at ~207 GB peak!
    torch.cuda.set_per_process_memory_fraction(0.97, local_rank)
    is_main = rank == 0

    # Keep cudnn.benchmark=False on ROCm/MIOpen (True triggers a ~28-minute exhaustive Find-mode stall with 0ms speedup!)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if args.tunableop_csv and hasattr(torch.cuda, "tunable"):
        torch.cuda.tunable.enable(True)
        torch.cuda.tunable.tuning_enable(bool(args.tunableop_tune))
        torch.cuda.tunable.set_filename(args.tunableop_csv)
        if os.path.isfile(args.tunableop_csv):
            torch.cuda.tunable.read_file(args.tunableop_csv)
        if is_main:
            print(f"[init] ROCm TunableOp enabled: csv={args.tunableop_csv} (tuning={args.tunableop_tune}, exists={os.path.isfile(args.tunableop_csv)})", flush=True)

    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)

    out_dir = Path(args.output_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    buckets = build_ar_buckets(
        base_res=args.base_res,
        step=args.bucket_step,
        min_dim=args.min_dim,
        max_dim=args.max_dim,
        max_ar=args.max_ar,
    )
    if is_main:
        print(f"[buckets] base_res={args.base_res}, step={args.bucket_step}, {len(buckets)} buckets:", flush=True)
        for idx, (bw, bh) in enumerate(buckets):
            toks = (bw // 16) * (bh // 16)
            print(f"  [{idx:2d}] {bw:4d}x{bh:4d} | AR={bw/bh:.3f} | {bw*bh/1e6:.3f} MP | lat={bh//16}x{bw//16} ({toks} toks)", flush=True)

    local_only = Path(args.model_path).is_dir()
    pmi = import_moss_components(args.model_path)

    if is_main:
        print(
            f"[init] Loading FLUX.2 VAE (triton_vae={args.triton_vae}) & Qwen3.5-9B "
            f"(packed_te={args.packed_te}, fp8_te={args.fp8_te}) from {args.model_path}...",
            flush=True,
        )

    vae_helper = FastFlux2VAE(
        args.model_path, device=device, local_only=local_only, compile_enc=args.compile_vae, use_triton_vae=args.triton_vae, enc_dtype=args.vae_dtype
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, subfolder="tokenizer", local_files_only=local_only)
    if args.packed_te:
        hf_te_cpu = AutoModel.from_pretrained(
            args.model_path, subfolder="text_encoder", dtype=torch.bfloat16, local_files_only=local_only
        ).eval()
        if hasattr(hf_te_cpu, "visual"):
            del hf_te_cpu.visual
        packed_te_engine = PackedTritonQwen35Encoder(hf_te_cpu, device=device, align_m=512)
        del hf_te_cpu
        torch.cuda.empty_cache()
        if is_main:
            print("[init] Built Unpadded Sequence-Packed Triton FP8 Qwen3.5-9B (dropped unused ViT, Triton GDN/conv1d/RMSNorm).", flush=True)
        te_helper = Qwen35EncoderHelper(
            tokenizer, None, device=device, max_len=args.max_txt_len, chunk_size=args.te_chunk_size, packed_engine=packed_te_engine
        )
    else:
        text_encoder = AutoModel.from_pretrained(
            args.model_path, subfolder="text_encoder", dtype=torch.bfloat16, local_files_only=local_only
        ).to(device).eval()
        text_encoder.requires_grad_(False)
        if args.fp8_te:
            n_rep = quantize_frozen_linears_fp8(text_encoder)
            torch.cuda.empty_cache()
            if is_main:
                print(f"[init] Quantized {n_rep} frozen Qwen3.5-9B linears to rowwise FP8 (zero compile wait).", flush=True)
        te_helper = Qwen35EncoderHelper(
            tokenizer, text_encoder, device=device, max_len=args.max_txt_len, chunk_size=args.te_chunk_size
        )

    resume_dir = find_resume_dir(out_dir, args.resume, args.auto_resume)
    start_step = 0
    seen_images = 0
    bucket_counts: Counter = Counter()

    if resume_dir is not None:
        if is_main:
            print(f"[resume] Loading MOSSImageTransformer (BF16 live) from {resume_dir}...", flush=True)
        transformer = load_moss_transformer_any_qkv(pmi, str(resume_dir), device, local_files_only=True)
        st_json = resume_dir / "state.json"
        if st_json.is_file():
            st_data = json.loads(st_json.read_text(encoding="utf-8"))
            start_step = int(st_data.get("step", 0))
            seen_images = int(st_data.get("seen_images", 0))
    else:
        if is_main:
            print(f"[init] Loading MOSSImageTransformer (BF16 live + FP32 master optimizer) from {args.model_path}...", flush=True)
        transformer = load_moss_transformer_any_qkv(pmi, args.model_path, device, subfolder="transformer", local_files_only=local_only)

    wrapper = MOSSPackedWrapper(
        transformer, pmi._rotate, pmi._situ,
        use_fp8=args.fp8, ckpt_every=args.ckpt_every, m_pad_align=args.m_pad_align,
        use_v3_block=args.v3_block, use_swiz_fp8=args.swiz_fp8,
    )
    wrapper.train()

    n_params = sum(p.numel() for p in wrapper.parameters() if p.requires_grad)
    if is_main:
        _chk = wrapper.export_official_state_dict(dtype=torch.bfloat16)
        del _chk
        print(
            f"[init] Trainable MOSSImageTransformer: {n_params / 1e9:.3f}B (ZERO TREAD, Mixed-AR Packed, v3_block={args.v3_block}) | "
            f"fp8={args.fp8} ({str(FP8_DT).split('.')[-1]}) | ckpt_every={args.ckpt_every} | "
            f"pack={args.pack_groups}x{args.vae_batch_size}={args.pack_groups * args.vae_batch_size} imgs/microbatch",
            flush=True,
        )

    optimizer = ZeRO2MuonAdamW(
        wrapper,
        lr=args.lr,
        muon_lr=args.muon_lr,
        muon_momentum=args.muon_momentum,
        muon_ns_steps=args.muon_ns_steps,
        betas=(args.beta1, args.beta2),
        eps=1e-8,
        weight_decay=args.weight_decay,
        qk_norm_decay_to_one=args.qk_norm_decay_to_one,
        ema_decay=args.ema_decay,
        ema_warmup=args.ema_warmup,
        optimizer_kind=args.optimizer,
        zero_stage=args.zero_stage,
        sync_last_only=args.zero2_sync_last,
    )
    if is_main:
        print(f"[init] Optimizer: {optimizer.summary_str()}", flush=True)

    opt_shard_path = out_dir / f"latest_optim_r{rank}.pt"
    if resume_dir is not None and opt_shard_path.is_file():
        try:
            opt_ckpt = torch.load(opt_shard_path, map_location="cpu", weights_only=False)
            if int(opt_ckpt.get("step", -1)) == start_step:
                optimizer.load_state_dict(opt_ckpt["optimizer"])
                wrapper.refresh_fp8_weights()
                if is_main:
                    print(
                        f"[resume] Restored ZeRO-{args.zero_stage} {args.optimizer} + EMA shards at step {start_step} "
                        f"(opt_step={optimizer.opt_step}, ema_step={optimizer.ema_step})",
                        flush=True,
                    )
            del opt_ckpt
        except Exception as e:
            if is_main:
                print(f"[resume] Warning: could not load {opt_shard_path.name} ({e}); continuing with fresh {args.optimizer} + EMA state (LR warmup active).", flush=True)

    if world_size > 1 and args.zero_stage == 1:
        ddp_model = DDP(
            wrapper, device_ids=[local_rank], output_device=local_rank,
            find_unused_parameters=False, gradient_as_bucket_view=True, bucket_cap_mb=200,
        )
    else:
        # ZeRO-2 uses overlapped post-accumulate ReduceScatter hooks directly -> ZERO DDP wrapper overhead!
        ddp_model = wrapper

    moss_noise_pmf, moss_noise_sigmas = (None, None)
    moss_res_pmf_cache: dict[int, torch.Tensor] = {}
    if args.noise_mode == "moss_stage3":
        moss_noise_pmf, moss_noise_sigmas = build_moss_stage3_noise_pmf(
            T=1000,
            mu=args.moss_mu,
            s=args.moss_s,
            cutoff=args.moss_cutoff,
            uniform_weight=args.moss_uniform,
            device=device,
        )
        if args.moss_res_shift:
            for bw, bh in buckets:
                hl, wl = bh // 16, bw // 16
                toks = hl * wl
                if toks not in moss_res_pmf_cache:
                    mu_k = effective_moss_mu(args.moss_mu, hl, wl, res_shift=True)
                    pmf_k, _ = build_moss_stage3_noise_pmf(
                        T=1000, mu=mu_k, s=args.moss_s, cutoff=args.moss_cutoff,
                        uniform_weight=args.moss_uniform, device=device,
                    )
                    moss_res_pmf_cache[toks] = pmf_k
        if is_main:
            n_mean = float((moss_noise_pmf * moss_noise_sigmas).sum().item())
            if args.moss_res_shift and moss_res_pmf_cache:
                tok_lo, tok_hi = min(moss_res_pmf_cache), max(moss_res_pmf_cache)
                e_lo = float((moss_res_pmf_cache[tok_lo] * moss_noise_sigmas).sum().item())
                e_hi = float((moss_res_pmf_cache[tok_hi] * moss_noise_sigmas).sum().item())
                print(
                    f"[noise] Official MOSS-Image Eq.4 discrete PMF + res_shift=True (anchored@4096): "
                    f"base_mu={args.moss_mu}, s={args.moss_s}, cutoff={args.moss_cutoff}, uniform={args.moss_uniform} | "
                    f"toks {tok_lo}..{tok_hi} -> E[sigma]={e_lo:.4f}..{e_hi:.4f}",
                    flush=True,
                )
            else:
                print(
                    f"[noise] Official MOSS-Image Stage-3 Eq.4 discrete PMF: mu={args.moss_mu}, s={args.moss_s}, "
                    f"cutoff={args.moss_cutoff}, uniform={args.moss_uniform} -> E[sigma]={n_mean:.4f}",
                    flush=True,
                )

    wandb_run = None
    if is_main and args.wandb_project and args.benchmark_steps <= 0:
        import wandb

        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name or out_dir.name,
            config=vars(args),
            resume="allow",
        )

    if args.val_at_step0 and start_step == 0 and args.benchmark_steps <= 0:
        if is_main:
            grids = run_multi_ar_validation(
                wrapper, pmi.MOSSImageScheduler, te_helper, vae_helper, device,
                out_dir=out_dir, step=0, num_steps=args.val_steps, guidance_scale=args.val_cfg,
                shift=args.val_shift, seed=args.seed,
            )
            if wandb_run is not None:
                import wandb
                wandb.log({f"val/{k}": wandb.Image(str(v)) for k, v in grids.items()}, step=0)
        if world_size > 1:
            dist.barrier()

    hf_token = args.hf_token or os.environ.get("HF_TOKEN") or None
    if args.dataset_dir:
        dataset = LocalImageFolderDataset(
            dataset_dir=args.dataset_dir,
            buckets=buckets,
            tag_dropout=args.tag_dropout,
            cfg_drop_prob=args.cfg_drop_prob,
            short_prompt_prob=args.short_prompt_prob,
            min_src_side=args.min_src_side,
            max_src_ar=args.max_src_ar,
            seed=args.seed,
        )
        if is_main:
            print(f"[dataset] LocalImageFolderDataset: {len(dataset.files):,} images under {args.dataset_dir}", flush=True)
    else:
        if is_main:
            shards = list_danbooru_shards(args.danbooru_repo, hf_token=hf_token)
            print(f"[danbooru] Found {len(shards)} shards in {args.danbooru_repo}", flush=True)
        else:
            shards = None
        if world_size > 1:
            obj = [shards]
            dist.broadcast_object_list(obj, src=0)
            shards = obj[0]

        if is_main and args.nl_index_dir:
            nl_p = Path(args.nl_index_dir)
            if (nl_p / "ids.npy").is_file() and (nl_p / "captions.bin").is_file():
                _tmp_nl = CompactDanbooruIndex(nl_p)
                print(
                    f"[nl-captions] Loaded mmap NL index {nl_p} ({len(_tmp_nl):,} posts) | "
                    f"mix: hybrid={args.nl_hybrid_prob:.2f}, pure_nl={args.nl_pure_prob:.2f} (long={args.nl_long_prob:.2f}), "
                    f"fad_tags={max(0.0, 1.0 - args.nl_hybrid_prob - args.nl_pure_prob):.2f} (short_p={args.short_prompt_prob:.2f})",
                    flush=True,
                )
                _tmp_nl.close()
            else:
                print(f"[nl-captions] WARNING: --nl_index_dir {nl_p} missing ids.npy/captions.bin; falling back to FAD tags only!", flush=True)

        dataset = AspectRatioDanbooruDataset(
            danbooru_repo=args.danbooru_repo,
            index_dir=args.danbooru_index_dir,
            buckets=buckets,
            tag_dropout=args.tag_dropout,
            cfg_drop_prob=args.cfg_drop_prob,
            short_prompt_prob=args.short_prompt_prob,
            min_src_side=args.min_src_side,
            max_src_ar=args.max_src_ar,
            hf_token=hf_token,
            seed=args.seed,
            fad_stats_path=args.fad_stats_path,
            nl_index_dir=args.nl_index_dir,
            nl_hybrid_prob=args.nl_hybrid_prob,
            nl_pure_prob=args.nl_pure_prob,
            nl_long_prob=args.nl_long_prob,
            shards=shards,
        )
    loader = DataLoader(
        dataset,
        batch_size=None,
        num_workers=args.num_workers,
        prefetch_factor=48 if args.num_workers > 0 else None,
        persistent_workers=args.num_workers > 0,
    )
    batcher = BucketBatcher(loader, batch_size=args.vae_batch_size, buckets=buckets)

    # Fixed held-out validation cache for literal-sigma (e.g. 0.25/0.50/0.75) flow MSE tracking
    val_loss_sigmas = parse_val_sigmas(args.val_loss_sigmas)
    fixed_val_cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    if is_main and args.benchmark_steps <= 0 and args.val_loss_samples > 0 and val_loss_sigmas:
        fixed_val_cache = build_fixed_val_cache(
            val_dir=args.val_dir,
            batcher=None if args.val_dir else batcher,
            buckets=buckets,
            vae_helper=vae_helper,
            te_helper=te_helper,
            num_samples=args.val_loss_samples,
            seed=args.seed,
        )
        print(
            f"[val_loss] Cached {len(fixed_val_cache)} fixed held-out samples "
            f"(source={'val_dir' if args.val_dir else 'held-out stream head'}) for sigmas={val_loss_sigmas}",
            flush=True,
        )
    if world_size > 1 and args.benchmark_steps <= 0 and args.val_loss_samples > 0 and val_loss_sigmas:
        dist.barrier()

    n_total_grps = args.grad_accum * args.pack_groups
    prefetcher = (
        AsyncStepPrefetcher(
            batcher, n_total_grps, te_helper=te_helper, queue_size=2,
            pack_groups=args.pack_groups, balance_tokens=args.balance_tokens,
        )
        if args.async_overlap
        else None
    )
    enc_stream = torch.cuda.Stream(device=device) if args.async_overlap else None
    main_stream = torch.cuda.current_stream(device)

    def _launch_encode_step(raw_grps_in, all_caps_in, tok_pack_in):
        if enc_stream is None:
            with torch.no_grad():
                ctx_r = te_helper.encode_from_packed_cpu(all_caps_in, tok_pack_in) if tok_pack_in is not None else te_helper.encode_flat_unpadded(all_caps_in)
                lats = [vae_helper.encode_u8(imgs_u8) for imgs_u8, _, _, _ in raw_grps_in]
            return raw_grps_in, ctx_r, lats, None
        with torch.cuda.stream(enc_stream), torch.no_grad():
            ctx_r = te_helper.encode_from_packed_cpu(all_caps_in, tok_pack_in) if tok_pack_in is not None else te_helper.encode_flat_unpadded(all_caps_in)
            lats = [vae_helper.encode_u8(imgs_u8) for imgs_u8, _, _, _ in raw_grps_in]
            ev = torch.cuda.Event()
            ev.record(enc_stream)
        return raw_grps_in, ctx_r, lats, ev

    per_gpu_micro = args.vae_batch_size * args.pack_groups
    global_bs = per_gpu_micro * args.grad_accum * world_size
    if is_main:
        vram_static = torch.cuda.memory_allocated(device) / (1024 ** 3)
        print(
            f"[train] Starting from step {start_step} -> {args.steps} | "
            f"per_gpu_pack={per_gpu_micro} ({args.pack_groups}x{args.vae_batch_size}) x accum={args.grad_accum} x world={world_size} = global_bs={global_bs} | "
            f"lr={args.lr:.2e} warmup={args.warmup_steps} | overlap={args.async_overlap} sync_last={args.zero2_sync_last} | static_vram={vram_static:.1f} GB",
            flush=True,
        )

    last_val_t = time.time()
    last_save_t = time.time()
    t_log0 = time.perf_counter()
    log_loss_sum = 0.0
    log_gn_sum = 0.0
    log_t_data = 0.0
    log_t_enc = 0.0
    log_t_dit = 0.0
    log_t_opt = 0.0
    log_dit_tflops = 0.0
    log_steps = 0
    step = start_step
    target_end_step = (start_step + args.benchmark_steps) if args.benchmark_steps > 0 else args.steps

    # Kick off initial prefetch + encode for first step
    next_encoded = None
    if step < target_end_step:
        td0 = time.perf_counter()
        if prefetcher is not None:
            r_g, a_c, t_p = prefetcher.next_step()
        else:
            r_g = [next(batcher) for _ in range(n_total_grps)]
            a_c = [c for grp in r_g for c in grp[1]]
            t_p = te_helper.prepare_packed_cpu(a_c) if te_helper.use_packed else None
        log_t_data += time.perf_counter() - td0
        next_encoded = _launch_encode_step(r_g, a_c, t_p)

    while step < target_end_step:
        lr_now = compute_lr(optimizer.opt_step, args.lr, args.warmup_steps, args.steps, args.lr_schedule, args.min_lr_ratio)
        optimizer.set_lr(lr_now)
        optimizer.zero_grad()

        # 1. Wait on current step's encoded latents & text hidden states (already overlapping w/ previous opt step!)
        te0 = time.perf_counter()
        raw_grps, all_ctx_rows, latents_by_grp, enc_ev = next_encoded
        next_encoded = None
        if enc_ev is not None:
            main_stream.wait_event(enc_ev)
            for t_lat in latents_by_grp:
                t_lat.record_stream(main_stream)
            for t_ctx in all_ctx_rows:
                t_ctx.record_stream(main_stream)
        for imgs_u8, _, _, wh in raw_grps:
            bucket_counts[f"{wh[0]}x{wh[1]}"] += imgs_u8.shape[0]
        log_t_enc += time.perf_counter() - te0

        # 2. Mixed-AR Sequence-Packed DiT forward + backward across grad_accum steps
        step_loss_t = torch.zeros(1, device=device, dtype=torch.float32)
        step_valid = True
        last_ars = ",".join(sorted({f"{raw_grps[i][3][0]}x{raw_grps[i][3][1]}" for i in range(n_total_grps)})[:3])

        tdit0 = time.perf_counter()
        for acc in range(args.grad_accum):
            g0 = acc * args.pack_groups
            g1 = g0 + args.pack_groups
            x0_list = [latents_by_grp[gi] for gi in range(g0, g1)]
            ctx_rows = all_ctx_rows[g0 * args.vae_batch_size : g1 * args.vae_batch_size]
            B = len(ctx_rows)

            with torch.no_grad():
                if args.noise_mode == "moss_stage3" and moss_noise_pmf is not None:
                    if args.moss_res_shift:
                        sig_parts = []
                        for x0 in x0_list:
                            bk, _, H_l, W_l = x0.shape
                            toks = H_l * W_l
                            pmf_k = moss_res_pmf_cache.get(toks)
                            if pmf_k is None:
                                mu_k = effective_moss_mu(args.moss_mu, H_l, W_l, res_shift=True)
                                pmf_k, _ = build_moss_stage3_noise_pmf(
                                    T=1000, mu=mu_k, s=args.moss_s, cutoff=args.moss_cutoff,
                                    uniform_weight=args.moss_uniform, device=device,
                                )
                                moss_res_pmf_cache[toks] = pmf_k
                            sig_parts.append(moss_noise_sigmas[torch.multinomial(pmf_k, bk, replacement=True)])
                        sigma = torch.cat(sig_parts, dim=0)
                    else:
                        idx_t = torch.multinomial(moss_noise_pmf, B, replacement=True)
                        sigma = moss_noise_sigmas[idx_t]
                    timesteps = sigma * 1000.0
                else:
                    u = torch.randn((B,), device=device, dtype=torch.float32) * args.ln_std + args.ln_mean
                    sigma = torch.sigmoid(u)
                    if args.train_shift != 1.0:
                        s = float(args.train_shift)
                        sigma = (s * sigma) / (1.0 + (s - 1.0) * sigma)
                    sigma = sigma.clamp(1e-4, 1.0 - 1e-4)
                    timesteps = sigma * 1000.0

                zt_list: list[torch.Tensor] = []
                vt_parts: list[torch.Tensor] = []
                b_off = 0
                for x0 in x0_list:
                    bk = x0.shape[0]
                    s_v = sigma[b_off : b_off + bk].view(bk, 1, 1, 1)
                    eps = torch.randn_like(x0)
                    zt_list.append((1.0 - s_v) * x0 + s_v * eps)
                    vt_parts.append((eps - x0).flatten(2).transpose(1, 2).reshape(-1, 128))
                    b_off += bk
                v_target_packed = torch.cat(vt_parts, dim=0)

            optimizer.begin_microbatch(is_first=(acc == 0), is_last=(acc == args.grad_accum - 1))
            use_no_sync = (world_size > 1 and args.zero_stage == 1 and acc < args.grad_accum - 1)
            sync_ctx = ddp_model.no_sync() if use_no_sync else torch.enable_grad()
            with sync_ctx:
                v_pred_packed = ddp_model(zt_list, timesteps, ctx_rows)
                loss = F.mse_loss(v_pred_packed.float(), v_target_packed)
                (loss / float(args.grad_accum)).backward()
                step_loss_t += loss.detach() / float(args.grad_accum)
            optimizer.finish_microbatch()
            # Exact per-GPU DiT FLOPs (42 blocks linear + attn + video/text embedders) for live FP8 MFU telemetry
            with torch.no_grad():
                mb_lin_t = 0.0
                mb_att_t = 0.0
                b_c = 0
                for x0 in x0_list:
                    bk, _, hk, wk = x0.shape
                    n_img = hk * wk
                    for j in range(bk):
                        L_s = n_img + int(ctx_rows[b_c].shape[0])
                        mb_lin_t += L_s
                        mb_att_t += float(L_s * L_s)
                        b_c += 1
                # 42 blocks * (679.48e6 linear/tok + 12*3072*L^2 attn) -> TFLOPs
                log_dit_tflops += 42.0 * (mb_lin_t * 679.477248e-6 + mb_att_t * 36864.0e-12)
        log_t_dit += time.perf_counter() - tdit0

        # Free current step's latents/ctx BEFORE launching next step's overlapped encoding!
        del raw_grps, all_ctx_rows, latents_by_grp

        # 3. OVERLAP: Immediately start step t+1 frozen Qwen3.5 + FLUX.2 VAE on `enc_stream`
        #    while step t runs Muon-AdamW + AllGather + in-place FP8 weight refresh on `main_stream`!
        if step + 1 < target_end_step:
            td0 = time.perf_counter()
            if prefetcher is not None:
                r_g, a_c, t_p = prefetcher.next_step()
            else:
                r_g = [next(batcher) for _ in range(n_total_grps)]
                a_c = [c for grp in r_g for c in grp[1]]
                t_p = te_helper.prepare_packed_cpu(a_c) if te_helper.use_packed else None
            log_t_data += time.perf_counter() - td0
            next_encoded = _launch_encode_step(r_g, a_c, t_p)

        topt0 = time.perf_counter()
        step_loss = float(step_loss_t.item())
        if not math.isfinite(step_loss):
            step_valid = False
            if is_main:
                print(f"[warn step {step}] Non-finite step_loss ({step_loss}) | ars={last_ars}", flush=True)

        if world_size > 1:
            valid_t = torch.tensor(1 if step_valid else 0, device=device, dtype=torch.int32)
            dist.all_reduce(valid_t, op=dist.ReduceOp.MIN)
            step_valid = bool(valid_t.item() == 1)

        if step_valid:
            gn = optimizer.step(args.max_grad_norm)
            if math.isfinite(gn):
                wrapper.refresh_fp8_weights()
            else:
                if is_main:
                    print(f"[warn step {step}] Non-finite grad_norm ({gn}); skipped step.", flush=True)
                gn = 0.0
        else:
            gn = 0.0
        log_t_opt += time.perf_counter() - topt0

        step += 1
        seen_images += global_bs
        log_loss_sum += step_loss
        log_gn_sum += gn
        log_steps += 1

        if is_main and (step % args.log_every == 0 or args.benchmark_steps > 0 or step == start_step + 1):
            dt = max(1e-6, time.perf_counter() - t_log0)
            avg_loss = log_loss_sum / max(1, log_steps)
            avg_gn = log_gn_sum / max(1, log_steps)
            st_s = log_steps / dt
            img_s = st_s * global_bs
            vram_peak = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            vram_cur = torch.cuda.memory_allocated(device) / (1024 ** 3)
            dit_tfs = log_dit_tflops / dt
            dit_only_tfs = log_dit_tflops / max(1e-6, log_t_dit)
            # Frozen Qwen3.5-9B + FLUX.2 VAE + text/video embedders add ~3.4 TF/img at 512px
            all_tfs = dit_tfs + (img_s / max(1, world_size)) * 3.4
            mfu_e2e_fp8 = 100.0 * dit_tfs / 2614.9
            mfu_all_fp8 = 100.0 * all_tfs / 2614.9
            mfu_dit_fp8 = 100.0 * dit_only_tfs / 2614.9
            print(
                f"step {step:7d} | loss={avg_loss:.4f} | gn={avg_gn:.3f} | lr={lr_now:.2e} | "
                f"{st_s:.2f} st/s ({img_s:.1f} img/s) | mfu={mfu_e2e_fp8:.1f}% (all={mfu_all_fp8:.1f}%, dit={mfu_dit_fp8:.1f}%, {dit_tfs:.0f} TF/s) | "
                f"t(d/e/m/o)={log_t_data/log_steps:.2f}/{log_t_enc/log_steps:.2f}/{log_t_dit/log_steps:.2f}/{log_t_opt/log_steps:.2f}s | "
                f"seen={seen_images:,} | ars={last_ars} | vram={vram_cur:.1f}/{vram_peak:.1f}GB",
                flush=True,
            )
            if wandb_run is not None:
                import wandb
                wandb.log(
                    {
                        "train/loss": avg_loss,
                        "train/grad_norm": avg_gn,
                        "train/lr": lr_now,
                        "train/steps_per_sec": st_s,
                        "train/images_per_sec": img_s,
                        "train/mfu_fp8_pct": mfu_e2e_fp8,
                        "train/mfu_dit_fp8_pct": mfu_dit_fp8,
                        "train/dit_tflops_per_gpu": dit_tfs,
                        "train/seen_images": seen_images,
                        "train/vram_peak_gb": vram_peak,
                    },
                    step=step,
                )
            t_log0 = time.perf_counter()
            log_loss_sum = 0.0
            log_gn_sum = 0.0
            log_t_data = 0.0
            log_t_enc = 0.0
            log_t_dit = 0.0
            log_t_opt = 0.0
            log_dit_tflops = 0.0
            log_steps = 0

        if args.benchmark_steps > 0:
            continue

        now = time.time()
        do_val = 1 if (is_main and args.val_every_mins > 0 and (now - last_val_t) >= args.val_every_mins * 60.0) else 0
        do_save = 1 if (is_main and args.save_every_mins > 0 and (now - last_save_t) >= args.save_every_mins * 60.0) else 0
        if world_size > 1:
            flags = torch.tensor([do_val, do_save], device=device, dtype=torch.int32)
            dist.broadcast(flags, src=0)
            do_val, do_save = int(flags[0].item()), int(flags[1].item())

        if do_val and next_encoded is not None and next_encoded[3] is not None:
            # Ensure overlapped frozen encoder finishes before validation touches te_helper/vae_helper!
            next_encoded[3].synchronize()

        if do_val:
            use_ema_val = (optimizer.my_ema is not None and args.val_use_ema)
            if use_ema_val:
                optimizer.load_ema_to_model()
            if is_main:
                grids = run_multi_ar_validation(
                    wrapper, pmi.MOSSImageScheduler, te_helper, vae_helper, device,
                    out_dir=out_dir, step=step, num_steps=args.val_steps, guidance_scale=args.val_cfg,
                    shift=args.val_shift, seed=args.seed,
                )
                val_loss_metrics = run_fixed_sigma_val_loss(
                    wrapper, fixed_val_cache, val_loss_sigmas, device, step=step
                )
                top_buckets = ", ".join(f"{k}:{v}" for k, v in bucket_counts.most_common(6))
                print(f"[buckets step {step}] Top AR counts (rank0): {top_buckets}", flush=True)
                if wandb_run is not None:
                    import wandb
                    wb_payload = {f"val/{k}": wandb.Image(str(v)) for k, v in grids.items()}
                    wb_payload.update(val_loss_metrics)
                    wandb.log(wb_payload, step=step)
                last_val_t = time.time()
            if world_size > 1:
                dist.barrier()
            if use_ema_val and not (do_save and args.save_ema_weights):
                optimizer.load_master_to_model()
                wrapper.refresh_fp8_weights()

        if do_save:
            use_ema_save = (optimizer.my_ema is not None and args.save_ema_weights)
            already_ema = (do_val and optimizer.my_ema is not None and args.val_use_ema)
            if use_ema_save and not already_ema:
                optimizer.load_ema_to_model()
            if is_main:
                save_checkpoint(
                    out_dir, wrapper, optimizer, step, seen_images, bucket_counts, args,
                    keep_last_n=args.keep_last_n, save_optim=args.save_optim,
                )
                last_save_t = time.time()
            elif args.save_optim:
                opt_tmp = out_dir / f"latest_optim_r{rank}.pt.tmp"
                torch.save({"step": int(step), "optimizer": optimizer.state_dict()}, opt_tmp)
                os.replace(opt_tmp, out_dir / f"latest_optim_r{rank}.pt")
            if world_size > 1:
                dist.barrier()
            if use_ema_save or already_ema:
                optimizer.load_master_to_model()
                wrapper.refresh_fp8_weights()

    if args.benchmark_steps > 0:
        if is_main:
            print(
                f"[benchmark] Completed {args.benchmark_steps} steps cleanly! Peak VRAM={torch.cuda.max_memory_allocated(device)/(1024**3):.1f} GB",
                flush=True,
            )
    else:
        if optimizer.my_ema is not None and args.save_ema_weights:
            optimizer.load_ema_to_model()
        if is_main:
            save_checkpoint(
                out_dir, wrapper, optimizer, step, seen_images, bucket_counts, args,
                keep_last_n=args.keep_last_n, save_optim=args.save_optim,
            )
            if wandb_run is not None:
                wandb_run.finish()
        elif args.save_optim:
            opt_tmp = out_dir / f"latest_optim_r{rank}.pt.tmp"
            torch.save({"step": int(step), "optimizer": optimizer.state_dict()}, opt_tmp)
            os.replace(opt_tmp, out_dir / f"latest_optim_r{rank}.pt")
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
