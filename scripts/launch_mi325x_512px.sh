#!/usr/bin/env bash
# Example: 2x AMD Instinct MI325X (256 GB) 512px Mixed-AR Packed Full Fine-Tuning on Streaming Danbooru2026
# Build the optional hipBLASLt COL16_4R16 library first: bash scripts/build_hblt_swiz.sh
set -euo pipefail

export MIOPEN_FIND_MODE=FAST
export TRITON_DEFAULT_FP_FUSION=1
export OMP_NUM_THREADS=4

MODEL_PATH="${MODEL_PATH:-OpenMOSS-Team/MOSS-Image-Base}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/moss_danbooru_512}"
DANBOORU_INDEX_DIR="${DANBOORU_INDEX_DIR:?Set DANBOORU_INDEX_DIR=/path/to/danbooru2026_index}"
NL_INDEX_DIR="${NL_INDEX_DIR:-}"
FAD_STATS_PATH="${FAD_STATS_PATH:-}"

torchrun --nproc_per_node=2 --master_port=29500 scripts/train_moss_image.py \
  --model_path "${MODEL_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --danbooru_repo nyanko-devs/danbooru2026 \
  --danbooru_index_dir "${DANBOORU_INDEX_DIR}" \
  ${NL_INDEX_DIR:+--nl_index_dir "${NL_INDEX_DIR}"} \
  ${FAD_STATS_PATH:+--fad_stats_path "${FAD_STATS_PATH}"} \
  --base_res 512 --bucket_step 64 --min_dim 320 --max_dim 768 --max_ar 2.0 \
  --min_src_side 320 --max_src_ar 3.0 \
  --vae_batch_size 14 --pack_groups 2 --grad_accum 9 --m_pad_align 128 --balance_tokens \
  --max_txt_len 256 --cfg_drop_prob 0.10 --tag_dropout 0.10 --short_prompt_prob 0.10 \
  --nl_hybrid_prob 0.50 --nl_pure_prob 0.35 --nl_long_prob 0.70 \
  --steps 100000 --num_workers 12 \
  --optimizer muon_adamw --zero_stage 2 --zero2_sync_last \
  --lr 5e-5 --muon_momentum 0.95 --muon_ns_steps 5 \
  --weight_decay 0.01 --qk_norm_decay_to_one 0.01 --beta1 0.9 --beta2 0.95 \
  --ema_decay 0.9999 --ema_warmup --val_use_ema --save_ema_weights \
  --noise_mode moss_stage3 --moss_mu -1.09 --moss_s 0.95 --moss_cutoff 0.95 --moss_uniform 0.01 \
  --warmup_steps 500 --lr_schedule constant --max_grad_norm 1.0 \
  --fp8 --v3_block --swiz_fp8 --packed_te --fp8_te --compile_vae --vae_dtype fp16 --async_overlap --ckpt_every 0 \
  --val_every_mins 30 --val_steps 28 --val_cfg 3.0 --val_shift 5.0 \
  --val_loss_sigmas 0.25,0.50,0.75 --val_loss_samples 16 \
  --save_every_mins 30 --keep_last_n 3 --save_optim --auto_resume \
  --qkv_format separated --log_every 10
