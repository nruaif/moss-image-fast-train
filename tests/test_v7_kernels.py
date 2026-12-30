"""CPU unit tests + GPU parity/speed benchmark for V7 MOSS kernels & training features."""
import math
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def test_cpu_features():
    from train_moss_image import effective_moss_mu, build_moss_stage3_noise_pmf, parse_val_sigmas

    assert effective_moss_mu(-1.09, 64, 64, res_shift=False) == -1.09
    assert effective_moss_mu(-1.09, 64, 64, res_shift=True) == -1.09
    mu_512 = effective_moss_mu(-1.09, 32, 32, res_shift=True)
    expected_512 = round(-1.09 - 0.5 * math.log(1024.0 / 4096.0), 8)
    assert abs(mu_512 - expected_512) < 1e-8

    pmf_1024, sig = build_moss_stage3_noise_pmf(mu=-1.09, s=0.95, cutoff=0.95, uniform_weight=0.01)
    pmf_512, _ = build_moss_stage3_noise_pmf(mu=mu_512, s=0.95, cutoff=0.95, uniform_weight=0.01)
    e1024, e512 = float((pmf_1024 * sig).sum()), float((pmf_512 * sig).sum())
    assert abs(float(pmf_1024.sum()) - 1.0) < 1e-5 and abs(float(pmf_512.sum()) - 1.0) < 1e-5
    assert e512 < e1024

    assert parse_val_sigmas("0.25, 0.50, 0.75") == [0.25, 0.5, 0.75]
    assert parse_val_sigmas("") == []
    print(f"[CPU OK] effective_moss_mu(512px)={mu_512:.4f} (E[s]={e512:.4f} vs 1024px E[s]={e1024:.4f}), parse_val_sigmas OK")


def test_gpu_v7_block_parity_and_speed():
    if not torch.cuda.is_available():
        print("[SKIP] No GPU available for V7 kernel test.")
        return
    import triton
    from moss_train.moss_triton_kernels import (
        TritonMOSSBlockFP8Fn,
        allocate_fp8_weight_pair,
        HBLT_SWIZ_AVAILABLE,
        _res_gate_rmsnorm_adaln_rowfp8_fwd_kernel,
        _rmsnorm_adaln_bwd_v3,
        _res_add_gate_bwd_rowfp8_v4,
        _res_gate_rmsnorm_adaln_bwd_rowfp8_v5,
        FP8_DT,
        FP8_MAX,
    )

    torch.manual_seed(42)
    dev = torch.device("cuda:0")
    B, D, FFN, heads = 28, 3072, 8192, 24
    HD = D // heads
    lens = [1132] * B
    tot = sum(lens)
    M_pad = ((tot + 127) // 128) * 128
    max_l = max(lens)
    cu = torch.tensor([0] + [sum(lens[: i + 1]) for i in range(B)], device=dev, dtype=torch.int32)
    offsets = cu.clone()
    sid = torch.cat(
        [torch.full((L,), i, device=dev, dtype=torch.int32) for i, L in enumerate(lens)]
        + [torch.zeros(M_pad - tot, device=dev, dtype=torch.int32)]
    )
    BLOCK_D = triton.next_power_of_2(D)

    def cos(a, b):
        return float(torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item())

    x = torch.randn(M_pad, D, device=dev, dtype=torch.bfloat16)
    o = torch.randn(M_pad, D, device=dev, dtype=torch.bfloat16)
    x[tot:] = 0
    o[tot:] = 0
    nw = torch.ones(D, device=dev, dtype=torch.bfloat16) + 0.1 * torch.randn(D, device=dev, dtype=torch.bfloat16)
    sc = torch.randn(B, D, device=dev, dtype=torch.bfloat16) * 0.1
    sh = torch.randn(B, D, device=dev, dtype=torch.bfloat16) * 0.1
    ga = torch.randn(B, D, device=dev, dtype=torch.bfloat16) * 0.1

    xm = torch.empty_like(x)
    y8 = torch.empty((M_pad, D), device=dev, dtype=FP8_DT)
    sy = torch.empty((M_pad, 1), device=dev)
    rstd = torch.empty((M_pad,), device=dev)
    _res_gate_rmsnorm_adaln_rowfp8_fwd_kernel[(M_pad,)](x, o, ga, nw, sc, sh, sid, xm, y8, sy, rstd, tot, M_pad, D, BLOCK_D, FP8_MAX, num_warps=8)

    dy2 = torch.randn(M_pad, D, device=dev, dtype=torch.bfloat16)
    dyc = torch.randn(M_pad, D, device=dev, dtype=torch.bfloat16)
    dy2[tot:] = 0
    dyc[tot:] = 0
    dx_ffn_ref, dnw_ref, dsc_ref, dsh_ref = _rmsnorm_adaln_bwd_v3(xm, nw, sc, offsets, rstd, dy2, tot, M_pad)
    dxt_ref, do8_ref, sdo_ref, dga_ref = _res_add_gate_bwd_rowfp8_v4(dyc, o, ga, offsets, tot, M_pad, add_dy=dx_ffn_ref)

    dxt_v5, do8_v5, sdo_v5, dnw_v5, dsc_v5, dsh_v5, dga_v5 = _res_gate_rmsnorm_adaln_bwd_rowfp8_v5(
        xm, o, nw, sc, ga, offsets, rstd, dy2, dyc, tot, M_pad
    )
    print(
        f"[BWD FUSION PARITY] dx_tot={cos(dxt_ref, dxt_v5):.7f} "
        f"do={cos(do8_ref.float()*sdo_ref, do8_v5.float()*sdo_v5):.7f} "
        f"dnw={cos(dnw_ref, dnw_v5):.7f} dsc={cos(dsc_ref, dsc_v5):.7f} "
        f"dsh={cos(dsh_ref, dsh_v5):.7f} dga={cos(dga_ref, dga_v5):.7f}"
    )
    assert cos(dxt_ref, dxt_v5) > 0.99999
    assert cos(do8_ref.float() * sdo_ref, do8_v5.float() * sdo_v5) > 0.9999
    assert cos(dnw_ref, dnw_v5) > 0.99999 and cos(dga_ref, dga_v5) > 0.99999

    def bench(fn, warmup=5, iters=20):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / iters

    t_bwd_old = bench(lambda: _res_add_gate_bwd_rowfp8_v4(dyc, o, ga, offsets, tot, M_pad, add_dy=_rmsnorm_adaln_bwd_v3(xm, nw, sc, offsets, rstd, dy2, tot, M_pad)[0]))
    t_bwd_new = bench(lambda: _res_gate_rmsnorm_adaln_bwd_rowfp8_v5(xm, o, nw, sc, ga, offsets, rstd, dy2, dyc, tot, M_pad))
    print(f"[MICROBENCH] bwd norm2+gate1 : {t_bwd_old:.3f} -> {t_bwd_new:.3f} ms ({t_bwd_old - t_bwd_new:+.3f} ms)")

    rope = torch.randn(tot, HD, device=dev, dtype=torch.bfloat16)
    wqkv = (torch.randn(3 * D, D, device=dev, dtype=torch.bfloat16) / math.sqrt(D)).requires_grad_(True)
    wo = (torch.randn(D, D, device=dev, dtype=torch.bfloat16) / math.sqrt(D)).requires_grad_(True)
    wup = (torch.randn(2 * FFN, D, device=dev, dtype=torch.bfloat16) / math.sqrt(D)).requires_grad_(True)
    wdn = (torch.randn(D, FFN, device=dev, dtype=torch.bfloat16) / math.sqrt(FFN)).requires_grad_(True)
    swiz = HBLT_SWIZ_AVAILABLE
    cqkv, co, cup, cdn = [allocate_fp8_weight_pair(w.data, swizzle=swiz) for w in (wqkv, wo, wup, wdn)]
    x_in = x.clone().requires_grad_(True)
    qw = torch.ones(HD, device=dev, dtype=torch.bfloat16)
    kw = torch.ones(HD, device=dev, dtype=torch.bfloat16)

    def run_blk():
        x_in.grad = wqkv.grad = wo.grad = wup.grad = wdn.grad = None
        y = TritonMOSSBlockFP8Fn.apply(
            x_in, rope, sh, sc, ga, sh, sc, ga, sid, offsets, cu, tot, M_pad, max_l, heads,
            nw, qw, kw, nw, wqkv, *cqkv, wo, *co, wup, *cup, wdn, *cdn, swiz,
        )
        y.backward(dyc)

    t_blk = bench(run_blk, warmup=3, iters=15)
    flops_tot = 6.0 * M_pad * (3 * D * D + D * D + 2 * FFN * D + D * FFN) + B * 12.0 * (1132 ** 2) * D
    print(f"[FULL V7 BLOCK swiz={swiz}] {t_blk:.3f} ms/blk ({flops_tot/(t_blk*1e9):.1f} TF/s = {flops_tot/(t_blk*1e9)/2614.9*100:.2f}% FP8 MFU)")


if __name__ == "__main__":
    test_cpu_features()
    test_gpu_v7_block_parity_and_speed()
