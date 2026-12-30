// Tuned AMD MI325X (GFX942) hipBLASLt FP8 GEMM Dispatcher with COL16_4R16 Preshuffled Weights
//
// In PyTorch row-major convention: D[M_py, N_py] = A[M_py, K] @ B[N_py, K]^T
// In hipBLASLt col-major convention:
//   A_lt = B[N_py, K]  (rows=K, cols=N_py, transA=T, optionally HIPBLASLT_ORDER_COL16_4R16)
//   B_lt = A[M_py, K]  (rows=K, cols=M_py, transB=N)
//   D_lt = D[M_py, N_py] (rows=N_py, cols=M_py)
//
// Auto-tunes top-64 hipBLASLt heuristic solutions ONCE per (role, coarse_bucket) and caches
// winning solutionIndex both in RAM and on disk (~/.cache/hblt_swiz_fp8_gfx942.txt).

#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#include <mutex>
#include <unistd.h>

namespace {

inline int coarse_bucket(int x) {
    if (x <= 2048) return 0;
    if (x <= 8192) return 1;
    if (x <= 20480) return 2;
    return 3;
}

struct RoleKey {
    int fixed0;
    int fixed1;
    int bucket;
    int rowcol;
    int swiz_b;
    bool operator==(const RoleKey& o) const {
        return fixed0 == o.fixed0 && fixed1 == o.fixed1 && bucket == o.bucket &&
               rowcol == o.rowcol && swiz_b == o.swiz_b;
    }
};

struct RoleKeyHash {
    size_t operator()(const RoleKey& k) const {
        size_t h = (size_t)k.fixed0 * 1315423911ULL;
        h ^= (size_t)k.fixed1 * 2654435761ULL + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= (size_t)((k.bucket << 4) | (k.rowcol << 2) | k.swiz_b) * 0x517cc1b727220a95ULL;
        return h;
    }
};

struct ExactKey {
    int M_py;
    int N_py;
    int K;
    int rowcol;
    int swiz_b;
    bool operator==(const ExactKey& o) const {
        return M_py == o.M_py && N_py == o.N_py && K == o.K &&
               rowcol == o.rowcol && swiz_b == o.swiz_b;
    }
};

struct ExactKeyHash {
    size_t operator()(const ExactKey& k) const {
        size_t h = (size_t)k.M_py * 1315423911ULL;
        h ^= (size_t)k.N_py * 2654435761ULL + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= (size_t)k.K * 0x517cc1b727220a95ULL + (h << 6) + (h >> 2);
        h ^= (size_t)((k.rowcol << 2) | k.swiz_b);
        return h;
    }
};

struct CachedPlan {
    hipblasLtMatrixLayout_t layA = nullptr;
    hipblasLtMatrixLayout_t layB = nullptr;
    hipblasLtMatrixLayout_t layD = nullptr;
    hipblasLtMatmulAlgo_t algo{};
    size_t ws_required = 0;
    int solution_index = -1;
    bool valid = false;
};

struct DeviceState {
    int device_id = -1;
    hipblasLtHandle_t handle = nullptr;
    hipblasLtMatmulDesc_t desc_rowcol = nullptr;
    hipblasLtMatmulDesc_t desc_scalar = nullptr;
    std::unordered_map<RoleKey, int, RoleKeyHash> role_to_sol;
    std::unordered_map<ExactKey, CachedPlan, ExactKeyHash> exact_cache;
    std::string cache_path;
    bool disk_loaded = false;
    bool verbose = false;
};

std::mutex g_mtx;
std::unordered_map<int, DeviceState*> g_dev_states;

static void init_desc(hipblasLtMatmulDesc_t* desc, bool rowcol) {
    hipblasLtMatmulDescCreate(desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
    hipblasOperation_t opT = HIPBLAS_OP_T;
    hipblasOperation_t opN = HIPBLAS_OP_N;
    hipblasLtMatmulDescSetAttribute(*desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    hipblasLtMatmulDescSetAttribute(*desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    hipblasLtMatmulMatrixScale_t mode = rowcol
        ? HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F
        : HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
    hipblasLtMatmulDescSetAttribute(*desc, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode));
    hipblasLtMatmulDescSetAttribute(*desc, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode));
}

static void load_disk_cache(DeviceState* st) {
    if (st->disk_loaded) return;
    st->disk_loaded = true;
    const char* env_path = std::getenv("HBLT_SWIZ_CACHE");
    if (env_path && env_path[0] != '\0') {
        st->cache_path = env_path;
    } else {
        const char* home = std::getenv("HOME");
        st->cache_path = std::string(home ? home : "/tmp") + "/.cache/hblt_swiz_fp8_gfx942.txt";
    }
    const char* env_verb = std::getenv("HBLT_SWIZ_VERBOSE");
    st->verbose = (env_verb && env_verb[0] == '1');

    std::ifstream ifs(st->cache_path);
    if (!ifs.is_open()) return;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;
        RoleKey rk{};
        int sol = -1;
        if (std::sscanf(line.c_str(), "%d %d %d %d %d %d",
                        &rk.fixed0, &rk.fixed1, &rk.bucket, &rk.rowcol, &rk.swiz_b, &sol) == 6) {
            if (sol >= 0) st->role_to_sol[rk] = sol;
        }
    }
}

static void save_disk_cache(DeviceState* st) {
    if (st->cache_path.empty()) return;
    std::error_code ec;
    auto parent = std::filesystem::path(st->cache_path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);
    // Write to temp file + rename for multi-rank safety
    std::string tmp_path = st->cache_path + ".tmp." + std::to_string((int)getpid());
    std::ofstream ofs(tmp_path, std::ios::trunc);
    if (!ofs.is_open()) return;
    ofs << "# fixed0 fixed1 bucket rowcol swiz_b solution_index\n";
    for (const auto& kv : st->role_to_sol) {
        ofs << kv.first.fixed0 << " " << kv.first.fixed1 << " " << kv.first.bucket << " "
            << kv.first.rowcol << " " << kv.first.swiz_b << " " << kv.second << "\n";
    }
    ofs.close();
    std::rename(tmp_path.c_str(), st->cache_path.c_str());
}

static DeviceState* get_device_state() {
    int dev = 0;
    (void)hipGetDevice(&dev);
    auto it = g_dev_states.find(dev);
    if (it != g_dev_states.end()) return it->second;

    std::lock_guard<std::mutex> lk(g_mtx);
    it = g_dev_states.find(dev);
    if (it != g_dev_states.end()) return it->second;

    auto* st = new DeviceState();
    st->device_id = dev;
    hipblasLtCreate(&st->handle);
    init_desc(&st->desc_rowcol, true);
    init_desc(&st->desc_scalar, false);
    load_disk_cache(st);
    g_dev_states[dev] = st;
    return st;
}

static RoleKey make_role_key(int M_py, int N_py, int K, int rowcol, int swiz_b) {
    if (rowcol) {
        // fwd/dx: N_py and K are fixed weight dims; M_py varies with packed batch tokens
        return RoleKey{N_py, K, coarse_bucket(M_py), 1, swiz_b};
    } else {
        // dW: M_py and N_py are fixed weight dims; K (= M_pad) varies with packed batch tokens
        return RoleKey{M_py, N_py, coarse_bucket(K), 0, swiz_b};
    }
}

static CachedPlan build_plan(
    DeviceState* st,
    const ExactKey& ek,
    const void* b_ptr, const void* a_ptr,
    const void* sb_ptr, const void* sa_ptr,
    void* d_ptr, void* ws_ptr, size_t ws_size,
    hipStream_t stream
) {
    CachedPlan plan;
    int m = ek.N_py;
    int n = ek.M_py;
    int k = ek.K;

    hipblasLtMatrixLayoutCreate(&plan.layA, HIP_R_8F_E4M3_FNUZ, k, m, k);
    if (ek.swiz_b) {
        hipblasLtOrder_t ord = HIPBLASLT_ORDER_COL16_4R16;
        hipblasLtMatrixLayoutSetAttribute(plan.layA, HIPBLASLT_MATRIX_LAYOUT_ORDER, &ord, sizeof(ord));
    }
    hipblasLtMatrixLayoutCreate(&plan.layB, HIP_R_8F_E4M3_FNUZ, k, n, k);
    hipblasLtMatrixLayoutCreate(&plan.layD, HIP_R_16BF, m, n, m);

    hipblasLtMatmulDesc_t desc = ek.rowcol ? st->desc_rowcol : st->desc_scalar;
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sb_ptr, sizeof(sb_ptr));
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sa_ptr, sizeof(sa_ptr));

    RoleKey rk = make_role_key(ek.M_py, ek.N_py, ek.K, ek.rowcol, ek.swiz_b);

    // 1. Try cached solutionIndex first!
    auto rit = st->role_to_sol.find(rk);
    if (rit != st->role_to_sol.end()) {
        std::vector<int> idxs = {rit->second};
        std::vector<hipblasLtMatmulHeuristicResult_t> res;
        if (hipblaslt_ext::getAlgosFromIndex(st->handle, idxs, res) == HIPBLAS_STATUS_SUCCESS && !res.empty()) {
            float alpha = 1.0f, beta = 0.0f;
            size_t ws_req = 0;
            if (hipblaslt_ext::matmulIsAlgoSupported(
                    st->handle, desc, &alpha, plan.layA, plan.layB, &beta,
                    plan.layD, plan.layD, res[0].algo, ws_req) == HIPBLAS_STATUS_SUCCESS &&
                ws_req <= ws_size) {
                plan.algo = res[0].algo;
                plan.ws_required = ws_req;
                plan.solution_index = rit->second;
                plan.valid = true;
                return plan;
            }
        }
    }

    // 2. Otherwise query top-64 heuristic solutions and benchmark once!
    hipblasLtMatmulPreference_t pref;
    hipblasLtMatmulPreferenceCreate(&pref);
    hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_size, sizeof(ws_size));

    constexpr int kMaxAlgos = 64;
    std::vector<hipblasLtMatmulHeuristicResult_t> algos(kMaxAlgos);
    int returned = 0;
    hipblasStatus_t st_h = hipblasLtMatmulAlgoGetHeuristic(
        st->handle, desc, plan.layA, plan.layB, plan.layD, plan.layD,
        pref, kMaxAlgos, algos.data(), &returned
    );
    hipblasLtMatmulPreferenceDestroy(pref);

    if (st_h != HIPBLAS_STATUS_SUCCESS || returned <= 0) {
        fprintf(stderr, "[hblt_swiz_fp8] ERROR: no algo for M=%d N=%d K=%d rowcol=%d swiz=%d (st=%d ret=%d)\n",
                ek.M_py, ek.N_py, ek.K, ek.rowcol, ek.swiz_b, (int)st_h, returned);
        return plan;
    }

    const char* no_tune = std::getenv("HBLT_SWIZ_NO_TUNE");
    int best_i = 0;
    double best_ms = 1e30;
    double def_ms = 1e30;

    if (returned > 1 && !(no_tune && no_tune[0] == '1')) {
        float alpha = 1.0f, beta = 0.0f;
        hipEvent_t ev0, ev1;
        (void)hipEventCreate(&ev0);
        (void)hipEventCreate(&ev1);
        (void)hipStreamSynchronize(stream);

        for (int i = 0; i < returned; ++i) {
            if (algos[i].state != HIPBLAS_STATUS_SUCCESS || algos[i].workspaceSize > ws_size) continue;
            // Warmup 2 iters
            hipblasStatus_t r0 = HIPBLAS_STATUS_SUCCESS;
            for (int w = 0; w < 2; ++w) {
                r0 = hipblasLtMatmul(
                    st->handle, desc, &alpha,
                    b_ptr, plan.layA, a_ptr, plan.layB,
                    &beta, d_ptr, plan.layD, d_ptr, plan.layD,
                    &algos[i].algo, ws_ptr, ws_size, stream
                );
                if (r0 != HIPBLAS_STATUS_SUCCESS) break;
            }
            if (r0 != HIPBLAS_STATUS_SUCCESS) continue;
            (void)hipStreamSynchronize(stream);

            (void)hipEventRecord(ev0, stream);
            constexpr int kIters = 6;
            for (int w = 0; w < kIters; ++w) {
                (void)hipblasLtMatmul(
                    st->handle, desc, &alpha,
                    b_ptr, plan.layA, a_ptr, plan.layB,
                    &beta, d_ptr, plan.layD, d_ptr, plan.layD,
                    &algos[i].algo, ws_ptr, ws_size, stream
                );
            }
            (void)hipEventRecord(ev1, stream);
            (void)hipEventSynchronize(ev1);
            float ms = 0.0f;
            (void)hipEventElapsedTime(&ms, ev0, ev1);
            double avg = ms / (double)kIters;
            if (i == 0) def_ms = avg;
            if (avg < best_ms) {
                best_ms = avg;
                best_i = i;
            }
        }
        (void)hipEventDestroy(ev0);
        (void)hipEventDestroy(ev1);
    }

    plan.algo = algos[best_i].algo;
    plan.ws_required = algos[best_i].workspaceSize;
    plan.solution_index = hipblaslt_ext::getIndexFromAlgo(plan.algo);
    plan.valid = true;

    if (plan.solution_index >= 0) {
        st->role_to_sol[rk] = plan.solution_index;
        save_disk_cache(st);
        if (st->verbose && def_ms < 1e20) {
            double flops = 2.0 * (double)ek.M_py * (double)ek.N_py * (double)ek.K;
            fprintf(stderr,
                    "[hblt_swiz_fp8] tuned (%d,%d,%d rc=%d sw=%d) -> sol=%d (idx %d/%d): %.3f -> %.3f ms (%.1f TF/s)\n",
                    ek.M_py, ek.N_py, ek.K, ek.rowcol, ek.swiz_b, plan.solution_index, best_i, returned,
                    def_ms, best_ms, flops / (best_ms * 1e9));
        }
    }
    return plan;
}

} // namespace

extern "C" {

// Computes D[M_py, N_py] (BF16) = A[M_py, K] (FP8) @ B[N_py, K]^T (FP8)
// where B is optionally preshuffled in HIPBLASLT_ORDER_COL16_4R16 (swiz_b=1).
// sa_ptr: [M_py] (if rowcol=1) or [1] (if rowcol=0)
// sb_ptr: [N_py] (if rowcol=1) or [1] (if rowcol=0)
int hblt_fp8_mm_bf16(
    const void* a_ptr,
    const void* b_ptr,
    const void* sa_ptr,
    const void* sb_ptr,
    void* d_ptr,
    int M_py,
    int N_py,
    int K,
    int rowcol,
    int swiz_b,
    void* ws_ptr,
    size_t ws_size,
    hipStream_t stream
) {
    DeviceState* st = get_device_state();
    ExactKey ek{M_py, N_py, K, rowcol, swiz_b};

    auto it = st->exact_cache.find(ek);
    if (it == st->exact_cache.end()) {
        CachedPlan plan = build_plan(st, ek, b_ptr, a_ptr, sb_ptr, sa_ptr, d_ptr, ws_ptr, ws_size, stream);
        if (!plan.valid) return -1;
        it = st->exact_cache.emplace(ek, plan).first;
    }

    const CachedPlan& plan = it->second;
    hipblasLtMatmulDesc_t desc = rowcol ? st->desc_rowcol : st->desc_scalar;
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sb_ptr, sizeof(sb_ptr));
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sa_ptr, sizeof(sa_ptr));

    float alpha = 1.0f;
    float beta = 0.0f;
    hipblasStatus_t rc = hipblasLtMatmul(
        st->handle, desc, &alpha,
        b_ptr, plan.layA,
        a_ptr, plan.layB,
        &beta,
        d_ptr, plan.layD,
        d_ptr, plan.layD,
        &plan.algo,
        ws_ptr, ws_size,
        stream
    );
    return (rc == HIPBLAS_STATUS_SUCCESS) ? 0 : (int)rc;
}

} // extern "C"
