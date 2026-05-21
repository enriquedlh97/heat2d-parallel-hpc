// CUDA Jacobi, shared-memory tiled. BLOCK x BLOCK threads cooperatively
// load a (BLOCK+2)^2 patch into shared memory then read neighbours from
// it. BLOCK is a compile-time macro (-DBLOCK=8/16/32). Wall time uses
// cudaEvent_t around the iteration loop only. The L4's 48 MiB L2 already
// absorbs the redundant reads, so this kernel comes within ~3% of naive
// at every measured size (see report section 3.3).

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#ifndef BLOCK
#error "must compile with -DBLOCK=N (e.g. -DBLOCK=8, -DBLOCK=16, -DBLOCK=32)"
#endif

namespace {

constexpr double TOP_BC = 100.0;

struct Args {
    int N = 0;
    int niter = 0;
    std::string output;
};

Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto need_val = [&](const char* name) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", name);
                std::exit(2);
            }
            return std::string(argv[++i]);
        };
        if (k == "--N")           a.N = std::stoi(need_val("--N"));
        else if (k == "--niter")  a.niter = std::stoi(need_val("--niter"));
        else if (k == "--output") a.output = need_val("--output");
        else {
            std::fprintf(stderr, "unknown arg: %s\n", k.c_str());
            std::exit(2);
        }
    }
    if (a.N <= 2 || a.niter < 0 || a.output.empty()) {
        std::fprintf(stderr,
                     "usage: heat_cuda_tiled --N <int> --niter <int> --output <path>\n");
        std::exit(2);
    }
    return a;
}

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        std::exit(4);
    }
}

void init_grid(double* u, int N) {
    std::memset(u, 0, sizeof(double) * static_cast<size_t>(N) * N);
    for (int j = 0; j < N; ++j) u[j] = TOP_BC;
}

// Cooperative single-pass halo load. Clamps keep edge-block halo reads
// inside [0, N), which lands on the boundary row/column (the BCs).
__global__ void jacobi_tiled(const double* __restrict__ u,
                             double* __restrict__ u_new, int N) {
    __shared__ double tile[BLOCK + 2][BLOCK + 2];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int gj = blockIdx.x * BLOCK + tx;
    int gi = blockIdx.y * BLOCK + ty;

    auto clamp = [](int v, int lo, int hi) {
        return v < lo ? lo : (v > hi ? hi : v);
    };
    int gi_c = clamp(gi, 0, N - 1);
    int gj_c = clamp(gj, 0, N - 1);
    tile[ty + 1][tx + 1] = u[gi_c * N + gj_c];

    if (tx == 0) {
        int gjL = clamp(gj - 1, 0, N - 1);
        tile[ty + 1][0] = u[gi_c * N + gjL];
    }
    if (tx == BLOCK - 1) {
        int gjR = clamp(gj + 1, 0, N - 1);
        tile[ty + 1][BLOCK + 1] = u[gi_c * N + gjR];
    }
    if (ty == 0) {
        int giU = clamp(gi - 1, 0, N - 1);
        tile[0][tx + 1] = u[giU * N + gj_c];
    }
    if (ty == BLOCK - 1) {
        int giD = clamp(gi + 1, 0, N - 1);
        tile[BLOCK + 1][tx + 1] = u[giD * N + gj_c];
    }

    __syncthreads();

    if (gi < 1 || gi > N - 2 || gj < 1 || gj > N - 2) return;
    double a = tile[ty][tx + 1];
    double b = tile[ty + 2][tx + 1];
    double c = tile[ty + 1][tx];
    double d = tile[ty + 1][tx + 2];
    // Left-associative (((a+b)+c)+d) matches NumPy's reduction order for
    // bit-exact correctness.
    u_new[gi * N + gj] = 0.25 * (((a + b) + c) + d);
}

void write_binary(const double* u, size_t n, const std::string& path) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "cannot open output: %s\n", path.c_str());
        std::exit(3);
    }
    f.write(reinterpret_cast<const char*>(u),
            static_cast<std::streamsize>(n * sizeof(double)));
}

double grid_sum(const double* u, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += u[i];
    return s;
}

double grid_max(const double* u, size_t n) {
    double m = (n == 0) ? 0.0 : u[0];
    for (size_t i = 0; i < n; ++i) if (u[i] > m) m = u[i];
    return m;
}

}  // namespace

int main(int argc, char** argv) {
    Args a = parse_args(argc, argv);

    const size_t total = static_cast<size_t>(a.N) * a.N;
    double *u = nullptr, *u_new = nullptr;
    check_cuda(cudaMallocManaged(&u, total * sizeof(double)),     "malloc u");
    check_cuda(cudaMallocManaged(&u_new, total * sizeof(double)), "malloc u_new");

    init_grid(u, a.N);
    init_grid(u_new, a.N);

    dim3 block(BLOCK, BLOCK);
    dim3 grid((a.N + BLOCK - 1) / BLOCK, (a.N + BLOCK - 1) / BLOCK);

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    cudaEventRecord(t0);
    for (int iter = 0; iter < a.niter; ++iter) {
        jacobi_tiled<<<grid, block>>>(u, u_new, a.N);
        std::swap(u, u_new);
    }
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);
    double wall = ms / 1000.0;
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);

    check_cuda(cudaDeviceSynchronize(), "after loop");

    write_binary(u, total, a.output);

    std::printf("TIMING,cuda,kernel=tiled,%d,%d,%.6f\n", a.N, a.niter, wall);
    std::printf("CHECKSUM,cuda,sum=%.6f,max=%.6f\n",
                grid_sum(u, total), grid_max(u, total));
    std::printf("WROTE,%s,%zu bytes\n", a.output.c_str(), total * sizeof(double));

    cudaFree(u);
    cudaFree(u_new);
    return 0;
}
