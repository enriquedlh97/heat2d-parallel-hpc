// CUDA Jacobi, naive kernel. One thread per interior cell, four
// neighbour reads from global memory. Wall time uses cudaEvent_t
// around the iteration loop only.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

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
                     "usage: heat_cuda_naive --N <int> --niter <int> --output <path>\n");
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

__global__ void jacobi_naive(const double* __restrict__ u,
                             double* __restrict__ u_new, int N) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < 1 || i > N - 2 || j < 1 || j > N - 2) return;
    int idx = i * N + j;
    double a = u[idx - N];
    double b = u[idx + N];
    double c = u[idx - 1];
    double d = u[idx + 1];
    // Left-associative (((a+b)+c)+d) matches NumPy's reduction order for
    // bit-exact correctness.
    u_new[idx] = 0.25 * (((a + b) + c) + d);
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
    init_grid(u_new, a.N);  // boundary rows must match so the top BC survives swap

    dim3 block(16, 16);
    dim3 grid((a.N + 15) / 16, (a.N + 15) / 16);

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    cudaEventRecord(t0);
    for (int iter = 0; iter < a.niter; ++iter) {
        jacobi_naive<<<grid, block>>>(u, u_new, a.N);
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

    std::printf("TIMING,cuda,kernel=naive,%d,%d,%.6f\n", a.N, a.niter, wall);
    std::printf("CHECKSUM,cuda,sum=%.6f,max=%.6f\n",
                grid_sum(u, total), grid_max(u, total));
    std::printf("WROTE,%s,%zu bytes\n", a.output.c_str(), total * sizeof(double));

    cudaFree(u);
    cudaFree(u_new);
    return 0;
}
