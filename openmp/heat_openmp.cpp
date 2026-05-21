// OpenMP Jacobi. Single `#pragma omp parallel for schedule(static)` on
// the outer loop. Threads come from OMP_NUM_THREADS.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <fstream>
#include <string>
#include <vector>

#include <omp.h>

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
        if (k == "--N")          a.N = std::stoi(need_val("--N"));
        else if (k == "--niter") a.niter = std::stoi(need_val("--niter"));
        else if (k == "--output") a.output = need_val("--output");
        else {
            std::fprintf(stderr, "unknown arg: %s\n", k.c_str());
            std::exit(2);
        }
    }
    if (a.N <= 2 || a.niter < 0 || a.output.empty()) {
        std::fprintf(stderr, "usage: heat_openmp --N <int> --niter <int> --output <path>\n");
        std::exit(2);
    }
    return a;
}

void init_grid(std::vector<double>& u, int N) {
    std::fill(u.begin(), u.end(), 0.0);
    for (int j = 0; j < N; ++j) u[j] = TOP_BC;
}

void jacobi_step(const std::vector<double>& u, std::vector<double>& u_new, int N) {
    #pragma omp parallel for schedule(static)
    for (int i = 1; i < N - 1; ++i) {
        const double* row_m = &u[(i - 1) * N];
        const double* row_0 = &u[i * N];
        const double* row_p = &u[(i + 1) * N];
        double*       out   = &u_new[i * N];
        for (int j = 1; j < N - 1; ++j) {
            out[j] = 0.25 * (row_m[j] + row_p[j] + row_0[j - 1] + row_0[j + 1]);
        }
    }
}

void write_binary(const std::vector<double>& u, const std::string& path) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "cannot open output: %s\n", path.c_str());
        std::exit(3);
    }
    f.write(reinterpret_cast<const char*>(u.data()),
            static_cast<std::streamsize>(u.size() * sizeof(double)));
}

double grid_sum(const std::vector<double>& u) {
    double s = 0.0;
    for (double v : u) s += v;
    return s;
}

double grid_max(const std::vector<double>& u) {
    double m = u.empty() ? 0.0 : u[0];
    for (double v : u) if (v > m) m = v;
    return m;
}

}  // namespace

int main(int argc, char** argv) {
    Args a = parse_args(argc, argv);

    // Warm the thread pool so the timed loop excludes team-creation overhead.
    #pragma omp parallel
    { (void)omp_get_thread_num(); }

    std::vector<double> u(static_cast<size_t>(a.N) * a.N);
    std::vector<double> u_new(static_cast<size_t>(a.N) * a.N);
    init_grid(u, a.N);
    init_grid(u_new, a.N);

    const int nthreads = omp_get_max_threads();

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int iter = 0; iter < a.niter; ++iter) {
        jacobi_step(u, u_new, a.N);
        std::swap(u, u_new);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double wall = std::chrono::duration<double>(t1 - t0).count();

    write_binary(u, a.output);

    std::printf("TIMING,openmp,threads=%d,%d,%d,%.6f\n",
                nthreads, a.N, a.niter, wall);
    std::printf("CHECKSUM,openmp,sum=%.6f,max=%.6f\n", grid_sum(u), grid_max(u));
    std::printf("WROTE,%s,%zu bytes\n", a.output.c_str(), u.size() * sizeof(double));
    return 0;
}
