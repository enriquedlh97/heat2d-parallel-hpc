// MPI 2D heat equation (Jacobi iteration).
// 1D row-wise decomposition, two MPI_Sendrecv halos per step,
// MPI_Gather to rank 0 for output. Requires N % size == 0.
// Wall time = MPI_Wtime between two MPI_Barriers (slowest rank).

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <mpi.h>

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
        std::fprintf(stderr, "usage: heat_mpi --N <int> --niter <int> --output <path>\n");
        std::exit(2);
    }
    return a;
}

// Both buffers initialised identically so the TOP_BC row on rank 0 survives swaps.
void init_local(std::vector<double>& u, [[maybe_unused]] int local_rows, int N, int rank) {
    std::fill(u.begin(), u.end(), 0.0);
    if (rank == 0) {
        double* top_row = &u[1 * N];  // local row 1 == global row 0
        for (int j = 0; j < N; ++j) top_row[j] = TOP_BC;
    }
}

void halo_exchange(std::vector<double>& u, int local_rows, int N,
                   int rank, int size) {
    int up   = (rank == 0)        ? MPI_PROC_NULL : rank - 1;
    int down = (rank == size - 1) ? MPI_PROC_NULL : rank + 1;

    MPI_Sendrecv(
        &u[1 * N],                N, MPI_DOUBLE, up,   0,
        &u[(local_rows + 1) * N], N, MPI_DOUBLE, down, 0,
        MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    MPI_Sendrecv(
        &u[local_rows * N], N, MPI_DOUBLE, down, 1,
        &u[0 * N],          N, MPI_DOUBLE, up,   1,
        MPI_COMM_WORLD, MPI_STATUS_IGNORE);
}

// Skip global boundary rows (the TOP_BC = 100.0 row on rank 0's local
// row 1, and the bottom edge held at 0.0 on the last rank's local row
// local_rows).
void jacobi_step_local(const std::vector<double>& u,
                       std::vector<double>& u_new,
                       int local_rows, int N, int rank, int size) {
    int i_start = (rank == 0)        ? 2            : 1;
    int i_end   = (rank == size - 1) ? local_rows   : local_rows + 1;

    for (int i = i_start; i < i_end; ++i) {
        const double* row_m = &u[(i - 1) * N];
        const double* row_0 = &u[i * N];
        const double* row_p = &u[(i + 1) * N];
        double*       out   = &u_new[i * N];
        for (int j = 1; j < N - 1; ++j) {
            out[j] = 0.25 * (row_m[j] + row_p[j] + row_0[j - 1] + row_0[j + 1]);
        }
    }
}

std::vector<double> gather_grid(const std::vector<double>& u,
                                int local_rows, int N, int rank) {
    std::vector<double> global_grid;
    if (rank == 0) {
        global_grid.resize(static_cast<size_t>(N) * N);
    }
    MPI_Gather(
        &u[1 * N],      local_rows * N, MPI_DOUBLE,
        rank == 0 ? global_grid.data() : nullptr,
                        local_rows * N, MPI_DOUBLE,
        0, MPI_COMM_WORLD);
    return global_grid;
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
    MPI_Init(&argc, &argv);
    int rank = 0, size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    Args a = parse_args(argc, argv);

    if (a.N % size != 0) {
        if (rank == 0) {
            std::fprintf(stderr, "N=%d is not divisible by size=%d\n",
                         a.N, size);
        }
        MPI_Finalize();
        return 2;
    }

    const int local_rows = a.N / size;
    const size_t local_size = static_cast<size_t>(local_rows + 2) * a.N;
    std::vector<double> u(local_size);
    std::vector<double> u_new(local_size);

    init_local(u,     local_rows, a.N, rank);
    init_local(u_new, local_rows, a.N, rank);

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (int iter = 0; iter < a.niter; ++iter) {
        halo_exchange(u, local_rows, a.N, rank, size);
        jacobi_step_local(u, u_new, local_rows, a.N, rank, size);
        std::swap(u, u_new);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    double wall = MPI_Wtime() - t0;

    std::vector<double> global = gather_grid(u, local_rows, a.N, rank);

    if (rank == 0) {
        write_binary(global, a.output);
        std::printf("TIMING,mpi,ranks=%d,%d,%d,%.6f\n",
                    size, a.N, a.niter, wall);
        std::printf("CHECKSUM,mpi,sum=%.6f,max=%.6f\n",
                    grid_sum(global), grid_max(global));
        std::printf("WROTE,%s,%zu bytes\n",
                    a.output.c_str(), global.size() * sizeof(double));
    }

    MPI_Finalize();
    return 0;
}
