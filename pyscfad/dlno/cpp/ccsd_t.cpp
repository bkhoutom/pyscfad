// Deterministic fragment (T) energy and pullback at one Laplace node.
// ccsd_t_dressing.cpp supplies the tensors with external indices dressed.
// All formulas here refer to those tensors. A bar denotes a cotangent.
#include "dense_matrix.h"
#include "triples_prepared.h"
#include <pybind11/stl.h>
#include <atomic>
#include <cstdlib>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>

namespace ccsd_native { namespace triples {
namespace {

struct SinglesProfile {
    enum phase {
        pack,
        forward_virtual,
        forward_occupied,
        contract,
        connected_seed,
        reverse_gv,
        reverse_tv,
        reverse_go,
        reverse_to,
        phase_count
    };

    std::array<double, phase_count> seconds{};
    // GV, T2V, GO, T2O, T1, FOV, T2, GG, in that order.
    std::array<double, 8> lock_wait{}, store{};
    std::array<size_t, 8> lock_calls{};
    double worker_seconds = 0., cpu_seconds = 0., barrier_seconds = 0.;
    size_t blocks = 0, minor_faults = 0, major_faults = 0, voluntary_switches = 0,
           involuntary_switches = 0;
};

struct PointResult {
    double energy;
    double elapsed_seconds;
    int setup_threads;
    int worker_threads;
    size_t resident_tensor_bytes;
    size_t reverse_buffer_bytes;
    size_t deterministic_blocks;
    size_t deterministic_workspace_bytes;
    size_t workspace_budget_bytes = 0;
    size_t numerator_cache_peak_bytes;
    size_t rank_four_packing_bytes;
    double left_build_worker_seconds;
    double right_worker_seconds;
    double left_reverse_worker_seconds;
    double left_build_wall_seconds, right_wall_seconds, left_reverse_wall_seconds;
    size_t occupied_block_batch_size, occupied_block_batches;
    size_t grouped_adjoint_groups, grouped_adjoint_max_terms;
    size_t grouped_adjoint_gemm_calls;
    // Worker time in seconds for (GV, T2V, GO, T2O) by (pack, GEMM, commit).
    std::array<std::array<double, 3>, 4> grouped_profile_seconds{};
    double grouped_spin_wall_seconds = 0., grouped_plan_wall_seconds = 0.,
           grouped_jobs_wall_seconds = 0.;
    double grouped_commit_wall_seconds = 0.;
    bool right_profile_enabled = false;
    std::vector<double> point_right_wall_seconds;
    std::vector<std::vector<double>> point_right_batch_wall_seconds;
    std::vector<SinglesProfile> point_right_profiles;
};

struct PreparedTensors {
    size_t no, nv, ns;
    std::vector<dense::Matrix> tensors;
};

struct PointCotangents {
    std::vector<dense::Matrix> prepared;
};

static constexpr size_t maximum_streaming_blocks = 128;

using index4 = std::array<size_t, 4>;
using index6 = std::array<size_t, 6>;

const size_t permutations[6][3] = {{0, 1, 2}, {1, 2, 0}, {2, 0, 1},
                                   {0, 2, 1}, {1, 0, 2}, {2, 1, 0}};

// This per-allocation hint leaves the host huge-page policy unchanged.
// Ignore unsupported/failed hints and retain ordinary-page correctness.
void triples_large_page_hint(double* data, size_t length) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    static const bool enabled = [] {
        const char* flag = std::getenv("PYSCFAD_TRIPLES_HUGEPAGES");
        return flag && std::strcmp(flag, "0") != 0;
    }();
    const size_t bytes = length * sizeof(double);
    if (!enabled || bytes < size_t(4) * 1024 * 1024)
        return;
    static const size_t page = size_t(sysconf(_SC_PAGESIZE));
    const uintptr_t begin = reinterpret_cast<uintptr_t>(data);
    // Leave boundary pages untouched. They may contain allocator
    // metadata or another allocation. Huge pages form in aligned interiors.
    const uintptr_t first = (begin + page - 1) / page * page;
    const uintptr_t last = (begin + bytes) / page * page;
    if (last > first)
        (void)madvise(reinterpret_cast<void*>(first), last - first, MADV_HUGEPAGE);
#else
    (void)data;
    (void)length;
#endif
}

// Tensor axes follow the Python C-order layout. A Matrix either borrows
// the contiguous input or owns the corresponding derivative buffer.
struct Tensor {
    int kind;
    index4 dims;
    dense::Matrix value, bar;

    Tensor(int k, index4 d, bool gradient, const double* values = nullptr) : kind(k), dims(d) {
        size_t length = 1;
        for (auto n : d) {
            if (n && length > std::numeric_limits<size_t>::max() / n)
                throw std::overflow_error("streaming triples: tensor dimensions overflow");
            length *= n;
        }
        if (values)
            value = dense::Matrix(const_cast<double*>(values), length, false, true);
        else
            value.zeros(length);
        if (gradient) {
            bar.set_size(length);
            triples_large_page_hint(bar.memptr(), length);
            bar.zeros();
        }
    }

    size_t offset(const index4& x) const {
        return ((x[0] * dims[1] + x[1]) * dims[2] + x[2]) * dims[3] + x[3];
    }
};

// Orbital indices (i, j, k, a, b, c) and the slot of the selected occupied leg.
struct OrbitalIndices {
    index6 orbitals;
    size_t selected; // position of the sole S index among the three occupied legs
};

OrbitalIndices permute(const OrbitalIndices& x, size_t p, bool pairs) {
    OrbitalIndices y = x;
    for (size_t d = 0; d < 3; ++d) {
        y.orbitals[d] = x.orbitals[permutations[p][d]];
        if (pairs)
            y.orbitals[d + 3] = x.orbitals[permutations[p][d] + 3];
        if (permutations[p][d] == x.selected)
            y.selected = d;
    }
    return y;
}

struct BlockSlices {
    std::array<size_t, 8> ids;
    std::array<index4, 8> indices;
};

// Permutations and restricted spin sum
//
// K = A W, where A = 4 I + (abc -> bca) + (abc -> cab)
//                   - 2 [(abc -> acb) + (abc -> bac) + (abc -> cba)].
// A is self-adjoint since the two cyclic terms have the same coefficient.
// Row-major abc storage is a column-major matrix with c rows and ab columns.
// Pair permutations of the numerator let the occupied spin permutations be
// evaluated as virtual permutations of this same block. This identity does
// not require symmetry of the input amplitudes or prepared integral tensors.
// Compile-time permutations avoid dynamic index selection in the innermost
// loop. The adjoint gathers through the inverse permutation.
template <size_t P> size_t triples_permuted_index(size_t a, size_t b, size_t c, size_t n) {
    if constexpr (P == 0)
        return (a * n + b) * n + c;
    if constexpr (P == 1)
        return (b * n + c) * n + a;
    if constexpr (P == 2)
        return (c * n + a) * n + b;
    if constexpr (P == 3)
        return (a * n + c) * n + b;
    if constexpr (P == 4)
        return (b * n + a) * n + c;
    return (c * n + b) * n + a;
}

template <size_t P> void triples_permute_impl(double* out, const double* raw, size_t n) {
    for (size_t a = 0; a < n; ++a)
        for (size_t b = 0; b < n; ++b) {
            double* dst = out + (a * n + b) * n;
            for (size_t c = 0; c < n; ++c) {
                const size_t source = triples_permuted_index<P>(a, b, c, n);
                dst[c] += raw[source];
            }
        }
}

void triples_permute_add(dense::Matrix& out, const dense::Matrix& raw, size_t n, size_t p,
                         bool pullback = false) {
    if (pullback && (p == 1 || p == 2))
        p = 3 - p;
    switch (p) {
#define TRIPLES_PERM(P)                                                                            \
    case P:                                                                                        \
        triples_permute_impl<P>(out.memptr(), raw.memptr(), n);                                    \
        break
        TRIPLES_PERM(0);
        TRIPLES_PERM(1);
        TRIPLES_PERM(2);
        TRIPLES_PERM(3);
        TRIPLES_PERM(4);
        TRIPLES_PERM(5);
#undef TRIPLES_PERM
    }
}

void triples_spin_into(dense::Matrix& out, const dense::Matrix& input, size_t n) {
    out.set_size(input.n_elem);
    const double* x = input.memptr();
    for (size_t a = 0; a < n; ++a)
        for (size_t b = 0; b < n; ++b)
            for (size_t c = 0; c < n; ++c)
                out[(a * n + b) * n + c] =
                    4 * x[(a * n + b) * n + c] + x[(b * n + c) * n + a] + x[(c * n + a) * n + b] -
                    2 * (x[(a * n + c) * n + b] + x[(b * n + a) * n + c] + x[(c * n + b) * n + a]);
}

// Cotangents share a single tensor bank. Each lock protects an occupied
// slab or, for tensors with two external occupied indices, an occupied
// pair. Independent j slices can then update their destinations concurrently.
// Profiling records the wait time separately from the update time.

struct ProfileScope {
    double* elapsed;
    double start;

    explicit ProfileScope(double* value) : elapsed(value), start(value ? omp_get_wtime() : 0.) {}

    ~ProfileScope() {
        if (elapsed)
            *elapsed += omp_get_wtime() - start;
    }
};

double* triples_profile_phase(SinglesProfile* p, SinglesProfile::phase phase) {
    return p ? &p->seconds[phase] : nullptr;
}

// The lock uses the same acquisition order with profiling on and off.
// A null profile disables the timer.
struct ProfileLock {
    std::mutex& mutex;
    SinglesProfile* profile;
    size_t item;
    double acquired = 0.;

    ProfileLock(std::mutex& lock, SinglesProfile* p, size_t index)
        : mutex(lock), profile(p), item(index) {
        const double tick = profile ? omp_get_wtime() : 0.;
        mutex.lock();
        if (profile) {
            acquired = omp_get_wtime();
            profile->lock_wait[item] += acquired - tick;
            ++profile->lock_calls[item];
        }
    }

    ~ProfileLock() {
        if (profile)
            profile->store[item] += omp_get_wtime() - acquired;
        mutex.unlock();
    }
};

struct SlabLocks {
    std::vector<size_t> starts;
    std::unique_ptr<std::mutex[]> locks;

    explicit SlabLocks(const std::vector<Tensor>& bank) {
        size_t count = 0;
        for (const auto& t : bank) {
            starts.push_back(count);
            count += t.kind == T2O                     ? t.dims[1]
                     : (t.kind == T2 || t.kind == T2V) ? t.dims[0] * t.dims[1]
                     : (t.kind == GO || t.kind == GG)  ? t.dims[0] * t.dims[2]
                                                       : t.dims[0];
        }
        locks.reset(new std::mutex[count]);
    }

    std::mutex& at(const BlockSlices& op, size_t item, const Tensor& t) {
        const auto& x = op.indices[item];
        const size_t slab = t.kind == T2O                     ? x[1]
                            : (t.kind == T2 || t.kind == T2V) ? x[0] * t.dims[1] + x[1]
                            : (t.kind == GO || t.kind == GG)  ? x[0] * t.dims[2] + x[2]
                                                              : x[0];
        return locks[starts[op.ids[item]] + slab];
    }
};

// Reused by an occupied-block worker. Matrix adjoints keep their separate
// shapes, avoiding a large delta allocation followed by a smaller resize.
// GO and T2O panels have shapes (no, nv) and (nv*nv, no) in BLAS order.
struct BlockWorkspace {
    dense::Matrix go_panel, t2o_panel, gv_bar, t2v_bar, go_bar, t2o_bar;
    dense::Matrix t1_bar, fov_bar, t2_bar, integral_bar;

    void prepare(size_t no, size_t nv, bool gradient) {
        go_panel.set_size(no, nv);
        t2o_panel.set_size(nv * nv, no);
        triples_large_page_hint(t2o_panel.memptr(), t2o_panel.n_elem);
        if (gradient) {
            gv_bar.set_size(nv, nv * nv);
            t2v_bar.set_size(nv, nv);
            go_bar.set_size(no, nv);
            t2o_bar.set_size(nv * nv, no);
            triples_large_page_hint(gv_bar.memptr(), gv_bar.n_elem);
            triples_large_page_hint(t2o_bar.memptr(), t2o_bar.n_elem);
            t1_bar.set_size(nv);
            fov_bar.set_size(nv);
            t2_bar.set_size(nv * nv);
            integral_bar.set_size(nv * nv);
        }
    }
};

// Each permutation identifies eight slices, in the order below. The sole
// selected occupied axis uses a projected tensor. In a connected contraction
// the remaining free axis of each slice is the summed orbital e or m.
enum Slice : size_t { kGV, kT2V, kGO, kT2O, kGG, kT1, kFov, kT2 };

BlockSlices describe_slices(const triples_layout& layout, const OrbitalIndices& t, size_t side) {
    const auto& x = t.orbitals;
    const size_t i = x[0], j = x[1], k = x[2], a = x[3], b = x[4], c = x[5], s = t.selected;
    auto id = [&](size_t kind, int slot) {
        return slot < 0 ? kind : layout.projected[side][kind][size_t(slot)];
    };
    BlockSlices op;
    op.ids = {{id(GV, s == 0 ? 0 : -1), id(T2V, s == 2 ? 0 : (s == 1 ? 1 : -1)),
               id(GO, s == 0 ? 0 : (s == 1 ? 1 : -1)), id(T2O, s == 2 ? 1 : -1),
               id(GG, s == 0 ? 0 : (s == 1 ? 1 : -1)), id(T1, s == 2 ? 0 : -1),
               id(FOV, s == 2 ? 0 : -1), id(T2, s == 0 ? 0 : (s == 1 ? 1 : -1))}};
    op.indices = {{{{i, a, b, 0}},
                   {{k, j, c, 0}},
                   {{i, a, j, 0}},
                   {{0, k, b, c}},
                   {{i, a, j, b}},
                   {{k, c, 0, 0}},
                   {{k, c, 0, 0}},
                   {{i, j, a, b}}}};
    return op;
}

std::vector<std::array<size_t, 3>> occupied_blocks(size_t no, size_t ns) {
    std::vector<std::array<size_t, 3>> out;
    for (size_t s = 0; s < ns; ++s)
        for (size_t j = 0; j < no; ++j)
            for (size_t k = 0; k <= j; ++k)
                out.push_back({s, j, k});
    return out;
}

// One disconnected term is
//   L_ijk^abc / 2 = (GG_iajb T1_kc + T2_ijab Fov_kc) / 2.
// Read both outer products from slices so L needs no virtual cube.
struct SinglesSlices {
    const double *integral, *t2, *t1, *fov;
    size_t stride;

    SinglesSlices(const std::vector<Tensor>& bank, const BlockSlices& op) {
        const auto& g = bank[op.ids[kGG]];
        integral = g.value.memptr() + g.offset(op.indices[kGG]);
        stride = g.dims[2] * g.dims[3];
        const auto& t = bank[op.ids[kT2]];
        t2 = t.value.memptr() + t.offset(op.indices[kT2]);
        const auto& o = bank[op.ids[kT1]];
        t1 = o.value.memptr() + o.offset(op.indices[kT1]);
        const auto& f = bank[op.ids[kFov]];
        fov = f.value.memptr() + f.offset(op.indices[kFov]);
    }

    double half_value(size_t a, size_t b, size_t c, size_t n) const {
        return .5 * (integral[a * stride + b] * t1[c] + t2[a * n + b] * fov[c]);
    }
};

template <size_t P>
void permute_coordinates(size_t a, size_t b, size_t c, size_t& x, size_t& y, size_t& z) {
    if constexpr (P == 0) {
        x = a;
        y = b;
        z = c;
    }
    if constexpr (P == 1) {
        x = b;
        y = c;
        z = a;
    }
    if constexpr (P == 2) {
        x = c;
        y = a;
        z = b;
    }
    if constexpr (P == 3) {
        x = a;
        y = c;
        z = b;
    }
    if constexpr (P == 4) {
        x = b;
        y = a;
        z = c;
    }
    if constexpr (P == 5) {
        x = c;
        y = b;
        z = a;
    }
}

// Contract a single permutation with K and accumulate its four derivatives.
// The inverse permutation P reads K in the coordinates of the singles term.
template <size_t P, bool Gradient>
double contract_singles(const dense::Matrix& spin_cube, const SinglesSlices& singles, size_t n,
                        double factor, BlockWorkspace& workspace, SinglesProfile* profile) {
    const double* spin_values = spin_cube.memptr();
    double *t1_bar = nullptr, *fov_bar = nullptr, *t2_bar = nullptr, *integral_bar = nullptr;
    if constexpr (Gradient) {
        workspace.t1_bar.zeros();
        workspace.fov_bar.zeros();
        t1_bar = workspace.t1_bar.memptr();
        fov_bar = workspace.fov_bar.memptr();
        t2_bar = workspace.t2_bar.memptr();
        integral_bar = workspace.integral_bar.memptr();
    }
    double energy = 0.;
    {
        ProfileScope timer(triples_profile_phase(profile, SinglesProfile::contract));
        for (size_t a = 0; a < n; ++a)
            for (size_t b = 0; b < n; ++b) {
                const double integral_value = singles.integral[a * singles.stride + b],
                             t2_value = singles.t2[a * n + b];
                double two_sum = 0., integral_sum = 0.;
#pragma omp simd reduction(+ : energy, two_sum, integral_sum)
                for (size_t c = 0; c < n; ++c) {
                    const double weight =
                        factor * spin_values[triples_permuted_index<P>(a, b, c, n)];
                    const double value =
                        .5 * (integral_value * singles.t1[c] + t2_value * singles.fov[c]);
                    energy += weight * value;
                    if constexpr (Gradient) {
                        const double half = .5 * weight;
                        t1_bar[c] += half * integral_value;
                        fov_bar[c] += half * t2_value;
                        two_sum += half * singles.fov[c];
                        integral_sum += half * singles.t1[c];
                    }
                }
                if constexpr (Gradient) {
                    t2_bar[a * n + b] = two_sum;
                    integral_bar[a * n + b] = integral_sum;
                }
            }
    }
    return energy;
}

template <size_t P>
double singles_seed(const SinglesSlices& singles, size_t a, size_t b, size_t c, size_t n) {
    size_t x, y, z;
    permute_coordinates<P>(a, b, c, x, y, z);
    return singles.half_value(x, y, z, n);
}

// Gather the six singles contributions to the connected seed in one pass.
void add_singles_seed(dense::Matrix& bar, const std::array<SinglesSlices, 6>& singles, size_t n,
                      double factor) {
    double* target = bar.memptr();
    for (size_t a = 0; a < n; ++a)
        for (size_t b = 0; b < n; ++b) {
            const size_t offset = (a * n + b) * n;
#pragma omp simd
            for (size_t c = 0; c < n; ++c) {
                const double value = singles_seed<0>(singles[0], a, b, c, n) +
                                     singles_seed<1>(singles[1], a, b, c, n) +
                                     singles_seed<2>(singles[2], a, b, c, n) +
                                     singles_seed<3>(singles[3], a, b, c, n) +
                                     singles_seed<4>(singles[4], a, b, c, n) +
                                     singles_seed<5>(singles[5], a, b, c, n);
                target[offset + c] += factor * value;
            }
        }
}

void store_singles_bars(std::vector<Tensor>& bank, const BlockSlices& op, size_t n,
                        const BlockWorkspace& w, SlabLocks& locks,
                        SinglesProfile* profile = nullptr) {
    auto& t1 = bank[op.ids[kT1]];
    auto& fv = bank[op.ids[kFov]];
    auto& t2 = bank[op.ids[kT2]];
    auto& gg = bank[op.ids[kGG]];
    const size_t n1 = t1.offset(op.indices[kT1]), nf = fv.offset(op.indices[kFov]);
    const size_t n2 = t2.offset(op.indices[kT2]), ng = gg.offset(op.indices[kGG]);
    {
        ProfileLock guard(locks.at(op, kT1, t1), profile, 4);
        dense::Matrix out(t1.bar.memptr() + n1, n, false, true);
        out += w.t1_bar;
    }
    {
        ProfileLock guard(locks.at(op, kFov, fv), profile, 5);
        dense::Matrix out(fv.bar.memptr() + nf, n, false, true);
        out += w.fov_bar;
    }
    {
        ProfileLock guard(locks.at(op, kT2, t2), profile, 6);
        dense::Matrix out(t2.bar.memptr() + n2, n * n, false, true);
        out += w.t2_bar;
    }
    {
        ProfileLock guard(locks.at(op, kGG, gg), profile, 7);
        const size_t stride = gg.dims[2] * gg.dims[3];
        for (size_t a = 0; a < n; ++a)
            for (size_t b = 0; b < n; ++b)
                gg.bar[ng + a * stride + b] += w.integral_bar[a * n + b];
    }
}

// Connected numerator
//
// Sum the following over the six simultaneous permutations of (ia,jb,kc).
//   W_ijk^abc = sum_e GV_iabe T2V_kjce - sum_m GO_iajm T2O_mkbc
// The internal e and m axes stay bare. Only external axes carry time factors.
//
// Group the twelve connected GEMMs into abc and bac output orderings.
// A matrix transpose puts the singleton virtual index first or last for
// free. One final (ab) permutation combines the two cubes. This uses no
// integral/T2 symmetry. Independent input cotangents are preserved.

// Blocks are enumerated as (s,j,k) with k<=j. Rotate the simultaneous
// occupied/virtual triples so the selected leg is last in the numerator,
// disconnected singles and grouped reverse. The spin sum commutes with
// this relabeling. Keep the triangular weight on the original j,k pair.
inline OrbitalIndices block_indices(const std::array<size_t, 3>& block) {
    return OrbitalIndices{{{block[1], block[2], block[0], 0, 0, 0}}, 2};
}

struct ConnectedPack {
    std::vector<dense::Matrix> value, bar;
    std::vector<size_t> ids;
    // T2O(m,k,b,c) -> contiguous (b,c)-by-m matrices for each k,
    // retaining both virtual pair orderings. Rank four, never a K cache.
    std::vector<dense::Matrix> occupied, occupied_swapped;
    std::vector<size_t> occupied_ids;

    explicit ConnectedPack(const std::vector<Tensor>& bank, const triples_layout& layout,
                           bool gradient, bool cache_occupied = false) {
        value.resize(bank.size());
        bar.resize(bank.size());
        ids = {layout.projected[0][GV][0]};
        for (auto id : ids) {
            value[id].set_size(bank[id].value.n_elem);
            if (gradient)
                bar[id].set_size(bank[id].value.n_elem);
        }
        occupied.resize(bank.size());
        occupied_swapped.resize(bank.size());
        if (cache_occupied) {
            occupied_ids = {T2O, layout.projected[0][T2O][1]};
            for (auto id : occupied_ids) {
                occupied[id].set_size(bank[id].value.n_elem);
                occupied_swapped[id].set_size(bank[id].value.n_elem);
            }
        }
    }

    size_t bytes() const {
        size_t n = 0;
        for (const auto& v : value)
            n += v.n_elem * sizeof(double);
        for (const auto& v : bar)
            n += v.n_elem * sizeof(double);
        for (const auto& v : occupied)
            n += v.n_elem * sizeof(double);
        for (const auto& v : occupied_swapped)
            n += v.n_elem * sizeof(double);
        return n;
    }

    const double* occupied_slice(const BlockSlices& op, size_t no, size_t nv, bool swap) const {
        const auto& v = swap ? occupied_swapped[op.ids[kT2O]] : occupied[op.ids[kT2O]];
        return v.n_elem ? v.memptr() + op.indices[kT2O][1] * no * nv * nv : nullptr;
    }
};

// Called collectively by the worker team. All packing and its reverse are
// rank-four operations, performed once per prepared left input.
void pack_connected_inputs(ConnectedPack& pack, const std::vector<Tensor>& bank, size_t n) {
    for (auto id : pack.ids) {
        const size_t pairs = bank[id].dims[0] * n * n;
#pragma omp for schedule(static)
        for (size_t pair = 0; pair < pairs; ++pair) {
            const size_t i = pair / (n * n), a = pair / n % n, b = pair % n;
            std::copy_n(bank[id].value.memptr() + pair * n, n,
                        pack.value[id].memptr() + ((i * n + b) * n + a) * n);
            if (pack.bar[id].n_elem)
                std::fill_n(pack.bar[id].memptr() + pair * n, n, 0.);
        }
    }
    for (auto id : pack.occupied_ids) {
        const auto& t = bank[id];
        const size_t no = t.dims[0], nk = t.dims[1];
#pragma omp for schedule(static)
        for (size_t pair = 0; pair < no * nk; ++pair) {
            const size_t k = pair / no, m = pair % no;
            const double* src = t.value.memptr() + (m * nk + k) * n * n;
            double* normal = pack.occupied[id].memptr() + pair * n * n;
            double* swapped = pack.occupied_swapped[id].memptr() + pair * n * n;
            std::copy_n(src, n * n, normal);
            for (size_t b = 0; b < n; ++b)
                for (size_t c = 0; c < n; ++c)
                    swapped[b * n + c] = src[c * n + b];
        }
    }
}

struct OutputOrder {
    bool alternate, singleton_first, swap_pair;

    OutputOrder(size_t p, bool occupied) {
        const auto* axes = permutations[p];
        const size_t singleton = axes[occupied ? 0 : 2];
        // For the virtual term bac, write directly to the bac cube.
        // abc, bca, acb, bac now all use natural GV pair order. Only
        // cab and cba need swapped pairs, and both have selected GV.
        alternate = singleton == 1 || (!occupied && axes[0] == 1 && singleton == 2);
        const size_t order[3] = {alternate ? 1u : 0u, alternate ? 0u : 1u, 2};
        singleton_first = singleton == order[0];
        swap_pair = axes[occupied ? 1 : 0] != order[singleton_first ? 1 : 0];
    }
};

void contract_virtual(std::vector<Tensor>& bank, const BlockSlices& op, ConnectedPack& pack,
                      size_t n, const OutputOrder& order, dense::Matrix& output, BlockWorkspace& w,
                      SlabLocks* locks) {
    auto& gv = bank[op.ids[kGV]];
    auto& tv = bank[op.ids[kT2V]];
    const size_t ng = gv.offset(op.indices[kGV]), nt = tv.offset(op.indices[kT2V]);
    auto& gvalue = order.swap_pair ? pack.value[op.ids[kGV]] : gv.value;
    dense::Matrix g(gvalue.memptr() + ng, n, n * n, false, true);
    dense::Matrix t(tv.value.memptr() + nt, n, n, false, true);
    dense::Matrix c(output.memptr(), order.singleton_first ? n * n : n,
                    order.singleton_first ? n : n * n, false, true);
    if (!locks) {
        if (order.singleton_first)
            c += g.t() * t;
        else
            c += t.t() * g;
    } else {
        if (order.singleton_first) {
            w.gv_bar = t * c.t();
            w.t2v_bar = g * c;
        } else {
            w.gv_bar = t * c;
            w.t2v_bar = g * c.t();
        }
        auto& gbar = order.swap_pair ? pack.bar[op.ids[kGV]] : gv.bar;
        dense::Matrix gb(gbar.memptr() + ng, n, n * n, false, true);
        dense::Matrix tb(tv.bar.memptr() + nt, n, n, false, true);
        {
            std::lock_guard<std::mutex> guard(locks->at(op, kGV, gv));
            gb += w.gv_bar;
        }
        {
            std::lock_guard<std::mutex> guard(locks->at(op, kT2V, tv));
            tb += w.t2v_bar;
        }
    }
}

void contract_occupied(std::vector<Tensor>& bank, const BlockSlices& op,
                       const ConnectedPack& packed, size_t no, size_t n, const OutputOrder& order,
                       dense::Matrix& output, BlockWorkspace& w, SlabLocks* locks) {
    auto& go = bank[op.ids[kGO]];
    auto& to = bank[op.ids[kT2O]];
    const size_t ng = go.offset(op.indices[kGO]), nt = to.offset(op.indices[kT2O]);
    const size_t gs = go.dims[2] * go.dims[3], ts = to.dims[1] * n * n;
    for (size_t a = 0; a < n; ++a)
        std::copy_n(go.value.memptr() + ng + a * gs, no, w.go_panel.colptr(a));
    const double* retained = packed.occupied_slice(op, no, n, order.swap_pair);
    if (!retained)
        for (size_t m = 0; m < no; ++m) {
            const double* src = to.value.memptr() + nt + m * ts;
            double* dst = w.t2o_panel.colptr(m);
            if (!order.swap_pair)
                std::copy_n(src, n * n, dst);
            else
                for (size_t b = 0; b < n; ++b)
                    for (size_t c = 0; c < n; ++c)
                        dst[b * n + c] = src[c * n + b];
        }
    dense::Matrix u(const_cast<double*>(retained ? retained : w.t2o_panel.memptr()), n * n, no,
                    false, true);
    dense::Matrix c(output.memptr(), order.singleton_first ? n * n : n,
                    order.singleton_first ? n : n * n, false, true);
    if (!locks) {
        if (order.singleton_first)
            c -= u * w.go_panel;
        else
            c -= w.go_panel.t() * u.t();
    } else {
        if (order.singleton_first) {
            w.go_bar = -u.t() * c;
            w.t2o_bar = -c * w.go_panel.t();
        } else {
            w.go_bar = -u.t() * c.t();
            w.t2o_bar = -c.t() * w.go_panel.t();
        }
        {
            std::lock_guard<std::mutex> guard(locks->at(op, kGO, go));
            for (size_t a = 0; a < n; ++a)
                for (size_t m = 0; m < no; ++m)
                    go.bar[ng + a * gs + m] += w.go_bar(m, a);
        }
        {
            std::lock_guard<std::mutex> guard(locks->at(op, kT2O, to));
            for (size_t m = 0; m < no; ++m)
                for (size_t b = 0; b < n; ++b)
                    for (size_t c = 0; c < n; ++c)
                        to.bar[nt + m * ts + b * n + c] +=
                            w.t2o_bar(order.swap_pair ? c * n + b : b * n + c, m);
        }
    }
}

void build_connected(std::vector<Tensor>& bank, const triples_layout& layout,
                     const OrbitalIndices& base, ConnectedPack& pack, size_t no, size_t n,
                     dense::Matrix& main, dense::Matrix& alternate, BlockWorkspace& workspace,
                     SlabLocks* locks = nullptr) {
    if (!locks) {
        main.zeros();
        alternate.zeros();
    } else {
        // The (ab) permutation is self-adjoint. Copy the seed in swapped order.
        for (size_t a = 0; a < n; ++a)
            for (size_t b = 0; b < n; ++b)
                std::copy_n(main.memptr() + (b * n + a) * n, n,
                            alternate.memptr() + (a * n + b) * n);
    }
    for (size_t p = 0; p < 6; ++p) {
        const auto op = describe_slices(layout, permute(base, p, true), 0);
        const OutputOrder v(p, false), o(p, true);
        contract_virtual(bank, op, pack, n, v, v.alternate ? alternate : main, workspace, locks);
        contract_occupied(bank, op, pack, no, n, o, o.alternate ? alternate : main, workspace,
                          locks);
    }
    if (!locks)
        triples_permute_add(main, alternate, n, 4);
}

// Grouped reverse contractions
//
// For each product X Y, add bar_W Y^T to bar_X and X^T bar_W to bar_Y.
// Both contributions from the occupied product have a minus sign.
// Group contributions by (operand, tensor id, slice offset). Each tile has
// one writer. GV and T2O use BLAS views and retained rank-four buffers.
enum class AdjointKind { gv, tv, go, to };

struct AdjointTerm {
    BlockSlices op;
    OutputOrder v, o;
    size_t block;

    AdjointTerm(BlockSlices operation, size_t permutation, size_t b)
        : op(std::move(operation)), v(permutation, false), o(permutation, true), block(b) {}
};

struct AdjointGroup {
    AdjointKind kind;
    size_t id, offset;
    std::vector<size_t> terms;
};

struct AdjointJob {
    size_t group, first, length;
};

struct AdjointPlan {
    std::vector<AdjointTerm> terms;
    std::vector<AdjointGroup> groups;
    std::vector<AdjointJob> jobs;
    size_t largest_group = 0;
};

constexpr size_t triples_adjoint_tile = 2048;

AdjointPlan plan_adjoint(const std::vector<Tensor>& bank, const triples_layout& layout,
                         const std::vector<std::array<size_t, 3>>& blocks, size_t first,
                         size_t count, size_t nv) {
    AdjointPlan result;
    result.terms.reserve(6 * count);
    std::map<std::tuple<size_t, size_t, size_t>, size_t> lookup;
    for (size_t b = 0; b < count; ++b) {
        const auto ijk = blocks[first + b];
        const OrbitalIndices base = block_indices(ijk);
        for (size_t p = 0; p < 6; ++p) {
            const auto op = describe_slices(layout, permute(base, p, true), 0);
            const size_t term = result.terms.size();
            result.terms.emplace_back(op, p, b);
            for (size_t item = 0; item < 4; ++item) {
                const size_t id = op.ids[item], offset = bank[id].offset(op.indices[item]);
                const auto key = std::make_tuple(item, id, offset);
                auto found = lookup.find(key);
                if (found == lookup.end()) {
                    const size_t group = result.groups.size();
                    lookup.emplace(key, group);
                    result.groups.push_back({AdjointKind(item), id, offset, {term}});
                } else
                    result.groups[found->second].terms.push_back(term);
            }
        }
    }
    for (size_t g = 0; g < result.groups.size(); ++g) {
        const auto& group = result.groups[g];
        result.largest_group = std::max(result.largest_group, group.terms.size());
        if (group.kind == AdjointKind::gv || group.kind == AdjointKind::to)
            for (size_t a = 0; a < nv * nv; a += triples_adjoint_tile)
                result.jobs.push_back({g, a, std::min(triples_adjoint_tile, nv * nv - a)});
        else
            result.jobs.push_back({g, 0, nv});
    }
    return result;
}

struct AdjointScratch {
    dense::Matrix out;

    void prepare(size_t no, size_t nv) { out.set_size(no * nv); }

    static size_t bytes(size_t no, size_t nv) { return no * nv * sizeof(double); }
};

// Retain only rank-four output layouts. BLAS can then consume views of the
// two existing cotangent cube orderings without per-job panel permutations.
struct RetainedAdjoints {
    std::vector<dense::Matrix> gv_swap, to_normal, to_swap;
    std::vector<size_t> gv_ids, to_ids;

    RetainedAdjoints(const std::vector<Tensor>& bank, const triples_layout& layout, bool enabled) {
        gv_swap.resize(bank.size());
        to_normal.resize(bank.size());
        to_swap.resize(bank.size());
        if (!enabled)
            return;
        gv_ids = {layout.projected[0][GV][0]};
        to_ids = {T2O, layout.projected[0][T2O][1]};
        for (size_t id : gv_ids)
            gv_swap[id].set_size(bank[id].value.n_elem);
        for (size_t id : to_ids) {
            to_normal[id].set_size(bank[id].value.n_elem);
            to_swap[id].set_size(bank[id].value.n_elem);
        }
    }

    size_t bytes() const {
        size_t n = 0;
        for (const auto* bank : {&gv_swap, &to_normal, &to_swap})
            for (const auto& x : *bank)
                n += x.n_elem * sizeof(double);
        return n;
    }

    // Called collectively once per point, after all occupied batches.
    void commit(std::vector<Tensor>& bank, size_t no, size_t n) const {
        for (size_t id : gv_ids) {
            const size_t count = bank[id].dims[0] * n * n;
#pragma omp for schedule(static)
            for (size_t p = 0; p < count; ++p) {
                const size_t i = p / (n * n), a = p / n % n, b = p % n;
                const double* src = gv_swap[id].memptr() + ((i * n + b) * n + a) * n;
                double* dst = bank[id].bar.memptr() + p * n;
#pragma omp simd
                for (size_t f = 0; f < n; ++f)
                    dst[f] += src[f];
            }
        }
        for (size_t id : to_ids) {
            const size_t nk = bank[id].dims[1];
#pragma omp for schedule(static)
            for (size_t k = 0; k < nk; ++k)
                for (size_t a = 0; a < n; ++a)
                    for (size_t b = 0; b < n; ++b) {
                        const double* normal =
                            to_normal[id].memptr() + (k * n * n + a * n + b) * no;
                        const double* swapped = to_swap[id].memptr() + (k * n * n + b * n + a) * no;
                        for (size_t m = 0; m < no; ++m)
                            bank[id].bar[(m * nk + k) * n * n + a * n + b] +=
                                normal[m] + swapped[m];
                    }
        }
    }
};

void triples_gemm_view(char ta, char tb, size_t m, size_t n, size_t k, double alpha,
                       const double* a, size_t lda, const double* b, size_t ldb, double* c,
                       size_t ldc) {
    int bm = dense::blas_int(m), bn = dense::blas_int(n), bk = dense::blas_int(k),
        ba = dense::blas_int(lda), bb = dense::blas_int(ldb), bc = dense::blas_int(ldc);
    double beta = 1.;
    ccsd_native::blas(&ta, &tb, &bm, &bn, &bk, &alpha, const_cast<double*>(a), &ba,
                      const_cast<double*>(b), &bb, &beta, c, &bc);
}

template <AdjointKind Kind>
size_t accumulate_tiled_adjoint(const AdjointGroup& group, const AdjointJob& job,
                                const AdjointPlan& plan, std::vector<Tensor>& bank,
                                RetainedAdjoints& retained, const std::vector<dense::Matrix>& main,
                                const std::vector<dense::Matrix>& alternate, size_t no, size_t n,
                                std::array<double, 3>* profile) {
    constexpr bool gv = Kind == AdjointKind::gv;
    for (size_t id : group.terms) {
        const auto& term = plan.terms[id];
        const auto& op = term.op;
        const auto& order = gv ? term.v : term.o;
        const double* c = (order.alternate ? alternate[term.block] : main[term.block]).memptr();
        const auto& source = bank[op.ids[gv ? kT2V : kGO]];
        const double* a = source.value.memptr() + source.offset(op.indices[gv ? kT2V : kGO]);
        double* out;
        if constexpr (gv)
            out = (order.swap_pair ? retained.gv_swap[group.id] : bank[group.id].bar).memptr() +
                  group.offset + job.first * n;
        else
            out = (order.swap_pair ? retained.to_swap[group.id] : retained.to_normal[group.id])
                      .memptr() +
                  (group.offset + job.first) * no;
        ProfileScope timer(profile ? &(*profile)[1] : nullptr);
        triples_gemm_view('N', order.singleton_first ? 'T' : 'N', gv ? n : no, job.length, n,
                          gv ? 1. : -1., a, gv ? n : source.dims[2] * source.dims[3],
                          c + job.first * (order.singleton_first ? 1 : n),
                          order.singleton_first ? n * n : n, out, gv ? n : no);
    }
    return group.terms.size();
}

// These adjoints are small matrices. Retain direct BLAS views of the large
// operands, accumulating into the owned output instead of copying and
// repacking the large reduction dimension solely to combine GEMM calls.
size_t accumulate_matrix_adjoint(const AdjointGroup& group, const AdjointPlan& plan,
                                 std::vector<Tensor>& bank, const ConnectedPack& packed,
                                 const std::vector<dense::Matrix>& main,
                                 const std::vector<dense::Matrix>& alternate, size_t no, size_t n,
                                 BlockWorkspace& workspace, AdjointScratch& work,
                                 std::array<double, 3>* profile = nullptr) {
    const bool tv = group.kind == AdjointKind::tv;
    auto& dest = bank[group.id];
    dense::Matrix out(tv ? dest.bar.memptr() + group.offset : work.out.memptr(), tv ? n : no, n,
                      false, true);
    if (!tv)
        out.zeros();
    size_t calls = 0;
    for (size_t id : group.terms) {
        const auto& term = plan.terms[id];
        const auto& op = term.op;
        const auto& order = tv ? term.v : term.o;
        const auto& cotangent = order.alternate ? alternate[term.block] : main[term.block];
        dense::Matrix c(const_cast<double*>(cotangent.memptr()), order.singleton_first ? n * n : n,
                        order.singleton_first ? n : n * n, false, true);
        if (tv) {
            auto& source = bank[op.ids[kGV]];
            const auto& values = order.swap_pair ? packed.value[op.ids[kGV]] : source.value;
            dense::Matrix g(const_cast<double*>(values.memptr()) + source.offset(op.indices[kGV]),
                            n, n * n, false, true);
            ProfileScope timer(profile ? &(*profile)[1] : nullptr);
            if (!packed.occupied_ids.empty()) {
                // Bound the active reduction panels to cache. Both operands
                // remain BLAS views, including the transposed cube case.
                for (size_t first = 0; first < n * n; first += 2048) {
                    const size_t length = std::min(size_t(2048), n * n - first);
                    triples_gemm_view('N', order.singleton_first ? 'N' : 'T', n, n, length, 1.,
                                      g.memptr() + first * n, n,
                                      c.memptr() + first * (order.singleton_first ? 1 : n),
                                      order.singleton_first ? n * n : n, out.memptr(), n);
                    ++calls;
                }
            } else {
                if (order.singleton_first)
                    out += g * c;
                else
                    out += g * c.t();
                ++calls;
            }
        } else {
            auto& source = bank[op.ids[kT2O]];
            const size_t offset = source.offset(op.indices[kT2O]), stride = source.dims[1] * n * n;
            const double* retained = packed.occupied_slice(op, no, n, order.swap_pair);
            {
                ProfileScope timer(profile ? &(*profile)[0] : nullptr);
                if (!retained)
                    for (size_t m = 0; m < no; ++m) {
                        const double* src = source.value.memptr() + offset + m * stride;
                        double* target = workspace.t2o_panel.colptr(m);
                        if (!order.swap_pair)
                            std::copy_n(src, n * n, target);
                        else
                            for (size_t b = 0; b < n; ++b)
                                for (size_t c = 0; c < n; ++c)
                                    target[b * n + c] = src[c * n + b];
                    }
            }
            dense::Matrix u(const_cast<double*>(retained ? retained : workspace.t2o_panel.memptr()),
                            n * n, no, false, true);
            ProfileScope timer(profile ? &(*profile)[1] : nullptr);
            if (order.singleton_first)
                out -= u.t() * c;
            else
                out -= u.t() * c.t();
            ++calls;
        }
    }
    if (!tv) {
        ProfileScope timer(profile ? &(*profile)[2] : nullptr);
        const size_t stride = dest.dims[2] * dest.dims[3];
        for (size_t a = 0; a < n; ++a)
            for (size_t m = 0; m < no; ++m)
                dest.bar[group.offset + a * stride + m] += out(m, a);
    }
    return calls;
}

// Occupied-block streaming and workspace accounting

struct ThreadUsage {
#if defined(__linux__)
    rusage usage{};

    explicit ThreadUsage(bool enabled) {
        if (enabled)
            getrusage(RUSAGE_THREAD, &usage);
    }

    void accumulate(const ThreadUsage& start, SinglesProfile& out) const {
        auto seconds = [](timeval t) { return double(t.tv_sec) + double(t.tv_usec) * 1e-6; };
        out.cpu_seconds += seconds(usage.ru_utime) + seconds(usage.ru_stime) -
                           seconds(start.usage.ru_utime) - seconds(start.usage.ru_stime);
        out.minor_faults += usage.ru_minflt - start.usage.ru_minflt;
        out.major_faults += usage.ru_majflt - start.usage.ru_majflt;
        out.voluntary_switches += usage.ru_nvcsw - start.usage.ru_nvcsw;
        out.involuntary_switches += usage.ru_nivcsw - start.usage.ru_nivcsw;
    }
#else
    explicit ThreadUsage(bool) {}

    void accumulate(const ThreadUsage&, SinglesProfile&) const {}
#endif
};

struct TensorBank {
    std::vector<Tensor> tensors;
    std::unique_ptr<SlabLocks> locks;

    explicit TensorBank(const PreparedTensors& input, const triples_layout& layout, bool gradient) {
        tensors.reserve(layout.tensors.size());
        for (size_t i = 0; i < layout.tensors.size(); ++i) {
            const auto& spec = layout.tensors[i];
            tensors.emplace_back(int(spec.kind), spec.dims, false, input.tensors[i].memptr());
            if (gradient)
                tensors.back().bar.set_size(tensors.back().value.n_elem);
        }
        locks = std::make_unique<SlabLocks>(tensors);
    }
};

// For block (s,j,k) with k <= j and quadrature weight w, let
//   f = -w (2 - delta_jk) / 3,
//   E = f <A W, W + L/2>,
//   bar_W = A [2 f W + f L/2].
// L sums all six disconnected permutations. The connected and disconnected
// terms share one dressed tensor bank. Only the current batch needs K and
// its seed, each with nv^3 entries per block.
PointResult evaluate_point(const PreparedTensors& left,
                           const std::vector<const PreparedTensors*>& points,
                           const std::vector<double>& weights, size_t workspace_limit,
                           size_t requested_batch, std::vector<double>& point_energies,
                           std::vector<PointCotangents>* vjps, bool profile_right) {
    const double started = omp_get_wtime();
    const bool gradient = vjps != nullptr;
    const size_t no = left.no, nv = left.nv, ns = left.ns, cube = nv * nv * nv;
    if (points.empty() || points.size() != weights.size())
        throw std::invalid_argument("streaming triples: inconsistent quadrature points");
    for (size_t q = 0; q < points.size(); ++q)
        if (points[q]->no != no || points[q]->nv != nv || points[q]->ns != ns ||
            !std::isfinite(weights[q]))
            throw std::invalid_argument("streaming triples: invalid point dimensions or weight");
    if (!requested_batch || requested_batch > maximum_streaming_blocks)
        throw std::invalid_argument(
            "streaming triples: block_batch_size must be between 1 and 128");
    if (points.size() != 1 || points[0] != &left)
        throw std::invalid_argument("streaming triples: expected one shared tensor bank per point");
    const triples_layout layout(no, nv, ns);
    std::vector<std::unique_ptr<TensorBank>> banks;
    banks.push_back(std::make_unique<TensorBank>(left, layout, gradient));
    ConnectedPack packed(banks[0]->tensors, layout, false, true);
    RetainedAdjoints retained(banks[0]->tensors, layout, gradient);

    struct zero_task {
        double* data;
        size_t length;
    };

    std::vector<zero_task> zero_tasks;
    constexpr size_t panel = (2 * 1024 * 1024) / sizeof(double);
    if (gradient)
        for (auto& bank : banks)
            for (auto& t : bank->tensors)
                for (size_t first = 0; first < t.bar.n_elem; first += panel)
                    zero_tasks.push_back(
                        {t.bar.memptr() + first, std::min(panel, size_t(t.bar.n_elem) - first)});
    for (auto* values : {&retained.gv_swap, &retained.to_normal, &retained.to_swap})
        for (auto& t : *values)
            for (size_t first = 0; first < t.n_elem; first += panel)
                zero_tasks.push_back(
                    {t.memptr() + first, std::min(panel, size_t(t.n_elem) - first)});
    const auto blocks = occupied_blocks(no, ns);
    // Per-worker scratch and per-block storage share the workspace allowance.
    const size_t workspace_bytes = (8 * cube + 6 * no * nv * nv + 8 * nv * nv) * sizeof(double) +
                                   (gradient ? AdjointScratch::bytes(no, nv) : 0);
    const size_t block_bytes = cube * sizeof(double) * (gradient ? 2 : 1);
    // The caller combines its configurable workspace cap with available headroom.
    const size_t budget = workspace_limit;
    // Resident tensors and rank-four packing are separate from this budget.
    // Even a zero allowance keeps one worker and one occupied block.
    const size_t cache_budget = budget > workspace_bytes ? budget - workspace_bytes : 0;
    const size_t batch_size =
        std::min({requested_batch, blocks.size(),
                  std::max(size_t(1), cache_budget / std::max(size_t(1), block_bytes))});
    const size_t scratch_budget =
        budget > batch_size * block_bytes ? budget - batch_size * block_bytes : 0;
    int workers =
        int(std::min({size_t(omp_get_max_threads()), batch_size,
                      std::max(size_t(1), scratch_budget / std::max(size_t(1), workspace_bytes))}));
    workers = std::max(1, workers);
    PointResult result{};
    result.workspace_budget_bytes = budget;
    result.right_profile_enabled = profile_right;
    result.point_right_wall_seconds.resize(points.size(), 0.);
    result.point_right_batch_wall_seconds.resize(points.size());
    result.point_right_profiles.resize(points.size());
    std::vector<std::vector<SinglesProfile>> point_profiles(
        size_t(workers), std::vector<SinglesProfile>(points.size()));
    std::vector<double> energies(blocks.size() * points.size());
    std::vector<std::array<double, 3>> worker_times(size_t(workers), {0., 0., 0.});
    std::vector<std::array<std::array<double, 3>, 4>> grouped_profiles{size_t(workers)};
    std::vector<dense::Matrix> spin_cube(batch_size), connected_seed(gradient ? batch_size : 0);
    for (auto& value : spin_cube)
        value.set_size(cube);
    for (auto& value : connected_seed)
        value.set_size(cube);
    AdjointPlan plan;
    std::vector<size_t> calls(size_t(workers), 0);
    double stage_start = 0., point_start = 0.;
    double grouped_start = 0.;
    std::exception_ptr failure;
    std::mutex error_lock;
    std::atomic<bool> failed{false};
    auto record_failure = [&]() {
        std::lock_guard<std::mutex> guard(error_lock);
        if (!failure)
            failure = std::current_exception();
        failed = true;
    };
#pragma omp parallel num_threads(workers)
    {
        const size_t worker = size_t(omp_get_thread_num());
        auto& times = worker_times[worker];
#pragma omp single
        result.setup_threads = result.worker_threads = omp_get_num_threads();
#pragma omp for schedule(static, 1)
        for (size_t z = 0; z < zero_tasks.size(); ++z)
            std::fill_n(zero_tasks[z].data, zero_tasks[z].length, 0.);
        pack_connected_inputs(packed, banks[0]->tensors, nv);
        dense::Matrix raw, tmp;
        BlockWorkspace workspace;
        AdjointScratch grouped;
        try {
            raw.set_size(cube);
            tmp.set_size(cube);
            workspace.prepare(no, nv, gradient);
            if (gradient)
                grouped.prepare(no, nv);
        } catch (...) {
            record_failure();
        }
        for (size_t first = 0; first < blocks.size(); first += batch_size) {
            const size_t count = std::min(batch_size, blocks.size() - first);
#pragma omp single
            stage_start = omp_get_wtime();
#pragma omp for schedule(dynamic, 1)
            for (size_t b = 0; b < count; ++b) {
                if (failed)
                    continue;
                try {
                    const auto ijk = blocks[first + b];
                    const OrbitalIndices base = block_indices(ijk);
                    const double tick = omp_get_wtime();
                    build_connected(banks[0]->tensors, layout, base, packed, no, nv, raw, tmp,
                                    workspace);
                    triples_spin_into(spin_cube[b], raw, nv);
                    {
                        const double factor = -(ijk[1] == ijk[2] ? 1. : 2.) * weights[0] / 3.;
                        energies[first + b] = factor * dense::dot(raw, spin_cube[b]);
                        // Seed with 2 f W before adding the singles contribution.
                        if (gradient)
                            connected_seed[b] = 2. * factor * raw;
                    }
                    times[0] += omp_get_wtime() - tick;
                } catch (...) {
                    record_failure();
                }
            }
#pragma omp single
            {
                result.left_build_wall_seconds += omp_get_wtime() - stage_start;
                stage_start = omp_get_wtime();
            }
            for (size_t q = 0; q < points.size(); ++q) {
#pragma omp single
                point_start = omp_get_wtime();
                auto& point_profile = point_profiles[worker][q];
                auto* profile = profile_right ? &point_profile : nullptr;
                const ThreadUsage usage_start(profile_right);
#pragma omp for schedule(dynamic, 1) nowait
                for (size_t index = 0; index < count; ++index) {
                    if (failed)
                        continue;
                    try {
                        const auto b = blocks[first + index];
                        const OrbitalIndices base = block_indices(b);
                        const double tick = omp_get_wtime();
                        auto& selected_bank = *banks[0];
                        auto& bank = selected_bank.tensors;
                        auto& locks = *selected_bank.locks;
                        double energy = energies[first + index];
                        {
                            const double f = -(b[1] == b[2] ? 1. : 2.) * weights[q] / 3.;
                            // Accumulate f <K, L/2> and the four singles derivatives.
                            std::array<BlockSlices, 6> ops;
                            for (size_t p = 0; p < 6; ++p)
                                ops[p] = describe_slices(layout, permute(base, p, true), 1);
                            const std::array<SinglesSlices, 6> singles{{{bank, ops[0]},
                                                                        {bank, ops[1]},
                                                                        {bank, ops[2]},
                                                                        {bank, ops[3]},
                                                                        {bank, ops[4]},
                                                                        {bank, ops[5]}}};
                            for (size_t p = 0; p < 6; ++p) {
                                const auto& op = ops[p];
                                const size_t inverse = p == 1 ? 2 : p == 2 ? 1 : p;
#define CONTRACT_SINGLES(P)                                                                        \
    case P:                                                                                        \
        energy += gradient ? contract_singles<P, true>(spin_cube[index], singles[p], nv, f,        \
                                                       workspace, profile)                         \
                           : contract_singles<P, false>(spin_cube[index], singles[p], nv, f,       \
                                                        workspace, profile);                       \
        break
                                switch (inverse) {
                                    CONTRACT_SINGLES(0);
                                    CONTRACT_SINGLES(1);
                                    CONTRACT_SINGLES(2);
                                    CONTRACT_SINGLES(3);
                                    CONTRACT_SINGLES(4);
                                    CONTRACT_SINGLES(5);
                                }
#undef CONTRACT_SINGLES
                                if (gradient)
                                    store_singles_bars(bank, op, nv, workspace, locks, profile);
                            }
                            if (gradient)
                                add_singles_seed(connected_seed[index], singles, nv, f);
                        }
                        energies[(first + index) * points.size() + q] = energy;
                        const double elapsed = omp_get_wtime() - tick;
                        times[1] += elapsed;
                        point_profile.worker_seconds += elapsed;
                        ++point_profile.blocks;
                    } catch (...) {
                        record_failure();
                    }
                }
                const double barrier_start = profile_right ? omp_get_wtime() : 0.;
#pragma omp barrier
                if (profile_right) {
                    point_profile.barrier_seconds += omp_get_wtime() - barrier_start;
                    ThreadUsage(true).accumulate(usage_start, point_profile);
                }
#pragma omp single
                {
                    const double elapsed = omp_get_wtime() - point_start;
                    result.point_right_wall_seconds[q] += elapsed;
                    result.point_right_batch_wall_seconds[q].push_back(elapsed);
                    result.right_wall_seconds += elapsed;
                }
            }
#pragma omp single
            stage_start = omp_get_wtime();
            if (gradient) {
                // Reuse K for bar_W and the seed buffer for its (ab) transpose.
#pragma omp for schedule(dynamic, 1)
                for (size_t b = 0; b < count; ++b) {
                    if (failed)
                        continue;
                    const double tick = omp_get_wtime();
                    triples_spin_into(spin_cube[b], connected_seed[b], nv);
                    for (size_t a = 0; a < nv; ++a)
                        for (size_t c = 0; c < nv; ++c)
                            std::copy_n(spin_cube[b].memptr() + (c * nv + a) * nv, nv,
                                        connected_seed[b].memptr() + (a * nv + c) * nv);
                    times[2] += omp_get_wtime() - tick;
                }
#pragma omp single
                {
                    result.grouped_spin_wall_seconds += omp_get_wtime() - stage_start;
                    grouped_start = omp_get_wtime();
                    try {
                        if (!failed) {
                            plan =
                                plan_adjoint(banks[0]->tensors, layout, blocks, first, count, nv);
                            result.grouped_adjoint_groups += plan.groups.size();
                            result.grouped_adjoint_max_terms =
                                std::max(result.grouped_adjoint_max_terms, plan.largest_group);
                        }
                    } catch (...) {
                        record_failure();
                    }
                    result.grouped_plan_wall_seconds += omp_get_wtime() - grouped_start;
                    grouped_start = omp_get_wtime();
                }
#pragma omp for schedule(dynamic, 1)
                for (size_t j = 0; j < plan.jobs.size(); ++j) {
                    if (failed)
                        continue;
                    try {
                        const double tick = omp_get_wtime();
                        const auto& job = plan.jobs[j];
                        const auto& group = plan.groups[job.group];
                        auto* gp =
                            profile_right ? &grouped_profiles[worker][size_t(group.kind)] : nullptr;
                        if (group.kind == AdjointKind::gv)
                            calls[worker] += accumulate_tiled_adjoint<AdjointKind::gv>(
                                group, job, plan, banks[0]->tensors, retained, spin_cube,
                                connected_seed, no, nv, gp);
                        else if (group.kind == AdjointKind::to)
                            calls[worker] += accumulate_tiled_adjoint<AdjointKind::to>(
                                group, job, plan, banks[0]->tensors, retained, spin_cube,
                                connected_seed, no, nv, gp);
                        else
                            calls[worker] += accumulate_matrix_adjoint(
                                group, plan, banks[0]->tensors, packed, spin_cube, connected_seed,
                                no, nv, workspace, grouped, gp);
                        times[2] += omp_get_wtime() - tick;
                    } catch (...) {
                        record_failure();
                    }
                }
#pragma omp single
                result.grouped_jobs_wall_seconds += omp_get_wtime() - grouped_start;
            }
#pragma omp single
            result.left_reverse_wall_seconds += gradient ? omp_get_wtime() - stage_start : 0.;
        }
        if (gradient) {
#pragma omp single
            stage_start = omp_get_wtime();
            retained.commit(banks[0]->tensors, no, nv);
#pragma omp single
            {
                result.grouped_commit_wall_seconds = omp_get_wtime() - stage_start;
                result.left_reverse_wall_seconds += result.grouped_commit_wall_seconds;
            }
        }
    }
    if (failure)
        std::rethrow_exception(failure);
    point_energies.assign(points.size(), 0.);
    for (size_t i = 0; i < blocks.size(); ++i)
        for (size_t q = 0; q < points.size(); ++q)
            point_energies[q] += energies[i * points.size() + q];
    for (double e : point_energies)
        result.energy += e;
    if (!std::isfinite(result.energy))
        throw std::runtime_error("streaming triples: nonfinite energy");
    for (const auto& t : worker_times) {
        result.left_build_worker_seconds += t[0];
        result.right_worker_seconds += t[1];
        result.left_reverse_worker_seconds += t[2];
    }
    for (const auto& worker : point_profiles)
        for (size_t q = 0; q < points.size(); ++q) {
            const auto& src = worker[q];
            auto& dst = result.point_right_profiles[q];
            dst.worker_seconds += src.worker_seconds;
            dst.cpu_seconds += src.cpu_seconds;
            dst.barrier_seconds += src.barrier_seconds;
            dst.blocks += src.blocks;
            dst.minor_faults += src.minor_faults;
            dst.major_faults += src.major_faults;
            dst.voluntary_switches += src.voluntary_switches;
            dst.involuntary_switches += src.involuntary_switches;
            for (size_t i = 0; i < src.seconds.size(); ++i)
                dst.seconds[i] += src.seconds[i];
            for (size_t i = 0; i < 8; ++i) {
                dst.lock_wait[i] += src.lock_wait[i];
                dst.store[i] += src.store[i];
                dst.lock_calls[i] += src.lock_calls[i];
            }
        }
    result.deterministic_blocks = blocks.size();
    result.deterministic_workspace_bytes = workspace_bytes * size_t(result.worker_threads);
    result.numerator_cache_peak_bytes = block_bytes * batch_size;
    result.occupied_block_batch_size = batch_size;
    result.occupied_block_batches = (blocks.size() + batch_size - 1) / batch_size;
    for (size_t c : calls)
        result.grouped_adjoint_gemm_calls += c;
    for (const auto& p : grouped_profiles)
        for (size_t k = 0; k < 4; ++k)
            for (size_t s = 0; s < 3; ++s)
                result.grouped_profile_seconds[k][s] += p[k][s];
    result.rank_four_packing_bytes = packed.bytes() + retained.bytes();
    for (const auto& bank : banks)
        for (const auto& t : bank->tensors)
            result.resident_tensor_bytes += (t.value.n_elem + t.bar.n_elem) * sizeof(double);
    result.resident_tensor_bytes += packed.bytes() + retained.bytes();
    if (gradient) {
        vjps->resize(banks.size());
        for (size_t q = 0; q < banks.size(); ++q) {
            auto& out = (*vjps)[q].prepared;
            out.reserve(layout.tensors.size());
            for (auto& t : banks[q]->tensors)
                out.push_back(std::move(t.bar));
        }
        result.reverse_buffer_bytes = result.deterministic_workspace_bytes;
    }
    result.elapsed_seconds = omp_get_wtime() - started;
    return result;
}

// Python arrays and checkpoint-compatible bindings

struct InputArray {
    py::array array;
    py::buffer_info info;
    std::string name;

    InputArray(py::handle value, const char* label, int rank) : name(label) {
        if (!py::isinstance<py::array>(value))
            throw py::type_error(name + " must be a NumPy float64 array");
        array = py::reinterpret_borrow<py::array>(value);
        if (!array.dtype().is(py::dtype::of<double>()))
            throw py::type_error(name + " must have real float64 dtype");
        info = array.request();
        if (info.ndim != rank)
            throw py::value_error(name + " has incorrect rank");
    }

    py::ssize_t size(size_t axis) const { return info.shape[axis]; }

    double get(std::initializer_list<py::ssize_t> index) const {
        const char* ptr = static_cast<const char*>(info.ptr);
        size_t axis = 0;
        for (auto i : index)
            ptr += i * info.strides[axis++];
        double value;
        std::memcpy(&value, ptr, sizeof(value));
        if (!std::isfinite(value))
            throw py::value_error(name + " must contain finite values");
        return value;
    }

    void shape(std::initializer_list<py::ssize_t> expected) const {
        size_t axis = 0;
        for (auto length : expected)
            if (size(axis++) != length)
                throw py::value_error(name + " has inconsistent dimensions");
    }
};

std::uint64_t unsigned_integer(py::handle value, const char* name) {
    if (PyBool_Check(value.ptr()) || !PyIndex_Check(value.ptr()))
        throw py::type_error(std::string(name) + " must be an integer");
    auto integer = py::reinterpret_steal<py::object>(PyNumber_Index(value.ptr()));
    if (!integer)
        throw py::error_already_set();
    const auto number = PyLong_AsUnsignedLongLong(integer.ptr());
    if (PyErr_Occurred())
        throw py::error_already_set();
    return number;
}

struct PreparedInput {
    PreparedTensors value;
    std::vector<py::array_t<double, py::array::c_style>> owners;

    explicit PreparedInput(py::tuple values) {
        if (values.size() != 26)
            throw py::value_error("stable triples: expected 26 tensors");
        InputArray t1(values[0], "t1", 2), selected(values[8], "selected ovvv", 4);
        if (t1.size(0) <= 0 || t1.size(1) <= 0 || selected.size(0) <= 0 ||
            selected.size(0) > t1.size(0))
            throw py::value_error("stable triples: invalid dimensions");
        value.no = size_t(t1.size(0));
        value.nv = size_t(t1.size(1));
        value.ns = size_t(selected.size(0));
        const ccsd_native::triples::triples_layout layout(value.no, value.nv, value.ns);
        owners.reserve(values.size());
        value.tensors.reserve(values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            const auto& spec = layout.tensors[i];
            InputArray input(values[i], "prepared tensor", int(spec.rank));
            for (size_t d = 0; d < spec.rank; ++d)
                if (input.size(d) != py::ssize_t(spec.dims[d]))
                    throw py::value_error("stable triples: inconsistent tensor shape");
            owners.push_back(py::array_t<double, py::array::c_style>::ensure(values[i]));
            const auto& a = owners.back();
            if (!a)
                throw py::value_error("stable triples: invalid array");
            for (py::ssize_t j = 0; j < a.size(); ++j)
                if (!std::isfinite(a.data()[j]))
                    throw py::value_error("stable triples: nonfinite tensor");
            value.tensors.emplace_back(const_cast<double*>(a.data()), size_t(a.size()), false,
                                       true);
        }
    }
};

// Existing Python diagnostics call the point timing and team size "sampling".
py::dict point_diagnostics(const PointResult& result) {
    py::dict out;
    out["energy"] = result.energy;
    out["sampling_seconds"] = result.elapsed_seconds;
    out["sampling_threads"] = result.worker_threads;
    out["setup_threads"] = result.setup_threads;
    out["resident_tensor_bytes"] = result.resident_tensor_bytes;
    out["reverse_buffer_bytes"] = result.reverse_buffer_bytes;
    out["deterministic_blocks"] = result.deterministic_blocks;
    out["deterministic_workspace_bytes"] = result.deterministic_workspace_bytes;
    out["workspace_budget_bytes"] = result.workspace_budget_bytes;
    return out;
}

py::tuple owned_prepared_bars(PointCotangents& bars,
                              const ccsd_native::triples::triples_layout& layout) {
    py::tuple out(layout.tensors.size());
    for (size_t i = 0; i < layout.tensors.size(); ++i) {
        const auto& spec = layout.tensors[i];
        auto owner = std::make_unique<dense::Matrix>(std::move(bars.prepared[i]));
        auto* ptr = owner.get();
        py::capsule lifetime(ptr, [](void* p) { delete static_cast<dense::Matrix*>(p); });
        owner.release();
        out[i] = py::array_t<double>(
            std::vector<py::ssize_t>(spec.dims.begin(), spec.dims.begin() + spec.rank),
            ptr->memptr(), lifetime);
    }
    return out;
}

} // namespace

void bind_point(py::module_& module) {
    module.attr("TRIPLES_DETERMINISTIC_BLOCKS") = true;
    module.attr("TRIPLES_DIAGONAL_VIRTUAL_DRESSING") = true;
    module.attr("TRIPLES_DIAGONAL_OCCUPIED_DRESSING") = true;
    // Existing callers and checkpoints use the exact flag names, function
    // name and version below. Change the version for algorithm changes only.
    module.attr("TRIPLES_VERSION") =
        "stc_triples:stable-external-legs:deterministic-blocks-v3:quadrature-reuse-v1"
        ":diagonal-virtual-v1:shared-dressing-v3:fused-cubes-v1:direct-L-v1:dynamic-blocks-v1"
        ":reverse-memory-v3:fused-singles-adjoint-v1:original-lis-occupied-v1"
        ":returned-bars-reserve-v1:streaming-quartic-memory-v1:one-permutation-left-v1"
        ":grouped-adjoint-128-v1:point-profile-v1:diagonal-occupied-v1:mrcc-partition-v1"
        ":mrcc-singles-only-v2:retained-t2-v1:grouped-profile-v1:blocked-group-pack-v1"
        ":direct-adjoint-layouts-v1:t2v-kblocked-v1:mrcc-deterministic-only-v1";
    module.attr("TRIPLES_QUADRATURE_STREAMING") = true;
    module.attr("TRIPLES_GROUPED_ADJOINT") = true;
    module.attr("TRIPLES_RIGHT_PROFILE") = true;
    module.attr("TRIPLES_MAX_STREAMING_BLOCKS") = maximum_streaming_blocks;
    module.attr("TRIPLES_MRCC_PARTITION") = true;
    module.attr("TRIPLES_PROJECTED_GV_PACK") = true;
    module.attr("TRIPLES_CONFIGURABLE_WORKSPACE") = true;
    module.def(
        "triples_mrcc_point",
        [](py::tuple values, double weight, bool with_grad, py::handle workspace_limit,
           py::handle block_batch_size, bool profile_grouped) {
            PreparedInput input(values);
            const auto budget = unsigned_integer(workspace_limit, "workspace_limit_bytes");
            const auto batch = unsigned_integer(block_batch_size, "block_batch_size");
            PointResult result;
            std::vector<PointCotangents> bars;
            std::vector<double> energies;
            {
                py::gil_scoped_release release;
                result = evaluate_point(input.value, {&input.value}, {weight}, size_t(budget),
                                        size_t(batch), energies, with_grad ? &bars : nullptr,
                                        profile_grouped);
            }
            auto out = point_diagnostics(result);
            out["connected_build_blocks"] = result.deterministic_blocks;
            out["connected_gemm_calls"] = 12 * result.deterministic_blocks;
            out["numerator_cache_peak_bytes"] = result.numerator_cache_peak_bytes;
            out["rank_four_packing_bytes"] = result.rank_four_packing_bytes;
            out["occupied_block_batch_size"] = result.occupied_block_batch_size;
            out["occupied_block_batches"] = result.occupied_block_batches;
            out["grouped_adjoint_gemm_calls"] = result.grouped_adjoint_gemm_calls;
            out["connected_build_seconds"] = result.left_build_wall_seconds;
            out["singles_seconds"] = result.right_wall_seconds;
            out["connected_reverse_seconds"] = result.left_reverse_wall_seconds;
            out["grouped_profile_enabled"] = profile_grouped;
            out["grouped_profile_worker_seconds"] = result.grouped_profile_seconds;
            out["grouped_spin_wall_seconds"] = result.grouped_spin_wall_seconds;
            out["grouped_plan_wall_seconds"] = result.grouped_plan_wall_seconds;
            out["grouped_jobs_wall_seconds"] = result.grouped_jobs_wall_seconds;
            out["grouped_commit_wall_seconds"] = result.grouped_commit_wall_seconds;
            if (with_grad)
                out["cotangents"] = owned_prepared_bars(
                    bars[0], ccsd_native::triples::triples_layout(input.value.no, input.value.nv,
                                                                  input.value.ns));
            return out;
        },
        py::arg("values"), py::arg("weight") = 1., py::kw_only(), py::arg("with_grad") = false,
        py::arg("workspace_limit_bytes") = size_t(16) * 1024 * 1024 * 1024,
        py::arg("block_batch_size") = 128, py::arg("profile_grouped") = false);
}
}} // namespace ccsd_native::triples
