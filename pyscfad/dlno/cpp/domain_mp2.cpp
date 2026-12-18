// Copyright 2026 The PySCFAD Authors (Apache-2.0).
// Selected-domain MP2 energy, occupied and virtual LIS matrices (D or W),
// and their reverse derivatives with respect to the Fock blocks and DF factors.
#include "tensor.h"
#include <pybind11/stl.h>
#include <cmath>

namespace ccsd_native { namespace dw {

// Column-major matrix. Views share storage and keep the parent column
// stride ld unless explicitly reshaped. Offsets and strides count doubles.
struct M {
    T storage;
    Index rows = 0, cols = 0, ld = 0;
    double* p = nullptr;
    M() = default;

    M(Index r, Index c, bool zero = false)
        : storage(std::vector<Index>{c, r}), rows(r), cols(c), ld(r), p(storage.p) {
        if (zero)
            clear();
    }

    M view(Index r, Index c, Index first = 0, Index leading = 0) const {
        M x = *this;
        x.rows = r;
        x.cols = c;
        x.p = p + first;
        x.ld = leading ? leading : ld;
        return x;
    }

    M columns(Index first, Index count) const { return view(rows, count, first * ld); }

    M row_panel(Index first, Index count) const { return view(count, cols, first); }

    double& operator()(Index i, Index j) const { return p[i + j * ld]; }

    void clear() {
#pragma omp parallel for if (!omp_in_parallel() && rows * cols > 65536) schedule(static)
        for (Index j = 0; j < cols; ++j)
            std::fill_n(p + j * ld, rows, 0.);
    }
};

int bi(Index n) {
    if (n < 0 || n > INT_MAX)
        throw std::overflow_error("W matrix exceeds SciPy BLAS integer range");
    return int(n);
}

void product(const M& a, const M& b, M c, char ta = 'N', char tb = 'N', double alpha = 1.,
             double beta = 0.) {
    const int m = bi(c.rows), n = bi(c.cols), k = bi(ta == 'N' ? a.cols : a.rows);
    if (c.rows != (ta == 'N' ? a.rows : a.cols) || c.cols != (tb == 'N' ? b.cols : b.rows) ||
        k != (tb == 'N' ? b.rows : b.cols))
        throw std::invalid_argument("W GEMM shape mismatch");
    if (!m || !n)
        return;
    if (!k) {
        for (Index j = 0; j < c.cols; ++j)
            for (Index i = 0; i < c.rows; ++i)
                c(i, j) = beta == 0. ? 0. : beta * c(i, j);
        return;
    }
    int lda = bi(a.ld), ldb = bi(b.ld), ldc = bi(c.ld), mm = m, nn = n, kk = k;
    // Inside a parallel region the caller has already distributed the products.
    if (omp_in_parallel())
        blas(&ta, &tb, &mm, &nn, &kk, &alpha, a.p, &lda, b.p, &ldb, &beta, c.p, &ldc);
    else
        parallel_gemm(ta, tb, m, n, k, a.p, lda, b.p, ldb, c.p, ldc, alpha, beta);
}

M multiply(const M& a, const M& b, char ta = 'N', char tb = 'N') {
    M c(ta == 'N' ? a.rows : a.cols, tb == 'N' ? b.cols : b.rows);
    product(a, b, c, ta, tb);
    return c;
}

void add(M a, const M& b, double scale = 1.) {
    if (a.rows != b.rows || a.cols != b.cols)
        throw std::invalid_argument("W add shape mismatch");
#pragma omp parallel for if (!omp_in_parallel() && a.rows * a.cols > 65536) schedule(static)
    for (Index j = 0; j < a.cols; ++j)
        for (Index i = 0; i < a.rows; ++i)
            a(i, j) += scale * b(i, j);
}

void copy(M to, const M& from) {
    for (Index j = 0; j < to.cols; ++j)
        std::copy_n(from.p + j * from.ld, to.rows, to.p + j * to.ld);
}

void symmetrize(M x) {
#pragma omp parallel for if (!omp_in_parallel() && x.rows * x.cols > 65536) schedule(static)
    for (Index j = 0; j < x.cols; ++j)
        for (Index i = 0; i < j; ++i)
            x(i, j) = x(j, i) = .5 * (x(i, j) + x(j, i));
}

// The spin sum S(X) = 2 X - X^T is its own adjoint.
M spin(const M& a) {
    M b(a.rows, a.cols);
    for (Index j = 0; j < a.cols; ++j)
        for (Index i = 0; i < a.rows; ++i)
            b(i, j) = 2 * a(i, j) - a(j, i);
    return b;
}

M from_c(const double* a, Index r, Index c) {
    M out(r, c);
    // Pack a row-major Python array into column-major storage in tiles.
#pragma omp parallel for collapse(2) if (!omp_in_parallel()) schedule(static)
    for (Index j = 0; j < c; j += 64)
        for (Index i = 0; i < r; i += 64)
            for (Index y = j; y < std::min(j + 64, c); ++y)
                for (Index x = i; x < std::min(i + 64, r); ++x)
                    out(x, y) = a[x * c + y];
    return out;
}

Array array(const M& a) {
    Array out({a.rows, a.cols});
    double* p = out.mutable_data();
    {
        py::gil_scoped_release release;
#pragma omp parallel for collapse(2) schedule(static)
        for (Index j = 0; j < a.cols; j += 64)
            for (Index i = 0; i < a.rows; i += 64)
                for (Index y = j; y < std::min(j + 64, a.cols); ++y)
                    for (Index x = i; x < std::min(i + 64, a.rows); ++x)
                        p[x * a.cols + y] = a(x, y);
    }
    return out;
}

// Transform symmetric blocks to the eigenbasis (U^T X U) or back (U X U^T).
M frame(const M& x, const M& u, bool inward) {
    M result = inward ? multiply(multiply(u, x, 'T'), u) : multiply(multiply(u, x), u, 'N', 'T');
    symmetrize(result);
    return result;
}

// Pull back exp(c (F - shift I)) in the eigenbasis of F. Multiply each
// symmetric seed entry by the divided difference c (exp(x) - exp(y))/(x - y),
// using its continuous limit c exp(x) at equal eigenvalues.
M divided(const double* eigen, Index n, double coefficient, double shift, const M& seed) {
    M out(n, n);
#pragma omp parallel for if (!omp_in_parallel() && n * n > 65536) schedule(static)
    for (Index j = 0; j < n; ++j)
        for (Index i = 0; i < n; ++i) {
            const double x = coefficient * (eigen[i] - shift), y = coefficient * (eigen[j] - shift),
                         gap = std::abs(x - y);
            out(i, j) = coefficient * std::exp(std::max(x, y)) *
                        (gap == 0 ? 1. : -std::expm1(-gap) / gap) * .5 * (seed(i, j) + seed(j, i));
        }
    return out;
}

// B_i(P,a) is a density-fitting (DF) block for occupied i, auxiliary P
// and virtual a. Rotate the virtual axis once to the Fvv eigenbasis.
// For each Laplace node t, cache the occupied matrix O and virtual scales V
//     O = Uo diag(exp( t (eo - shift))) Uo^T
//     V =    diag(exp(-t (ev - shift)))
// The common shift cancels in each dressed factor C_i = (sum_k B_k O_ki) V.
struct Propagator {
    Index no, nv, np;
    M b, uo, uv;
    const double *eo, *ev, *roots;
    double shift;
    std::vector<M> occupied;
    std::vector<std::vector<double>> scales;

    Propagator(const Array& factors, const Array& occ_vectors, const Array& vir_vectors,
               const Array& occ_energies, const Array& vir_energies, const Array& nodes)
        : no(factors.shape(1)), nv(factors.shape(2)), np(factors.shape(0)),
          b(from_c(factors.data(), np, no * nv)), uo(from_c(occ_vectors.data(), no, no)),
          uv(from_c(vir_vectors.data(), nv, nv)), eo(occ_energies.data()), ev(vir_energies.data()),
          roots(nodes.data()), shift(.5 * (eo[no - 1] + ev[0])) {
        rotate(b, b, true);
        for (Index l = 0; l < nodes.size(); ++l) {
            M scaled(no, no);
            for (Index j = 0; j < no; ++j)
                for (Index i = 0; i < no; ++i)
                    scaled(i, j) = uo(i, j) * std::exp(roots[l] * (eo[j] - shift));
            occupied.push_back(multiply(scaled, uo, 'N', 'T'));
            scales.emplace_back(nv);
            for (Index a = 0; a < nv; ++a)
                scales.back()[a] = std::exp(-roots[l] * (ev[a] - shift));
        }
    }

    void rotate(const M& input, M output, bool inward) const {
        const Index panel = std::max<Index>(1, 8 * 1024 * 1024 / (8 * nv)),
                    count = (np + panel - 1) / panel;
#pragma omp parallel for schedule(static)
        for (Index task = 0; task < no * count; ++task) {
            const Index first = (task % count) * panel, n = std::min(np - first, panel),
                        i = task / count;
            M temp(n, nv);
            product(input.columns(i * nv, nv).row_panel(first, n), uv, temp, 'N',
                    inward ? 'N' : 'T');
            copy(output.columns(i * nv, nv).row_panel(first, n), temp);
        }
    }

    void apply_occupied(Index point, M c) const {
        // Fold P and a into one row index, leaving occupied orbitals as columns.
        const M input = b.view(np * nv, no, 0, np * nv), out = c.view(np * nv, no, 0, np * nv);
        const Index panel = std::max<Index>(1, 2 * 1024 * 1024 / (8 * no));
#pragma omp parallel for schedule(static)
        for (Index first = 0; first < input.rows; first += panel) {
            const Index n = std::min(panel, input.rows - first);
            product(input.row_panel(first, n), occupied[point], out.row_panel(first, n));
        }
    }

    void apply(Index point, M c) const {
        apply_occupied(point, c);
#pragma omp parallel for schedule(static)
        for (Index j = 0; j < no * nv; ++j) {
            const double factor = scales[point][j % nv];
#pragma omp simd
            for (Index p = 0; p < np; ++p)
                c(p, j) *= factor;
        }
    }

    void reverse(Index point, M scratch, const M& dressed_bar, M foo_bar, M fvv_bar,
                 M factors_bar) const {
        // A bar denotes a cotangent. For Y_i = sum_k B_k O_ki and C_i = Y_i V,
        // accumulate V_bar = sum_i Y_i^T C_bar_i before overwriting Y_i in
        // scratch with Y_bar_i = C_bar_i V.
        apply_occupied(point, scratch);
        M vir_exp_bar(nv, nv, true);
#pragma omp parallel
        {
            M local(nv, nv, true);
#pragma omp for schedule(static)
            for (Index i = 0; i < no; ++i) {
                M y_i = scratch.columns(i * nv, nv),
                  dressed_i_bar = dressed_bar.columns(i * nv, nv);
                product(y_i, dressed_i_bar, local, 'T', 'N', 1., 1.);
                for (Index a = 0; a < nv; ++a) {
                    const double scale = scales[point][a];
#pragma omp simd
                    for (Index p = 0; p < np; ++p)
                        y_i(p, a) = dressed_i_bar(p, a) * scale;
                }
            }
#pragma omp critical(dw_virtual_gram)
            add(vir_exp_bar, local);
        }

        // With (P,a) flattened, O_bar = B^T Y_bar and B_bar += Y_bar O.
        M occ_exp_bar(no, no, true);
        const M input = b.view(np * nv, no, 0, np * nv),
                y_bar = scratch.view(np * nv, no, 0, np * nv),
                out = factors_bar.view(np * nv, no, 0, np * nv);
        const Index panel = std::max<Index>(1, 2 * 1024 * 1024 / (8 * no));
#pragma omp parallel
        {
            M local(no, no, true);
#pragma omp for schedule(static)
            for (Index first = 0; first < y_bar.rows; first += panel) {
                const Index n = std::min(panel, y_bar.rows - first);
                product(input.row_panel(first, n), y_bar.row_panel(first, n), local, 'T', 'N', 1.,
                        1.);
                product(y_bar.row_panel(first, n), occupied[point], out.row_panel(first, n), 'N',
                        'N', 1., 1.);
            }
#pragma omp critical(dw_occupied_gram)
            add(occ_exp_bar, local);
        }

        add(foo_bar,
            frame(divided(eo, no, roots[point], shift, frame(occ_exp_bar, uo, true)), uo, false));
        add(fvv_bar, divided(ev, nv, -roots[point], shift, vir_exp_bar));
    }
};

// Sequential selection retains the two factors of the virtual contraction
// until the occupied subspace is known. The cached rotation is Uv.
struct Sequential {
    std::vector<M> amplitudes, grams;
    M rotation;
    Index no = 0, nv = 0;
    bool consumed = false;
};

struct Result {
    std::vector<M> wo, wv;
    std::vector<double> energies;
    M fo, fv, b;
    std::map<std::string, double> times;
    std::shared_ptr<Sequential> sequential;
};

// For each occupied target i = targets[s], j runs over all occupied partners.
// Column j of T or H stores entry (a,b) of its virtual block at row a + nv*b.
//     G_j = B_i^T B_j
//     T_j = -sum_l w_l C_i(t_l)^T C_j(t_l)
//     E_i = sum_j <T_j, S(G_j)>  (Frobenius inner product)
// For W use H_j = S(G_j). For D use H_j = S(T_j). In either case
//     occupied = sym(T^T H)
//     virtual  = sym(sum_j (T_j H_j^T + T_j^T H_j) / 2)
// where sym(X) = (X + X^T) / 2. Sum over targets unless per_target is set.
Result evaluate(const Array& factors, const Array& occ_vectors, const Array& vir_vectors,
                const Array& occ_energies, const Array& vir_energies, const Array& nodes,
                const Array& weights, const std::vector<Index>& targets, const Array& energy_bars,
                const Array& occupied_bars, const Array& virtual_bars, bool per_target,
                bool sequential, bool density, bool energy_only, const Array& rotation,
                const py::object& rotation_pullback) {
    const double start = omp_get_wtime();
    Result out;
    for (const auto* key :
         {"propagation_seconds", "amplitude_seconds", "contraction_seconds", "seed_seconds",
          "reverse_seconds", "reverse_factor_seconds", "amplitude_vjp_seconds",
          "propagator_vjp_seconds", "propagation_allocation_seconds",
          "propagation_occupied_seconds", "propagation_virtual_seconds", "spin_seconds",
          "occupied_density_seconds", "bare_gram_worker_seconds", "occupied_w_worker_seconds",
          "virtual_w_worker_seconds", "virtual_energy_seconds"})
        out.times[key] = 0.;
    const Index no = factors.shape(1), nv = factors.shape(2), np = factors.shape(0), vv = nv * nv,
                nt = targets.size();
    const bool reverse = energy_bars.size() != 0;
    const bool sequential_reverse = reverse && rotation.ndim() == 2;
    out.energies.resize(per_target ? nt : 1, 0.);
    Propagator dress(factors, occ_vectors, vir_vectors, occ_energies, vir_energies, nodes);
    out.times["eigensystem_layout_seconds"] = omp_get_wtime() - start;

    // Store nt*no*nv^2 amplitudes and reuse np*no*nv dressed factors across
    // nodes. Python batches scalar targets to bound the amplitude storage.
    // Each node requires nt*no products of shape (nv,np) by (np,nv).
    std::vector<M> amplitudes, bar_amplitudes;
    for (Index s = 0; s < nt; ++s)
        amplitudes.emplace_back(vv, no, true);
    M dressed(np, no * nv);
    for (Index l = 0; l < nodes.size(); ++l) {
        double tick = omp_get_wtime();
        dress.apply(l, dressed);
        out.times["propagation_seconds"] += omp_get_wtime() - tick;
        tick = omp_get_wtime();
#pragma omp parallel for schedule(static)
        for (Index task = 0; task < nt * no; ++task) {
            const Index s = task / no, j = task % no;
            product(dressed.columns(targets[s] * nv, nv), dressed.columns(j * nv, nv),
                    amplitudes[s].view(nv, nv, j * vv, nv), 'T', 'N', -weights.data()[l], 1.);
        }
        out.times["amplitude_seconds"] += omp_get_wtime() - tick;
    }

    if (reverse) {
        out.fo = M(no, no, true);
        out.fv = M(nv, nv, true);
        out.b = M(np, no * nv, true);
        for (Index s = 0; s < nt; ++s)
            bar_amplitudes.emplace_back(vv, no, true);
    } else {
        if (!energy_only)
            for (Index s = 0; s < (per_target ? nt : 1); ++s) {
                out.wo.emplace_back(no, no, true);
                out.wv.emplace_back(nv, nv, true);
            }
        if (sequential) {
            out.sequential = std::make_shared<Sequential>();
            out.sequential->no = no;
            out.sequential->nv = nv;
            out.sequential->rotation = dress.uv;
        }
    }

    // In sequential reverse, first pull the virtual seed through T' = T U
    // and H' = H U. The occupied selection depends on all targets, so sum
    // U_bar = T^T T'_bar + H^T H'_bar over targets before calling Python
    // once for the selection's contribution to the occupied seed.
    std::vector<M> sequential_spin, projected_spin_bars;
    M selection_bar, sequential_rotation;
    if (sequential_reverse) {
        const double tick = omp_get_wtime();
        const Index nr = rotation.shape(1);
        sequential_rotation = from_c(rotation.data(), no, nr);
        const M& occupied_rotation = sequential_rotation;
        M rotation_bar(no, nr, true);
        for (Index s = 0; s < nt; ++s) {
            M spin_blocks(vv, no);
            const M target_factors = dress.b.columns(targets[s] * nv, nv);
#pragma omp parallel for schedule(static)
            for (Index j = 0; j < no; ++j)
                copy(spin_blocks.view(nv, nv, j * vv, nv),
                     spin(density ? amplitudes[s].view(nv, nv, j * vv, nv)
                                  : multiply(target_factors, dress.b.columns(j * nv, nv), 'T')));
            M projected_t = multiply(amplitudes[s], occupied_rotation),
              projected_spin = multiply(spin_blocks, occupied_rotation);
            M projected_t_bar(vv, nr), projected_spin_bar(vv, nr);
            M seed = frame(from_c(virtual_bars.data() + s * vv, nv, nv), dress.uv, true);
            // For symmetric seed A, T'_bar_j = (A H'_j + H'_j A) / 2.
            // Exchange T' and H' to get H'_bar_j.
#pragma omp parallel for schedule(static)
            for (Index j = 0; j < nr; ++j) {
                const M tj = projected_t.view(nv, nv, j * vv, nv),
                        spin_j = projected_spin.view(nv, nv, j * vv, nv);
                M tj_bar = projected_t_bar.view(nv, nv, j * vv, nv),
                  spin_j_bar = projected_spin_bar.view(nv, nv, j * vv, nv);
                product(seed, spin_j, tj_bar, 'N', 'N', .5);
                product(spin_j, seed, tj_bar, 'N', 'N', .5, 1.);
                product(seed, tj, spin_j_bar, 'N', 'N', .5);
                product(tj, seed, spin_j_bar, 'N', 'N', .5, 1.);
            }
            product(amplitudes[s], projected_t_bar, rotation_bar, 'T', 'N', 1., 1.);
            product(spin_blocks, projected_spin_bar, rotation_bar, 'T', 'N', 1., 1.);
            product(projected_t_bar, occupied_rotation, bar_amplitudes[s], 'N', 'T');
            sequential_spin.push_back(std::move(spin_blocks));
            // Keep H'_bar at rank nr until this target needs H_bar = H'_bar U^T.
            projected_spin_bars.push_back(std::move(projected_spin_bar));
        }
        out.times["sequential_seed_seconds"] = omp_get_wtime() - tick;

        const double selection_start = omp_get_wtime();
        {
            py::gil_scoped_acquire acquire;
            Array correction = rotation_pullback(array(rotation_bar)).cast<Array>();
            shape_is(T{Input(correction)}, {no, no});
            selection_bar = from_c(correction.data(), no, no);
        }
        symmetrize(selection_bar);
        out.times["occupied_selection_pullback_seconds"] = omp_get_wtime() - selection_start;
    }

    const double contractions = omp_get_wtime();
    for (Index s = 0; s < nt; ++s) {
        const M& t = amplitudes[s];
        const M target_factors = dress.b.columns(targets[s] * nv, nv);
        M spin_blocks, spin_bars, occ_seed, vir_seed;
        bool occupied_active = false, virtual_active = false;
        if (reverse) {
            occ_seed = from_c(occupied_bars.data() + s * no * no, no, no);
            symmetrize(occ_seed);
            if (sequential_reverse)
                add(occ_seed, selection_bar);
            // E_i = trace(W_occ), so the energy seed adds to the diagonal.
            if (!density)
                for (Index i = 0; i < no; ++i)
                    occ_seed(i, i) += energy_bars.data()[s];
            for (Index j = 0; j < no * no; ++j)
                occupied_active |= occ_seed.p[j] != 0.;
            if (!sequential_reverse) {
                vir_seed = frame(from_c(virtual_bars.data() + s * vv, nv, nv), dress.uv, true);
                for (Index j = 0; j < vv; ++j)
                    virtual_active |= vir_seed.p[j] != 0.;
            }
            spin_blocks = sequential_reverse ? std::move(sequential_spin[s]) : M(vv, no);
            spin_bars = M(vv, no, !sequential_reverse);
            if (sequential_reverse) {
                product(projected_spin_bars[s], sequential_rotation, spin_bars, 'N', 'T');
                projected_spin_bars[s] = M();
            }
        } else if (sequential)
            spin_blocks = M(vv, no);
        std::vector<double> target_energy(no, 0.);

        // Forward streams up to four partner blocks per thread. Only reverse
        // and sequential selection need H beyond the current panel.
        const Index panel =
            reverse ? 1 : std::max<Index>(1, std::min<Index>(4, no / omp_get_max_threads()));
        if (!sequential_reverse) {
#pragma omp parallel
            {
                M local;
                if (!reverse && !sequential && !energy_only)
                    local = M(nv, nv, true);
                M occupied_panel(vv, panel);
                double gram_time = 0., occ_time = 0., vir_time = 0.;
#pragma omp for schedule(static)
                for (Index first = 0; first < no; first += panel) {
                    const Index last = std::min(no, first + panel);
                    for (Index j = first; j < last; ++j) {
                        const double tick = omp_get_wtime();
                        M bare = multiply(target_factors, dress.b.columns(j * nv, nv), 'T');
                        M spin_j = spin(bare);
                        const M tj = t.view(nv, nv, j * vv, nv);
                        {
                            double e = 0.;
                            for (Index k = 0; k < vv; ++k)
                                e += tj.p[k] * spin_j.p[k];
                            target_energy[j] = e;
                        }
                        // Energy always uses S(G_j), even when D needs S(T_j).
                        if (density)
                            spin_j = spin(tj);
                        gram_time += omp_get_wtime() - tick;
                        if (reverse || sequential)
                            copy(spin_blocks.view(nv, nv, j * vv, nv), spin_j);
                        if (!reverse && !energy_only) {
                            copy(occupied_panel.columns(j - first, 1), spin_j.view(vv, 1, 0, vv));
                            if (!sequential) {
                                const double vstart = omp_get_wtime();
                                const M tj = t.view(nv, nv, j * vv, nv);
                                product(tj, spin_j, local, 'N', 'T', .5, 1.);
                                product(tj, spin_j, local, 'T', 'N', .5, 1.);
                                vir_time += omp_get_wtime() - vstart;
                            }
                        }
                    }
                    if (!reverse && !energy_only) {
                        const double tick = omp_get_wtime();
                        product(t, occupied_panel.columns(0, last - first),
                                out.wo[per_target ? s : 0].columns(first, last - first), 'T', 'N',
                                1., 1.);
                        occ_time += omp_get_wtime() - tick;
                    }
                }
#pragma omp critical(dw_forward_reduce)
                {
                    if (!reverse && !sequential && !energy_only)
                        add(out.wv[per_target ? s : 0], local);
                    out.times["bare_gram_worker_seconds"] += gram_time;
                    out.times["occupied_w_worker_seconds"] += occ_time;
                    out.times["virtual_w_worker_seconds"] += vir_time;
                }
            }
        }

        for (double e : target_energy)
            out.energies[per_target ? s : 0] += e;
        if (sequential)
            out.sequential->grams.push_back(std::move(spin_blocks));
        if (reverse) {
            M t_bar = bar_amplitudes[s];
            // For occupied seed A, add H A^T to T_bar and T A to H_bar.
            if (occupied_active) {
#pragma omp parallel for schedule(static)
                for (Index first = 0; first < vv; first += 8192) {
                    const Index n = std::min<Index>(8192, vv - first);
                    product(spin_blocks.row_panel(first, n), occ_seed, t_bar.row_panel(first, n),
                            'N', 'T', 1., 1.);
                    product(t.row_panel(first, n), occ_seed, spin_bars.row_panel(first, n), 'N',
                            'N', 1., sequential_reverse ? 1. : 0.);
                }
            }

#pragma omp parallel
            {
                // Each worker writes distinct partner columns of B_bar and
                // accumulates the shared target contribution locally.
                M local(np, nv, true);
#pragma omp for schedule(static)
                for (Index j = 0; j < no; ++j) {
                    M tj = t.view(nv, nv, j * vv, nv), tj_bar = t_bar.view(nv, nv, j * vv, nv);
                    M spin_j_bar = spin_bars.view(nv, nv, j * vv, nv);
                    if (virtual_active && !sequential_reverse) {
                        const M spin_j = spin_blocks.view(nv, nv, j * vv, nv);
                        product(vir_seed, spin_j, tj_bar, 'N', 'N', .5, 1.);
                        product(spin_j, vir_seed, tj_bar, 'N', 'N', .5, 1.);
                        product(vir_seed, tj, spin_j_bar, 'N', 'N', .5, 1.);
                        product(tj, vir_seed, spin_j_bar, 'N', 'N', .5, 1.);
                    }
                    // Pull S back to G_j for W or to T_j for D.
                    M spin_pullback = spin(spin_j_bar);
                    if (density) {
                        // For D, differentiate E_i separately with respect to T_j and G_j.
                        add(tj_bar, spin_pullback);
                        M bare = multiply(target_factors, dress.b.columns(j * nv, nv), 'T');
                        add(tj_bar, spin(bare), energy_bars.data()[s]);
                        spin_pullback = spin(tj);
                        for (Index k = 0; k < vv; ++k)
                            spin_pullback.p[k] *= energy_bars.data()[s];
                    }
                    // B_bar_j += B_i G_bar_j and B_bar_i += B_j G_bar_j^T.
                    product(target_factors, spin_pullback, out.b.columns(j * nv, nv), 'N', 'N', 1.,
                            1.);
                    product(dress.b.columns(j * nv, nv), spin_pullback, local, 'N', 'T', 1., 1.);
                }
#pragma omp critical(dw_factor_reduce)
                add(out.b.columns(targets[s] * nv, nv), local);
            }
        }
    }

    if (!reverse) {
        for (Index s = 0; s < Index(out.wo.size()); ++s) {
            symmetrize(out.wo[s]);
            symmetrize(out.wv[s]);
            if (!sequential)
                out.wv[s] = frame(out.wv[s], dress.uv, false);
        }
        if (sequential)
            out.sequential->amplitudes = std::move(amplitudes);
    }
    out.times["contraction_seconds"] = omp_get_wtime() - contractions;

    if (reverse) {
        // Reuse the final node's C, then recompute each earlier node once.
        // Propagator::reverse uses the same buffer as scratch.
        amplitudes.clear();
        const double reverse_start = omp_get_wtime();
        M dressed_bar(np, no * nv);
        for (Index step = 0; step < nodes.size(); ++step) {
            const Index l = nodes.size() - 1 - step;
            double tick = omp_get_wtime();
            if (step)
                dress.apply(l, dressed);
            out.times["reverse_factor_seconds"] += omp_get_wtime() - tick;
            tick = omp_get_wtime();
            for (Index s = 0; s < nt; ++s) {
                const M dressed_target = dressed.columns(targets[s] * nv, nv),
                        t_bar = bar_amplitudes[s];
#pragma omp parallel
                {
                    M local(np, nv, true);
#pragma omp for schedule(static)
                    for (Index j = 0; j < no; ++j) {
                        const M tj_bar = t_bar.view(nv, nv, j * vv, nv);
                        // C_bar_j += -w_l C_i T_bar_j
                        // C_bar_i += -w_l C_j T_bar_j^T
                        product(dressed_target, tj_bar, dressed_bar.columns(j * nv, nv), 'N', 'N',
                                -weights.data()[l], s ? 1. : 0.);
                        product(dressed.columns(j * nv, nv), tj_bar, local, 'N', 'T',
                                -weights.data()[l], 1.);
                    }
#pragma omp critical(dw_amplitude_reduce)
                    add(dressed_bar.columns(targets[s] * nv, nv), local);
                }
            }
            out.times["amplitude_vjp_seconds"] += omp_get_wtime() - tick;
            tick = omp_get_wtime();
            dress.reverse(l, dressed, dressed_bar, out.fo, out.fv, out.b);
            out.times["propagator_vjp_seconds"] += omp_get_wtime() - tick;
        }

        bar_amplitudes.clear();
        dressed_bar = M();
        dress.b = M();
        out.fv = frame(out.fv, dress.uv, false);
        dress.rotate(out.b, dressed, false);
        out.b = std::move(dressed);
        out.times["reverse_seconds"] = omp_get_wtime() - reverse_start;
    }
    out.times["native_total_seconds"] = omp_get_wtime() - start;
    return out;
}

py::dict run(const Array& b, const Array& uo, const Array& uv, const Array& eo, const Array& ev,
             const Array& roots, const Array& weights, const std::vector<Index>& targets,
             const Array& energy_bars, const Array& occupied_bars, const Array& virtual_bars,
             bool per_target, bool sequential, bool density, bool energy_only,
             const Array& rotation, const py::object& rotation_pullback) {
    if (b.ndim() != 3 || !b.shape(0) || !b.shape(1) || !b.shape(2))
        throw py::value_error("W requires nonempty rank-three factors");
    const Index no = b.shape(1), nv = b.shape(2), nt = targets.size();
    for (const auto* a :
         {&b, &uo, &uv, &eo, &ev, &roots, &weights, &energy_bars, &occupied_bars, &virtual_bars})
        T{Input(*a)};
    shape_is(T{Input(uo)}, {no, no});
    shape_is(T{Input(uv)}, {nv, nv});
    shape_is(T{Input(eo)}, {no});
    shape_is(T{Input(ev)}, {nv});
    if (roots.ndim() != 1 || !roots.size())
        throw py::value_error("W requires a nonempty Laplace grid");
    shape_is(T{Input(weights)}, {roots.size()});
    if (!nt)
        throw py::value_error("W requires selected occupied targets");
    std::vector<bool> seen(no, false);
    for (auto i : targets) {
        if (i < 0 || i >= no || seen[i])
            throw py::value_error("Invalid W target");
        seen[i] = true;
    }
    if (sequential && energy_only)
        throw py::value_error("Sequential mode requires W or D matrices");
    if (energy_bars.size()) {
        shape_is(T{Input(energy_bars)}, {nt});
        shape_is(T{Input(occupied_bars)}, {nt, no, no});
        shape_is(T{Input(virtual_bars)}, {nt, nv, nv});
        if (sequential)
            throw py::value_error(
                "Sequential reverse uses an occupied rotation, not a forward workspace");
    }
    if (rotation.ndim() == 2) {
        if (!energy_bars.size() || sequential || energy_only || per_target ||
            rotation_pullback.is_none())
            throw py::value_error(
                "Sequential reverse requires matrix seeds and a rotation pullback");
        T{Input(rotation)};
        if (rotation.shape(0) != no || rotation.shape(1) > no)
            throw py::value_error("Invalid occupied rotation");
    } else if (!rotation_pullback.is_none())
        throw py::value_error("Missing sequential occupied rotation");
    Result result;
    {
        py::gil_scoped_release release;
        result = evaluate(b, uo, uv, eo, ev, roots, weights, targets, energy_bars, occupied_bars,
                          virtual_bars, per_target, sequential, density, energy_only, rotation,
                          rotation_pullback);
    }
    py::dict out;
    out["timings"] = result.times;
    out["openmp_dynamic"] = omp_get_dynamic() != 0;
    out["energy"] = result.energies;
    if (energy_bars.size()) {
        out["foo"] = array(result.fo);
        out["fvv"] = array(result.fv);
        Array bars = array(result.b);
        bars.resize({b.shape(0), no, nv});
        out["B"] = bars;
    } else {
        py::list occupied, virtuals;
        for (Index i = 0; i < Index(result.wo.size()); ++i) {
            occupied.append(array(result.wo[i]));
            virtuals.append(array(result.wv[i]));
        }
        out["energy"] = result.energies;
        out["occupied"] = occupied;
        out["virtual"] = virtuals;
        if (sequential)
            out["workspace"] = result.sequential;
    }
    return out;
}

// Complete only the virtual matrix using T U and H U for the retained
// occupied columns U. The energy and occupied block stayed unprojected.
Array finish(Sequential& cache, const Array& rotation) {
    if (cache.consumed)
        throw py::value_error("Sequential W workspace already consumed");
    if (rotation.ndim() != 2 || rotation.shape(0) != cache.no || rotation.shape(1) > cache.no)
        throw py::value_error("Invalid occupied rotation");
    M result;
    {
        py::gil_scoped_release release;
        const Index nv = cache.nv, vv = nv * nv, nr = rotation.shape(1);
        M occupied_rotation = from_c(rotation.data(), cache.no, nr);
        M gram = multiply(occupied_rotation, occupied_rotation, 'T');
        double error = 0.;
        for (Index j = 0; j < nr; ++j)
            for (Index i = 0; i < nr; ++i)
                error += std::pow(gram(i, j) - (i == j), 2);
        if (error > 1e-16)
            throw std::invalid_argument("Occupied rotation must be orthonormal");
        result = M(nv, nv, true);
        for (Index s = 0; s < Index(cache.amplitudes.size()); ++s) {
            M projected_t = multiply(cache.amplitudes[s], occupied_rotation),
              projected_spin = multiply(cache.grams[s], occupied_rotation);
            cache.amplitudes[s] = M();
            cache.grams[s] = M();
            const int workers = std::max(1, std::min(omp_get_max_threads(), bi(nr)));
#pragma omp parallel num_threads(workers)
            {
                M local(nv, nv, true);
#pragma omp for schedule(static)
                for (Index j = 0; j < nr; ++j) {
                    M tj = projected_t.view(nv, nv, j * vv, nv),
                      spin_j = projected_spin.view(nv, nv, j * vv, nv);
                    product(tj, spin_j, local, 'N', 'T', .5, 1.);
                    product(tj, spin_j, local, 'T', 'N', .5, 1.);
                }
#pragma omp critical(dw_sequential_reduce)
                add(result, local);
            }
        }
        result = frame(result, cache.rotation, false);
        cache.amplitudes.clear();
        cache.grams.clear();
        cache.rotation = M();
        cache.consumed = true;
    }
    return array(result);
}

}} // namespace ccsd_native::dw

void bind_deterministic_w(py::module_& m) {
    using namespace ccsd_native::dw;
    py::class_<Sequential, std::shared_ptr<Sequential>>(m, "DeterministicWWorkspace");
    m.def("deterministic_w", &run, py::arg("B").noconvert(), py::arg("Uo").noconvert(),
          py::arg("Uv").noconvert(), py::arg("eo").noconvert(), py::arg("ev").noconvert(),
          py::arg("roots").noconvert(), py::arg("weights").noconvert(), py::arg("targets"),
          py::arg("energy_bars").noconvert(), py::arg("occupied_bars").noconvert(),
          py::arg("virtual_bars").noconvert(), py::arg("per_target") = false,
          py::arg("sequential") = false, py::arg("density") = false, py::arg("energy_only") = false,
          py::arg("occupied_rotation") = ccsd_native::Array(0),
          py::arg("rotation_pullback") = py::none());
    m.def("finish_deterministic_w", &finish, py::arg("workspace"), py::arg("rotation").noconvert());
}
