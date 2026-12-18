// Symmetric half-Laplace dressing for the fragment (T) correction.
// At quadrature node t, each numerator carries the external factors
// O = exp[+(t/2)(F_oo - mu I)] and V = exp[-(t/2)(F_vv - mu I)].
// A selected occupied index carries U^T O. Contracted indices stay bare.

#include "dense_matrix.h"
#include "triples_prepared.h"
#include <pybind11/stl.h>

namespace ccsd_native { namespace triples {
void bind_point(py::module_&);

namespace {
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Shape = std::vector<py::ssize_t>;

struct Axis {
    size_t axis, matrix;
};

Shape shape(const Array& a) {
    return Shape(a.shape(), a.shape() + a.ndim());
}

Array copy(const Array& a) {
    Array result(shape(a));
    std::memcpy(result.mutable_data(), a.data(), size_t(a.size()) * sizeof(double));
    return result;
}

void check_shape(const Array& a, const Shape& expected) {
    if (shape(a) != expected)
        throw py::value_error("smooth triples dressing: inconsistent input shape");
}

// Diagonalize the symmetric part once per fragment and reuse it at every node.
struct Spectrum {
    dense::Matrix values, vectors;
};

Spectrum spectrum(const Array& fock) {
    const size_t n = size_t(fock.shape(0));
    Array sym({py::ssize_t(n), py::ssize_t(n)});
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j)
            sym.mutable_data()[i * n + j] = .5 * (fock.data()[i * n + j] + fock.data()[j * n + i]);
    auto result = py::module_::import("scipy.linalg")
                      .attr("eigh")(sym, py::arg("check_finite") = false, py::arg("driver") = "evd")
                      .cast<py::tuple>();
    auto values = Array::ensure(result[0]), vectors = Array::ensure(result[1]);
    Spectrum out;
    out.values.set_size(n);
    out.vectors.set_size(n, n);
    std::copy_n(values.data(), n, out.values.data);
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j)
            out.vectors(i, j) = vectors.data()[i * n + j];
    return out;
}

// For F = Q diag(e) Q^T, return Q diag(f(e)) Q^T, f(e) = exp(c (e - mu)).
dense::Matrix exponential(const Spectrum& eig, double coefficient, double shift) {
    if (coefficient == 0.)
        return dense::eye(eig.values.n_elem, eig.values.n_elem);
    dense::Matrix scaled(eig.vectors);
    for (size_t j = 0; j < scaled.n_cols; ++j) {
        const double factor = std::exp(coefficient * (eig.values[j] - shift));
        for (size_t i = 0; i < scaled.n_rows; ++i)
            scaled(i, j) *= factor;
    }
    return scaled * eig.vectors.t();
}

// In the eigenbasis, multiply the symmetric cotangent elementwise by
// (f(e_p) - f(e_q)) / (e_p - e_q). Factor out the larger exponential and
// use expm1 near degeneracy, with the derivative f'(e_p) at coincidence.
dense::Matrix exponential_vjp(const Spectrum& eig, double coefficient, double shift,
                              const dense::Matrix& adjoint) {
    const size_t n = eig.values.n_elem;
    if (coefficient == 0.)
        return dense::Matrix(n, n, dense::zero);
    dense::Matrix sym(n, n);
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j)
            sym(i, j) = .5 * (adjoint(i, j) + adjoint(j, i));
    dense::Matrix rotated = eig.vectors.t() * sym * eig.vectors;
    for (size_t p = 0; p < n; ++p)
        for (size_t q = 0; q < n; ++q) {
            const double x = coefficient * (eig.values[p] - shift),
                         y = coefficient * (eig.values[q] - shift);
            const double delta = std::abs(x - y);
            const double factor = delta == 0. ? coefficient
                                  : delta < 1.
                                      ? coefficient * (-std::expm1(-delta) / delta)
                                      : std::copysign(1., coefficient) * (-std::expm1(-delta)) /
                                            std::abs(eig.values[p] - eig.values[q]);
            rotated(p, q) *= std::exp(std::max(x, y)) * factor;
        }
    dense::Matrix out = eig.vectors * rotated * eig.vectors.t();
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < i; ++j)
            out(i, j) = out(j, i) = .5 * (out(i, j) + out(j, i));
    return out;
}

// View a C-order tensor as (outer, orbital, inner). Fold (outer, inner)
// into rows of a column-major panel, with one column per orbital.
// A panel may span several outer slices. Scatter reverses this packing.
void gather(const double* input, dense::Matrix& packed, size_t n, size_t inner, size_t first,
            size_t count) {
    packed.set_size(count, n);
    for (size_t j = 0; j < n; ++j) {
        size_t done = 0;
        while (done < count) {
            const size_t row = first + done, run = std::min(count - done, inner - row % inner);
            std::memcpy(packed.colptr(j) + done,
                        input + ((row / inner) * n + j) * inner + row % inner,
                        run * sizeof(double));
            done += run;
        }
    }
}

void scatter(double* output, const dense::Matrix& packed, size_t n, size_t inner, size_t first,
             size_t count) {
    for (size_t j = 0; j < n; ++j) {
        size_t done = 0;
        while (done < count) {
            const size_t row = first + done, run = std::min(count - done, inner - row % inner);
            std::memcpy(output + ((row / inner) * n + j) * inner + row % inner,
                        packed.colptr(j) + done, run * sizeof(double));
            done += run;
        }
    }
}

void multiply(const dense::Matrix& input, const dense::Matrix& matrix, dense::Matrix& output,
              bool blas) {
    if (blas && matrix.n_rows >= 16) {
        output = input * matrix.t();
        return;
    }
    output.zeros(input.n_rows, matrix.n_rows);
    for (size_t i = 0; i < matrix.n_rows; ++i)
        for (size_t j = 0; j < matrix.n_cols; ++j) {
            const double scale = matrix(i, j);
            double* dst = output.colptr(i);
            const double* src = input.colptr(j);
#pragma omp simd
            for (size_t r = 0; r < input.n_rows; ++r)
                dst[r] += scale * src[r];
        }
}

// Diagonal virtual factors need neither gathered panels nor dense GEMMs.
// Scale tensor cotangents the same way. The pullback still computes the
// full matrix cotangent in stable_matrix_bar before scaling.
Array stable_scale_axis(const Array& input, size_t axis, const dense::Matrix& matrix) {
    const size_t n = size_t(input.shape(axis));
    if (matrix.n_rows != n || matrix.n_cols != n)
        throw py::value_error("stable triples: inconsistent diagonal transform");
    const dense::Matrix factors = matrix.diag();
    Array output(shape(input));
    size_t inner = 1;
    for (size_t d = axis + 1; d < size_t(input.ndim()); ++d)
        inner *= size_t(input.shape(d));
    const size_t blocks = size_t(input.size()) / inner;
    const double* source = input.data();
    double* dest = output.mutable_data();
    py::gil_scoped_release release;
#pragma omp parallel for schedule(static)
    for (size_t block = 0; block < blocks; ++block) {
        const double factor = factors[block % n];
        const size_t start = block * inner;
#pragma omp simd
        for (size_t r = 0; r < inner; ++r)
            dest[start + r] = factor * source[start + r];
    }
    return output;
}

// In the original occupied LIS, U^T=[I_S,0]. Copy its selected rows and
// scatter their cotangents instead of multiplying by a dense projector.
// The independent matrix cotangent is still evaluated in full below.
Array stable_selected_axis(const Array& input, size_t axis, size_t no, size_t ns, bool adjoint) {
    Shape dims = shape(input);
    const size_t input_dim = adjoint ? ns : no, output_dim = adjoint ? no : ns;
    if (size_t(dims[axis]) != input_dim)
        throw py::value_error("stable triples: inconsistent selected occupied axis");
    dims[axis] = py::ssize_t(output_dim);
    Array output(dims);
    size_t inner = 1;
    for (size_t d = axis + 1; d < size_t(input.ndim()); ++d)
        inner *= size_t(input.shape(d));
    const size_t outer = size_t(input.size()) / (input_dim * inner);
    const double* source = input.data();
    double* dest = output.mutable_data();
    py::gil_scoped_release release;
    if (adjoint) {
#pragma omp parallel for simd schedule(static) if (output.size() >= 32768)
        for (py::ssize_t i = 0; i < output.size(); ++i)
            dest[i] = 0.;
    }
    // Split long copies so a leading occupied axis on ovvv can use all threads.
    constexpr size_t panel = 262144;
    const size_t selected = ns * inner, panels = (selected + panel - 1) / panel;
#pragma omp parallel for schedule(static) if (outer * selected >= 32768)
    for (size_t task = 0; task < outer * panels; ++task) {
        const size_t block = task / panels, first = (task % panels) * panel;
        std::copy_n(source + block * input_dim * inner + first, std::min(panel, selected - first),
                    dest + block * output_dim * inner + first);
    }
    return output;
}

// One axis transform is Y = X M^T in panel coordinates. M can be
// rectangular when projecting from all occupied orbitals onto the selection.
Array stable_transform(const Array& input, size_t axis, const dense::Matrix& matrix,
                       bool optimized) {
    Shape dims = shape(input);
    const size_t input_dim = size_t(dims[axis]), output_dim = matrix.n_rows;
    if (matrix.n_cols != input_dim)
        throw py::value_error("stable triples: inconsistent transform");
    dims[axis] = py::ssize_t(output_dim);
    Array output(dims);
    size_t inner = 1;
    for (size_t d = axis + 1; d < size_t(input.ndim()); ++d)
        inner *= size_t(input.shape(d));
    const size_t rows = size_t(input.size()) / input_dim;
    if (optimized && (inner == 1 || inner == rows)) {
        // Boundary axes are already contiguous matrices in one orientation.
        // Views avoid both packing buffers and the element-sized memcpy runs
        // of a last-axis gather. One BLAS call owns its configured thread team.
        py::gil_scoped_release release;
        if (inner == 1) {
            const dense::Matrix source(const_cast<double*>(input.data()), input_dim, rows, false,
                                       true);
            dense::Matrix target(output.mutable_data(), output_dim, rows, false, true);
            target = matrix * source;
        } else {
            const dense::Matrix source(const_cast<double*>(input.data()), rows, input_dim, false,
                                       true);
            dense::Matrix target(output.mutable_data(), rows, output_dim, false, true);
            target = source * matrix.t();
        }
        return output;
    }
    // Target 2 MiB per worker for each panel, with at least one row.
    const size_t panel = std::max(
        size_t(1), size_t(2 * 1024 * 1024) / (sizeof(double) * std::max(input_dim, output_dim)));
    std::exception_ptr error;
    py::gil_scoped_release release;
#pragma omp parallel
    {
        dense::Matrix packed, result;
#pragma omp for schedule(dynamic)
        for (size_t first = 0; first < rows; first += panel) {
            try {
                const size_t count = std::min(panel, rows - first);
                gather(input.data(), packed, input_dim, inner, first, count);
                multiply(packed, matrix, result, true);
                scatter(output.mutable_data(), result, output_dim, inner, first, count);
            } catch (...) {
#pragma omp critical(stable_triples_error)
                {
                    if (!error)
                        error = std::current_exception();
                }
            }
        }
    }
    if (error)
        std::rethrow_exception(error);
    return output;
}

// For Y = X M^T, the matrix cotangent is bar_Y^T X. Accumulate one
// matrix per thread across packed panels, then sum the partial results.
dense::Matrix stable_matrix_bar(const Array& raw, const Array& bar, size_t axis, bool optimized) {
    const size_t input_dim = size_t(raw.shape(axis)), output_dim = size_t(bar.shape(axis));
    size_t inner = 1;
    for (size_t d = axis + 1; d < size_t(raw.ndim()); ++d)
        inner *= size_t(raw.shape(d));
    const size_t rows = size_t(raw.size()) / input_dim;
    if (optimized && (inner == 1 || inner == rows)) {
        // Full rectangular matrix bars are required even for diagonal
        // propagators. These views have the same orientation as the forward.
        dense::Matrix result;
        py::gil_scoped_release release;
        if (inner == 1) {
            const dense::Matrix source(const_cast<double*>(raw.data()), input_dim, rows, false,
                                       true);
            const dense::Matrix adjoint(const_cast<double*>(bar.data()), output_dim, rows, false,
                                        true);
            result = adjoint * source.t();
        } else {
            const dense::Matrix source(const_cast<double*>(raw.data()), rows, input_dim, false,
                                       true);
            const dense::Matrix adjoint(const_cast<double*>(bar.data()), rows, output_dim, false,
                                        true);
            result = adjoint.t() * source;
        }
        return result;
    }
    // Target 2 MiB per worker for each panel, with at least one row.
    const size_t panel = std::max(
        size_t(1), size_t(2 * 1024 * 1024) / (sizeof(double) * std::max(input_dim, output_dim)));
    std::vector<dense::Matrix> thread_bars(static_cast<size_t>(omp_get_max_threads()));
    for (auto& partial_bar : thread_bars)
        partial_bar.zeros(output_dim, input_dim);
    std::exception_ptr error;
    py::gil_scoped_release release;
#pragma omp parallel
    {
        dense::Matrix source, adjoint;
        auto& partial_bar = thread_bars[size_t(omp_get_thread_num())];
#pragma omp for schedule(dynamic)
        for (size_t first = 0; first < rows; first += panel) {
            try {
                const size_t count = std::min(panel, rows - first);
                gather(raw.data(), source, input_dim, inner, first, count);
                gather(bar.data(), adjoint, output_dim, inner, first, count);
                if (true && std::min(output_dim, input_dim) >= 16)
                    partial_bar += adjoint.t() * source;
                else
                    for (size_t i = 0; i < output_dim; ++i)
                        for (size_t j = 0; j < input_dim; ++j) {
                            const double* a = adjoint.colptr(i);
                            const double* b = source.colptr(j);
                            double sum = 0.;
#pragma omp simd reduction(+ : sum)
                            for (size_t r = 0; r < count; ++r)
                                sum += a[r] * b[r];
                            partial_bar(i, j) += sum;
                        }
            } catch (...) {
#pragma omp critical(stable_triples_error)
                {
                    if (!error)
                        error = std::current_exception();
                }
            }
        }
    }
    if (error)
        std::rethrow_exception(error);
    dense::Matrix result(output_dim, input_dim, dense::zero);
    for (const auto& partial_bar : thread_bars)
        result += partial_bar;
    return result;
}

// Python inputs and their cotangents share the following C-order layouts.
// T1[i,a], T2[i,j,a,b], (ia|bc), (ia|jk), (ia|jb), F_ov[i,a],
// F_oo[i,j], F_vv[a,b], U[i,s]. Here s indexes selected occupied orbitals.
class StableDressing {
    std::vector<Array> inputs_;
    Spectrum occupied_, virtual_;
    dense::Matrix virtual_diagonal_, occupied_diagonal_;
    double occupied_offdiag_norm_ = 0.;
    double virtual_offdiag_norm_ = 0.;
    dense::Matrix projection_;
    double shift_ = 0., cached_node_ = 0.;
    bool full_external_ = false, selected_occupied_frame_ = false, symmetric_partition_ = false;
    std::vector<ccsd_native::triples::triples_tensor_spec> specs_;
    std::vector<std::vector<Axis>> plans_;
    std::vector<std::vector<Array>> prefixes_;
    std::vector<Array> graph_prefixes_;
    bool graph_cached_ = false;
    size_t tape_bytes_ = 0, cached_bytes_ = 0, peak_bytes_ = 0, hits_ = 0, rebuilds_ = 0;

    double external_time(double node) const {
        return full_external_ && !symmetric_partition_ ? node : node / 2;
    }

    std::vector<dense::Matrix> matrices(double node, bool diagonal_virtual) const {
        if (!std::isfinite(node) || node < 0)
            throw py::value_error("stable triples: node must be finite and nonnegative");
        // In the symmetric graph, matrix indices 0, 1 and 2 select O, V and U^T.
        // The midgap shift bounds both exponentials by one and cancels between
        // the equal numbers of occupied and virtual legs in each numerator.
        if (full_external_ && node == 0.)
            return {dense::eye(projection_.n_rows, projection_.n_rows),
                    dense::eye(virtual_diagonal_.n_elem, virtual_diagonal_.n_elem),
                    projection_.t()};
        dense::Matrix virtual_factor;
        if (diagonal_virtual)
            virtual_factor =
                dense::diagmat(dense::exp((-external_time(node)) * (virtual_diagonal_ - shift_)));
        else
            virtual_factor = exponential(virtual_, -external_time(node), shift_);
        dense::Matrix occupied_factor;
        if (occupied_diagonal_at(node))
            occupied_factor =
                dense::diagmat(dense::exp(external_time(node) * (occupied_diagonal_ - shift_)));
        else
            occupied_factor = exponential(occupied_, external_time(node), shift_);
        std::vector<dense::Matrix> result = {std::move(occupied_factor), std::move(virtual_factor),
                                             projection_.t()};
        if (!full_external_)
            result.emplace_back(projection_.t() * exponential(occupied_, node, shift_));
        return result;
    }

    Array transform(const Array& input, const Axis& axis, const dense::Matrix& matrix,
                    bool diagonal_virtual) const {
        if (axis.matrix == 2 && selected_occupied_frame_)
            return stable_selected_axis(input, axis.axis, projection_.n_rows, projection_.n_cols,
                                        matrix.n_rows == projection_.n_rows);
        // The matrix bar is computed in full before this tensor-only shortcut.
        if (axis.matrix == 0 && matrix.is_diagmat())
            return stable_scale_axis(input, axis.axis, matrix);
        return diagonal_virtual && axis.matrix == 1
                   ? stable_scale_axis(input, axis.axis, matrix)
                   : stable_transform(input, axis.axis, matrix, full_external_);
    }

    // Nodes 0..5 are the original amplitudes, integrals and F_ov. Each later
    // node applies one axis transform to an earlier parent. Multiple output
    // slots can share a node without sharing writable Python arrays.
    struct GraphNode {
        size_t parent, source;
        Axis axis;
        Shape dims;
    };

    struct Graph {
        std::vector<GraphNode> nodes;
        std::vector<size_t> outputs, children;
        size_t tape_bytes = 0;
    };

    Graph graph(bool diagonal_virtual, bool identity) const {
        using namespace ccsd_native::triples;
        Graph result;
        for (size_t source = 0; source < 6; ++source)
            result.nodes.push_back({source, source, {0, 0}, shape(inputs_[source])});
        // At t = 0 only U^T is needed. Reuse identical edges at every node.
        auto add = [&](size_t parent, size_t axis, size_t matrix) {
            if (identity && matrix < 2)
                return parent;
            for (size_t i = 6; i < result.nodes.size(); ++i) {
                const auto& edge = result.nodes[i];
                if (edge.parent == parent && edge.axis.axis == axis && edge.axis.matrix == matrix)
                    return i;
            }
            auto dims = result.nodes[parent].dims;
            if (matrix == 2)
                dims[axis] = inputs_[8].shape(1);
            result.nodes.push_back(
                {parent, result.nodes[parent].source, {axis, matrix}, std::move(dims)});
            return result.nodes.size() - 1;
        };
        result.outputs.resize(specs_.size());
        for (size_t kind = 0; kind < NTYPES; ++kind) {
            if (triples_doubles_kind(kind))
                continue;
            size_t current = specs_[kind].source;
            for (const auto& axis : plans_[kind])
                current = add(current, axis.axis, axis.matrix);
            result.outputs[kind] = current;
        }
        // T2[i,j,a,b] always carries O on j and V on a. T2V leaves b bare
        // and T2O leaves i bare for the respective internal contractions.
        // Complete T2 with a diagonal V when available, otherwise with O.
        const size_t doubles_prefix = add(add(1, 1, 0), 2, 1);
        result.outputs[T2V] = add(doubles_prefix, 0, 0);
        result.outputs[T2O] = add(doubles_prefix, 3, 1);
        result.outputs[T2] =
            diagonal_virtual ? add(result.outputs[T2V], 3, 1) : add(result.outputs[T2O], 0, 0);
        for (size_t slot = NTYPES; slot < specs_.size(); ++slot) {
            const auto& spec = specs_[slot];
            size_t selected_axis = spec.rank;
            for (size_t axis = 0; axis < spec.rank; ++axis)
                if (spec.transform[axis] == 4)
                    selected_axis = axis;
            if (selected_axis < spec.rank) {
                // The base tensor already carries O on this axis. Apply U^T
                // once to obtain the selected half-dressed factor U^T O.
                result.outputs[slot] = add(result.outputs[spec.kind], selected_axis, 2);
            } else {
                size_t current = spec.source;
                for (const auto& axis : plans_[slot])
                    current = add(current, axis.axis, axis.matrix);
                result.outputs[slot] = current;
            }
        }
        result.children.assign(result.nodes.size(), 0);
        for (size_t i = 6; i < result.nodes.size(); ++i)
            ++result.children[result.nodes[i].parent];
        // Reverse needs only the distinct non-root parents. Public leaf outputs
        // and immutable caller inputs are never part of the retained tape.
        for (size_t i = 6; i < result.nodes.size(); ++i)
            if (result.children[i]) {
                size_t count = 1;
                for (auto dim : result.nodes[i].dims)
                    count *= size_t(dim);
                result.tape_bytes += count * sizeof(double);
            }
        return result;
    }

    // Drop a temporary after its last consumer. Retained parents stay alive
    // through graph_prefixes_ until the corresponding reverse pass.
    py::tuple graph_forward(const Graph& plan, const std::vector<dense::Matrix>& transforms,
                            bool diagonal_virtual, bool retain) {
        std::vector<Array> values(plan.nodes.size());
        std::vector<size_t> remaining_uses = plan.children, output_uses(plan.nodes.size(), 0);
        for (auto output : plan.outputs) {
            ++remaining_uses[output];
            ++output_uses[output];
        }
        for (size_t i = 0; i < 6; ++i)
            values[i] = inputs_[i];
        if (retain)
            graph_prefixes_.resize(plan.nodes.size());
        for (size_t i = 6; i < plan.nodes.size(); ++i) {
            const auto& edge = plan.nodes[i];
            values[i] = transform(values[edge.parent], edge.axis, transforms[edge.axis.matrix],
                                  diagonal_virtual);
            if (retain && plan.children[i])
                graph_prefixes_[i] = values[i];
            if (--remaining_uses[edge.parent] == 0)
                values[edge.parent] = Array();
        }
        py::tuple out(plan.outputs.size());
        for (size_t slot = 0; slot < plan.outputs.size(); ++slot) {
            const auto id = plan.outputs[slot];
            // Outputs may be overwritten by the caller. Do not expose input or
            // tape memory, or alias distinct public slots at the identity node.
            out[slot] = (id < 6 || output_uses[id] > 1 || (retain && plan.children[id]))
                            ? copy(values[id])
                            : values[id];
            if (--remaining_uses[id] == 0)
                values[id] = Array();
        }
        return out;
    }

    // Retain all non-root parents together only when they fit the budget.
    py::tuple graph_prepare(double node, size_t cache_limit_bytes) {
        clear_cache();
        const bool diagonal_virtual = virtual_diagonal_at(node);
        const auto transforms = matrices(node, diagonal_virtual);
        const auto plan = graph(diagonal_virtual, node == 0.);
        const bool retain = cache_limit_bytes > 0 && plan.tape_bytes <= cache_limit_bytes;
        try {
            auto out = graph_forward(plan, transforms, diagonal_virtual, retain);
            graph_cached_ = retain;
            cached_node_ = node;
            cached_bytes_ = retain ? plan.tape_bytes : 0;
            peak_bytes_ = std::max(peak_bytes_, cached_bytes_);
            return out;
        } catch (...) {
            clear_cache();
            throw;
        }
    }

    Array graph_replay(const Graph& plan, size_t id, const std::vector<dense::Matrix>& transforms,
                       bool diagonal_virtual) const {
        // Each node has one parent. Replay a single ancestor chain with two
        // staging tensors when the cache is disabled.
        std::vector<size_t> chain;
        for (; id >= 6; id = plan.nodes[id].parent)
            chain.push_back(id);
        Array value = inputs_[id];
        for (auto i = chain.rbegin(); i != chain.rend(); ++i) {
            const auto& edge = plan.nodes[*i];
            value = transform(value, edge.axis, transforms[edge.axis.matrix], diagonal_virtual);
        }
        return value;
    }

    static void graph_add(Array& sum, const Array& value) {
        if (!sum.size()) {
            sum = copy(value);
            return;
        }
        const double* source = value.data();
        double* dest = sum.mutable_data();
        const auto count = sum.size();
        py::gil_scoped_release release;
#pragma omp parallel for simd schedule(static) if (count >= 32768)
        for (py::ssize_t i = 0; i < count; ++i)
            dest[i] += source[i];
    }

    py::tuple graph_pullback(double node, py::tuple cotangents, size_t cache_limit_bytes) {
        if (!std::isfinite(node) || node < 0) {
            clear_cache();
            throw py::value_error("stable triples: node must be finite and nonnegative");
        }
        if (cotangents.size() != specs_.size()) {
            clear_cache();
            throw py::value_error("stable triples: invalid cotangent count");
        }
        // Validate all independent slots before consuming the tape or doing work.
        std::vector<Array> output_bars;
        try {
            for (size_t i = 0; i < specs_.size(); ++i) {
                auto bar = Array::ensure(cotangents[i]);
                if (!bar)
                    throw py::value_error("stable triples: invalid cotangent");
                const auto& spec = specs_[i];
                check_shape(bar, Shape(spec.dims.begin(), spec.dims.begin() + spec.rank));
                output_bars.push_back(std::move(bar));
            }
        } catch (...) {
            clear_cache();
            throw;
        }
        const bool diagonal_virtual = virtual_diagonal_at(node);
        const auto transforms = matrices(node, diagonal_virtual);
        const auto plan = graph(diagonal_virtual, node == 0.);
        if ((!graph_cached_ || cached_node_ != node) && cache_limit_bytes > 0 &&
            plan.tape_bytes <= cache_limit_bytes) {
            graph_prepare(node, cache_limit_bytes);
            ++rebuilds_;
        }
        const bool cached = graph_cached_ && cached_node_ == node;
        auto prefixes = std::move(graph_prefixes_);
        clear_cache();
        hits_ += size_t(cached);
        if (!cached)
            prefixes.clear();
        std::vector<dense::Matrix> transform_bars;
        for (const auto& transform_matrix : transforms)
            transform_bars.emplace_back(transform_matrix.n_rows, transform_matrix.n_cols,
                                        dense::zero);
        py::tuple out(inputs_.size());
        for (size_t i = 0; i < inputs_.size(); ++i) {
            Array zero(shape(inputs_[i]));
            std::fill(zero.mutable_data(), zero.mutable_data() + zero.size(), 0.);
            out[i] = std::move(zero);
        }
        // Some slots map directly to inputs at t = 0. Accumulate those first.
        // Other nodes collect contributions from their children in pending.
        std::vector<Array> pending(plan.nodes.size());
        for (size_t slot = 0; slot < plan.outputs.size(); ++slot)
            if (plan.outputs[slot] < 6) {
                auto sum = out[plan.outputs[slot]].cast<Array>();
                graph_add(sum, output_bars[slot]);
            }
        for (size_t id = plan.nodes.size(); id-- > 6;) {
            Array bar = std::move(pending[id]);
            for (size_t slot = 0; slot < plan.outputs.size(); ++slot)
                if (plan.outputs[slot] == id)
                    graph_add(bar, output_bars[slot]);
            if (!bar.size())
                continue;
            const auto& edge = plan.nodes[id];
            Array parent_value =
                edge.parent < 6 ? inputs_[edge.parent]
                : cached        ? prefixes[edge.parent]
                                : graph_replay(plan, edge.parent, transforms, diagonal_virtual);
            // Y = X M^T contributes bar_Y^T X to bar_M and bar_Y M to bar_X.
            // Compute the full matrix response even for diagonal and selector paths.
            transform_bars[edge.axis.matrix] +=
                stable_matrix_bar(parent_value, bar, edge.axis.axis, true);
            auto parent_bar =
                transform(bar, edge.axis, transforms[edge.axis.matrix].t(), diagonal_virtual);
            if (edge.parent < 6) {
                auto sum = out[edge.parent].cast<Array>();
                graph_add(sum, parent_bar);
            } else {
                // Descending topological order visits a shared parent only after
                // every consumer and every independent public slot has contributed.
                auto& sum = pending[edge.parent];
                if (!sum.size())
                    sum = std::move(parent_bar);
                else
                    graph_add(sum, parent_bar);
            }
            if (cached)
                prefixes[id] = Array();
        }
        // Sum over all uses of each transform before differentiating O, V
        // and U^T back to the two Fock blocks and the occupied projector.
        const dense::Matrix occupied_fock_bar =
            exponential_vjp(occupied_, external_time(node), shift_, transform_bars[0]);
        const dense::Matrix virtual_fock_bar =
            exponential_vjp(virtual_, -external_time(node), shift_, transform_bars[1]);
        const dense::Matrix projection_bar = transform_bars[2].t();
        const dense::Matrix* matrix_bars[3] = {&occupied_fock_bar, &virtual_fock_bar,
                                               &projection_bar};
        for (size_t k = 0; k < 3; ++k) {
            auto value = out[6 + k].cast<Array>();
            const auto& b = *matrix_bars[k];
            for (size_t i = 0; i < b.n_rows; ++i)
                for (size_t j = 0; j < b.n_cols; ++j)
                    value.mutable_data()[i * b.n_cols + j] = b(i, j);
        }
        return out;
    }

  public:
    explicit StableDressing(py::tuple inputs, bool full_external = false,
                            bool symmetric_partition = false)
        : full_external_(full_external), symmetric_partition_(symmetric_partition) {
        if (!symmetric_partition_ || !full_external_)
            throw py::value_error(
                "stable triples: expected full external dressing and a symmetric partition");
        if (inputs.size() != 9)
            throw py::value_error("stable triples: expected nine integral inputs");
        for (auto value : inputs) {
            auto a = Array::ensure(value);
            if (!a)
                throw py::value_error("stable triples: expected real arrays");
            for (py::ssize_t i = 0; i < a.size(); ++i)
                if (!std::isfinite(a.data()[i]))
                    throw py::value_error("stable triples: nonfinite input");
            inputs_.push_back(std::move(a));
        }
        if (inputs_[0].ndim() != 2 || inputs_[8].ndim() != 2)
            throw py::value_error("stable triples: invalid input rank");
        const auto no = inputs_[0].shape(0), nv = inputs_[0].shape(1), ns = inputs_[8].shape(1);
        if (no <= 0 || nv <= 0 || ns <= 0 || ns > no)
            throw py::value_error("stable triples: invalid dimensions");
        check_shape(inputs_[1], {no, no, nv, nv});
        check_shape(inputs_[2], {no, nv, nv, nv});
        check_shape(inputs_[3], {no, nv, no, no});
        check_shape(inputs_[4], {no, nv, no, nv});
        check_shape(inputs_[5], {no, nv});
        check_shape(inputs_[6], {no, no});
        check_shape(inputs_[7], {nv, nv});
        check_shape(inputs_[8], {no, ns});
        occupied_ = spectrum(inputs_[6]);
        occupied_diagonal_.set_size(size_t(no));
        for (size_t i = 0; i < size_t(no); ++i) {
            occupied_diagonal_[i] = inputs_[6].data()[i * size_t(no) + i];
            double row = 0.;
            for (size_t j = 0; j < size_t(no); ++j)
                if (i != j)
                    row += std::abs(.5 * inputs_[6].data()[i * size_t(no) + j] +
                                    .5 * inputs_[6].data()[j * size_t(no) + i]);
            occupied_offdiag_norm_ = std::max(occupied_offdiag_norm_, row);
        }
        virtual_diagonal_.set_size(size_t(nv));
        for (size_t i = 0; i < size_t(nv); ++i) {
            virtual_diagonal_[i] = inputs_[7].data()[i * size_t(nv) + i];
            double row = 0.;
            for (size_t j = 0; j < size_t(nv); ++j)
                if (i != j)
                    row += std::abs(.5 * inputs_[7].data()[i * size_t(nv) + j] +
                                    .5 * inputs_[7].data()[j * size_t(nv) + i]);
            virtual_offdiag_norm_ = std::max(virtual_offdiag_norm_, row);
        }
        if (virtual_offdiag_norm_ == 0.) {
            // No eigensolve or orbital reordering is needed for diagonal Fvv.
            virtual_.values = virtual_diagonal_;
            virtual_.vectors.eye(size_t(nv), size_t(nv));
        } else
            virtual_ = spectrum(inputs_[7]);
        if (virtual_.values.min() <= occupied_.values.max())
            throw py::value_error("stable triples: requires positive gap");
        shift_ = .5 * occupied_.values.max() + .5 * virtual_.values.min();
        projection_.set_size(size_t(no), size_t(ns));
        for (size_t i = 0; i < size_t(no); ++i)
            for (size_t s = 0; s < size_t(ns); ++s)
                projection_(i, s) = inputs_[8].data()[i * size_t(ns) + s];
        double selector_error = 0.;
        for (size_t i = 0; i < size_t(no); ++i) {
            double row = 0.;
            for (size_t s = 0; s < size_t(ns); ++s)
                row += std::abs(projection_(i, s) - double(i == s));
            selector_error = std::max(selector_error, row);
        }
        selected_occupied_frame_ = selector_error <= 32 * std::numeric_limits<double>::epsilon();
        specs_ = ccsd_native::triples::triples_layout(size_t(no), size_t(nv), size_t(ns)).tensors;
        // Both sides of the contraction project the dressed occupied index.
        // Mark these axes with code 4 so graph() can reuse the dressed tensor.
        if (symmetric_partition_)
            for (auto& spec : specs_)
                for (auto& transform : spec.transform)
                    if (transform == 3)
                        transform = 4;
        for (const auto& spec : specs_) {
            std::vector<Axis> plan;
            // List projections first. The shared graph handles code 4 separately.
            for (size_t d = 0; d < spec.rank; ++d)
                if (spec.transform[d] >= 3)
                    plan.push_back({d, spec.transform[d] - 1});
            for (size_t d = 0; d < spec.rank; ++d)
                if (spec.transform[d] > 0 && spec.transform[d] < 3)
                    plan.push_back({d, spec.transform[d] - 1});
            auto dims = shape(inputs_[spec.source]);
            for (size_t k = 0; k + 1 < plan.size(); ++k) {
                if (plan[k].matrix >= 2)
                    dims[plan[k].axis] = ns;
                size_t n = 1;
                for (auto d : dims)
                    n *= size_t(d);
                tape_bytes_ += n * sizeof(double);
            }
            plans_.push_back(std::move(plan));
        }
    }

    void clear_cache() {
        prefixes_.clear();
        graph_prefixes_.clear();
        graph_cached_ = false;
        cached_bytes_ = 0;
    }

    size_t cache_bytes() const { return cached_bytes_; }

    size_t cache_hits() const { return hits_; }

    size_t peak_cache_bytes() const { return peak_bytes_; }

    size_t cache_rebuilds() const { return rebuilds_; }

    bool selected_occupied_frame() const { return selected_occupied_frame_; }

    bool occupied_diagonal_at(double node) const {
        if (!std::isfinite(node) || node < 0)
            throw py::value_error("stable triples: node must be finite and nonnegative");
        // The shifted occupied generator is negative definite. The same
        // Duhamel error bound as for virtual factors permits roundoff only.
        return external_time(node) * occupied_offdiag_norm_ <=
               32 * std::numeric_limits<double>::epsilon();
    }

    bool virtual_diagonal_at(double node) const {
        if (!std::isfinite(node) || node < 0)
            throw py::value_error("stable triples: node must be finite and nonnegative");
        // The full and diagonal shifted exponentials are contractions.
        // Duhamel's formula bounds their difference in spectral norm by
        // (t/2) ||F_vv - diag(F_vv)||. The maximum absolute row sum bounds
        // this norm for a symmetric residual. Allow only roundoff-sized error.
        return external_time(node) * virtual_offdiag_norm_ <=
               32 * std::numeric_limits<double>::epsilon();
    }

    py::tuple prepare(double node, size_t cache_limit_bytes = 0) {
        return graph_prepare(node, cache_limit_bytes);
    }

    py::tuple pullback(double node, py::tuple cotangents, size_t cache_limit_bytes = 0) {
        return graph_pullback(node, cotangents, cache_limit_bytes);
    }
};
} // namespace

void bind_dressing(py::module_& module) {
    // Preserve the original Python partition keyword for existing callers.
    py::class_<StableDressing>(module, "StableTriplesDressing")
        .def(py::init<py::tuple, bool, bool>(), py::arg("inputs"), py::kw_only(),
             py::arg("full_external") = false, py::arg("mrcc_partition") = false)
        .def("occupied_diagonal_at", &StableDressing::occupied_diagonal_at, py::arg("node"))
        .def(
            "virtual_diagonal_at", &StableDressing::virtual_diagonal_at, py::arg("node"),
            "Whether this node uses scalar virtual dressing within a roundoff-sized primal error bound.")
        .def("prepare", &StableDressing::prepare, py::arg("node"), py::arg("cache_limit_bytes") = 0)
        .def("pullback", &StableDressing::pullback, py::arg("node"), py::arg("cotangents"),
             py::arg("cache_limit_bytes") = 0)
        .def("clear_cache", &StableDressing::clear_cache)
        .def_property_readonly("cache_bytes", &StableDressing::cache_bytes)
        .def_property_readonly("cache_hits", &StableDressing::cache_hits)
        .def_property_readonly("peak_cache_bytes", &StableDressing::peak_cache_bytes)
        .def_property_readonly("cache_rebuilds", &StableDressing::cache_rebuilds)
        .def_property_readonly("selected_occupied_frame", &StableDressing::selected_occupied_frame);
}
}} // namespace ccsd_native::triples

void bind_native_triples(py::module_& module) {
    ccsd_native::triples::bind_dressing(module);
    ccsd_native::triples::bind_point(module);
}
