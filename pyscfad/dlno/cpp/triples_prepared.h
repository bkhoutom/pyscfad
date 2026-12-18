#ifndef PYSCFAD_TRIPLES_PREPARED_H
#define PYSCFAD_TRIPLES_PREPARED_H
#include <array>
#include <vector>
#include <cstddef>

namespace ccsd_native { namespace triples {
// C-order layout shared by dressing and the point contraction.
// i,j,k,m span no occupied orbitals, a,b,c,e span nv virtual orbitals,
// and s spans ns selected occupied orbitals. The six source arrays are
// T1[i,a], T2[i,j,a,b], GV[i,a,b,e], GO[i,a,j,m], GG[i,a,j,b] and Fov[i,a].
// T2V and T2O reuse T2 with the contracted e or m axis left bare.
enum triples_kind { T1, T2, GV, GO, GG, FOV, T2V, T2O, NTYPES };

struct triples_tensor_spec {
    size_t kind, source, rank;
    std::array<size_t, 4> dims;
    // 0 identity, 1 occupied factor O, 2 virtual factor V. Codes 3 and 4
    // mark selected axes on the two sides. Symmetric dressing maps 3 to
    // 4 and applies U^T to the O-dressed axis on both sides.
    std::array<size_t, 4> transform;
};

struct triples_layout {
    std::vector<triples_tensor_spec> tensors;
    // projected[side][kind][slot] selects the tensor for a given occupied
    // slot. Side 0 supplies connected terms and side 1 supplies singles.
    size_t projected[2][NTYPES][2];

    triples_layout(size_t no, size_t nv, size_t ns) {
        // The first eight slots are unprojected. Pad rank-two shapes with ones.
        tensors = {{T1, 0, 2, {no, nv, 1, 1}, {1, 2, 0, 0}},
                   {T2, 1, 4, {no, no, nv, nv}, {1, 1, 2, 2}},
                   {GV, 2, 4, {no, nv, nv, nv}, {1, 2, 2, 0}},
                   {GO, 3, 4, {no, nv, no, no}, {1, 2, 1, 0}},
                   {GG, 4, 4, {no, nv, no, nv}, {1, 2, 1, 2}},
                   {FOV, 5, 2, {no, nv, 1, 1}, {1, 2, 0, 0}},
                   {T2V, 1, 4, {no, no, nv, nv}, {1, 1, 2, 0}},
                   {T2O, 1, 4, {no, no, nv, nv}, {0, 1, 2, 2}}};
        for (size_t side = 0; side < 2; ++side)
            for (size_t kind = 0; kind < NTYPES; ++kind)
                for (size_t slot = 0; slot < 2; ++slot) {
                    projected[side][kind][slot] = kind;
                    if (side == 0 && (kind == T1 || kind == T2 || kind == GG || kind == FOV))
                        continue;
                    if (kind == T2O && slot != 1)
                        continue;
                    const bool two =
                        (kind == T2 || kind == T2V || kind == T2O || kind == GO || kind == GG);
                    if (slot && !two)
                        continue;
                    const size_t axis = slot ? ((kind == GO || kind == GG) ? 2 : 1) : 0;
                    auto spec = tensors[kind];
                    spec.dims[axis] = ns;
                    spec.transform[axis] = side ? 4 : 3;
                    projected[side][kind][slot] = tensors.size();
                    tensors.push_back(spec);
                }
    }
};

inline bool triples_doubles_kind(size_t kind) {
    return kind == T2 || kind == T2V || kind == T2O;
}
}} // namespace ccsd_native::triples
#endif
