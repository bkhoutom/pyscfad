#pragma once
#include <algorithm>
#include <cstddef>

namespace ccsd_native { namespace triples {

struct workspace_plan {
    size_t batch_size;
    size_t workers;
};

// Prioritize concurrent blocks over retaining more blocks in the cache.
// Each worker needs scratch plus one cached block. Leave unused headroom free
// once the largest feasible team is reserved.
// The caller supplies positive byte costs and block/thread/batch bounds.
inline workspace_plan plan_workspace(size_t budget, size_t scratch_bytes,
        size_t block_bytes, size_t blocks, size_t batch_limit, size_t threads) {
    const size_t ceiling = std::min(blocks, batch_limit);
    const size_t worker_limit = std::min(threads, ceiling);
    size_t workers = 0;
    // Division avoids overflow from multiplying a candidate team by its cost.
    for (size_t n = 1; n <= worker_limit; ++n) {
        const size_t per_worker = budget / n;
        if (scratch_bytes > per_worker || block_bytes > per_worker - scratch_bytes)
            break;
        workers = n;
    }
    // Preserve the existing advisory-budget behavior for tiny allowances.
    if (!workers) return {1, 1};
    return {workers, workers};
}

}}
