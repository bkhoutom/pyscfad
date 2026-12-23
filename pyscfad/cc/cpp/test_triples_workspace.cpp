#include "triples_workspace.h"
#include <iostream>
#include <stdexcept>

using ccsd_native::triples::plan_workspace;

void require(bool condition) {
    if (!condition) throw std::runtime_error("triples workspace policy failed");
}

int main() {
    // Regression: allocating cache first used to leave only four workers.
    const size_t no=54, nv=276, cube=nv*nv*nv, gib=size_t(1)<<30;
    const size_t scratch=(8*cube+6*no*nv*nv+8*nv*nv+no*nv)*8;
    const size_t block=cube*16;
    auto plan=plan_workspace(16*gib,scratch,block,1485,128,32);
    require(plan.workers==9 && plan.batch_size==9);
    plan=plan_workspace(64*gib,scratch,block,1485,128,32);
    require(plan.workers==32 && plan.batch_size==32);
    plan=plan_workspace(16*gib,scratch,block,1485,3,32);
    require(plan.workers==3 && plan.batch_size==3);

    // Exhaustive small integer budgets: independently enumerate feasible teams
    // and batches, checking maximum concurrency and the advisory fallback.
    for (size_t scratch_bytes : {size_t(1),size_t(7),size_t(31)})
    for (size_t block_bytes : {size_t(1),size_t(5),size_t(17)})
    for (size_t blocks : {size_t(1),size_t(3),size_t(19)})
    for (size_t cap : {size_t(1),size_t(4),size_t(16)})
    for (size_t threads : {size_t(1),size_t(2),size_t(8)})
    for (size_t budget=0; budget<=256; ++budget) {
        size_t best_workers=0;
        for (size_t batch=1; batch<=blocks && batch<=cap; ++batch)
        for (size_t workers=1; workers<=threads && workers<=batch; ++workers)
            if (batch*block_bytes+workers*scratch_bytes<=budget &&
                workers>best_workers) {
                best_workers=workers;
            }
        const auto got=plan_workspace(budget,scratch_bytes,block_bytes,blocks,cap,threads);
        require(got.workers==(best_workers ? best_workers : 1));
        require(got.batch_size==got.workers);
    }
    std::cout << "triples workspace policy passed\n";
}
