#include "distributed.hpp"

namespace gkcc {

void DistributedTrainer::all_reduce(std::vector<Tensor*>& params) {
    // Stub: In real implementation, use MPI or similar
    // For now, do nothing (single device)
}

void DistributedTrainer::broadcast(Tensor& param, int root) {
    // Stub
}

int DistributedTrainer::get_rank() {
    return 0; // Single device
}

int DistributedTrainer::get_world_size() {
    return 1; // Single device
}

} // namespace gkcc