#ifndef DISTRIBUTED_HPP
#define DISTRIBUTED_HPP

#include "tensor.hpp"
#include <vector>

namespace gkcc {

class DistributedTrainer {
public:
    static void all_reduce(std::vector<Tensor*>& params); // Stub for all-reduce
    static void broadcast(Tensor& param, int root = 0); // Stub for broadcast
    static int get_rank(); // Stub for rank
    static int get_world_size(); // Stub for world size
};

} // namespace gkcc

#endif