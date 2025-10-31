#ifndef POOL_ALLOCATOR_HPP
#define POOL_ALLOCATOR_HPP

#include <vector>
#include <cstdlib>

class PoolAllocator {
    std::vector<void*> pool;
    size_t block_size;
public:
    PoolAllocator(size_t bs) : block_size(bs) {}
    void* allocate(size_t size);
    void deallocate(void* ptr);
};

#endif