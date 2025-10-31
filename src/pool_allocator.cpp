#include "pool_allocator.hpp"

void* PoolAllocator::allocate(size_t size) {
    // For simplicity, always allocate new to avoid size mismatch
    return std::aligned_alloc(64, size);
}

void PoolAllocator::deallocate(void* ptr) {
    std::free(ptr);
}