#ifndef DATA_LOADERS_HPP
#define DATA_LOADERS_HPP

#include "tensor.hpp"
#include <vector>
#include <string>

namespace gkcc {

class CSVLoader {
public:
    static std::vector<Tensor> load_csv(const std::string& filename, bool has_header = false);
};

class ImageLoader {
public:
    // Simple BMP loader (24-bit)
    static Tensor load_bmp(const std::string& filename);
    static void save_bmp(const std::string& filename, const Tensor& image);
};

} // namespace gkcc

#endif