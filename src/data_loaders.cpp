#include "data_loaders.hpp"
#include <fstream>
#include <sstream>
#include <iostream>
#include <vector>
#include <cstring>

namespace gkcc {

std::vector<Tensor> CSVLoader::load_csv(const std::string& filename, bool has_header) {
    std::vector<Tensor> data;
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Failed to open file: " << filename << std::endl;
        return data;
    }
    std::string line;
    std::vector<std::vector<float>> rows;
    while (std::getline(file, line)) {
        if (has_header && rows.empty()) continue;
        std::stringstream ss(line);
        std::string cell;
        std::vector<float> row;
        while (std::getline(ss, cell, ',')) {
            row.push_back(std::stof(cell));
        }
        rows.push_back(row);
    }
    if (rows.empty()) return data;
    size_t num_cols = rows[0].size();
    for (size_t c = 0; c < num_cols; ++c) {
        Tensor col({rows.size()});
        for (size_t r = 0; r < rows.size(); ++r) {
            col[r] = rows[r][c];
        }
        data.push_back(col);
    }
    return data;
}

Tensor ImageLoader::load_bmp(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Failed to open BMP file: " << filename << std::endl;
        return Tensor();
    }
    // Simple BMP header read (24-bit)
    char header[54];
    file.read(header, 54);
    int width = *(int*)&header[18];
    int height = *(int*)&header[22];
    int data_offset = *(int*)&header[10];
    file.seekg(data_offset, std::ios::beg);
    int row_padded = (width * 3 + 3) & (~3);
    std::vector<char> img_data(row_padded * height);
    file.read(img_data.data(), img_data.size());
    Tensor image({height, width, 3});
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int idx = (height - 1 - y) * row_padded + x * 3;
            image(y, x, 0) = img_data[idx + 2] / 255.0f; // R
            image(y, x, 1) = img_data[idx + 1] / 255.0f; // G
            image(y, x, 2) = img_data[idx] / 255.0f;     // B
        }
    }
    return image;
}

void ImageLoader::save_bmp(const std::string& filename, const Tensor& image) {
    // Simplified save, assume (h, w, 3)
    int height = image.shape()[0];
    int width = image.shape()[1];
    int row_padded = (width * 3 + 3) & (~3);
    int file_size = 54 + row_padded * height;
    char header[54] = {0};
    header[0] = 'B'; header[1] = 'M';
    *(int*)&header[2] = file_size;
    *(int*)&header[10] = 54;
    *(int*)&header[14] = 40;
    *(int*)&header[18] = width;
    *(int*)&header[22] = height;
    *(short*)&header[26] = 1;
    *(short*)&header[28] = 24;
    std::ofstream file(filename, std::ios::binary);
    file.write(header, 54);
    std::vector<char> img_data(row_padded * height, 0);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int idx = (height - 1 - y) * row_padded + x * 3;
            img_data[idx + 2] = (char)(image(y, x, 0) * 255); // R
            img_data[idx + 1] = (char)(image(y, x, 1) * 255); // G
            img_data[idx] = (char)(image(y, x, 2) * 255);     // B
        }
    }
    file.write(img_data.data(), img_data.size());
}

} // namespace gkcc