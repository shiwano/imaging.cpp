#pragma once
#include "imaging.h"
#include <vector>

namespace imaging {
float cubic(float x);
std::vector<uint8_t> rgb8(const imaging_image &image);
std::vector<uint8_t> lanczos_rgb(const std::vector<uint8_t> &pixels, int width, int height, int size);
std::vector<uint8_t> resize_rgb(const std::vector<uint8_t> &pixels, int width, int height, int w, int h, bool bicubic);
std::vector<uint8_t> center_crop_rgb(const std::vector<uint8_t> &pixels, int width, int height, int edge, int crop,
                                     bool bicubic = true);
std::vector<uint8_t> bilinear_rgb(const std::vector<uint8_t> &pixels, int width, int height, int size);
std::vector<uint8_t> bicubic_mask(const std::vector<uint8_t> &pixels, int size, int width, int height);
std::vector<float> planar_rgb(const imaging_image &image);
void interpolate_positions(const float *src, float *dst, int w, int h, int dim);
}

namespace ben2 {
void refine_foreground(const std::vector<uint8_t> &rgb, const std::vector<uint8_t> &mask, int width, int height,
                       std::vector<uint8_t> &rgba);
}
