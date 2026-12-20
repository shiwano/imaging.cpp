#include "io/image.hpp"
#include <algorithm>

int main() {
    auto mask = imaging::bicubic_mask({0, 70, 255, 255, 128, 0, 1, 254, 30}, 3, 5, 2);
    if (mask != std::vector<uint8_t>{99, 91, 85, 136, 165, 99, 149, 212, 85, 0}) return 1;
    std::vector<uint8_t> rgb(30), rgba(40);
    for (int i = 0; i < 30; ++i) rgb[i] = i * 8;
    ben2::refine_foreground(rgb, mask, 5, 2, rgba);
    const uint8_t red[] = {75, 88, 92, 92, 108, 122, 136, 159, 140, 121};
    for (int i = 0; i < 10; ++i) {
        for (int k = 0; k < 3; ++k)
            if (rgba[4 * i + k] != red[i] + k * 8) return 1;
        if (rgba[4 * i + 3] != mask[i]) return 1;
    }
    ben2::refine_foreground({13, 37, 90}, {255}, 1, 1, rgba);
    return rgba[0] != 13 || rgba[1] != 37 || rgba[2] != 90 || rgba[3] != 255;
}
