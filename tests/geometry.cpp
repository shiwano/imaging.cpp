#include "core/internal.hpp"
#include <cmath>
#include <iostream>

int main() {
    imaging_result r{};
    r.width = 97;
    r.height = 71;
    const int count = r.width * r.height;
    r.mask.resize(count, 255);
    constexpr float focal = 85.f, shift = 0.35f, scale = 1.75f;
    for (int i = 0; i < count; ++i) {
        float z = 1 + (i % 19) * 0.15f;
        float x = (i % r.width + 0.5f - r.width / 2.f) * z / focal;
        float y = (i / r.width + 0.5f - r.height / 2.f) * z / focal;
        r.points.insert(r.points.end(), {x, y, z - shift});
        r.normal.insert(r.normal.end(), {0, 3, 4});
        if (i % 7 == 0) r.mask[i] = 0;
    }
    auto original = r.points;
    moge::project(r, scale);
    if (std::abs(r.intrinsics[0] - focal) > 1e-4f || r.intrinsics[0] != r.intrinsics[4] || r.intrinsics[2] != 48.5f ||
        r.intrinsics[5] != 35.5f)
        return 1;
    for (int i = 0; i < count; ++i) {
        auto p = &r.points[3 * i];
        auto n = &r.normal[3 * i];
        if (i % 7 == 0) {
            if (r.mask[i] || !std::isinf(r.depth[i]) || !std::isinf(p[0]) || n[1] != 0) return 2;
            continue;
        }
        if (r.mask[i] != 255 || r.depth[i] != p[2] || n[1] != 0.6f || n[2] != 0.8f) return 3;
        original[3 * i + 2] += shift;
        for (int j = 0; j < 3; ++j)
            if (std::abs(original[3 * i + j] * scale - p[j]) > 1e-5f) return 4;
    }
}
