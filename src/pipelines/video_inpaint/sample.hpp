#pragma once
#include <cstdint>

namespace video_inpaint {
struct Sample {
    int i[4];
    float weight[4];
    Sample(int w, int h, float x, float y) {
        int a = int(x), b = int(y);
        x -= a;
        y -= b;
        i[0] = b * w + a;
        i[1] = i[0] + (a < w - 1);
        i[2] = i[0] + (b < h - 1 ? w : 0);
        i[3] = i[2] + (a < w - 1);
        weight[0] = (1 - x) * (1 - y);
        weight[1] = x * (1 - y);
        weight[2] = (1 - x) * y;
        weight[3] = x * y;
    }
    template <class V> float get(const V *v, int step = 1) const {
        float value = 0;
        for (int k = 0; k < 4; ++k) value += weight[k] * v[step * i[k]];
        return value;
    }
    bool masked(const uint8_t *mask) const { return get(mask) > 0; }
};
}
