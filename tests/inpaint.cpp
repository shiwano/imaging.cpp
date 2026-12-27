#include "pipelines/video_inpaint/sample.hpp"

int main() {
    const uint8_t mask[9] = {0, 0, 0, 0, 1, 0, 0, 0, 0};
    for (int y = 0; y < 3; ++y)
        for (int x = 0; x < 3; ++x)
            if (video_inpaint::Sample(3, 3, x, y).masked(mask) != (x == 1 && y == 1)) return 1;
    if (!video_inpaint::Sample(3, 3, .5f, .5f).masked(mask)) return 2;
    if (video_inpaint::Sample(3, 3, 0, .5f).masked(mask)) return 3;
    return 0;
}
