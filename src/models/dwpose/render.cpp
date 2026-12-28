#include "core/internal.hpp"
#include <algorithm>
#include <cmath>

namespace dwpose {
namespace {
struct Point {
    float x, y, score;
};
using Color = std::array<uint8_t, 3>;

Color hue(int index, int count, int brightness = 255) {
    Color color{};
    for (int i = 0; i < 3; ++i) {
        float h = std::abs(std::fmod(6.f * index / count + 6 - 2 * i, 6.f) - 3);
        color[i] = uint8_t(std::round(brightness * std::clamp(h - 1, 0.f, 1.f)));
    }
    return color;
}

struct Canvas {
    imaging_result &result;
    float threshold;

    void dot(Point p, int radius, Color color) {
        if (p.score <= threshold) return;
        int x = int(p.x), y = int(p.y);
        for (int j = std::max(0, y - radius); j <= std::min(result.height - 1, y + radius); ++j)
            for (int i = std::max(0, x - radius); i <= std::min(result.width - 1, x + radius); ++i)
                if ((i - x) * (i - x) + (j - y) * (j - y) <= radius * radius)
                    std::copy(color.begin(), color.end(), result.image.data() + 3 * (j * result.width + i));
    }

    void line(Point a, Point b, Color color, bool limb) {
        if (std::min(a.score, b.score) <= threshold) return;
        float dx = b.x - a.x, dy = b.y - a.y;
        int steps = std::max(1, int(std::ceil(std::max(std::abs(dx), std::abs(dy)))));
        for (int i = 0; i <= steps; ++i) {
            float t = float(i) / steps;
            int radius = limb ? int(std::round(8 * std::sqrt(t * (1 - t)))) : 1;
            dot({a.x + t * dx, a.y + t * dy, a.score}, radius, color);
        }
    }

    void draw(const float *data, int parts) {
        auto point = [&](int i) { return Point{data[3 * i], data[3 * i + 1], data[3 * i + 2]}; };
        if (parts & 1) {
            constexpr int order[] = {0, 0, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3};
            constexpr int edges[][2] = {{1, 2}, {1, 5},  {2, 3},   {3, 4},  {5, 6},   {6, 7},
                                        {1, 8}, {8, 9},  {9, 10},  {1, 11}, {11, 12}, {12, 13},
                                        {1, 0}, {0, 14}, {14, 16}, {0, 15}, {15, 17}};
            Point p[18];
            for (int i = 0; i < 18; ++i) p[i] = point(order[i]);
            auto a = p[2], b = p[5];
            p[1] = {(a.x + b.x) / 2, (a.y + b.y) / 2, std::min(a.score, b.score)};
            for (int i = 0; i < 17; ++i) line(p[edges[i][0]], p[edges[i][1]], hue(i, 18, 153), true);
            for (int i = 0; i < 18; ++i) dot(p[i], 4, hue(i, 18));
        }
        if (parts & 2) {
            for (int start : {91, 112}) {
                for (int i = 0; i < 20; ++i)
                    line(point(start + (i % 4 ? i : 0)), point(start + i + 1), hue(i, 20), false);
                for (int i = 0; i < 21; ++i) dot(point(start + i), 4, {0, 0, 255});
            }
        }
        if (parts & 4)
            for (int i = 23; i < 91; ++i) dot(point(i), 3, {255, 255, 255});
    }
};
}

void render(imaging_result &result, int parts, float threshold) {
    result.image.resize(3 * result.width * result.height);
    Canvas canvas{result, threshold};
    for (size_t i = 0; i < result.poses.size(); i += 399) canvas.draw(result.poses.data() + i, parts);
}
}
