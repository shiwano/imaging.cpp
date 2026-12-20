#include "core/internal.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace moge {
namespace {
struct Sample {
    double x, y, z, u, v;
};

struct Fit {
    double focal = 1, shift = 0, loss = 0, gradient = 0, curvature = 0;
};

Fit evaluate(const std::vector<Sample> &samples, double shift) {
    double a = 0, b = 0, da = 0, db = 0;
    for (auto p : samples) {
        double inv = 1 / (p.z + shift);
        double dot = (p.x * p.u + p.y * p.v) * inv;
        double square = (p.x * p.x + p.y * p.y) * inv * inv;
        a += dot;
        b += square;
        da -= dot * inv;
        db -= 2 * square * inv;
    }
    if (b < 1e-18) return {};
    Fit fit;
    fit.shift = shift;
    fit.focal = a / b;
    double df = (da - fit.focal * db) / b;
    for (auto p : samples) {
        double inv = 1 / (p.z + shift);
        double f = fit.focal * inv;
        double dx = f * p.x - p.u, dy = f * p.y - p.v;
        double derivative = (df - f) * inv;
        fit.loss += dx * dx + dy * dy;
        fit.gradient += derivative * (dx * p.x + dy * p.y);
        fit.curvature += derivative * derivative * (p.x * p.x + p.y * p.y);
    }
    return fit;
}

Fit recover(const imaging_result &r, double diagonal) {
    std::vector<Sample> samples;
    samples.reserve(4096);
    for (int j = 0; j < 64; ++j) {
        for (int i = 0; i < 64; ++i) {
            int x = i * r.width / 64, y = j * r.height / 64;
            int k = y * r.width + x;
            if (!r.mask[k]) continue;
            auto p = &r.points[k * 3];
            samples.push_back({p[0], p[1], p[2], (2 * x + 1 - r.width) / diagonal,
                               (2 * y + 1 - r.height) / diagonal});
        }
    }
    if (samples.size() < 2) return {};
    auto fit = evaluate(samples, 0);
    double damping = 1e-6;
    for (int i = 0; i < 64 && fit.curvature > 1e-20; ++i) {
        auto next = evaluate(samples, fit.shift - fit.gradient / (fit.curvature + damping));
        if (next.loss < fit.loss) {
            bool done = fit.loss - next.loss < 1e-3 * fit.loss;
            fit = next;
            if (done) break;
            damping *= 0.25;
        } else {
            damping *= 10;
        }
    }
    return fit;
}
}

void project(imaging_result &r, float scale) {
    double diagonal = std::hypot(r.width, r.height);
    auto fit = recover(r, diagonal);
    float f = float(fit.focal * diagonal / 2);
    float cx = r.width * 0.5f, cy = r.height * 0.5f;
    if (!std::isfinite(f) || f <= 0 || !std::isfinite(scale) || scale <= 0)
        throw std::runtime_error("invalid camera parameters");
    r.intrinsics = {f, 0, cx, 0, f, cy, 0, 0, 1};
    r.depth.resize(r.mask.size());
    for (size_t i = 0; i < r.depth.size(); ++i) {
        auto p = &r.points[i * 3];
        auto n = &r.normal[i * 3];
        float z = (p[2] + float(fit.shift)) * scale;
        if (!r.mask[i] || !(z > 0) || !std::isfinite(z)) {
            r.mask[i] = 0;
            r.depth[i] = std::numeric_limits<float>::infinity();
            std::fill_n(p, 3, r.depth[i]);
            std::fill_n(n, 3, 0.f);
            continue;
        }
        r.depth[i] = p[2] = z;
        p[0] = (float(i % r.width) + 0.5f - cx) * z / f;
        p[1] = (float(i / r.width) + 0.5f - cy) * z / f;
        float length = std::max(1e-12f, std::hypot(n[0], n[1], n[2]));
        for (int j = 0; j < 3; ++j) n[j] /= length;
    }
}
}
