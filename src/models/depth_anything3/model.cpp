#include "blocks/dpt.hpp"
#include "modules/conv.hpp"
#include "modules/layout.hpp"
#include "modules/linear.hpp"
#include <algorithm>
#include <cmath>

namespace depth_anything3 {
namespace {
void resize_pixels(std::vector<float> &pixels, int width, int height, int w, int h) {
    if (width == w && height == h) return;
    bool up = w > width || h > height;
    // OpenCV falls back to 11-bit interpolation coefficients for single rows and columns.
    bool fixed = up && (width == 1 || height == 1);
    auto pass = [&](int src, int dst, int rows) {
        std::vector<float> out(size_t(dst) * rows * 3);
        double scale = double(src) / dst;
        for (int x = 0; x < dst; ++x) {
            double start = x * scale, end = (x + 1) * scale;
            double center = (x + .5) * scale - .5;
            int first = up ? int(std::floor(center)) - 1 : int(start);
            int last = up ? first + 4 : std::min(src, int(std::ceil(end)));
            for (int i = first; i < last; ++i) {
                float weight = up ? imaging::cubic(center - i)
                                  : (std::min(end, i + 1.) - std::max(start, double(i))) / scale;
                if (fixed) weight = std::nearbyint(weight * 2048.f) / 2048.f;
                int j = std::clamp(i, 0, src - 1);
                for (int k = 0; k < 3; ++k)
                    for (int y = 0; y < rows; ++y)
                        out[(k * dst + x) * rows + y] += weight * pixels[(k * rows + y) * src + j];
            }
        }
        pixels.swap(out);
    };
    pass(width, w, height);
    pass(height, h, w);
    for (auto &p : pixels) p = std::clamp(std::nearbyint(p * 255.f), 0.f, 255.f) / 255.f;
}

struct DepthGraph : imaging::DPT {
    Tensor maps, fov;
    std::array<Tensor, 3> coords;
    std::vector<Positions> grids;

    Tensor add_uv(Tensor x) {
        int n = x->ne[0] / 2, cols = x->ne[1], rows = x->ne[2];
        auto u = ggml_new_tensor_2d(c, GGML_TYPE_F32, n, cols);
        auto v = ggml_new_tensor_3d(c, GGML_TYPE_F32, n, 1, rows);
        ggml_set_input(u);
        ggml_set_input(v);
        grids.push_back({u, v});
        auto horizontal = ggml_repeat_4d(c, u, n, cols, rows, 1);
        auto vertical = ggml_repeat_4d(c, v, n, cols, rows, 1);
        return ggml_add(c, x, ggml_concat(c, horizontal, vertical, 0));
    }

    static void set_axis(Tensor axis, float diagonal) {
        int n = axis->ne[0], length = ggml_nrows(axis);
        std::vector<float> data(ggml_nelements(axis));
        for (int j = 0; j < n / 2; ++j) {
            float frequency = std::pow(100.f, -2.f * j / n);
            for (int i = 0; i < length; ++i) {
                float angle = (2 * i + 1 - length) / diagonal * frequency;
                data[i * n + j] = .1f * std::sin(angle);
                data[i * n + j + n / 2] = .1f * std::cos(angle);
            }
        }
        ggml_backend_tensor_set(axis, data.data(), 0, ggml_nbytes(axis));
    }

    DepthGraph(const Weights &m, int width, int height, int cols, int rows, bool base)
        : DPT(m, width, height, cols, rows, base ? 768 : 384, "pretrained.", true) {
        for (auto &p : coords) {
            p = ggml_new_tensor_1d(c, GGML_TYPE_I32, w * h + 1);
            ggml_set_input(p);
        }
        const string prefix = "pretrained.";
        auto x = embed(prefix, rgb);
        for (int i = 0; i < 4; ++i) x = transform(x, prefix, i);
        auto camera = ggml_view_1d(c, model.tensor(prefix + "camera_token", dim, 2), dim, 0);
        auto patches = ggml_view_2d(c, x, dim, w * h, x->nb[1], x->nb[1]);
        x = ggml_concat(c, camera, patches, 1);
        std::array<Tensor, 4> levels{};
        for (int i = 0; i < 4; ++i) {
            auto local = transform(x, prefix, 4 + 2 * i, {coords[0], coords[1]});
            x = transform(local, prefix, 5 + 2 * i, {coords[2], coords[2]});
            if (i == 3) {
                auto cls = ggml_concat(c, ggml_view_1d(c, local, dim, 0), ggml_view_1d(c, x, dim, 0), 0);
                auto a = ggml_relu(c, imaging::linear(c, model, cls, "cam_dec.backbone.0", 2 * dim));
                auto b = ggml_relu(c, imaging::linear(c, model, a, "cam_dec.backbone.2", 2 * dim));
                fov = ggml_relu(c, imaging::linear(c, model, b, "cam_dec.fc_fov.0", 2));
                ggml_set_output(fov);
                ggml_build_forward_expand(graph, fov);
            }
            auto tokens = ggml_concat(c, local, norm(x, prefix + "norm", 1e-5f), 0);
            auto spatial = ggml_view_3d(c, tokens, 2 * dim, w, h, tokens->nb[1], w * tokens->nb[1], tokens->nb[1]);
            auto features = norm(spatial, "head.norm", 1e-5f);
            levels[i] = add_uv(imaging::conv1x1(c, model, features, "head.projects." + std::to_string(i), (dim / 8) << i));
        }
        auto y = add_uv(fuse(levels, "head.", dim / 6));
        y = ggml_relu(c, conv(y, "head.scratch.output_conv2.0", 32));
        y = ggml_exp(c, imaging::conv1x1(c, model, y, "head.scratch.output_conv2.2", 2));
        maps = resize(imaging::planar(c, y), width, height);
        ggml_set_output(maps);
        ggml_build_forward_expand(graph, maps);
    }

    void populate(const Weights &host, const imaging_image &image) override {
        set_position(host, "pretrained.");
        auto pixels = imaging::planar_rgb(image);
        double scale = 14. * std::max(w, h) / std::max(width, height);
        int a = std::nearbyint(width * scale), b = std::nearbyint(height * scale);
        resize_pixels(pixels, width, height, a, b);
        resize_pixels(pixels, a, b, w * 14, h * 14);
        constexpr float mean[] = {.485f, .456f, .406f}, sd[] = {.229f, .224f, .225f};
        for (size_t i = 0; i < pixels.size(); ++i) {
            int k = i / (pixels.size() / 3);
            pixels[i] = (pixels[i] - mean[k]) / sd[k];
        }
        ggml_backend_tensor_set(rgb, pixels.data(), 0, ggml_nbytes(rgb));
        std::vector<int32_t> pos(w * h + 1);
        for (int k = 0; k < 3; ++k) {
            for (int i = 0; i < w * h; ++i) pos[i + 1] = 1 + (k == 0 ? i / w : k == 1 ? i % w : 0);
            ggml_backend_tensor_set(coords[k], pos.data(), 0, ggml_nbytes(coords[k]));
        }
        for (auto [u, v] : grids) {
            float diagonal = std::hypot(float(u->ne[1]), float(v->ne[2]));
            set_axis(u, diagonal);
            set_axis(v, diagonal);
        }
    }

    void read(imaging_result &r) const override {
        float angles[2];
        ggml_backend_tensor_get(fov, angles, 0, sizeof(angles));
        float cx = width * .5f, cy = height * .5f;
        float fx = cx / std::max(std::tan(angles[1] * .5f), 1e-6f);
        float fy = cy / std::max(std::tan(angles[0] * .5f), 1e-6f);
        r.intrinsics = {fx, 0, cx, 0, fy, cy, 0, 0, 1};
        size_t count = size_t(width) * height, bytes = count * sizeof(float);
        r.depth.resize(count);
        r.confidence.resize(count);
        r.points.resize(3 * count);
        ggml_backend_tensor_get(maps, r.depth.data(), 0, bytes);
        ggml_backend_tensor_get(maps, r.confidence.data(), bytes, bytes);
        for (size_t i = 0; i < count; ++i) {
            float z = r.depth[i];
            r.confidence[i] += 1;
            r.points[3 * i] = (i % width + .5f - cx) * z / fx;
            r.points[3 * i + 1] = (i / width + .5f - cy) * z / fy;
            r.points[3 * i + 2] = z;
        }
    }
};
}

std::unique_ptr<Graph> build(const Weights &model, int width, int height, int cols, int rows, bool base) {
    return std::make_unique<DepthGraph>(model, width, height, cols, rows, base);
}
}
