#include "blocks/dinov2.hpp"
#include "modules/conv.hpp"
#include "modules/layout.hpp"
#include "modules/linear.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace moge {
namespace {
using Tensor = ggml_tensor *;
using Pyramid = std::array<Tensor, 5>;
using std::string;
using std::to_string;
constexpr int channels[] = {1024, 256, 128, 64, 32};
struct MoGeGraph : imaging::DINOv2 {
    Tensor points, normal, mask, scale;
    Pyramid uv;
    Tensor feature = nullptr, raw = nullptr;
    bool refining = false;

    std::array<Tensor, 4> encode(Tensor &cls, Tensor image) {
        const string base = "encoder.backbone.";
        auto x = embed(base, image);
        std::array<Tensor, 4> features{};
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 6; ++j) x = transform(x, base, 6 * i + j);
            auto output = norm(x, base + "norm");
            if (i == 3) cls = ggml_view_1d(c, output, dim, 0);
            features[i] = ggml_view_3d(c, output, dim, w, h, output->nb[1], w * output->nb[1], output->nb[1]);
        }
        return features;
    }

    Tensor pad_edges(Tensor x, int axis) {
        auto edge = [&](int i) {
            return ggml_view_3d(c, x, axis == 0 ? 1 : x->ne[0], axis == 1 ? 1 : x->ne[1], x->ne[2], x->nb[1], x->nb[2],
                                i * x->nb[axis]);
        };
        auto left = ggml_concat(c, edge(0), x, axis);
        return ggml_concat(c, left, edge(x->ne[axis] - 1), axis);
    }

    Tensor conv(Tensor x, const string &name, int out) {
        auto padded = pad_edges(pad_edges(imaging::planar(c, x), 0), 1);
        return imaging::conv2d(c, model, padded, name, out, {3, 1, 0}, true);
    }

    Tensor upsample(Tensor x, const string &name, int out, bool bilinear) {
        int width = x->ne[1], height = x->ne[2];
        if (bilinear) {
            x = imaging::interleaved(c, resize(imaging::planar(c, x), width * 2, height * 2));
        } else {
            x = transpose_conv(x, name + ".0", out, 2);
        }
        return conv(x, name + ".1", out);
    }

    Pyramid stack(const string &name, const Pyramid &inputs) {
        Pyramid levels{};
        Tensor x = nullptr;
        for (int i = 0; i < 5; ++i) {
            auto feature = imaging::conv1x1(c, model, inputs[i], name + ".input_blocks." + to_string(i), channels[i]);
            x = x ? ggml_add(c, x, feature) : feature;
            if (i > 0 && i < 4) {
                for (int j = 0; j < (name == "neck" ? 2 : 1); ++j) {
                    auto block = name + ".res_blocks." + to_string(i) + "." + to_string(j) + ".layers.";
                    auto y = conv(ggml_relu(c, x), block + "2", channels[i]);
                    x = ggml_add(c, x, conv(ggml_relu(c, y), block + "5", channels[i]));
                }
            }
            levels[i] = x;
            if (i < 4) x = upsample(x, name + ".resamplers." + to_string(i), channels[i + 1], i == 3);
        }
        return levels;
    }

    MoGeGraph(const Weights &m, int width, int height, int cols, int rows, bool refine)
        : DINOv2(m, width, height, cols, rows, 1024, "encoder.backbone.") {
        auto mean = model.tensor("encoder.image_mean", 1, 1, 3);
        auto sd = model.tensor("encoder.image_std", 1, 1, 3);
        auto image = ggml_div(c, ggml_sub(c, resize(rgb, w * 14, h * 14, true), mean), sd);
        ggml_set_name(image, "preprocess");
        Tensor cls = nullptr;
        auto layers = encode(cls, image);
        Tensor encoded = nullptr;
        for (int i = 0; i < 4; ++i) {
            auto level = imaging::conv1x1(c, model, layers[i], "encoder.output_projections." + to_string(i), 1024);
            encoded = encoded ? ggml_add(c, encoded, level) : level;
        }
        ggml_set_name(encoded, "encoder");
        for (int i = 0; i < 5; ++i) {
            uv[i] = ggml_new_tensor_3d(c, GGML_TYPE_F32, 2, w << i, h << i);
            ggml_set_input(uv[i]);
        }
        Pyramid inputs = uv;
        inputs[0] = ggml_concat(c, encoded, uv[0], 0);
        if (refine) {
            feature = inputs[0];
            ggml_set_output(feature);
        }
        auto neck = stack("neck", inputs);
        auto head = [&](const string &name, int out) {
            auto y = imaging::conv1x1(c, model, stack(name, neck).back(), name + ".output_blocks.4", out);
            ggml_set_name(y, name.c_str());
            if (refine && name == "points_head") {
                raw = y;
                ggml_set_output(raw);
            }
            return imaging::interleaved(c, resize(imaging::planar(c, y), width, height));
        };
        points = head("points_head", 3);
        normal = head("normal_head", 3);
        mask = head("mask_head", 1);
        auto y = ggml_relu(c, imaging::linear(c, model, cls, "scale_head.0", 1024));
        y = ggml_relu(c, imaging::linear(c, model, y, "scale_head.2", 1024));
        scale = imaging::linear(c, model, y, "scale_head.4", 1);
        ggml_set_name(scale, "scale_head");
        for (auto output : {points, normal, mask, scale}) {
            ggml_set_output(output);
            ggml_build_forward_expand(graph, output);
        }
    }

    void populate(const Weights &host, const imaging_image &image) override;
    void read(imaging_result &result) const override;
};

void MoGeGraph::populate(const Weights &host, const imaging_image &image) {
    inputs(host, image, "encoder.backbone.");
    float diag = std::hypot(float(image.width), float(image.height));
    for (auto uv : this->uv) {
        std::vector<float> grid(ggml_nelements(uv));
        auto p = grid.data();
        int width = uv->ne[1], height = uv->ne[2];
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                *p++ = ((2.f * x + 1) / width - 1) * image.width / diag;
                *p++ = ((2.f * y + 1) / height - 1) * image.height / diag;
            }
        }
        ggml_backend_tensor_set(uv, grid.data(), 0, ggml_nbytes(uv));
    }
}

void finish(imaging_result &r, float scale) {
    for (size_t i = 0; i < r.mask.size(); ++i) {
        float z = std::exp(r.points[3 * i + 2]);
        r.points[3 * i] *= z;
        r.points[3 * i + 1] *= z;
        r.points[3 * i + 2] = z;
    }
    project(r, std::exp(scale));
}

void MoGeGraph::read(imaging_result &r) const {
    size_t n = size_t(width) * height;
    auto coords = refining ? raw : points;
    r.points.resize(ggml_nelements(coords));
    r.normal.resize(3 * n);
    std::vector<float> mask(n);
    ggml_backend_tensor_get(coords, r.points.data(), 0, ggml_nbytes(coords));
    ggml_backend_tensor_get(normal, r.normal.data(), 0, ggml_nbytes(normal));
    ggml_backend_tensor_get(this->mask, mask.data(), 0, ggml_nbytes(this->mask));
    r.mask.resize(n);
    for (size_t i = 0; i < n; ++i) r.mask[i] = mask[i] > 0 ? 255 : 0;
    if (!refining) {
        float value;
        ggml_backend_tensor_get(scale, &value, 0, sizeof(value));
        finish(r, value);
    }
}
}

void run(imaging_session &s, const imaging_request &q, imaging_result &r, int steps) {
    auto &base = static_cast<MoGeGraph &>(*s.plan);
    base.refining = steps > 0;
    s.compute(q, q.image, r, 0, size_t(steps) + 1);
    if (!steps) return;
    float scale;
    ggml_backend_tensor_get(base.scale, &scale, 0, sizeof(scale));
    std::vector<float> features(ggml_nelements(base.feature));
    ggml_backend_tensor_get(base.feature, features.data(), 0, ggml_nbytes(base.feature));
    refine(s, q, r, steps, base.w, base.h, features);
    finish(r, scale);
}

std::unique_ptr<Graph> build(const Weights &model, int width, int height, int cols, int rows, bool refine) {
    return std::make_unique<MoGeGraph>(model, width, height, cols, rows, refine);
}
}
