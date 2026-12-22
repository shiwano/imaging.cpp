#include "modules/layout.hpp"
#include "modules/linear.hpp"
#include <algorithm>
#include <cmath>

namespace transnetv2 {
namespace {
constexpr int window = 100, step = 50, context_frames = 25;
constexpr int pixels = 48 * 27, bytes = pixels * 3;

struct TransNet : Graph {
    ggml_tensor *input, *histograms, *output;

    ggml_tensor *dilated(ggml_tensor *x, const std::string &name, int filters) {
        ggml_tensor *columns = nullptr, *features = nullptr;
        int area = x->ne[0] * x->ne[1];
        for (int d : {1, 2, 4, 8}) {
            auto branch = name + "." + std::to_string(d);
            auto spatial = model.matrix(branch + ".spatial.weight", 3, 3, x->ne[2], filters * 2);
            if (!columns)
                columns = imaging::rows(c, ggml_im2col(c, spatial, x, 1, 1, 1, 1, 1, 1, true, spatial->type));
            if (columns->type != spatial->type) throw std::runtime_error("mixed spatial kernel types");
            auto y = ggml_mul_mat(c, ggml_reshape_2d(c, spatial, columns->ne[0], filters * 2), columns);
            // Treat each spatial position as a column and time as the dilated convolution axis.
            y = ggml_reshape_3d(c, ggml_cont(c, ggml_transpose(c, y)), area, window, filters * 2);
            auto temporal = model.matrix(branch + ".temporal.weight", 1, 3, filters * 2, filters);
            auto frames = ggml_im2col(c, temporal, y, 1, 1, 0, d, 1, d, true, temporal->type);
            y = ggml_mul_mat(c, ggml_reshape_2d(c, temporal, filters * 6, filters), imaging::rows(c, frames));
            features = features ? ggml_concat(c, features, y, 0) : y;
        }
        auto scaled = ggml_mul(c, features, model.tensor(name + ".scale", filters * 4));
        auto y = ggml_add(c, scaled, model.tensor(name + ".bias", filters * 4));
        return ggml_reshape_4d(c, ggml_relu(c, y), filters * 4, x->ne[0], x->ne[1], window);
    }

    ggml_tensor *similarity(ggml_tensor *x, const std::string &name) {
        x = ggml_l2_norm(c, x, 1e-12f);
        auto pairs = ggml_mul_mat(c, x, x);
        auto padded = ggml_pad_ext(c, pairs, 50, 50, 0, 0, 0, 0, 0, 0);
        auto band = ggml_view_2d(c, padded, 101, window, padded->nb[1] + padded->nb[0], 0);
        return ggml_relu(c, imaging::linear(c, model, ggml_cont(c, band), name + ".fc", 128));
    }

    explicit TransNet(const Weights &m) : Graph(m, 48, 27, 0, 0) {
        input = ggml_new_tensor_4d(c, GGML_TYPE_F32, 48, 27, 3, window);
        histograms = ggml_new_tensor_2d(c, GGML_TYPE_F32, 512, window);
        ggml_set_input(input);
        ggml_set_input(histograms);
        auto x = input;
        ggml_tensor *means = nullptr;
        for (int stage = 0; stage < 3; ++stage) {
            int filters = 16 << stage;
            auto name = "stage." + std::to_string(stage);
            auto shortcut = dilated(x, name + ".0", filters);
            auto residual = dilated(imaging::planar(c, shortcut), name + ".1", filters);
            x = imaging::planar(c, ggml_add(c, shortcut, residual));
            x = ggml_pool_2d(c, x, GGML_OP_POOL_AVG, 2, 2, 2, 2, 0, 0);
            auto flat = ggml_reshape_3d(c, x, x->ne[0] * x->ne[1], filters * 4, window);
            auto mean = ggml_reshape_2d(c, ggml_mean(c, flat), filters * 4, window);
            means = means ? ggml_concat(c, means, mean, 0) : mean;
        }
        auto projection = imaging::linear(c, m, means, "frame_sim_layer.projection", 128);
        auto frames = similarity(projection, "frame_sim_layer");
        auto colors = similarity(histograms, "color_hist_layer");
        x = ggml_reshape_2d(c, imaging::interleaved(c, x), 256 * 3 * 6, window);
        x = ggml_concat(c, ggml_concat(c, colors, frames, 0), x, 0);
        x = ggml_relu(c, imaging::linear(c, m, x, "fc1", 1024));
        output = ggml_sigmoid(c, imaging::linear(c, m, x, "cls_layer1", 1));
        ggml_set_output(output);
        ggml_build_forward_expand(graph, output);
    }

    void populate(const Weights &, const imaging_image &image) override {
        std::vector<float> rgb(window * bytes), bins(window * 512);
        auto p = image.data;
        for (int t = 0; t < window; ++t)
            for (int i = 0; i < pixels; ++i, p += 3) {
                for (int k = 0; k < 3; ++k) rgb[(3 * t + k) * pixels + i] = p[k] / 255.f;
                ++bins[t * 512 + (p[0] >> 5) * 64 + (p[1] >> 5) * 8 + (p[2] >> 5)];
            }
        ggml_backend_tensor_set(input, rgb.data(), 0, ggml_nbytes(input));
        ggml_backend_tensor_set(histograms, bins.data(), 0, ggml_nbytes(histograms));
    }

    void read(imaging_result &result) const override {
        float scores[step];
        ggml_backend_tensor_get(output, scores, context_frames * sizeof(float), sizeof(scores));
        for (float score : scores) {
            if (!std::isfinite(score)) throw std::runtime_error("invalid TransNet V2 probability");
            result.probabilities.push_back(score);
        }
    }
};
}

std::unique_ptr<Graph> build(const Weights &model) {
    return std::make_unique<TransNet>(model);
}

void run(imaging_session &session, const imaging_request &request, imaging_result &result) {
    session.prepare(48, 27, 0, 0);
    size_t count = 0;
    for (const auto &chunk : request.chunks) count += chunk.count;
    size_t windows = (count + step - 1) / step;
    result.probabilities.reserve(windows * step);
    std::vector<uint8_t> buffer(window * bytes);
    imaging_image image{buffer.data(), buffer.size(), 48 * 3, 48, 27 * window, IMAGING_RGB8};
    size_t chunk = 0;
    int frame = 0;
    for (size_t i = 0; i < windows; ++i) {
        if (i) std::copy_n(buffer.data() + step * bytes, step * bytes, buffer.data());
        for (int t = i ? step : 0; t < window; ++t) {
            const auto &f = request.chunks[chunk];
            auto src = f.data + frame * f.frame_stride;
            for (int y = 0; y < 27; ++y)
                std::copy_n(src + y * f.row_stride, 144, buffer.data() + t * bytes + y * 144);
            if (!i && t < context_frames) continue;
            if (frame + 1 < f.count) ++frame;
            else if (chunk + 1 < request.chunks.size()) {
                ++chunk;
                frame = 0;
            }
        }
        session.compute(request, image, result, i, windows);
    }
    result.probabilities.resize(count);
}
}
