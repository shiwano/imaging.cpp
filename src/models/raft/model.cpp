#include "modules/conv.hpp"
#include <algorithm>
#include <cmath>
#include <climits>

namespace raft {
namespace {
using T = ggml_tensor *;

struct RAFT : Graph {
    int cols, rows, n;
    T first, second, grid, output;
    std::array<T, 4> pyramid, offsets;

    T conv(T x, const std::string &name, int channels, int kernel = 3, int stride = 1, bool norm = false) {
        auto y = imaging::conv2d(c, model, x, name, channels, {kernel, stride, kernel / 2}, true);
        y = imaging::planar(c, y);
        if (!norm) return y;
        auto flat = ggml_reshape_2d(c, y, y->ne[0] * y->ne[1], channels);
        return ggml_reshape_3d(c, ggml_norm(c, flat, 1e-5f), y->ne[0], y->ne[1], channels);
    }

    T encode(T x, bool feature) {
        std::string prefix = feature ? "feature_encoder." : "context_encoder.";
        x = ggml_relu(c, conv(x, prefix + "convnormrelu.0", 32, 7, 2, feature));
        for (int i = 0; i < 6; ++i) {
            auto name = prefix + "layer" + std::to_string(i / 2 + 1) + "." + std::to_string(i % 2) + ".";
            int channels = 32 * (i / 2 + 1), stride = i && i % 2 == 0 ? 2 : 1;
            auto y = ggml_relu(c, conv(x, name + "convnormrelu1.0", channels / 4, 1, 1, feature));
            y = ggml_relu(c, conv(y, name + "convnormrelu2.0", channels / 4, 3, stride, feature));
            y = ggml_relu(c, conv(y, name + "convnormrelu3.0", channels, 1, 1, feature));
            if (stride == 2) x = conv(x, name + "downsample.0", channels, 1, 2, feature);
            x = ggml_relu(c, ggml_add(c, x, y));
        }
        return conv(x, prefix + "conv", feature ? 128 : 160, 1);
    }

    void correlate() {
        auto a = imaging::rows(c, imaging::interleaved(c, encode(first, true)));
        auto b = imaging::rows(c, imaging::interleaved(c, encode(second, true)));
        auto scores = ggml_scale(c, ggml_mul_mat(c, b, a), 1.f / std::sqrt(128.f));
        auto volume = ggml_reshape_3d(c, scores, cols, rows, n);
        for (int i = 0; i < 4; ++i) {
            if (i) volume = ggml_pool_2d(c, volume, GGML_OP_POOL_AVG, 2, 2, 2, 2, 0, 0);
            // A radius-3 window plus its bilinear neighbors fits even at a fully exterior center.
            pyramid[i] = ggml_pad_ext(c, volume, 8, 8, 8, 8, 0, 0, 0, 0);
            offsets[i] = ggml_new_tensor_1d(c, GGML_TYPE_F32, 49);
            ggml_set_input(offsets[i]);
        }
    }

    T lookup(T coords, int level) {
        auto p = pyramid[level];
        int stride = p->ne[0];
        auto axis = [&](int channel, int size) {
            auto v = ggml_view_2d(c, coords, 1, n, sizeof(float), channel * coords->nb[2]);
            return ggml_clamp(c, ggml_scale(c, v, 1.f / (1 << level)), -4, size - 16 + 3);
        };
        auto x = axis(0, stride), y = axis(1, p->ne[1]);
        auto left = ggml_floor(c, x), top = ggml_floor(c, y);
        auto dx = ggml_sub(c, x, left), dy = ggml_sub(c, y, top);
        auto base = ggml_add(c, left, ggml_scale_bias(c, top, stride, 8 * stride + 8));
        auto indices = ggml_add(c, ggml_repeat_4d(c, base, 49, n, 1, 1), offsets[level]);
        auto data = ggml_reshape_3d(c, p, 1, stride * p->ne[1], n);
        T sum = nullptr;
        for (int i = 0; i < 4; ++i) {
            auto index = ggml_scale_bias(c, indices, 1, i % 2 + (i / 2) * stride);
            auto values = ggml_get_rows(c, data, ggml_cast(c, index, GGML_TYPE_I32));
            auto wx = i % 2 ? dx : ggml_scale_bias(c, dx, -1, 1);
            auto wy = i / 2 ? dy : ggml_scale_bias(c, dy, -1, 1);
            auto part = ggml_mul(c, ggml_reshape_2d(c, values, 49, n), ggml_mul(c, wx, wy));
            sum = sum ? ggml_add(c, sum, part) : part;
        }
        return sum;
    }

    T update(T &hidden, T context, T coords) {
        auto corr = lookup(coords, 0);
        for (int i = 1; i < 4; ++i) corr = ggml_concat(c, corr, lookup(coords, i), 0);
        corr = ggml_reshape_3d(c, corr, 196, cols, rows);
        std::string motion = "update_block.motion_encoder.";
        corr = ggml_relu(c, imaging::conv1x1(c, model, corr, motion + "convcorr1.0", 96));
        auto flow = ggml_sub(c, coords, grid);
        auto f = ggml_relu(c, conv(flow, motion + "convflow1.0", 64, 7));
        f = ggml_relu(c, conv(f, motion + "convflow2.0", 32));
        auto features = ggml_concat(c, imaging::planar(c, corr), f, 2);
        features = ggml_relu(c, conv(features, motion + "conv.0", 80));
        auto input = ggml_concat(c, context, ggml_concat(c, features, flow, 2), 2);
        auto hx = ggml_concat(c, hidden, input, 2);
        std::string gru = "update_block.recurrent_block.convgru1.";
        auto z = ggml_sigmoid(c, conv(hx, gru + "convz", 96));
        auto r = ggml_sigmoid(c, conv(hx, gru + "convr", 96));
        auto q = ggml_tanh(c, conv(ggml_concat(c, ggml_mul(c, r, hidden), input, 2), gru + "convq", 96));
        hidden = ggml_add(c, ggml_mul(c, ggml_scale_bias(c, z, -1, 1), hidden), ggml_mul(c, z, q));
        auto head = ggml_relu(c, conv(hidden, "update_block.flow_head.conv1", 128));
        return ggml_add(c, coords, conv(head, "update_block.flow_head.conv2", 2));
    }

    RAFT(const Weights &model, int width, int height)
        : Graph(model, width, height, 0, 0), cols(std::max(16, (width + 7) / 8)),
          rows(std::max(16, (height + 7) / 8)), n(cols * rows) {
        if (int64_t(n) * (cols + 16) * (rows + 16) > INT_MAX)
            throw std::invalid_argument("RAFT correlation volume exceeds 32-bit indexing");
        first = ggml_new_tensor_3d(c, GGML_TYPE_F32, cols * 8, rows * 8, 3);
        second = ggml_dup_tensor(c, first);
        grid = ggml_new_tensor_3d(c, GGML_TYPE_F32, cols, rows, 2);
        for (auto t : {first, second, grid}) ggml_set_input(t);
        correlate();
        auto encoded = encode(first, false);
        auto hidden = ggml_tanh(c, ggml_view_3d(c, encoded, cols, rows, 96, encoded->nb[1], encoded->nb[2], 0));
        auto context = ggml_relu(c, ggml_view_3d(c, encoded, cols, rows, 64, encoded->nb[1], encoded->nb[2], 96 * encoded->nb[2]));
        auto coords = grid;
        for (int i = 0; i < 12; ++i) coords = update(hidden, context, coords);
        auto mode = uint32_t(GGML_SCALE_MODE_BILINEAR) | GGML_SCALE_FLAG_ALIGN_CORNERS;
        output = ggml_scale(c, ggml_interpolate(c, ggml_sub(c, coords, grid), cols * 8, rows * 8, 2, 1, mode), 8);
        ggml_set_output(output);
        ggml_build_forward_expand(graph, output);
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_MUL_MAT) ggml_prec_set_acc(node, GGML_PREC_F32);
        }
    }

    void upload(T dst, const uint8_t *data, size_t stride) {
        std::vector<float> pixels(ggml_nelements(dst));
        for (int y = 0; y < rows * 8; ++y) {
            auto row = data + std::min(y, height - 1) * stride;
            for (int x = 0; x < cols * 8; ++x) {
                auto rgb = row + 3 * std::min(x, width - 1);
                for (int i = 0; i < 3; ++i)
                    pixels[(i * rows * 8 + y) * cols * 8 + x] = rgb[i] / 255.f * 2 - 1;
            }
        }
        ggml_backend_tensor_set(dst, pixels.data(), 0, ggml_nbytes(dst));
    }

    void configure(const Weights &, const imaging_request &request) override {
        auto &f = request.chunks.back();
        upload(second, f.data + (f.count - 1) * f.frame_stride, f.row_stride);
    }

    void populate(const Weights &, const imaging_image &image) override {
        upload(first, image.data, image.stride);
        std::vector<float> xy(2 * n);
        for (int i = 0; i < n; ++i) {
            xy[i] = i % cols;
            xy[n + i] = i / cols;
        }
        ggml_backend_tensor_set(grid, xy.data(), 0, ggml_nbytes(grid));
        for (int i = 0; i < 4; ++i) {
            float delta[49];
            for (int j = 0; j < 49; ++j) delta[j] = j / 7 - 3 + (j % 7 - 3) * pyramid[i]->ne[0];
            ggml_backend_tensor_set(offsets[i], delta, 0, sizeof(delta));
        }
    }

    void read(imaging_result &result) const override {
        std::vector<float> values(ggml_nelements(output));
        ggml_backend_tensor_get(output, values.data(), 0, ggml_nbytes(output));
        result.flow.resize(2 * width * height);
        for (int i = 0; i < 2; ++i)
            for (int y = 0; y < height; ++y)
                std::copy_n(values.data() + (i * rows * 8 + y) * cols * 8, width,
                            result.flow.data() + (i * height + y) * width);
    }
};
}

std::unique_ptr<Graph> build(const Weights &model, int width, int height) {
    return std::make_unique<RAFT>(model, width, height);
}
}
