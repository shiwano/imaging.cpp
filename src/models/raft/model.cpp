#include "modules/conv.hpp"
#include "modules/linear.hpp"
#include "modules/norm.hpp"
#include <algorithm>
#include <cmath>
#include <climits>

namespace raft {
namespace {
using T = ggml_tensor *;

struct RAFT : Graph {
    int cols, rows, n;
    bool sea, medium;
    int radius, pad, samples, left_pad, top_pad;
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

    T sea_encode(T x, const std::string &prefix) {
        x = ggml_relu(c, conv(x, prefix + "conv1", 64, 7, 2));
        constexpr int depths[] = {3, 4, 6};
        for (int stage = 0; stage < 3; ++stage) {
            int dim = 64 << stage;
            for (int i = 0; i < (medium ? depths[stage] : 2); ++i) {
                auto p = prefix + "layer" + std::to_string(stage + 1) + "." + std::to_string(i) + ".";
                int stride = stage && !i ? 2 : 1;
                auto y = ggml_relu(c, conv(x, p + "conv1", dim, 3, stride));
                y = ggml_relu(c, conv(y, p + "conv2", dim));
                if (stride == 2) x = conv(x, p + "downsample.0", dim, 1, 2);
                x = ggml_relu(c, ggml_add(c, x, y));
            }
        }
        return conv(x, prefix + "final_conv", 256, 1);
    }

    T refine(T hidden, T input, const std::string &p) {
        auto x = ggml_concat(c, hidden, input, 2);
        auto kernel = model.matrix(p + ".dwconv.weight", 7, 7, 1, 384);
        auto y = ggml_conv_2d_dw_direct(c, kernel, x, 1, 1, 3, 3, 1, 1);
        y = ggml_add(c, imaging::interleaved(c, y), model.tensor(p + ".dwconv.bias", 384));
        y = imaging::layer_norm(c, model, y, p + ".norm", 1e-6f);
        y = imaging::linear(c, model, imaging::rows(c, y), p + ".pwconv1", 512);
        y = imaging::linear(c, model, ggml_gelu_erf(c, y), p + ".pwconv2", 384);
        y = ggml_mul(c, y, model.tensor(p + ".gamma", 384));
        y = ggml_add(c, imaging::interleaved(c, x), ggml_reshape_3d(c, y, 384, cols, rows));
        return imaging::planar(c, imaging::conv1x1(c, model, y, p + ".final", 128));
    }

    T upsample(T hidden, T flow) {
        auto mask = ggml_relu(c, imaging::conv3x3(c, model, hidden, "upsample_weight.0", 256));
        mask = imaging::conv1x1(c, model, mask, "upsample_weight.2", 576);
        mask = ggml_reshape_3d(c, mask, 64, 9, n);
        mask = ggml_cont(c, ggml_transpose(c, mask));
        mask = ggml_soft_max(c, ggml_scale(c, ggml_reshape_2d(c, mask, 9, 64 * n), .25f));
        auto padded = ggml_pad_ext(c, ggml_scale(c, flow, 8), 1, 1, 1, 1, 0, 0, 0, 0);
        // Each of the 64 subpixels uses its own distribution over the same nine neighbors.
        T patches = nullptr;
        for (int i = 0; i < 9; ++i) {
            auto patch = ggml_view_3d(c, padded, cols, rows, 2, padded->nb[1], padded->nb[2],
                                      (i % 3) * padded->nb[0] + (i / 3) * padded->nb[1]);
            patches = patches ? ggml_concat(c, patches, patch, 3) : patch;
        }
        patches = ggml_reshape_3d(c, patches, n, 2, 9);
        patches = ggml_cont(c, ggml_permute(c, patches, 2, 1, 0, 3));
        auto y = ggml_mul_mat(c, ggml_reshape_3d(c, mask, 9, 64, n), patches);
        y = ggml_cont(c, ggml_permute(c, y, 0, 2, 1, 3));
        y = ggml_reshape_4d(c, y, 8, 8, cols, rows * 2);
        y = ggml_cont(c, ggml_permute(c, y, 0, 2, 1, 3));
        return ggml_reshape_3d(c, y, cols * 8, rows * 8, 2);
    }

    T sea_flow(int iterations) {
        auto encoded = conv(sea_encode(ggml_concat(c, first, second, 2), "cnet."), "init_conv", 256);
        auto hidden = ggml_view_3d(c, encoded, cols, rows, 128, encoded->nb[1], encoded->nb[2], 0);
        auto context = ggml_view_3d(c, encoded, cols, rows, 128, encoded->nb[1], encoded->nb[2], 128 * encoded->nb[2]);
        auto predict = [&] {
            auto y = conv(ggml_relu(c, conv(hidden, "flow_head.0", 256)), "flow_head.2", 6);
            return ggml_view_3d(c, y, cols, rows, 2, y->nb[1], y->nb[2], 0);
        };
        auto flow = predict();
        std::string p = "update_block.encoder.";
        for (int i = 0; i < iterations; ++i) {
            auto corr = neighborhood(ggml_add(c, grid, flow));
            corr = ggml_relu(c, imaging::conv1x1(c, model, corr, p + "convc1", 256));
            corr = ggml_relu(c, conv(imaging::planar(c, corr), p + "convc2", 192));
            auto f = ggml_relu(c, conv(flow, p + "convf1", 128, 7));
            f = ggml_relu(c, conv(f, p + "convf2", 64));
            auto motion = ggml_relu(c, conv(ggml_concat(c, corr, f, 2), p + "conv", 126));
            auto input = ggml_concat(c, context, ggml_concat(c, motion, flow, 2), 2);
            hidden = refine(hidden, input, "update_block.refine.0");
            hidden = refine(hidden, input, "update_block.refine.1");
            flow = ggml_add(c, flow, predict());
        }
        return upsample(hidden, flow);
    }

    void correlate() {
        auto a = imaging::rows(c, imaging::interleaved(c, sea ? sea_encode(first, "fnet.") : encode(first, true)));
        auto b = imaging::rows(c, imaging::interleaved(c, sea ? sea_encode(second, "fnet.") : encode(second, true)));
        auto scores = ggml_scale(c, ggml_mul_mat(c, b, a), 1.f / std::sqrt(float(a->ne[0])));
        auto volume = ggml_reshape_3d(c, scores, cols, rows, n);
        for (int i = 0; i < 4; ++i) {
            if (i) volume = ggml_pool_2d(c, volume, GGML_OP_POOL_AVG, 2, 2, 2, 2, 0, 0);
            // The window plus its bilinear neighbors fits even at a fully exterior center.
            pyramid[i] = ggml_pad_ext(c, volume, pad, pad, pad, pad, 0, 0, 0, 0);
            offsets[i] = ggml_new_tensor_1d(c, GGML_TYPE_F32, samples);
            ggml_set_input(offsets[i]);
        }
    }

    T lookup(T coords, int level) {
        auto p = pyramid[level];
        int stride = p->ne[0];
        auto axis = [&](int channel, int size) {
            auto v = ggml_view_2d(c, coords, 1, n, sizeof(float), channel * coords->nb[2]);
            return ggml_clamp(c, ggml_scale(c, v, 1.f / (1 << level)), -radius - 1, size - 2 * pad + radius);
        };
        auto x = axis(0, stride), y = axis(1, p->ne[1]);
        auto left = ggml_floor(c, x), top = ggml_floor(c, y);
        auto dx = ggml_sub(c, x, left), dy = ggml_sub(c, y, top);
        auto base = ggml_add(c, left, ggml_scale_bias(c, top, stride, pad * stride + pad));
        auto indices = ggml_add(c, ggml_repeat_4d(c, base, samples, n, 1, 1), offsets[level]);
        auto data = ggml_reshape_3d(c, p, 1, stride * p->ne[1], n);
        T sum = nullptr;
        for (int i = 0; i < 4; ++i) {
            auto index = ggml_scale_bias(c, indices, 1, i % 2 + (i / 2) * stride);
            auto values = ggml_get_rows(c, data, ggml_cast(c, index, GGML_TYPE_I32));
            auto wx = i % 2 ? dx : ggml_scale_bias(c, dx, -1, 1);
            auto wy = i / 2 ? dy : ggml_scale_bias(c, dy, -1, 1);
            auto part = ggml_mul(c, ggml_reshape_2d(c, values, samples, n), ggml_mul(c, wx, wy));
            sum = sum ? ggml_add(c, sum, part) : part;
        }
        return sum;
    }

    T neighborhood(T coords) {
        auto corr = lookup(coords, 0);
        for (int i = 1; i < 4; ++i) corr = ggml_concat(c, corr, lookup(coords, i), 0);
        return ggml_reshape_3d(c, corr, 4 * samples, cols, rows);
    }

    T update(T &hidden, T context, T coords) {
        auto corr = neighborhood(coords);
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

    T small_flow() {
        auto encoded = encode(first, false);
        auto hidden = ggml_tanh(c, ggml_view_3d(c, encoded, cols, rows, 96, encoded->nb[1], encoded->nb[2], 0));
        auto context =
            ggml_relu(c, ggml_view_3d(c, encoded, cols, rows, 64, encoded->nb[1], encoded->nb[2], 96 * encoded->nb[2]));
        auto coords = grid;
        for (int i = 0; i < 12; ++i) coords = update(hidden, context, coords);
        auto mode = uint32_t(GGML_SCALE_MODE_BILINEAR) | GGML_SCALE_FLAG_ALIGN_CORNERS;
        return ggml_scale(c, ggml_interpolate(c, ggml_sub(c, coords, grid), cols * 8, rows * 8, 2, 1, mode), 8);
    }

    RAFT(const Weights &model, int width, int height, const std::string &arch, int iterations)
        : Graph(model, width, height, iterations, 0), cols(std::max(16, (width + 7) / 8)),
          rows(std::max(16, (height + 7) / 8)), n(cols * rows), sea(arch != "raft-small"), medium(arch == "sea-raft-m"),
          radius(sea ? 4 : 3), pad(2 * radius + 2), samples((pad - 1) * (pad - 1)),
          left_pad(sea ? (cols * 8 - width) / 2 : 0), top_pad(sea ? (rows * 8 - height) / 2 : 0) {
        if (int64_t(n) * (cols + 2 * pad) * (rows + 2 * pad) > INT_MAX)
            throw std::invalid_argument("RAFT correlation volume exceeds 32-bit indexing");
        first = ggml_new_tensor_3d(c, GGML_TYPE_F32, cols * 8, rows * 8, 3);
        second = ggml_dup_tensor(c, first);
        grid = ggml_new_tensor_3d(c, GGML_TYPE_F32, cols, rows, 2);
        for (auto t : {first, second, grid}) ggml_set_input(t);
        correlate();
        output = sea ? sea_flow(iterations ? iterations : 4) : small_flow();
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
            auto row = data + std::clamp(y - top_pad, 0, height - 1) * stride;
            for (int x = 0; x < cols * 8; ++x) {
                auto rgb = row + 3 * std::clamp(x - left_pad, 0, width - 1);
                for (int i = 0; i < 3; ++i) pixels[(i * rows * 8 + y) * cols * 8 + x] = rgb[i] / 255.f * 2 - 1;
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
        std::vector<float> delta(samples);
        int side = 2 * radius + 1;
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < samples; ++j) delta[j] = j / side - radius + (j % side - radius) * pyramid[i]->ne[0];
            ggml_backend_tensor_set(offsets[i], delta.data(), 0, ggml_nbytes(offsets[i]));
        }
    }

    void read(imaging_result &result) const override {
        std::vector<float> values(ggml_nelements(output));
        ggml_backend_tensor_get(output, values.data(), 0, ggml_nbytes(output));
        result.flow.resize(2 * width * height);
        for (int i = 0; i < 2; ++i)
            for (int y = 0; y < height; ++y)
                std::copy_n(values.data() + (i * rows * 8 + y + top_pad) * cols * 8 + left_pad, width,
                            result.flow.data() + (i * height + y) * width);
    }
};
}

std::unique_ptr<Graph> build(const Weights &model, int width, int height, const std::string &arch, int iterations) {
    return std::make_unique<RAFT>(model, width, height, arch, iterations);
}
}
