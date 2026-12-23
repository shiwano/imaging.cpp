#include "io/image.hpp"
#include "modules/conv.hpp"
#include "modules/layout.hpp"
#include "modules/linear.hpp"
#include "modules/norm.hpp"
#include <algorithm>
#include <cmath>

namespace nafnet {
namespace {
struct NAFNet : Graph {
    ggml_tensor *rgb, *output;
    const bool local;

    ggml_tensor *linear(ggml_tensor *x, const std::string &name, int out, bool bias = true) {
        auto y = imaging::linear(c, model, imaging::rows(c, x), name, out, false);
        y = ggml_reshape_3d(c, y, out, x->ne[1], x->ne[2]);
        return bias ? ggml_add(c, y, model.tensor(name + ".bias", out)) : y;
    }

    ggml_tensor *norm(ggml_tensor *x, const std::string &name) { return imaging::layer_norm(c, model, x, name, 1e-6f); }

    ggml_tensor *gate(ggml_tensor *x) {
        int channels = x->ne[0] / 2;
        auto half = [&](int i) {
            return ggml_view_3d(c, x, channels, x->ne[1], x->ne[2], x->nb[1], x->nb[2], i * channels * x->nb[0]);
        };
        return ggml_mul(c, half(0), half(1));
    }

    ggml_tensor *window_mean(ggml_tensor *x, int kernel) {
        int n = x->ne[0], rows = x->ne[1], channels = x->ne[2];
        int k = std::min(n, kernel);
        if (k == n) return ggml_repeat(c, ggml_mean(c, x), x);
        auto sums = ggml_pad_ext(c, ggml_cumsum(c, x), 1, 0, 0, 0, 0, 0, 0, 0);
        auto slice = [&](int start) {
            return ggml_view_3d(c, sums, n - k + 1, rows, channels, sums->nb[1], sums->nb[2], start * sums->nb[0]);
        };
        auto means = ggml_scale(c, ggml_sub(c, slice(k), slice(0)), 1.f / k);
        auto edge = [&](int start, int count) {
            auto v = ggml_view_3d(c, means, 1, rows, channels, means->nb[1], means->nb[2], start * means->nb[0]);
            return ggml_repeat_4d(c, v, count, rows, channels, 1);
        };
        return ggml_concat(c, ggml_concat(c, edge(0, (k - 1) / 2), means, 0), edge(n - k, k / 2), 0);
    }

    ggml_tensor *pool(ggml_tensor *x, int level) {
        int kernel = 384 >> level;
        auto y = imaging::planar(c, x);
        if (!local || (y->ne[0] <= kernel && y->ne[1] <= kernel)) {
            auto rows = ggml_reshape_2d(c, y, y->ne[0] * y->ne[1], y->ne[2]);
            return ggml_reshape_1d(c, ggml_mean(c, rows), y->ne[2]);
        }
        y = window_mean(y, kernel);
        y = window_mean(ggml_cont(c, ggml_transpose(c, y)), kernel);
        return ggml_cont(c, ggml_permute(c, y, 2, 1, 0, 3));
    }

    ggml_tensor *blocks(ggml_tensor *x, const std::string &prefix, int count, int level) {
        int dim = x->ne[0];
        for (int i = 0; i < count; ++i) {
            auto name = prefix + "." + std::to_string(i) + ".";
            auto y = linear(norm(x, name + "norm1"), name + "conv1", 2 * dim);
            auto kernel = model.matrix(name + "conv2.weight", 3, 3, 1, 2 * dim);
            y = ggml_conv_2d_dw_direct(c, kernel, imaging::planar(c, y), 1, 1, 1, 1, 1, 1);
            y = imaging::interleaved(c, y);
            y = gate(ggml_add(c, y, model.tensor(name + "conv2.bias", 2 * dim)));
            auto attention = linear(pool(y, level), name + "sca.1", dim);
            y = linear(ggml_mul(c, y, attention), name + "conv3", dim);
            x = ggml_add(c, x, ggml_mul(c, y, model.tensor(name + "beta", dim)));
            y = gate(linear(norm(x, name + "norm2"), name + "conv4", 2 * dim));
            y = linear(y, name + "conv5", dim);
            x = ggml_add(c, x, ggml_mul(c, y, model.tensor(name + "gamma", dim)));
        }
        return x;
    }

    ggml_tensor *up(ggml_tensor *x, int i) {
        int dim = x->ne[0] / 2;
        auto y = linear(x, "ups." + std::to_string(i) + ".0", 4 * dim, false);
        return imaging::pixel_shuffle_2x(c, y);
    }

    NAFNet(const Weights &model, int width, int height, Family family, int channels, bool cuda)
        : Graph(model, width, height, 0, 0), local(family == Family::NAFNetGoPro) {
        rgb = ggml_new_tensor_3d(c, GGML_TYPE_F32, width, height, 3);
        ggml_set_input(rgb);
        auto input = ggml_pad(c, rgb, (16 - width % 16) % 16, (16 - height % 16) % 16, 0, 0);
        auto x = imaging::conv2d(c, model, input, "intro", channels, {3, 1, 1, cuda}, true);
        ggml_tensor *skip[4];
        const int sidd[] = {2, 2, 4, 8}, gopro[] = {1, 1, 1, 28};
        for (int i = 0; i < 4; ++i) {
            auto index = std::to_string(i);
            skip[i] = blocks(x, "encoders." + index, local ? gopro[i] : sidd[i], i);
            channels *= 2;
            x = imaging::conv2d(c, model, imaging::planar(c, skip[i]), "downs." + index, channels, {2, 2, 0, cuda},
                                true);
        }
        x = blocks(x, "middle_blks", local ? 1 : 12, 4);
        for (int i = 0; i < 4; ++i) {
            x = ggml_add(c, up(x, i), skip[3 - i]);
            x = blocks(x, "decoders." + std::to_string(i), local ? 1 : 2, 3 - i);
        }
        auto features = imaging::planar(c, x);
        auto kernel = model.matrix("ending.weight", 3, 3, features->ne[2], 3);
        ggml_tensor *residual;
        // F32 GEMM would expand the entire 3x3 im2col buffer into CUDA scratch memory.
        if (cuda && kernel->type == GGML_TYPE_F16) {
            auto y = ggml_conv_2d_direct(c, kernel, features, 1, 1, 1, 1, 1, 1);
            residual = ggml_add(c, imaging::interleaved(c, y), model.tensor("ending.bias", 3));
        } else {
            residual = imaging::conv3x3(c, model, features, "ending", 3);
        }
        output = ggml_add(c, residual, ggml_permute(c, input, 1, 2, 0, 3));
        ggml_set_output(output);
        ggml_build_forward_expand(graph, output);
        if (!cuda) return;
        // The gated activations and their projections can exceed the F16 range.
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_MUL_MAT) ggml_prec_set_acc(node, GGML_PREC_F32);
        }
    }

    void populate(const Weights &, const imaging_image &image) override {
        auto pixels = imaging::planar_rgb(image);
        ggml_backend_tensor_set(rgb, pixels.data(), 0, ggml_nbytes(rgb));
    }

    void read(imaging_result &result) const override {
        std::vector<float> values(ggml_nelements(output));
        ggml_backend_tensor_get(output, values.data(), 0, ggml_nbytes(output));
        result.image.resize(size_t(width) * height * 3);
        for (int y = 0; y < height; ++y) {
            auto row = values.data() + y * output->ne[1] * 3;
            for (int i = 0; i < width * 3; ++i) {
                if (!std::isfinite(row[i])) throw std::runtime_error("non-finite NAFNet output");
                result.image[y * width * 3 + i] = uint8_t(std::nearbyint(std::clamp(row[i], 0.f, 1.f) * 255));
            }
        }
    }
};
}

size_t cuda_scratch(ggml_cgraph *graph) {
    // The direct ending convolution stages a zero-padded F16 input outside the graph allocator.
    for (int i = ggml_graph_n_nodes(graph) - 1; i >= 0; --i) {
        auto node = ggml_graph_node(graph, i);
        if (node->op != GGML_OP_CONV_2D) continue;
        auto x = node->src[1];
        return sizeof(ggml_fp16_t) * (x->ne[0] + 2) * (x->ne[1] + 2) * x->ne[2];
    }
    return 0;
}

void check_memory(const imaging_session &session, ggml_cgraph *graph) {
    auto backend = session.backend.get();
    ggml_gallocr_ptr probe(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
    if (!probe) throw std::bad_alloc();
    size_t workspace;
    ggml_gallocr_reserve_n_size(probe.get(), graph, nullptr, nullptr, &workspace);

    size_t available, total;
    ggml_backend_dev_memory(ggml_backend_get_device(backend), &available, &total);
    if (session.allocator) available += ggml_gallocr_get_buffer_size(session.allocator.get(), 0);
    // ggml's legacy CUDA pool reserves 5% extra on a cache miss.
    size_t scratch = cuda_scratch(graph);
    size_t extra = scratch <= session.nafnet_cuda_scratch ? 0 : scratch + scratch / 20;
    // Allow for cuBLAS initialization, weight conversions and pool granularity.
    if (workspace + extra + (64u << 20) > available) throw std::bad_alloc();
}

std::unique_ptr<Graph> build(const Weights &model, int width, int height, Family family, int channels, bool cuda) {
    return std::make_unique<NAFNet>(model, width, height, family, channels, cuda);
}
}
