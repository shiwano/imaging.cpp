#include "io/image.hpp"
#include "modules/attention.hpp"
#include "modules/conv.hpp"
#include "modules/linear.hpp"
#include "modules/norm.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace topiq {
namespace {
using namespace imaging;
using std::string;
using std::to_string;

struct TOPIQ : Graph {
    ggml_tensor *input, *output;
    std::vector<ggml_tensor *> averages;

    ggml_tensor *stage(ggml_tensor *x, int level, int count) {
        int dim = 64 << (level - 1);
        for (int j = 0; j < count; ++j) {
            string p = "layer" + to_string(level) + "." + to_string(j) + ".";
            int stride = !j && level > 1 ? 2 : 1;
            auto y = ggml_relu(c, conv1x1(c, model, x, p + "conv1", dim));
            y = ggml_relu(c, conv3x3(c, model, planar(c, y), p + "conv2", dim, stride));
            y = conv1x1(c, model, y, p + "conv3", dim * 4);
            if (!j)
                x = conv2d(c, model, planar(c, x), p + "downsample.0", dim * 4, {1, stride, 0}, true);
            x = ggml_relu(c, ggml_add(c, x, y));
        }
        return x;
    }

    ggml_tensor *average(ggml_tensor *x, int size) {
        auto weights = ggml_new_tensor_2d(c, GGML_TYPE_F32, x->ne[0], size);
        ggml_set_input(weights);
        averages.push_back(weights);
        return ggml_mul_mat(c, weights, x);
    }

    ggml_tensor *pool(ggml_tensor *x, int tw, int th) {
        int nx = x->ne[1], ny = x->ne[2];
        if (nx <= tw || ny <= th) return x;
        x = planar(c, x);
        if (nx % tw == 0 && ny % th == 0)
            return interleaved(c, ggml_pool_2d(c, x, GGML_OP_POOL_AVG, nx / tw, ny / th, nx / tw, ny / th, 0, 0));
        x = average(x, tw);
        x = average(ggml_cont(c, ggml_transpose(c, x)), th);
        return ggml_cont(c, ggml_permute(c, x, 2, 1, 0, 3));
    }

    ggml_tensor *attention(ggml_tensor *x, const string &p, ggml_tensor *memory = nullptr) {
        auto norm = [&](ggml_tensor *t, int i) { return layer_norm(c, model, t, p + ".norm" + to_string(i), 1e-5f); };
        string a = p + (memory ? ".multihead_attn" : ".self_attn");
        auto heads = [&](ggml_tensor *t, const char *suffix) {
            auto y = linear(c, model, t, a + suffix, 256);
            return ggml_permute(c, ggml_reshape_3d(c, y, 64, 4, t->ne[1]), 0, 2, 1, 3);
        };
        auto q = norm(x, 1);
        auto kv = memory ? norm(memory, 2) : q;
        auto y = scaled_dot_product_attention(c, heads(q, ".q"), heads(kv, ".k"), heads(kv, ".v"), .125f);
        y = ggml_cont_2d(c, ggml_permute(c, y, 0, 2, 1, 3), 256, x->ne[1]);
        x = ggml_add(c, x, linear(c, model, y, a + ".out_proj", 256));
        y = linear(c, model, norm(x, memory ? 3 : 2), p + ".linear1", 1024);
        return ggml_add(c, x, linear(c, model, ggml_gelu_erf(c, y), p + ".linear2", 256));
    }

    ggml_tensor *tokens(ggml_tensor *x, int i, ggml_tensor *pos, int tw, int th) {
        auto index = to_string(i);
        string p = "weight_pool." + index + ".";
        auto gate = conv1x1(c, model, x, p + "gate", x->ne[0]);
        gate = ggml_gelu_erf(c, conv1x1(c, model, gate, p + "weight_blk.0", 64));
        gate = ggml_gelu_erf(c, conv3x3(c, model, planar(c, gate), p + "weight_blk.2", 64));
        gate = ggml_sigmoid(c, conv3x3(c, model, planar(c, gate), p + "weight_blk.4", 1));
        x = ggml_gelu_erf(c, conv1x1(c, model, x, p + "feature", x->ne[0]));
        x = pool(ggml_mul(c, x, gate), tw, th);
        x = ggml_gelu_erf(c, conv1x1(c, model, x, "dim_reduce." + index + ".0", 256));
        auto pe = ggml_interpolate(c, pos, x->ne[1], x->ne[2], 256, 1, GGML_SCALE_MODE_BICUBIC);
        x = rows(c, ggml_add(c, x, interleaved(c, pe)));
        return attention(x, "sa_attn_blks." + index + ".layers.0");
    }

    TOPIQ(const Weights &m, int width, int height) : Graph(m, width, height, 0, 0) {
        input = ggml_new_tensor_3d(c, GGML_TYPE_F32, width, height, 3);
        ggml_set_input(input);
        ggml_tensor *features[5];
        features[0] = ggml_relu(c, conv2d(c, m, input, "conv1", 64, {7, 2, 3}, true));
        auto x = interleaved(c, ggml_pool_2d(c, planar(c, features[0]), GGML_OP_POOL_MAX, 3, 3, 2, 2, 1, 1));
        constexpr int blocks[] = {3, 4, 6, 3};
        for (int i = 0; i < 4; ++i) features[i + 1] = x = stage(x, i + 1, blocks[i]);
        auto hpos = ggml_repeat_4d(c, m.tensor("h_emb", 1, 32, 128), 32, 32, 128, 1);
        auto wpos = ggml_repeat_4d(c, m.tensor("w_emb", 32, 1, 128), 32, 32, 128, 1);
        auto pos = ggml_concat(c, hpos, wpos, 2);
        int tw = x->ne[1], th = x->ne[2];
        for (int i = 4; i >= 0; --i) {
            auto t = tokens(features[i], i, pos, tw, th);
            x = i == 4 ? t : attention(x, "attn_blks." + to_string(3 - i) + ".layers.0", t);
        }
        x = attention(x, "attn_pool");
        x = ggml_reshape_1d(c, ggml_mean(c, ggml_cont(c, ggml_transpose(c, x))), 256);
        for (int i : {0, 3}) {
            x = layer_norm(c, m, x, "score_linear." + to_string(i), 1e-5f);
            x = ggml_gelu_erf(c, linear(c, m, x, "score_linear." + to_string(i + 1), 256));
        }
        output = linear(c, m, x, "score_linear.6", 1);
        ggml_set_output(output);
        ggml_build_forward_expand(graph, output);
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_MUL_MAT) ggml_prec_set_acc(node, GGML_PREC_F32);
            if (ggml_nelements(node) > std::numeric_limits<int>::max())
                throw std::invalid_argument("TOPIQ intermediate exceeds 32-bit indexing");
        }
    }

    void populate(const Weights &, const imaging_image &image) override {
        auto rgb = planar_rgb(image);
        constexpr float mean[] = {.485f, .456f, .406f}, stddev[] = {.229f, .224f, .225f};
        for (int i = 0; i < 3; ++i) {
            auto channel = rgb.data() + i * width * height;
            for (int j = 0; j < width * height; ++j) channel[j] = (channel[j] - mean[i]) / stddev[i];
        }
        ggml_backend_tensor_set(input, rgb.data(), 0, ggml_nbytes(input));
        for (auto weights : averages) {
            int n = weights->ne[0], size = weights->ne[1];
            std::vector<float> data(n * size);
            for (int i = 0; i < size; ++i) {
                int start = i * n / size, end = ((i + 1) * n + size - 1) / size;
                std::fill(data.begin() + i * n + start, data.begin() + i * n + end, 1.f / (end - start));
            }
            ggml_backend_tensor_set(weights, data.data(), 0, ggml_nbytes(weights));
        }
    }

    void read(imaging_result &result) const override {
        ggml_backend_tensor_get(output, &result.score, 0, sizeof(float));
        if (!std::isfinite(result.score)) throw std::runtime_error("invalid TOPIQ score");
    }
};
}

std::unique_ptr<Graph> build(const Weights &model, int width, int height) {
    return std::make_unique<TOPIQ>(model, width, height);
}
}
