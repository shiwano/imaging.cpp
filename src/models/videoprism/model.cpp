#include "tokenizer.hpp"
#include "blocks/transformer.hpp"
#include "io/image.hpp"
#include "modules/feed_forward.hpp"
#include <algorithm>

namespace videoprism {
namespace {
struct VideoPrism : imaging::Transformer {
    const Tokenizer &tokenizer;
    T input, output, mask = nullptr;

    T attend(T query, T tokens, const string &name, bool pool = false) {
        int depth = pool ? 256 : 64;
        auto project = [&](T x, const char *suffix) {
            auto y = linear(x, name + suffix, 12 * depth);
            return ggml_permute(c, ggml_reshape_4d(c, y, depth, 12, x->ne[1], x->ne[2]), 0, 2, 1, 3);
        };
        auto q = project(query, ".query"), k = project(tokens, ".key");
        auto v = ggml_cont(c, ggml_transpose(c, project(tokens, ".value")));
        if (pool) q = ggml_mul(c, q, model.tensor("pool.scale", depth));
        T result = nullptr;
        // Bound the auxiliary encoder's 4096 x 4096 attention workspace.
        int step = std::min<int>(512, q->ne[1]);
        for (int i = 0; i < q->ne[1]; i += step) {
            auto part = step == q->ne[1]
                            ? q
                            : ggml_view_4d(c, q, depth, step, 12, 1, q->nb[1], q->nb[2], q->nb[3], i * q->nb[1]);
            auto scores = ggml_mul_mat(c, k, part);
            if (!pool) scores = ggml_tanh(c, ggml_scale(c, scores, 1.f / (8 * 50)));
            auto prob = ggml_soft_max_ext(c, scores, mask, pool ? 1.f : 50.f, 0);
            auto y = ggml_mul_mat(c, v, prob);
            y = ggml_cont_3d(c, ggml_permute(c, y, 0, 2, 1, 3), 12 * depth, step, query->ne[2]);
            result = result ? ggml_concat(c, result, y, 1) : y;
        }
        return linear(result, name + ".post", 768);
    }

    T encode(T x, const string &prefix, int layers) {
        for (int i = 0; i < layers; ++i) {
            auto name = prefix + "." + std::to_string(i);
            auto y = norm(x, name + ".norm1");
            x = ggml_add(c, x, attend(y, y, name + ".attn"));
            y = imaging::feed_forward(c, model, norm(x, name + ".norm2"), name + ".fc1", name + ".fc2", 3072,
                                      mask ? ggml_relu : ggml_gelu);
            x = ggml_add(c, x, y);
        }
        return x;
    }

    VideoPrism(const Weights &m, const Tokenizer &tok, int width, int height)
        : Transformer(m, width, height, 0, 0), tokenizer(tok) {
        if (width) {
            input = ggml_new_tensor_3d(c, GGML_TYPE_F32, 972, 256, 16);
            auto x = ggml_add(c, linear(input, "patch", 768), model.tensor("spatial.position", 768, 256));
            x = norm(encode(x, "spatial", 12), "spatial.norm");
            x = ggml_cont(c, ggml_permute(c, x, 0, 2, 1, 3));
            x = ggml_add(c, x, model.tensor("temporal.position", 768, 16));
            x = norm(encode(x, "temporal", 4), "temporal.norm");
            x = ggml_cont_2d(c, ggml_permute(c, x, 0, 2, 1, 3), 768, 4096);
            x = encode(x, "aux", 2);
            output = norm(attend(model.tensor("pool.query_token", 768), x, "pool", true), "pool.norm");
        } else {
            input = ggml_new_tensor_1d(c, GGML_TYPE_I32, 64);
            mask = ggml_new_tensor_2d(c, GGML_TYPE_F32, 65, 65);
            ggml_set_input(mask);
            auto x = ggml_get_rows(c, model.matrix("text.token.weight", 768, 32000), input);
            x = ggml_add(c, ggml_scale(c, x, std::sqrt(768.f)), model.tensor("text.position", 768, 64));
            x = ggml_concat(c, x, model.tensor("text.cls", 768), 1);
            x = encode(x, "text", 12);
            output = norm(ggml_view_1d(c, x, 768, 64 * x->nb[1]), "text.norm");
        }
        ggml_set_input(input);
        ggml_build_forward_expand(graph, output);
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_MUL_MAT) ggml_prec_set_acc(node, GGML_PREC_F32);
        }
    }

    void configure(const Weights &, const imaging_request &request) override {
        if (mask) {
            auto ids = tokenizer.encode(request.text);
            float weights[65 * 65];
            for (int i = 0; i < 65; ++i)
                for (int j = 0; j < 65; ++j)
                    weights[65 * i + j] = j > i || (j < 64 && size_t(j) >= ids.size()) ? -INFINITY : 0;
            ids.resize(64);
            ggml_backend_tensor_set(input, ids.data(), 0, ggml_nbytes(input));
            ggml_backend_tensor_set(mask, weights, 0, sizeof(weights));
            return;
        }
        int64_t count = 0;
        for (auto &chunk : request.chunks) count += chunk.count;
        auto chunk = request.chunks.begin();
        int64_t start = 0;
        std::vector<float> patches(288 * 288 * 3);
        int64_t previous = -1;
        for (int i = 0; i < 16; ++i) {
            auto index = (2 * i + 1) * count / 32;
            while (index >= start + chunk->count) {
                start += chunk->count;
                ++chunk;
            }
            if (index != previous) {
                size_t offset = (index - start) * chunk->frame_stride;
                imaging_image image{chunk->data + offset, chunk->size - offset, chunk->row_stride, width, height,
                                    IMAGING_RGB8};
                auto rgb = imaging::bilinear_rgb(imaging::rgb8(image), width, height, 288);
                for (int y = 0; y < 288; ++y)
                    for (int x = 0; x < 288; ++x) {
                        int patch = y / 18 * 16 + x / 18;
                        for (int k = 0; k < 3; ++k)
                            patches[patch * 972 + (y % 18 * 18 + x % 18) * 3 + k] = rgb[(y * 288 + x) * 3 + k] / 255.f;
                    }
                previous = index;
            }
            ggml_backend_tensor_set(input, patches.data(), i * input->nb[2], input->nb[2]);
        }
    }
    void populate(const Weights &, const imaging_image &) override {}
    void read(imaging_result &r) const override { r.read_embedding(output); }
};
}

std::unique_ptr<Graph> build(const Weights &m, const Tokenizer &tok, int width, int height) {
    return std::make_unique<VideoPrism>(m, tok, width, height);
}

void load(imaging_model &model, const gguf_context *file) {
    model.videoprism = std::make_shared<Tokenizer>(file);
    build(model, *model.videoprism, 288, 288);
    build(model, *model.videoprism, 0, 0);
}
}
