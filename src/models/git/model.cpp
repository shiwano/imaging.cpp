#include "blocks/transformer.hpp"
#include "io/image.hpp"
#include "io/utf8.hpp"
#include "modules/feed_forward.hpp"
#include "wordpiece.hpp"
#include <algorithm>
#include <limits>

namespace git_caption {
namespace {
constexpr int dim = 768, vocabulary = 30522, limit = 32, layers = 6;
using Cache = std::array<ggml_tensor *, layers * 2>;

struct Git : imaging::Transformer {
    Cache kv{}, past{};
    T input, position = nullptr, mask = nullptr, logits = nullptr;
    int prefix;
    mutable int next = 0;

    T vision(T patches, int frame) {
        auto x = imaging::linear(c, model, patches, "vision.embeddings.patch_embedding", dim, false);
        x = ggml_concat(c, model.tensor("vision.embeddings.class_embedding", dim), x, 1);
        x = norm(ggml_add(c, x, model.tensor("vision.position", dim, 197)), "vision.pre_layrnorm", 1e-5f);
        for (int i = 0; i < 12; ++i) {
            auto name = "vision.encoder.layers." + std::to_string(i);
            auto y = norm(x, name + ".layer_norm1", 1e-5f);
            x = ggml_add(c, x, attention(y, y, y, name + ".self_attn", dim, 12));
            y = norm(x, name + ".layer_norm2", 1e-5f);
            x = ggml_add(
                c, x, imaging::feed_forward(c, model, y, name + ".mlp.fc1", name + ".mlp.fc2", 3072, ggml_gelu_quick));
        }
        x = norm(x, "vision.post_layernorm", 1e-5f);
        if (prefix > 197) x = ggml_add(c, x, model.tensor("img_temporal_embedding." + std::to_string(frame), dim));
        return x;
    }

    T heads(T x) { return ggml_permute(c, ggml_reshape_3d(c, x, 64, 12, x->ne[1]), 0, 2, 1, 3); }

    T cache(T x, int i) {
        kv[i] = x;
        ggml_set_output(x);
        ggml_build_forward_expand(graph, x);
        if (!mask) return x;
        past[i] = ggml_new_tensor_2d(c, GGML_TYPE_F32, dim, prefix + limit - 1);
        ggml_set_input(past[i]);
        ggml_set_output(past[i]);
        return ggml_concat(c, past[i], x, 1);
    }

    Git(const Weights &weights, int frames, bool decode) : Transformer(weights, 224, 224, 0, 0), prefix(frames * 197) {
        T x = nullptr;
        if (!decode) {
            input = ggml_new_tensor_2d(c, GGML_TYPE_F32, dim, 196 * frames);
            ggml_set_input(input);
            for (int i = 0; i < frames; ++i) {
                auto patches = ggml_view_2d(c, input, dim, 196, input->nb[1], i * 196 * input->nb[1]);
                auto y = vision(patches, i);
                x = x ? ggml_concat(c, x, y, 1) : y;
            }
            x = norm(linear(x, "projection.0", dim), "projection.1", 1e-5f);
        } else {
            input = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1);
            position = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1);
            mask = ggml_new_tensor_1d(c, GGML_TYPE_F32, prefix + limit);
            for (auto t : {input, position, mask}) ggml_set_input(t);
            auto word = ggml_get_rows(c, model.matrix("embeddings.word_embeddings.weight", dim, vocabulary), input);
            auto pos = ggml_get_rows(c, model.matrix("embeddings.position_embeddings.weight", dim, 1024), position);
            x = norm(ggml_add(c, word, pos), "embeddings.LayerNorm", 1e-12f);
        }
        for (int i = 0; i < layers; ++i) {
            auto name = "encoder.layer." + std::to_string(i);
            auto k = heads(cache(linear(x, name + ".attention.self.key", dim), 2 * i));
            auto v = heads(cache(linear(x, name + ".attention.self.value", dim), 2 * i + 1));
            if (!decode && i == layers - 1) break;
            auto q = heads(linear(x, name + ".attention.self.query", dim));
            auto scores = ggml_scale(c, ggml_mul_mat(c, k, q), .125f);
            if (mask) scores = ggml_add(c, scores, mask);
            auto y = ggml_mul_mat(c, ggml_cont(c, ggml_transpose(c, v)), ggml_soft_max(c, scores));
            y = ggml_cont_2d(c, ggml_permute(c, y, 0, 2, 1, 3), dim, x->ne[1]);
            y = linear(y, name + ".attention.output.dense", dim);
            x = norm(ggml_add(c, x, y), name + ".attention.output.LayerNorm", 1e-12f);
            y = imaging::feed_forward(c, model, x, name + ".intermediate.dense", name + ".output.dense", 3072,
                                      ggml_gelu_erf);
            x = norm(ggml_add(c, x, y), name + ".output.LayerNorm", 1e-12f);
        }
        if (decode) {
            logits = linear(x, "output", vocabulary);
            ggml_build_forward_expand(graph, logits);
        }
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_MUL_MAT) ggml_prec_set_acc(node, GGML_PREC_F32);
        }
    }

    void encode(const imaging_request &request) {
        constexpr float mean[] = {.48145466f, .4578275f, .40821073f}, stddev[] = {.26862954f, .26130258f, .27577711f};
        int total = 0;
        for (auto &chunk : request.chunks) total += chunk.count;
        auto chunk = request.chunks.begin();
        int start = 0;
        std::vector<float> patches(196 * dim);
        for (int t = 0; t < (total ? 6 : 1); ++t) {
            request.check_cancelled();
            auto frame = request.image;
            if (total) {
                int index = (2 * t + 1) * int64_t(total) / 12;
                while (index >= start + chunk->count) {
                    start += chunk->count;
                    ++chunk;
                }
                frame.data = chunk->data + (index - start) * chunk->frame_stride;
                frame.stride = chunk->row_stride;
                frame.size = chunk->size - (index - start) * chunk->frame_stride;
            }
            auto rgb = imaging::center_crop_rgb(imaging::rgb8(frame), frame.width, frame.height, 224, 224, !total);
            for (int y = 0; y < 224; ++y)
                for (int x = 0; x < 224; ++x)
                    for (int k = 0; k < 3; ++k) {
                        float v = rgb[(y * 224 + x) * 3 + k] / 255.f;
                        int p = (y / 16 * 14 + x / 16) * dim + k * 256 + y % 16 * 16 + x % 16;
                        patches[p] = total ? (v - .5f) * 2 : (v - mean[k]) / stddev[k];
                    }
            auto bytes = patches.size() * sizeof(float);
            ggml_backend_tensor_set(input, patches.data(), t * bytes, bytes);
        }
    }

    void step(int32_t token, int32_t index) {
        ggml_backend_tensor_set(input, &token, 0, sizeof(token));
        ggml_backend_tensor_set(position, &index, 0, sizeof(index));
        // The current key and value follow the fixed-capacity history.
        std::vector<float> bias(prefix + limit);
        std::fill(bias.begin() + prefix + index, bias.end() - 1, -std::numeric_limits<float>::infinity());
        ggml_backend_tensor_set(mask, bias.data(), 0, ggml_nbytes(mask));
    }

    void populate(const Weights &, const imaging_image &) override {}
    void read(imaging_result &) const override {
        if (!logits) return;
        std::vector<float> scores(vocabulary);
        ggml_backend_tensor_get(logits, scores.data(), 0, ggml_nbytes(logits));
        for (float score : scores)
            if (!std::isfinite(score)) throw std::runtime_error("invalid GIT logits");
        next = int(std::max_element(scores.begin(), scores.end()) - scores.begin());
    }
};

}

void run(imaging_session &session, const imaging_request &request, imaging_result &result) {
    const Weights &weights =
        session.device_model ? *session.device_model : static_cast<const Weights &>(*session.model);
    int frames = request.task == Task::VideoCaption ? 6 : 1;
    auto encoder = std::make_unique<Git>(weights, frames, false);
    auto &vision = *encoder;
    session.install(std::move(encoder));
    vision.encode(request);
    session.compute(request, request.image, result, 0, 2);
    std::array<std::vector<float>, layers * 2> cache;
    for (size_t i = 0; i < cache.size(); ++i) {
        cache[i].resize(ggml_nelements(vision.kv[i]));
        ggml_backend_tensor_get(vision.kv[i], cache[i].data(), 0, ggml_nbytes(vision.kv[i]));
    }
    auto decoder = std::make_unique<Git>(weights, frames, true);
    auto &text = *decoder;
    session.install(std::move(decoder));
    for (size_t i = 0; i < cache.size(); ++i) {
        auto bytes = cache[i].size() * sizeof(float);
        ggml_backend_tensor_set(text.past[i], cache[i].data(), 0, bytes);
        ggml_backend_tensor_memset(text.past[i], 0, bytes, ggml_nbytes(text.past[i]) - bytes);
    }
    int token = 101;
    for (int step = 0; step < limit; ++step) {
        text.step(token, step);
        session.compute(request, request.image, result, limit + step, 2 * limit);
        token = text.next;
        if (token == 102) break;
        if (token != 0 && token != 100 && token != 101 && token != 103)
            append(result.caption, session.model->vocabulary[token]);
        if (step == limit - 1) break;
        for (size_t i = 0; i < cache.size(); ++i) {
            std::array<float, dim> row;
            ggml_backend_tensor_get(text.kv[i], row.data(), 0, sizeof(row));
            ggml_backend_tensor_set(text.past[i], row.data(), (text.prefix + step) * sizeof(row), sizeof(row));
        }
    }
    clean_up(result.caption);
}

void load(imaging_model &model, const gguf_context *file) {
    auto id = gguf_find_key(file, "git.vocab");
    if (id < 0 || gguf_get_kv_type(file, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(file, id) != GGUF_TYPE_STRING ||
        gguf_get_arr_n(file, id) != vocabulary)
        throw std::runtime_error("invalid GIT vocabulary");
    for (int i = 0; i < vocabulary; ++i) {
        std::string token = gguf_get_arr_str(file, id, i);
        if (token.empty() || token.size() > 1024) throw std::runtime_error("invalid WordPiece length");
        for (size_t j = 0; j < token.size(); j += imaging::character_size(token, j))
            if (static_cast<unsigned char>(token[j]) < 32) throw std::runtime_error("invalid WordPiece");
        model.vocabulary.push_back(std::move(token));
    }
    int frames = model.family == Family::GitCoco ? 1 : 6;
    (void)Git(model, frames, false);
    (void)Git(model, frames, true);
}
}
