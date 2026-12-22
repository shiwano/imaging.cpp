#include "core/internal.hpp"
#include "io/image.hpp"
#include "modules/conv.hpp"
#include "modules/linear.hpp"
#include "modules/norm.hpp"
#include <algorithm>
#include <cmath>

namespace sam3 {
namespace {
using T = ggml_tensor *;
using std::string, std::to_string;

struct Detector : Graph {
    ImageCache &cache;
    T rgb = nullptr, encoded_image = nullptr;
    T ids, boxes, logits, presence, masks;
    float threshold = 0.5f;

    T linear(T x, const string &name, int out = 256) {
        return imaging::linear(c, model, x, name, out);
    }

    T norm(T x, const string &name, float eps = 1e-5f) {
        return imaging::layer_norm(c, model, x, name, eps);
    }

    T rotate(T x, int n) {
        auto name = "rope" + to_string(n);
        auto pairs = ggml_reshape_2d(c, x, 2, ggml_nelements(x) / 2);
        auto y = ggml_mul_mat(c, model.tensor("rotate", 2, 2), pairs);
        auto apply = [&](T a, const string &suffix) {
            return ggml_mul(c, ggml_reshape_4d(c, a, 64, 16, n*n, 5184/(n*n)),
                            model.tensor(name + suffix, 64, 1, n*n));
        };
        return ggml_add(c, apply(x, ".cos"), apply(y, ".sin"));
    }

    T attention(const string &p, T q, T k, T v, T bias = nullptr, int window = 0, bool text = false) {
        int dim = q->ne[0], d = dim == 1024 ? 64 : 32;
        auto project = [&](T x, const string &name, bool rope) {
            auto y = linear(x, p + name + "_proj", dim);
            int count = window ? window * window : x->ne[1];
            y = rope && window ? rotate(y, window) :
                ggml_reshape_4d(c, y, d, dim/d, count, x->ne[1]/count);
            return ggml_permute(c, y, 0, 2, 1, 3);
        };
        auto query = project(q, ".q", true);
        auto key = project(k, ".k", true);
        auto value = project(v, ".v", false);
        auto scores = ggml_scale(c, ggml_mul_mat(c, key, query), 1.f / std::sqrt(float(d)));
        if (bias) scores = ggml_add(c, scores, bias);
        auto y = ggml_mul_mat(c, ggml_cont(c, ggml_transpose(c, value)), ggml_soft_max(c, scores));
        y = ggml_cont_2d(c, ggml_permute(c, y, 0, 2, 1, 3), dim, q->ne[1]);
        return linear(y, p + (text ? ".out_proj" : ".o_proj"), dim);
    }

    T mlp(T x, const string &p, int hidden) {
        auto y = linear(x, p + ".mlp.fc1", hidden);
        return linear(hidden == 2048 ? ggml_relu(c, y) : ggml_gelu_erf(c, y), p + ".mlp.fc2", x->ne[0]);
    }

    T windows(T x, bool reverse) {
        x = ggml_reshape_4d(c, x, 1024 * 24, reverse ? 24 : 3, reverse ? 3 : 24, 3);
        return ggml_cont_2d(c, ggml_permute(c, x, 0, 2, 1, 3), 1024, 5184);
    }

    T vision() {
        rgb = ggml_new_tensor_3d(c, GGML_TYPE_F32, 1008, 1008, 3);
        ggml_set_input(rgb);
        auto x = imaging::conv2d(c, model, rgb, "vision.patch", 1024, {14, 14, 0}, false, imaging::ConvOutput::Tokens);
        x = ggml_add(c, x, model.tensor("vision.embeddings.position_embeddings", 1024, 5184));
        x = norm(x, "vision.layer_norm", 1e-6f);
        for (int i = 0; i < 32; ++i) {
            auto p = "vision.layers." + to_string(i);
            bool local = i % 8 != 7;
            auto y = norm(x, p + ".layer_norm1", 1e-6f);
            if (local) y = windows(y, false);
            y = attention(p + ".attention", y, y, y, nullptr, local ? 24 : 72);
            x = ggml_add(c, x, local ? windows(y, true) : y);
            x = ggml_add(c, x, mlp(norm(x, p + ".layer_norm2", 1e-6f), p, 4736));
        }
        ggml_set_output(x);
        return x;
    }

    T pyramid(T x, int level) {
        auto p = "fpn." + to_string(level);
        for (int i = 0; i < 2-level; ++i) {
            auto name = p + ".scale_layers." + to_string(i*2);
            int dim = x->ne[0] / 2;
            if (i) x = ggml_gelu_erf(c, x);
            x = imaging::linear(c, model, x, name, dim*4, false);
            x = ggml_add(c, imaging::pixel_shuffle_2x(c, x), model.tensor(name + ".bias", dim));
        }
        x = imaging::conv1x1(c, model, x, p + ".proj1", 256);
        return imaging::conv3x3(c, model, imaging::planar(c, x), p + ".proj2", 256);
    }

    T prompt() {
        ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, w);
        ggml_set_input(ids);
        auto x = ggml_get_rows(c, model.matrix("text.embeddings.token_embedding.weight", 1024, 49408), ids);
        auto pos = model.tensor("text.embeddings.position_embedding", 1024, 32);
        x = ggml_add(c, x, ggml_view_2d(c, pos, 1024, w, pos->nb[1], 0));
        auto mask = model.tensor("causal", 32, 32);
        mask = ggml_cont(c, ggml_view_2d(c, mask, w, w, mask->nb[1], 0));
        for (int i = 0; i < 24; ++i) {
            auto p = "text.encoder.layers." + to_string(i);
            auto y = norm(x, p + ".layer_norm1");
            x = ggml_add(c, x, attention(p + ".self_attn", y, y, y, mask, 0, true));
            x = ggml_add(c, x, mlp(norm(x, p + ".layer_norm2"), p, 4096));
        }
        return linear(norm(x, "text.final_layer_norm"), "text_projection");
    }

    T encode(T x, T pos, T text) {
        for (int i = 0; i < 6; ++i) {
            auto p = "encoder.layers." + to_string(i);
            auto y = norm(x, p + ".layer_norm1");
            auto q = ggml_add(c, y, pos);
            x = ggml_add(c, x, attention(p + ".self_attn", q, q, y));
            y = norm(x, p + ".layer_norm2");
            x = ggml_add(c, x, attention(p + ".cross_attn", y, text, text));
            x = ggml_add(c, x, mlp(norm(x, p + ".layer_norm3"), p, 2048));
        }
        return x;
    }

    T head(T x, const string &name, int out, bool three = false, int hidden = 256) {
        x = ggml_relu(c, linear(x, name + ".layer1", hidden));
        x = linear(x, name + ".layer2", three ? 256 : out);
        return three ? linear(ggml_relu(c, x), name + ".layer3", out) : x;
    }

    T coordinate(T ref, int i) {
        return ggml_cont(c, ggml_view_2d(c, ref, 1, 200, ref->nb[1], i * sizeof(float)));
    }

    T query_position(T ref) {
        T result = nullptr;
        for (int i : {1, 0, 2, 3}) {
            auto angles = ggml_mul_mat(c, ggml_reshape_2d(c, model.tensor("freq", 64), 1, 64), coordinate(ref, i));
            auto sin = ggml_reshape_3d(c, ggml_sin(c, angles), 1, 64, 200);
            auto cos = ggml_reshape_3d(c, ggml_cos(c, angles), 1, 64, 200);
            auto pair = ggml_reshape_2d(c, ggml_concat(c, sin, cos, 0), 128, 200);
            result = result ? ggml_concat(c, result, pair, 0) : pair;
        }
        auto x = head(result, "decoder.ref_point_head", 256);
        return ggml_pad_ext(c, x, 0,0,1,0,0,0,0,0);
    }

    T relative_bias(T ref) {
        auto axis = [&](int i) {
            auto pair = ggml_concat(c, coordinate(ref, i), coordinate(ref, i+2), 0);
            auto ends = ggml_mul_mat(c, model.tensor("corners", 2, 2), pair);
            auto coords = ggml_reshape_3d(c, model.tensor("coords", 72), 1, 72, 1);
            auto delta = ggml_repeat_4d(c, coords, 2, 72, 200, 1);
            delta = ggml_sub(c, delta, ggml_reshape_3d(c, ends, 2, 1, 200));
            auto mag = ggml_scale_bias(c, ggml_abs(c, delta), 8.f, 1.f);
            auto log = ggml_scale(c, ggml_log(c, mag), 1.f/std::log(8.f));
            auto x = ggml_mul(c, ggml_sgn(c, delta), log);
            x = head(x, i ? "decoder.box_rpb_embed_y" : "decoder.box_rpb_embed_x", 8);
            return ggml_cont(c, ggml_permute(c, x, 2, 0, 1, 3));
        };
        auto x = ggml_reshape_4d(c, axis(0), 72, 1, 200, 8);
        auto y = ggml_reshape_4d(c, axis(1), 1, 72, 200, 8);
        auto bias = ggml_add(c, ggml_repeat_4d(c, x, 72, 72, 200, 8), y);
        return ggml_pad_ext(c, ggml_reshape_3d(c, bias, 5184, 200, 8), 0,0,1,0,0,0,0,0);
    }

    T decode(T vision, T pos, T text) {
        auto x = ggml_concat(c, model.tensor("decoder.presence_token", 256),
                             model.tensor("decoder.query_embed", 256, 200), 1);
        auto ref = ggml_sigmoid(c, model.tensor("decoder.reference_points", 4, 200));
        auto key = ggml_add(c, vision, pos);
        T queries = nullptr;
        for (int i = 0; i < 6; ++i) {
            auto p = "decoder.layers." + to_string(i);
            auto pe = query_position(ref);
            auto q = ggml_add(c, x, pe);
            auto update = [&](const string &name, T query, T k, T v, T bias = nullptr) {
                auto y = attention(p + name, query, k, v, bias);
                x = norm(ggml_add(c, x, y), p + name + "_layer_norm");
            };
            update(".self_attn", q, q, x);
            update(".text_cross_attn", ggml_add(c, x, pe), text, text);
            update(".vision_cross_attn", ggml_add(c, x, pe), key, vision, relative_bias(ref));
            x = norm(ggml_add(c, x, mlp(x, p, 2048)), p + ".mlp_layer_norm");
            queries = norm(ggml_view_2d(c, x, 256, 200, x->nb[1], x->nb[1]), "decoder.output_layer_norm");
            auto delta = head(queries, "decoder.box_head", 4, true);
            auto a = ggml_clamp(c, ref, .001f, 1.f);
            auto b = ggml_clamp(c, ggml_scale_bias(c, ref, -1.f, 1.f), .001f, 1.f);
            ref = ggml_sigmoid(c, ggml_add(c, delta, ggml_log(c, ggml_div(c, a, b))));
        }
        boxes = ref;
        auto token = norm(ggml_view_1d(c, x, 256, 0), "decoder.presence_layer_norm");
        presence = head(token, "decoder.presence_head", 1, true);
        string p = "dot_product_scoring.";
        auto z = head(text, p + "text_mlp", 256, false, 2048);
        z = norm(ggml_add(c, z, text), p + "text_mlp_out_norm");
        z = ggml_reshape_1d(c, ggml_mean(c, ggml_cont(c, ggml_transpose(c, z))), 256);
        logits = ggml_scale(c, ggml_mul_mat(c, linear(queries, p + "query_proj"), linear(z, p + "text_proj")), 1.f/16);
        return queries;
    }

    T segment(T backbone, T vision, T text, T queries) {
        string p = "mask_decoder.";
        auto q = norm(vision, p + "prompt_cross_attn_norm");
        auto x = ggml_add(c, vision, attention(p + "prompt_cross_attn", q, text, text));
        x = imaging::planar(c, ggml_reshape_3d(c, x, 256, 72, 72));
        for (int i = 0; i < 2; ++i) {
            auto y = imaging::planar(c, pyramid(backbone, 1-i));
            x = ggml_add(c, ggml_upscale(c, x, 2, GGML_SCALE_MODE_NEAREST), y);
            x = imaging::conv3x3(c, model, x, p + "pixel_decoder.conv_layers." + to_string(i), 256);
            x = ggml_group_norm(c, imaging::planar(c, x), 8, 1e-5f);
            auto name = p + "pixel_decoder.norms." + to_string(i);
            x = ggml_mul(c, x, model.tensor(name + ".weight", 1, 1, 256));
            x = ggml_relu(c, ggml_add(c, x, model.tensor(name + ".bias", 1, 1, 256)));
        }
        x = imaging::conv1x1(c, model, imaging::rows(c, imaging::interleaved(c, x)), p + "instance_projection", 256);
        for (int i = 0; i < 3; ++i) {
            queries = linear(queries, p + "mask_embedder.layers." + to_string(i));
            if (i < 2) queries = ggml_relu(c, queries);
        }
        return ggml_sigmoid(c, ggml_mul_mat(c, x, queries));
    }

    Detector(const Weights &m, int width, int height, int tokens, ImageCache &cache, bool reuse)
        : Graph(m, width, height, tokens, reuse), cache(cache) {
        if (!reuse) encoded_image = vision();
        auto backbone = ggml_reshape_3d(c, reuse ? cache.embedding : encoded_image, 1024, 72, 72);
        auto pos = model.tensor("pos", 256, 5184);
        auto text = prompt();
        auto encoded = encode(imaging::rows(c, pyramid(backbone, 2)), pos, text);
        auto queries = decode(encoded, pos, text);
        masks = segment(backbone, encoded, text, queries);
        for (auto output : {boxes, logits, presence, masks}) {
            ggml_set_output(output);
            ggml_build_forward_expand(graph, output);
        }
    }

    void configure(const Weights &host, const imaging_request &req) override {
        auto tokens = tokenize(*static_cast<const imaging_model &>(host).tokenizer, req.text);
        ggml_backend_tensor_set(ids, tokens.data(), 0, ggml_nbytes(ids));
        threshold = req.score_threshold;
    }

    void populate(const Weights &, const imaging_image &) override {
        if (!rgb) return;
        auto pixels = imaging::resize_rgb(cache.pixels, width, height, 1008, 1008, false);
        constexpr int n = 1008*1008;
        std::vector<float> data(n*3);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < 3; ++j) data[n*j+i] = pixels[3*i+j] / 127.5f - 1.f;
        ggml_backend_tensor_set(rgb, data.data(), 0, ggml_nbytes(rgb));
    }

    void read(imaging_result &r) const override {
        if (encoded_image) ggml_backend_tensor_copy(encoded_image, cache.embedding);
        float scores[200], coords[800], present;
        ggml_backend_tensor_get(logits, scores, 0, sizeof(scores));
        ggml_backend_tensor_get(boxes, coords, 0, sizeof(coords));
        ggml_backend_tensor_get(presence, &present, 0, sizeof(present));
        auto sigmoid = [](float x, float limit) { return 1.f / (1.f + std::exp(-std::clamp(x, -limit, limit))); };
        std::vector<int> keep;
        for (int i = 0; i < 200; ++i) {
            scores[i] = sigmoid(scores[i], 12) * sigmoid(present, 10);
            if (!std::isfinite(scores[i])) throw std::runtime_error("invalid SAM 3 score");
            if (scores[i] > threshold) keep.push_back(i);
        }
        std::stable_sort(keep.begin(), keep.end(), [&](int a, int b) { return scores[a] > scores[b]; });
        std::vector<float> mask(288*288);
        for (int i : keep) {
            auto edge = [&](int axis, int extent, bool upper) {
                auto box = coords + 4*i;
                float v = (box[axis] + (upper ? .5f : -.5f) * box[axis+2]) * extent;
                if (!std::isfinite(v)) throw std::runtime_error("invalid SAM 3 box");
                v = std::clamp(v, 0.f, float(extent));
                return int(upper ? std::ceil(v) : std::floor(v));
            };
            imaging_detection d{edge(0, width, false), edge(1, height, false), edge(0, width, true),
                                edge(1, height, true), 0, scores[i]};
            if (d.x0 >= d.x1 || d.y0 >= d.y1) continue;
            r.mask_names.push_back("mask_" + to_string(r.detections.size()));
            r.detections.push_back(d);
            ggml_backend_tensor_get(masks, mask.data(), i*mask.size()*sizeof(float), mask.size()*sizeof(float));
            append_mask(r.mask, mask);
        }
    }

    void append_mask(std::vector<uint8_t> &out, const std::vector<float> &mask) const {
        auto start = out.size();
        out.resize(start + size_t(width)*height);
        for (int y = 0; y < height; ++y) {
            float fy = std::max(0.f, (y+.5f)*288/height-.5f);
            int y0 = int(fy), y1 = std::min(287, y0+1);
            for (int x = 0; x < width; ++x) {
                float fx = std::max(0.f, (x+.5f)*288/width-.5f);
                int x0 = int(fx), x1 = std::min(287, x0+1);
                auto row = [&](int j) {
                    auto a = mask.data() + 288*j;
                    return a[x0] + (a[x1]-a[x0])*(fx-x0);
                };
                out[start++] = row(y0) + (row(y1)-row(y0))*(fy-y0) > .5f ? 255 : 0;
            }
        }
    }
};
}

std::unique_ptr<Graph> build(const Weights &model, int width, int height, int tokens, ImageCache &cache, bool reuse) {
    return std::make_unique<Detector>(model, width, height, tokens, cache, reuse);
}

void run(imaging_session &session, const imaging_request &request, imaging_result &result) {
    auto tokens = tokenize(*session.model->tokenizer, request.text);
    auto &cache = session.sam3_cache;
    if (!cache.buffer) {
        cache.context.reset(ggml_init({ggml_tensor_overhead(), nullptr, true}));
        if (!cache.context) throw std::bad_alloc();
        cache.embedding = ggml_new_tensor_2d(cache.context.get(), GGML_TYPE_F32, 1024, 5184);
        cache.buffer.reset(ggml_backend_alloc_ctx_tensors(cache.context.get(), session.backend.get()));
        if (!cache.buffer) throw std::bad_alloc();
    }
    auto pixels = imaging::rgb8(request.image);
    bool reuse = cache.width == result.width && cache.height == result.height && cache.pixels == pixels;
    session.prepare(result.width, result.height, int(tokens.size()), reuse);
    session.plan->configure(*session.model, request);
    if (!reuse) {
        cache.width = 0;
        cache.pixels = std::move(pixels);
    }
    session.compute(request, request.image, result);
    cache.width = result.width;
    cache.height = result.height;
}
}
