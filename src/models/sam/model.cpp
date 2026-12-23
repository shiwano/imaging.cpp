// SAM 2 adapted for ggml from Meta Platforms, Inc. and affiliates.
#include "video.hpp"
#include "io/image.hpp"
#include "modules/attention.hpp"
#include "modules/conv.hpp"
#include "modules/feed_forward.hpp"
#include "modules/layout.hpp"
#include <algorithm>

namespace sam {
namespace {
using std::to_string;

struct SAM : Video {
    T rgb, prompts, grid, logits;
    int rw, rh;
    bool hiera;
    T high0 = nullptr, high1 = nullptr;

    T encode() {
        auto pos = model.tensor("pos_embed", 768, 64, 64);
        auto x =
            ggml_add(c, patch_embedding(rgb, "patch_embed.projection", 16, 768), ggml_reshape_2d(c, pos, 768, 4096));
        for (int i = 0; i < 12; ++i) {
            string p = "layers." + to_string(i);
            bool global = i % 3 == 2;
            auto y = norm(x, p + ".layer_norm1");
            if (!global) y = windows(y, 64, false);
            y = vision_attention(y, p + ".attn", global ? 64 : 14);
            x = ggml_add(c, x, global ? y : windows(y, 64, true));
            y = imaging::feed_forward(c, model, norm(x, p + ".layer_norm2"), p + ".mlp.lin1", p + ".mlp.lin2", 3072,
                                      ggml_gelu_erf);
            x = ggml_add(c, x, y);
        }
        x = norm(imaging::conv1x1(c, model, x, "neck.conv1", 256, false), "neck.layer_norm1");
        x = imaging::planar(c, ggml_reshape_3d(c, x, 256, 64, 64));
        x = imaging::conv3x3(c, model, x, "neck.conv2", 256, 1, false);
        return norm(ggml_reshape_2d(c, x, 256, 4096), "neck.layer_norm2");
    }

    T pool(T x, int size) {
        int d = x->ne[0];
        auto y = ggml_reshape_3d(c, x, d, size, x->ne[1] / size);
        y = imaging::planar(c, y);
        y = ggml_pool_2d(c, y, GGML_OP_POOL_MAX, 2, 2, 2, 2, 0, 0);
        return ggml_cont_2d(c, ggml_permute(c, y, 1, 2, 0, 3), d, x->ne[1] / 4);
    }

    T hiera_block(T x, int i, int size, int window, bool down) {
        string p = "blocks." + to_string(i);
        int in = x->ne[0], d = down ? 2 * in : in;
        int tiles = (size + window - 1) / window, padded = tiles * window;
        auto y = norm(x, p + ".norm1");
        if (down) x = pool(linear(y, p + ".proj", d), size);
        if (tiles > 1) {
            y = ggml_reshape_3d(c, y, in, size, size);
            if (padded > size) y = ggml_pad(c, y, 0, padded - size, padded - size, 0);
            y = ggml_reshape_4d(c, y, in * window, tiles, window, tiles);
            y = ggml_cont_2d(c, ggml_permute(c, y, 0, 2, 1, 3), in, padded * padded);
        }
        auto qkv = linear(y, p + ".attn.qkv", 3 * d);
        auto head = [&](int index) {
            auto t = ggml_view_2d(c, qkv, d, padded * padded, qkv->nb[1], index * d * sizeof(float));
            int n = window;
            if (down && index == 0) {
                t = pool(ggml_cont(c, t), n);
                n /= 2;
            }
            return ggml_view_4d(c, t, 96, n * n, d / 96, tiles * tiles, t->nb[1], 96 * sizeof(float), n * n * t->nb[1],
                                0);
        };
        y = imaging::scaled_dot_product_attention(c, head(0), head(1), head(2), 1.f / std::sqrt(96.f));
        if (down) {
            window /= 2;
            size /= 2;
            padded /= 2;
        }
        y = ggml_cont_2d(c, ggml_permute(c, y, 0, 2, 1, 3), d, padded * padded);
        y = linear(y, p + ".attn.proj", d);
        if (tiles > 1) {
            y = ggml_reshape_4d(c, y, d * window, window, tiles, tiles);
            y = ggml_cont_3d(c, ggml_permute(c, y, 0, 2, 1, 3), d, padded, padded);
            if (padded > size) y = ggml_cont(c, ggml_view_3d(c, y, d, size, size, y->nb[1], y->nb[2], 0));
            y = ggml_reshape_2d(c, y, d, size * size);
        }
        x = ggml_add(c, x, y);
        y = imaging::feed_forward(c, model, norm(x, p + ".norm2"), p + ".mlp.layers.0", p + ".mlp.layers.1", 4 * d,
                                  ggml_gelu_erf);
        return ggml_add(c, x, y);
    }

    T encode_hiera() {
        auto x = imaging::patch_embedding(c, model, rgb, "patch_embed.proj", 96, {7, 4, 3});
        x = ggml_add(c, x, model.tensor("pos_embed", 96, 65536));
        constexpr int windows[] = {8, 8, 4, 4, 14, 64, 14, 64, 14, 64, 14, 7};
        int size = 256;
        T lateral = nullptr;
        for (int i = 0; i < 12; ++i) {
            bool down = i == 1 || i == 3 || i == 10;
            x = hiera_block(x, i, size, windows[i], down);
            if (down) size /= 2;
            if (i == 0) high0 = linear(linear(x, "neck.3", 256), "conv_s0", 32);
            if (i == 2) high1 = linear(linear(x, "neck.2", 256), "conv_s1", 64);
            if (i == 9) lateral = linear(x, "neck.1", 256);
        }
        x = ggml_reshape_3d(c, linear(x, "neck.0", 256), 256, 32, 32);
        x = ggml_interpolate(c, x, 256, 64, 64, 1, GGML_SCALE_MODE_NEAREST);
        x = ggml_add(c, lateral, ggml_reshape_2d(c, x, 256, 4096));
        return x;
    }

    T upsample(T x, const string &name, int n, int d) {
        auto w = model.matrix(name + ".weight", x->ne[0], 4 * d);
        auto y = ggml_reshape_4d(c, ggml_mul_mat(c, w, x), 2 * d, 2, n, n);
        y = ggml_cont_2d(c, ggml_permute(c, y, 0, 2, 1, 3), d, n * n * 4);
        return ggml_add(c, y, model.tensor(name + ".bias", d));
    }

    T decode(T image) {
        auto tokens = ggml_concat(c, model.tensor("iou_token", 256), model.tensor("mask_tokens", 256, 4), 1);
        if (hiera) tokens = ggml_concat(c, model.tensor("obj_score_token", 256), tokens, 1);
        float eps = hiera ? 1e-5f : 1e-6f;
        auto pe = ggml_concat(c, tokens, prompts, 1);
        auto q = pe, k = ggml_add(c, image, model.tensor("no_mask_embed", 256));
        for (int i = 0; i < 2; ++i) {
            string p = "decoder." + to_string(i);
            auto t = i ? ggml_add(c, q, pe) : q;
            auto a = attention(t, t, q, p + ".self_attn", 256, 8);
            q = norm(i ? ggml_add(c, q, a) : a, p + ".layer_norm1", eps);
            auto spatial = ggml_add(c, k, grid);
            a = attention(ggml_add(c, q, pe), spatial, k, p + ".cross_attn_token_to_image", 128, 8);
            q = norm(ggml_add(c, q, a), p + ".layer_norm2", eps);
            a = imaging::feed_forward(c, model, q, p + ".mlp.lin1", p + ".mlp.lin2", 2048, ggml_relu);
            q = norm(ggml_add(c, q, a), p + ".layer_norm3", eps);
            a = attention(spatial, ggml_add(c, q, pe), q, p + ".cross_attn_image_to_token", 128, 8);
            k = norm(ggml_add(c, k, a), p + ".layer_norm4", eps);
        }
        auto a = attention(ggml_add(c, q, pe), ggml_add(c, k, grid), k, "final_attn_token_to_image", 128, 8);
        q = norm(ggml_add(c, q, a), "layer_norm_final_attn", 1e-5f);
        auto token = ggml_view_1d(c, q, 256, (hiera ? 2 : 1) * q->nb[1]);
        auto mask_token = token;
        token = ggml_relu(c, linear(token, "hyper.proj_in", 256));
        token = ggml_relu(c, linear(token, "hyper.layers.0", 256));
        token = linear(token, "hyper.proj_out", 32);
        if (h) token = select_mask(q, mask_token, token);
        auto y = upsample(k, "upscale_conv1", 64, 64);
        if (hiera) y = ggml_add(c, y, high1);
        y = ggml_gelu_erf(c, norm(y, "upscale_layer_norm"));
        y = upsample(y, "upscale_conv2", 128, 32);
        if (hiera) y = ggml_add(c, y, high0);
        y = ggml_gelu_erf(c, y);
        return ggml_reshape_2d(c, ggml_mul_mat(c, token, y), 256, 256);
    }

    SAM(const Weights &model, int width, int height, int count, bool hiera, int stage, History *state)
        : Video(model, width, height, count, stage), hiera(hiera) {
        history = state;
        double scale = 1024. / std::max(width, height);
        rw = std::max(1, int(width * scale + .5));
        rh = std::max(1, int(height * scale + .5));
        if (hiera) rw = rh = 1024;
        model.tensor("fourier", 128, 2);
        model.tensor("not_a_point_embed", 256);
        for (int i = 0; i < 4; ++i) model.tensor("point_embed." + to_string(i), 256);
        rgb = ggml_new_tensor_3d(c, GGML_TYPE_F32, 1024, 1024, 3);
        prompts = ggml_new_tensor_2d(c, GGML_TYPE_F32, 256, count);
        grid = ggml_new_tensor_2d(c, GGML_TYPE_F32, 256, 4096);
        for (auto t : {rgb, prompts, grid}) ggml_set_input(t);
        auto image = hiera ? encode_hiera() : encode();
        auto mask = decode(hiera ? condition(image) : image);
        if (h) mask = encode_memory(image, mask);
        if (!hiera) {
            auto full = ggml_interpolate(c, mask, 1024, 1024, 1, 1, GGML_SCALE_MODE_BILINEAR);
            mask = ggml_cont(c, ggml_view_2d(c, full, rw, rh, full->nb[1], 0));
        }
        logits = ggml_interpolate(c, mask, width, height, 1, 1, GGML_SCALE_MODE_BILINEAR);
        ggml_set_output(logits);
        ggml_build_forward_expand(graph, logits);
    }

    void configure(const Weights &host, const imaging_request &request) override {
        auto matrix = static_cast<const float *>(host.tensor("fourier", 128, 2)->data);
        auto position = [&](float x, float y, float *dst) {
            for (int i = 0; i < 128; ++i) {
                float angle = 6.283185307f * ((2 * x - 1) * matrix[i] + (2 * y - 1) * matrix[128 + i]);
                dst[i] = std::sin(angle);
                dst[i + 128] = std::cos(angle);
            }
        };
        std::vector<float> spatial(4096 * 256), tokens(w * 256);
        for (int i = 0; i < 4096; ++i) position((i % 64 + .5f) / 64, (i / 64 + .5f) / 64, spatial.data() + i * 256);
        int index = 0;
        auto add = [&](int x, int y, int label) {
            auto dst = tokens.data() + 256 * index++;
            if (label >= 0) position((float(x) * rw / width + .5f) / 1024, (float(y) * rh / height + .5f) / 1024, dst);
            string name = label < 0 ? "not_a_point_embed" : "point_embed." + to_string(label);
            auto v = static_cast<const float *>(host.tensor(name, 256)->data);
            for (int i = 0; i < 256; ++i) dst[i] += v[i];
        };
        if (h > 1) {
            load_history();
            add(0, 0, -1);
        }
        for (auto p : request.points) add(p.x, p.y, p.label);
        auto b = request.box;
        if (b[2]) {
            add(b[0], b[1], 2);
            add(b[2], b[3], 3);
        }
        if (!b[2] || hiera) add(0, 0, -1);
        ggml_backend_tensor_set(grid, spatial.data(), 0, ggml_nbytes(grid));
        ggml_backend_tensor_set(prompts, tokens.data(), 0, ggml_nbytes(prompts));
    }

    static std::vector<float> resize_hiera(const imaging_image &image) {
        auto pixels = imaging::planar_rgb(image);
        auto pass = [&](int length, int rows) {
            std::vector<float> out(size_t(3) * rows * 1024);
            float scale = length / 1024.f, radius = std::max(1.f, scale);
            for (int x = 0; x < 1024; ++x) {
                float center = (x + .5f) * scale;
                int first = std::max(0, int(center - radius + .5f));
                int end = std::min(length, int(center + radius + .5f));
                auto coeff = [&](int i) { return std::max(0.f, 1 - std::abs(i + .5f - center) / radius); };
                float sum = 0;
                for (int i = first; i < end; ++i) sum += coeff(i);
                for (int i = first; i < end; ++i) {
                    float weight = coeff(i) / sum;
                    for (int k = 0; k < 3; ++k)
                        for (int y = 0; y < rows; ++y)
                            out[(k * 1024 + x) * rows + y] += pixels[(k * rows + y) * length + i] * weight;
                }
            }
            pixels.swap(out);
        };
        pass(image.width, image.height);
        pass(image.height, 1024);
        return pixels;
    }

    void populate(const Weights &, const imaging_image &image) override {
        auto data = hiera ? resize_hiera(image) : std::vector<float>(3 * 1024 * 1024);
        if (!hiera) {
            auto pixels = imaging::resize_rgb(imaging::rgb8(image), width, height, rw, rh, false);
            for (int y = 0; y < rh; ++y)
                for (int x = 0; x < rw; ++x)
                    for (int k = 0; k < 3; ++k) data[(k * 1024 + y) * 1024 + x] = pixels[(y * rw + x) * 3 + k] / 255.f;
        }
        constexpr float mean[] = {.485f, .456f, .406f}, sd[] = {.229f, .224f, .225f};
        for (int k = 0; k < 3; ++k)
            for (int y = 0; y < rh; ++y)
                for (int x = 0; x < rw; ++x) {
                    auto &v = data[(k * 1024 + y) * 1024 + x];
                    v = (v - mean[k]) / sd[k];
                }
        ggml_backend_tensor_set(rgb, data.data(), 0, ggml_nbytes(rgb));
    }

    void read(imaging_result &r) const override {
        std::vector<float> values(size_t(width) * height);
        ggml_backend_tensor_get(logits, values.data(), 0, ggml_nbytes(logits));
        r.mask.resize(values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            if (!std::isfinite(values[i])) throw std::runtime_error("non-finite SAM logits");
            r.mask[i] = values[i] > 0 ? 255 : 0;
        }
    }
};
}

void finish_frame(Graph &graph, const imaging_request &request) {
    static_cast<SAM &>(graph).save_history(request);
}

std::unique_ptr<Graph> build(const Weights &model, int width, int height, int count, bool hiera, int stage,
                             History *history) {
    return std::make_unique<SAM>(model, width, height, count, hiera, stage, history);
}
}
