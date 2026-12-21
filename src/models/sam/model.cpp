#include "blocks/transformer.hpp"
#include "blocks/conv.hpp"
#include "io/image.hpp"
#include <algorithm>

namespace sam {
namespace {
using std::to_string;

struct SAM : imaging::Transformer {
    T rgb, prompts, grid, logits;
    int rw, rh;

    T windows(T x, bool reverse) {
        if (reverse) {
            auto y = ggml_reshape_4d(c, x, 768 * 14, 14, 5, 5);
            y = ggml_cont_3d(c, ggml_permute(c, y, 0, 2, 1, 3), 768, 70, 70);
            return ggml_cont_2d(c, ggml_view_3d(c, y, 768, 64, 64, y->nb[1], y->nb[2], 0), 768, 4096);
        }
        auto y = ggml_pad(c, ggml_reshape_3d(c, x, 768, 64, 64), 0, 6, 6, 0);
        y = ggml_reshape_4d(c, y, 768 * 14, 5, 14, 5);
        return ggml_cont_2d(c, ggml_permute(c, y, 0, 2, 1, 3), 768, 70 * 70);
    }

    T vision_attention(T x, const string &name, int n) {
        int count = n * n, batches = n == 64 ? 1 : 25;
        auto qkv = linear(x, name + ".qkv", 3 * 768);
        auto head = [&](int i) {
            return ggml_view_4d(c, qkv, 64, count, 12, batches, qkv->nb[1], 64 * sizeof(float),
                                count * qkv->nb[1], i * 768 * sizeof(float));
        };
        auto q = head(0);
        auto scores = ggml_scale(c, ggml_mul_mat(c, head(1), q), 0.125f);
        scores = ggml_reshape_4d(c, scores, n, n, count, 12 * batches);
        auto query = ggml_cont_4d(c, q, 64, n, n, 12 * batches);
        for (bool vertical : {false, true}) {
            auto tab = model.tensor(name + (vertical ? ".rel_pos_h" : ".rel_pos_w"), 64, n, n);
            auto table = ggml_reshape_4d(c, tab, 64, n, 1, n);
            auto src = vertical ? ggml_permute(c, query, 0, 1, 3, 2) : ggml_permute(c, query, 0, 3, 1, 2);
            auto rel = ggml_mul_mat(c, table, src);
            rel = vertical ? ggml_permute(c, rel, 0, 1, 3, 2) : ggml_permute(c, rel, 0, 2, 3, 1);
            rel = ggml_cont_4d(c, rel, vertical ? 1 : n, vertical ? n : 1, count, 12 * batches);
            scores = ggml_add(c, scores, rel);
        }
        auto prob = ggml_soft_max(c, ggml_reshape_4d(c, scores, count, count, 12, batches));
        auto y = ggml_mul_mat(c, ggml_cont(c, ggml_transpose(c, head(2))), prob);
        y = ggml_cont_2d(c, ggml_permute(c, y, 0, 2, 1, 3), 768, count * batches);
        return linear(y, name + ".proj", 768);
    }

    T encode() {
        auto pos = model.tensor("pos_embed", 768, 64, 64);
        auto x = ggml_add(c, patch_embedding(rgb, "patch_embed.projection", 16, 768), ggml_reshape_2d(c, pos, 768, 4096));
        for (int i = 0; i < 12; ++i) {
            string p = "layers." + to_string(i);
            bool global = i % 3 == 2;
            auto y = norm(x, p + ".layer_norm1");
            if (!global) y = windows(y, false);
            y = vision_attention(y, p + ".attn", global ? 64 : 14);
            x = ggml_add(c, x, global ? y : windows(y, true));
            y = linear(norm(x, p + ".layer_norm2"), p + ".mlp.lin1", 3072);
            x = ggml_add(c, x, linear(ggml_gelu_erf(c, y), p + ".mlp.lin2", 768));
        }
        auto w = model.matrix("neck.conv1.weight", 1, 1, 768, 256);
        x = norm(ggml_mul_mat(c, ggml_reshape_2d(c, w, 768, 256), x), "neck.layer_norm1");
        x = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, x, 256, 64, 64), 2, 0, 1, 3));
        x = imaging::conv3x3(c, model, x, "neck.conv2", 256, 1, false);
        return norm(ggml_reshape_2d(c, x, 256, 4096), "neck.layer_norm2");
    }

    T upsample(T x, const string &name, int n, int d) {
        auto w = model.matrix(name + ".weight", x->ne[0], 4 * d);
        auto y = ggml_reshape_4d(c, ggml_mul_mat(c, w, x), 2 * d, 2, n, n);
        y = ggml_cont_2d(c, ggml_permute(c, y, 0, 2, 1, 3), d, n * n * 4);
        return ggml_add(c, y, model.tensor(name + ".bias", d));
    }

    T decode(T image) {
        auto tokens = ggml_concat(c, model.tensor("iou_token", 256), model.tensor("mask_tokens", 256, 4), 1);
        auto pe = ggml_concat(c, tokens, prompts, 1);
        auto q = pe, k = ggml_add(c, image, model.tensor("no_mask_embed", 256));
        for (int i = 0; i < 2; ++i) {
            string p = "decoder." + to_string(i);
            auto t = i ? ggml_add(c, q, pe) : q;
            auto a = attention(t, t, q, p + ".self_attn", 256, 8);
            q = norm(i ? ggml_add(c, q, a) : a, p + ".layer_norm1");
            auto spatial = ggml_add(c, k, grid);
            a = attention(ggml_add(c, q, pe), spatial, k, p + ".cross_attn_token_to_image", 128, 8);
            q = norm(ggml_add(c, q, a), p + ".layer_norm2");
            a = linear(ggml_relu(c, linear(q, p + ".mlp.lin1", 2048)), p + ".mlp.lin2", 256);
            q = norm(ggml_add(c, q, a), p + ".layer_norm3");
            a = attention(spatial, ggml_add(c, q, pe), q, p + ".cross_attn_image_to_token", 128, 8);
            k = norm(ggml_add(c, k, a), p + ".layer_norm4");
        }
        auto a = attention(ggml_add(c, q, pe), ggml_add(c, k, grid), k, "final_attn_token_to_image", 128, 8);
        q = norm(ggml_add(c, q, a), "layer_norm_final_attn", 1e-5f);
        auto token = ggml_view_1d(c, q, 256, q->nb[1]);
        token = ggml_relu(c, linear(token, "hyper.proj_in", 256));
        token = ggml_relu(c, linear(token, "hyper.layers.0", 256));
        token = linear(token, "hyper.proj_out", 32);
        auto y = ggml_gelu_erf(c, norm(upsample(k, "upscale_conv1", 64, 64), "upscale_layer_norm"));
        y = ggml_gelu_erf(c, upsample(y, "upscale_conv2", 128, 32));
        return ggml_reshape_2d(c, ggml_mul_mat(c, token, y), 256, 256);
    }

    SAM(const Weights &model, int width, int height, int count) : Transformer(model, width, height, count, 0) {
        double scale = 1024. / std::max(width, height);
        rw = std::max(1, int(width * scale + .5));
        rh = std::max(1, int(height * scale + .5));
        model.tensor("fourier", 128, 2);
        model.tensor("not_a_point_embed", 256);
        for (int i = 0; i < 4; ++i) model.tensor("point_embed." + to_string(i), 256);
        rgb = ggml_new_tensor_3d(c, GGML_TYPE_F32, 1024, 1024, 3);
        prompts = ggml_new_tensor_2d(c, GGML_TYPE_F32, 256, count);
        grid = ggml_new_tensor_2d(c, GGML_TYPE_F32, 256, 4096);
        for (auto t : {rgb, prompts, grid}) ggml_set_input(t);
        auto full = ggml_interpolate(c, decode(encode()), 1024, 1024, 1, 1, GGML_SCALE_MODE_BILINEAR);
        auto crop = ggml_view_2d(c, full, rw, rh, full->nb[1], 0);
        logits = ggml_interpolate(c, ggml_cont(c, crop), width, height, 1, 1, GGML_SCALE_MODE_BILINEAR);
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
        for (int i = 0; i < 4096; ++i)
            position((i % 64 + .5f) / 64, (i / 64 + .5f) / 64, spatial.data() + i * 256);
        int index = 0;
        auto add = [&](int x, int y, int label) {
            auto dst = tokens.data() + 256 * index++;
            if (label >= 0) position((float(x) * rw / width + .5f) / 1024, (float(y) * rh / height + .5f) / 1024, dst);
            string name = label < 0 ? "not_a_point_embed" : "point_embed." + to_string(label);
            auto v = static_cast<const float *>(host.tensor(name, 256)->data);
            for (int i = 0; i < 256; ++i) dst[i] += v[i];
        };
        for (auto p : request.points) add(p.x, p.y, p.label);
        auto b = request.box;
        if (b[2]) {
            add(b[0], b[1], 2);
            add(b[2], b[3], 3);
        } else add(0, 0, -1);
        ggml_backend_tensor_set(grid, spatial.data(), 0, ggml_nbytes(grid));
        ggml_backend_tensor_set(prompts, tokens.data(), 0, ggml_nbytes(prompts));
    }

    void populate(const Weights &, const imaging_image &image) override {
        auto pixels = imaging::resize_rgb(imaging::rgb8(image), width, height, rw, rh, false);
        std::vector<float> data(3 * 1024 * 1024);
        constexpr float mean[] = {.485f, .456f, .406f}, sd[] = {.229f, .224f, .225f};
        for (int y = 0; y < rh; ++y)
            for (int x = 0; x < rw; ++x)
                for (int k = 0; k < 3; ++k)
                    data[(k * 1024 + y) * 1024 + x] = (pixels[(y * rw + x) * 3 + k] / 255.f - mean[k]) / sd[k];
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

std::unique_ptr<Graph> build(const Weights &model, int width, int height, int count) {
    return std::make_unique<SAM>(model, width, height, count);
}
}
