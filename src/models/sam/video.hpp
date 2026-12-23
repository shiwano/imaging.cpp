// SAM 2 adapted for ggml from Meta Platforms, Inc. and affiliates.
#pragma once
#include "blocks/vitdet.hpp"
#include "modules/feed_forward.hpp"
#include <algorithm>

namespace sam {
struct Video : imaging::ViTDet {
    using ViTDet::ViTDet;
    History *history = nullptr;
    T positions{}, memories{}, pointers{}, distances{}, new_memory{}, new_pointer{}, visible{};

    int pointer_count() const { return h - 1; }
    int memory_count() const { return std::min(7, pointer_count()); }

    T rotary(T x, int spatial) {
        auto pixels = ggml_view_3d(c, x, 128, 1, spatial * 2, 128 * sizeof(float), 128 * sizeof(float), 0);
        auto pos = ggml_view_1d(c, positions, spatial * 2, 0);
        auto y = ggml_reshape_2d(c, ggml_rope(c, pixels, pos, 128, 0), 256, spatial);
        if (x->ne[1] == spatial) return y;
        auto tail = ggml_view_2d(c, x, 256, x->ne[1] - spatial, x->nb[1], spatial * x->nb[1]);
        return ggml_concat(c, y, tail, 1);
    }

    T attend(T query, T key, T value, const string &name, int spatial) {
        auto q = rotary(linear(query, name + ".q_proj", 256), 4096);
        auto k = rotary(linear(key, name + ".k_proj", 256), spatial);
        auto v = linear(value, name + ".v_proj", 256);
        auto y = imaging::scaled_dot_product_attention(c, q, k, v, 1.f / 16);
        return linear(y, name + ".out_proj", 256);
    }

    T condition(T image) {
        if (h <= 1) return ggml_add(c, image, model.tensor("no_mem_embed", 256));
        int n = memory_count(), p = pointer_count();
        positions = ggml_new_tensor_1d(c, GGML_TYPE_I32, n * 8192);
        memories = ggml_new_tensor_3d(c, GGML_TYPE_F32, 64, 4096, n);
        pointers = ggml_new_tensor_2d(c, GGML_TYPE_F32, 64, 4 * p);
        distances = ggml_new_tensor_2d(c, GGML_TYPE_F32, 256, p);
        for (auto t : {positions, memories, pointers, distances}) ggml_set_input(t);
        auto temporal = model.tensor("maskmem_tpos_enc", 64, 1, 1, 7);
        auto offsets = ggml_view_3d(c, temporal, 64, 1, 1, temporal->nb[1], temporal->nb[2], 6 * temporal->nb[3]);
        for (int i = 1; i < n; ++i) {
            auto t =
                ggml_view_3d(c, temporal, 64, 1, 1, temporal->nb[1], temporal->nb[2], (n - i - 1) * temporal->nb[3]);
            offsets = ggml_concat(c, offsets, t, 2);
        }
        auto keys = ggml_add(c, ggml_add(c, memories, model.tensor("memory_pe", 64, 4096)), offsets);
        auto ptr_pos = linear(distances, "obj_ptr_tpos_proj", 64);
        auto ptr_keys = ggml_add(c, ggml_reshape_3d(c, pointers, 64, 4, p), ggml_reshape_3d(c, ptr_pos, 64, 1, p));
        keys = ggml_concat(c, imaging::rows(c, keys), imaging::rows(c, ptr_keys), 1);
        auto values = ggml_concat(c, imaging::rows(c, memories), pointers, 1);
        auto x = ggml_add(c, image, ggml_scale(c, model.tensor("vision_pe", 256, 4096), .1f));
        for (int i = 0; i < 4; ++i) {
            string layer = "memory_attention.layers." + std::to_string(i);
            auto y = norm(x, layer + ".norm1", 1e-5f);
            x = ggml_add(c, x, attend(y, y, y, layer + ".self_attn", 4096));
            y = norm(x, layer + ".norm2", 1e-5f);
            x = ggml_add(c, x, attend(y, keys, values, layer + ".cross_attn_image", n * 4096));
            y = imaging::feed_forward(c, model, norm(x, layer + ".norm3", 1e-5f), layer + ".linear1",
                                      layer + ".linear2", 2048, ggml_relu);
            x = ggml_add(c, x, y);
        }
        return norm(x, "memory_attention.norm", 1e-5f);
    }

    T mlp(T x, const string &prefix, int dim) {
        x = ggml_relu(c, linear(x, prefix + ".layers.0", 256));
        x = ggml_relu(c, linear(x, prefix + ".layers.1", 256));
        return linear(x, prefix + ".layers.2", dim);
    }

    T select_mask(T q, T token, T single) {
        auto row = [&](int i) { return ggml_view_1d(c, q, 256, i * q->nb[1]); };
        visible = ggml_step(c, mlp(row(0), "pred_obj_score_head", 1));
        if (w == 2) {
            auto scores = ggml_sigmoid(c, mlp(row(1), "iou_prediction_head", 4));
            auto best = ggml_argmax(c, ggml_cont(c, ggml_view_1d(c, scores, 3, sizeof(float))));
            auto candidates = ggml_view_2d(c, q, 256, 3, q->nb[1], 3 * q->nb[1]);
            token = ggml_get_rows(c, candidates, best);
            auto masks = mlp(row(3), "hyper.1", 32);
            for (int i = 2; i <= 3; ++i)
                masks = ggml_concat(c, masks, mlp(row(i + 2), "hyper." + std::to_string(i), 32), 1);
            single = ggml_get_rows(c, masks, best);
        }
        auto ptr = mlp(token, "obj_ptr_proj", 256);
        auto absent = ggml_scale_bias(c, visible, -1, 1);
        new_pointer = ggml_add(c, ggml_mul(c, ptr, visible), ggml_mul(c, model.tensor("no_obj_ptr", 256), absent));
        return single;
    }

    T encode_memory(T image, T mask) {
        auto absent = ggml_scale_bias(c, visible, -1, 1);
        mask = ggml_add(c, ggml_mul(c, mask, visible), ggml_scale(c, absent, -1024));
        auto x = ggml_interpolate(c, mask, 1024, 1024, 1, 1, GGML_SCALE_MODE_BILINEAR);
        x = ggml_scale_bias(c, ggml_sigmoid(c, x), 20, -10);
        string prefix = "memory_encoder.mask_downsampler.encoder.";
        for (int i = 0; i < 4; ++i) {
            x = imaging::conv3x3(c, model, x, prefix + std::to_string(i * 3), 4 << (2 * i), 2);
            x = ggml_gelu_erf(c, norm(x, prefix + std::to_string(i * 3 + 1)));
            if (i < 3) x = imaging::planar(c, x);
        }
        x = imaging::conv1x1(c, model, x, prefix + "12", 256);
        auto features = imaging::conv1x1(c, model, image, "memory_encoder.pix_feat_proj", 256);
        x = ggml_add(c, x, ggml_reshape_3d(c, features, 256, 64, 64));
        for (int i = 0; i < 2; ++i) {
            string layer = "memory_encoder.fuser.layers." + std::to_string(i);
            auto kernel = model.matrix(layer + ".dwconv.weight", 7, 7, 1, 256);
            auto y = ggml_conv_2d_dw_direct(c, kernel, imaging::planar(c, x), 1, 1, 3, 3, 1, 1);
            y = ggml_add(c, imaging::interleaved(c, y), model.tensor(layer + ".dwconv.bias", 256));
            y = imaging::feed_forward(c, model, norm(y, layer + ".norm"), layer + ".pwconv1", layer + ".pwconv2", 1024,
                                      ggml_gelu_erf);
            x = ggml_add(c, x, ggml_mul(c, y, model.tensor(layer + ".gamma", 256)));
        }
        x = imaging::conv1x1(c, model, x, "memory_encoder.out_proj", 64);
        new_memory = ggml_add(c, x, ggml_mul(c, model.tensor("no_obj_embed_spatial", 64), absent));
        for (auto t : {new_pointer, new_memory}) {
            ggml_set_output(t);
            ggml_build_forward_expand(graph, t);
        }
        return mask;
    }

    static size_t slot(uint64_t frame, size_t count) { return frame ? 1 + (frame - 1) % (count - 1) : 0; }

    void load_history() {
        int n = memory_count(), p = pointer_count();
        std::vector<int32_t> coords(n * 8192);
        for (int i = 0; i < n * 4096; ++i) {
            coords[2 * i] = i % 64;
            coords[2 * i + 1] = i / 64 % 64;
        }
        ggml_backend_tensor_set(positions, coords.data(), 0, ggml_nbytes(positions));
        for (int i = 0; i < n; ++i) {
            auto index = slot(i ? history->frames - (n - i) : 0, history->spatial.size());
            ggml_backend_tensor_set(memories, history->spatial[index].data(), i * memories->nb[2], memories->nb[2]);
        }
        std::vector<float> times(p * 256);
        for (int i = 0; i < p; ++i) {
            auto index = slot(i ? history->frames - i : 0, history->pointers.size());
            auto &ptr = history->pointers[index];
            ggml_backend_tensor_set(pointers, ptr.data(), i * sizeof(ptr), sizeof(ptr));
            float distance = float(i ? i : history->frames) / 15;
            for (int j = 0; j < 128; ++j) {
                float angle = distance / std::pow(10000.f, (j / 2) / 64.f);
                times[256 * i + j] = std::sin(angle);
                times[256 * i + j + 128] = std::cos(angle);
            }
        }
        ggml_backend_tensor_set(distances, times.data(), 0, ggml_nbytes(distances));
    }

    void save_history(const imaging_request &request) const {
        std::vector<float> spatial(ggml_nelements(new_memory));
        ggml_backend_tensor_get(new_memory, spatial.data(), 0, ggml_nbytes(new_memory));
        std::array<float, 256> pointer;
        ggml_backend_tensor_get(new_pointer, pointer.data(), 0, ggml_nbytes(new_pointer));
        request.report(1.f);
        if (h == 1) *history = {};
        history->width = width;
        history->height = height;
        auto frame = history->frames++;
        history->spatial[slot(frame, history->spatial.size())] = std::move(spatial);
        history->pointers[slot(frame, history->pointers.size())] = pointer;
    }
};
}
