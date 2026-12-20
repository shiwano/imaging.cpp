#pragma once
#include "core/internal.hpp"
#include <cmath>

namespace imaging {
using std::string;
using std::to_string;

struct SwinGraph : Graph {
    using Graph::Graph;
    using T = ggml_tensor *;
    std::map<T, std::vector<int32_t>> indices;
    std::map<T, std::vector<float>> constants;

    T input(ggml_type type, int a, int b = 1, int d = 1, int e = 1) {
        auto t = ggml_new_tensor_4d(c, type, a, b, d, e);
        ggml_set_input(t);
        return t;
    }

    T rows(T x) { return ggml_reshape_2d(c, x, x->ne[0], ggml_nrows(x)); }
    T planar(T x) { return ggml_cont(c, ggml_permute(c, x, 2, 0, 1, 3)); }
    T channels(T x) { return ggml_cont(c, ggml_permute(c, x, 1, 2, 0, 3)); }

    T linear(T x, const string &name, int out, bool bias = true) {
        auto y = ggml_mul_mat(c, model.matrix(name + ".weight", x->ne[0], out), rows(x));
        if (bias) y = ggml_add(c, y, model.tensor(name + ".bias", out));
        return ggml_reshape_4d(c, y, out, x->ne[1], x->ne[2], x->ne[3]);
    }

    T norm(T x, const string &name) {
        auto y = ggml_norm(c, x, 1e-5f);
        return ggml_add(c, ggml_mul(c, y, model.tensor(name + ".weight", x->ne[0])),
                        model.tensor(name + ".bias", x->ne[0]));
    }

    struct Windows { T order, inverse, mask; int count, area; };

    Windows windows(int n, int shift, int batch, int window) {
        int side = (n + window - 1) / window, padded = window * side, count = side * side;
        int area = window * window;
        auto order = input(GGML_TYPE_I32, batch * count * area);
        auto inverse = input(GGML_TYPE_I32, batch * n * n);
        auto mask = shift ? input(GGML_TYPE_F32, area, area, 1, count) : nullptr;
        auto &src = indices[order], &dst = indices[inverse];
        dst.resize(batch * n * n);
        for (int b = 0; b < batch; ++b) {
            std::vector<int> region(area);
            for (int i = 0; i < count; ++i) {
                for (int j = 0; j < area; ++j) {
                    int u = i % side * window + j % window + shift;
                    int v = i / side * window + j / window + shift;
                    region[j] = (u >= padded) + 2 * (v >= padded);
                    int x = u % padded, y = v % padded;
                    int index = x < n && y < n ? (b * n + y) * n + x : batch * n * n;
                    if (index < batch * n * n) dst[index] = int32_t(src.size());
                    src.push_back(index);
                }
                if (mask && !b) {
                    auto &values = constants[mask];
                    for (int a : region)
                        for (int k : region) values.push_back(a == k ? 0.f : -100.f);
                }
            }
        }
        return {order, inverse, mask, count * batch, area};
    }

    T swin(T x, const string &name, const Windows &win) {
        int dim = x->ne[0], heads = dim / 32, area = win.area;
        auto y = ggml_pad(c, rows(norm(x, name + ".norm1")), 0, 1, 0, 0);
        y = ggml_get_rows(c, y, win.order);
        auto qkv = linear(y, name + ".attn.qkv", dim * 3);
        auto head = [&](int i) {
            return ggml_view_4d(c, qkv, 32, area, heads, win.count, qkv->nb[1], 32 * sizeof(float),
                                area * qkv->nb[1], i * dim * sizeof(float));
        };
        auto scores = ggml_scale(c, ggml_mul_mat(c, head(1), head(0)), 1.f / std::sqrt(32.f));
        scores = ggml_add(c, scores, model.tensor(name + ".attn.bias", area, area, heads));
        if (win.mask) scores = ggml_add(c, scores, win.mask);
        auto values = ggml_cont(c, ggml_transpose(c, head(2)));
        y = ggml_mul_mat(c, values, ggml_soft_max(c, scores));
        y = ggml_cont_2d(c, ggml_permute(c, y, 0, 2, 1, 3), dim, area * win.count);
        y = ggml_get_rows(c, linear(y, name + ".attn.proj", dim), win.inverse);
        x = ggml_add(c, x, ggml_reshape(c, y, x));
        y = linear(norm(x, name + ".norm2"), name + ".mlp.fc1", 4 * dim);
        return ggml_add(c, x, linear(ggml_gelu_erf(c, y), name + ".mlp.fc2", dim));
    }

    T merge(T x, const string &name) {
        int n = x->ne[1] / 2, d = x->ne[0], batch = x->ne[3];
        auto order = input(GGML_TYPE_I32, batch * n * n * 4);
        auto &idx = indices[order];
        for (int b = 0; b < batch; ++b)
            for (int y = 0; y < n; ++y)
                for (int u = 0; u < n; ++u)
                    for (int j = 0; j < 4; ++j)
                        idx.push_back(((b * 2 * n + 2 * y + j % 2) * 2 * n + 2 * u + j / 2));
        auto joined = ggml_reshape_4d(c, ggml_get_rows(c, rows(x), order), d * 4, n, n, batch);
        return linear(norm(joined, name + ".norm"), name + ".reduction", d * 2, false);
    }

    std::array<T, 5> encode(T x, const string &prefix, int dim, int window, int depth) {
        int n = x->ne[1] / 4, batch = x->ne[3];
        auto kernel = model.matrix(prefix + ".patch_embed.proj.weight", 4, 4, 3, dim);
        x = ggml_im2col(c, kernel, planar(x), 4, 4, 0, 0, 1, 1, true, kernel->type);
        x = ggml_mul_mat(c, ggml_reshape_2d(c, kernel, 48, dim), rows(x));
        x = ggml_add(c, x, model.tensor(prefix + ".patch_embed.proj.bias", dim));
        x = norm(ggml_reshape_4d(c, x, dim, n, n, batch), prefix + ".patch_embed.norm");
        std::array<T, 5> features{x};
        for (int stage = 0; stage < 4; ++stage) {
            auto base = prefix + ".layers." + to_string(stage);
            Windows layouts[] = {windows(n, 0, batch, window), windows(n, window / 2, batch, window)};
            for (int i = 0; i < (stage == 2 ? depth : 2); ++i)
                x = swin(x, base + ".blocks." + to_string(i), layouts[i % 2]);
            features[stage + 1] = norm(x, prefix + ".norm" + to_string(stage));
            if (stage < 3) x = merge(x, base + ".downsample");
            n /= 2;
        }
        return features;
    }

    void upload_rgb(T rgb, const std::vector<uint8_t> &resized) {
        std::vector<float> data(resized.size());
        constexpr float mean[] = {0.485f, 0.456f, 0.406f}, sd[] = {0.229f, 0.224f, 0.225f};
        for (size_t i = 0; i < data.size(); ++i)
            data[i] = (resized[i] / 255.f - mean[i % 3]) / sd[i % 3];
        ggml_backend_tensor_set(rgb, data.data(), 0, ggml_nbytes(rgb));
    }

    void upload_constants() {
        for (auto &[t, v] : indices) ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
        for (auto &[t, v] : constants) ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
    }
};
}
