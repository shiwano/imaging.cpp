#pragma once
#include "core/internal.hpp"
#include <cmath>

namespace imaging {
struct Transformer : Graph {
    using Graph::Graph;
    using T = ggml_tensor *;
    using string = std::string;

    T linear(T x, const string &name, int out) {
        auto w = model.matrix(name + ".weight", x->ne[0], out);
        return ggml_add(c, ggml_mul_mat(c, w, x), model.tensor(name + ".bias", out));
    }

    T norm(T x, const string &name, float eps = 1e-6f) {
        auto y = ggml_norm(c, x, eps);
        y = ggml_mul(c, y, model.tensor(name + ".weight", x->ne[0]));
        return ggml_add(c, y, model.tensor(name + ".bias", x->ne[0]));
    }

    T patch_embedding(T rgb, const string &name, int patch, int dim) {
        int channels = patch * patch * rgb->ne[2];
        auto weight = model.matrix(name + ".weight", patch, patch, rgb->ne[2], dim);
        auto col = ggml_im2col(c, weight, rgb, patch, patch, 0, 0, 1, 1, true, weight->type);
        auto x = ggml_mul_mat(c, ggml_reshape_2d(c, weight, channels, dim), ggml_reshape_2d(c, col, channels, ggml_nrows(col)));
        return ggml_add(c, x, model.tensor(name + ".bias", dim));
    }

    T attention(T query, T key, T value, const string &name, int dim, int heads) {
        int size = dim / heads;
        auto project = [&](T x, const char *suffix) {
            auto t = linear(x, name + suffix, dim);
            return ggml_permute(c, ggml_reshape_3d(c, t, size, heads, x->ne[1]), 0, 2, 1, 3);
        };
        auto q = project(query, ".q_proj"), k = project(key, ".k_proj"), v = project(value, ".v_proj");
        auto scores = ggml_scale(c, ggml_mul_mat(c, k, q), 1.f / std::sqrt(float(size)));
        auto y = ggml_mul_mat(c, ggml_cont(c, ggml_transpose(c, v)), ggml_soft_max(c, scores));
        y = ggml_cont_2d(c, ggml_permute(c, y, 0, 2, 1, 3), dim, query->ne[1]);
        return linear(y, name + ".out_proj", query->ne[0]);
    }
};
}
