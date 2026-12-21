#pragma once
#include "core/internal.hpp"
#include "modules/attention.hpp"
#include "modules/conv.hpp"
#include "modules/linear.hpp"
#include "modules/norm.hpp"
#include <cmath>

namespace imaging {
struct Transformer : Graph {
    using Graph::Graph;
    using T = ggml_tensor *;
    using string = std::string;

    T linear(T x, const string &name, int out) {
        return imaging::linear(c, model, x, name, out);
    }

    T norm(T x, const string &name, float eps = 1e-6f) {
        return layer_norm(c, model, x, name, eps);
    }

    T patch_embedding(T rgb, const string &name, int patch, int dim) {
        return imaging::patch_embedding(c, model, rgb, name, dim, {patch, patch, 0});
    }

    T attention(T query, T key, T value, const string &name, int dim, int heads) {
        int size = dim / heads;
        auto project = [&](T x, const char *suffix) {
            auto t = linear(x, name + suffix, dim);
            return ggml_permute(c, ggml_reshape_3d(c, t, size, heads, x->ne[1]), 0, 2, 1, 3);
        };
        auto q = project(query, ".q_proj"), k = project(key, ".k_proj"), v = project(value, ".v_proj");
        auto y = scaled_dot_product_attention(c, q, k, v, 1.f / std::sqrt(float(size)));
        y = ggml_cont_2d(c, ggml_permute(c, y, 0, 2, 1, 3), dim, query->ne[1]);
        return linear(y, name + ".out_proj", query->ne[0]);
    }
};
}
