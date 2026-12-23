// Adapted for ggml from Transformers SAM and ViTDet (Meta AI and Hugging Face).
#pragma once
#include "transformer.hpp"

namespace imaging {
struct ViTDet : Transformer {
    using Transformer::Transformer;

    T windows(T x, int size, bool reverse) {
        int dim = x->ne[0], tiles = (size + 13) / 14, padded = tiles * 14;
        if (reverse) {
            auto y = ggml_reshape_4d(c, x, dim * 14, 14, tiles, tiles);
            y = ggml_cont_3d(c, ggml_permute(c, y, 0, 2, 1, 3), dim, padded, padded);
            return ggml_cont_2d(c, ggml_view_3d(c, y, dim, size, size, y->nb[1], y->nb[2], 0), dim, size * size);
        }
        auto y = ggml_pad(c, ggml_reshape_3d(c, x, dim, size, size), 0, padded - size, padded - size, 0);
        y = ggml_reshape_4d(c, y, dim * 14, tiles, 14, tiles);
        return ggml_cont_2d(c, ggml_permute(c, y, 0, 2, 1, 3), dim, padded * padded);
    }

    T vision_attention(T x, const string &name, int n, const string &suffix = "") {
        int dim = x->ne[0], heads = dim / 64, count = n * n, batches = x->ne[1] / count;
        auto qkv = linear(x, name + ".qkv", 3 * dim);
        auto head = [&](int i) {
            return ggml_view_4d(c, qkv, 64, count, heads, batches, qkv->nb[1], 64 * sizeof(float), count * qkv->nb[1],
                                i * dim * sizeof(float));
        };
        auto q = head(0);
        auto scores = ggml_scale(c, ggml_mul_mat(c, head(1), q), 0.125f);
        scores = ggml_reshape_4d(c, scores, n, n, count, heads * batches);
        auto query = ggml_cont_4d(c, q, 64, n, n, heads * batches);
        for (bool vertical : {false, true}) {
            auto tab = model.tensor(name + (vertical ? ".rel_pos_h" : ".rel_pos_w") + suffix, 64, n, n);
            auto table = ggml_reshape_4d(c, tab, 64, n, 1, n);
            auto src = vertical ? ggml_permute(c, query, 0, 1, 3, 2) : ggml_permute(c, query, 0, 3, 1, 2);
            auto rel = ggml_mul_mat(c, table, src);
            rel = vertical ? ggml_permute(c, rel, 0, 1, 3, 2) : ggml_permute(c, rel, 0, 2, 3, 1);
            rel = ggml_cont_4d(c, rel, vertical ? 1 : n, vertical ? n : 1, count, heads * batches);
            scores = ggml_add(c, scores, rel);
        }
        auto prob = ggml_soft_max(c, ggml_reshape_4d(c, scores, count, count, heads, batches));
        auto y = ggml_mul_mat(c, ggml_cont(c, ggml_transpose(c, head(2))), prob);
        y = ggml_cont_2d(c, ggml_permute(c, y, 0, 2, 1, 3), dim, count * batches);
        return linear(y, name + ".proj", dim);
    }
};
}
