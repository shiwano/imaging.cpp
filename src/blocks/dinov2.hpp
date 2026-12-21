#pragma once
#include "core/internal.hpp"
#include "io/image.hpp"

namespace imaging {
using Tensor = ggml_tensor *;
struct DINOv2 : Graph {
    using string = std::string;
    using Tensor = ggml_tensor *;
    int dim;
    Tensor rgb, position;

    DINOv2(const Weights &m, int width, int height, int cols, int rows, int dim, const string &prefix, bool resized = false)
        : Graph(m, width, height, cols, rows), dim(dim) {
        rgb = ggml_new_tensor_3d(c, GGML_TYPE_F32, resized ? 14 * w : width, resized ? 14 * h : height, 3);
        position = ggml_new_tensor_2d(c, GGML_TYPE_F32, dim, w * h + 1);
        ggml_set_input(rgb);
        ggml_set_input(position);
        model.tensor(prefix + "pos_embed", dim, 1370);
    }

    void inputs(const Weights &host, const imaging_image &image, const string &prefix) {
        auto pixels = planar_rgb(image);
        ggml_backend_tensor_set(rgb, pixels.data(), 0, ggml_nbytes(rgb));
        set_position(host, prefix);
    }

    void set_position(const Weights &host, const string &prefix) {
        auto pos = host.tensor(prefix + "pos_embed", dim, 1370);
        std::vector<float> embedding(ggml_nelements(position));
        interpolate_positions(static_cast<float *>(pos->data), embedding.data(), w, h, dim);
        ggml_backend_tensor_set(position, embedding.data(), 0, ggml_nbytes(position));
    }

    Tensor planar(Tensor x) {
        return ggml_cont(c, ggml_permute(c, x, 2, 0, 1, 3));
    }

    Tensor interleaved(Tensor x) {
        return ggml_cont(c, ggml_permute(c, x, 1, 2, 0, 3));
    }

    Tensor resize(Tensor x, int width, int height, bool antialias = false) {
        uint32_t mode = GGML_SCALE_MODE_BILINEAR;
        if (antialias) mode |= GGML_SCALE_FLAG_ANTIALIAS;
        return ggml_interpolate(c, x, width, height, x->ne[2], 1, mode);
    }

    Tensor affine(Tensor x, const string &name, int out, int kernel = 0) {
        int in = x->ne[0];
        auto weight = kernel ? model.matrix(name + ".weight", kernel, kernel, in / (kernel * kernel), out)
                             : model.matrix(name + ".weight", in, out);
        auto matrix = ggml_reshape_2d(c, weight, in, out);
        return ggml_add(c, ggml_mul_mat(c, matrix, x), model.tensor(name + ".bias", out));
    }

    Tensor norm(Tensor x, const string &name, float eps = 1e-6f) {
        int dim = x->ne[0];
        auto n = ggml_norm(c, x, eps);
        return ggml_add(c, ggml_mul(c, n, model.tensor(name + ".weight", dim)), model.tensor(name + ".bias", dim));
    }

    using Positions = std::array<Tensor, 2>;

    Tensor rotate(Tensor x, Positions pos) {
        auto heads = ggml_permute(c, x, 0, 2, 1, 3);
        auto axis = [&](int i) {
            auto part = ggml_view_3d(c, heads, 32, heads->ne[1], heads->ne[2], heads->nb[1], heads->nb[2], i * 32 * sizeof(float));
            return ggml_rope_ext(c, ggml_cont(c, part), pos[i], nullptr, 32, GGML_ROPE_TYPE_NEOX, 0, 100, 1, 0, 1, 0, 0);
        };
        return ggml_permute(c, ggml_concat(c, axis(0), axis(1), 0), 0, 2, 1, 3);
    }

    Tensor attention(Tensor x, const string &name, Positions pos) {
        int count = x->ne[1];
        auto qkv = affine(x, name + ".qkv", 3 * dim);
        auto head = [&](int index) {
            return ggml_view_3d(c, qkv, 64, count, dim / 64, qkv->nb[1], 64 * sizeof(float), index * dim * sizeof(float));
        };
        auto q = head(0), k = head(1);
        if (pos[0]) {
            q = rotate(norm(ggml_cont(c, q), name + ".q_norm", 1e-5f), pos);
            k = rotate(norm(ggml_cont(c, k), name + ".k_norm", 1e-5f), pos);
        }
        auto scores = ggml_mul_mat(c, k, q);
        auto prob = ggml_soft_max(c, ggml_scale(c, scores, 0.125f));
        auto v = ggml_cont(c, ggml_transpose(c, head(2)));
        auto values = ggml_mul_mat(c, v, prob);
        auto merged = ggml_cont_2d(c, ggml_permute(c, values, 0, 2, 1, 3), dim, count);
        return affine(merged, name + ".proj", dim);
    }

    Tensor embed(const string &base, Tensor image) {
        auto patch = base + "patch_embed.proj";
        auto kernel = model.matrix(patch + ".weight", 14, 14, 3, dim);
        auto patches = ggml_im2col(c, kernel, image, 14, 14, 0, 0, 1, 1, true, kernel->type);
        auto tokens = affine(ggml_reshape_2d(c, patches, 588, w * h), patch, dim, 14);
        return ggml_add(c, ggml_concat(c, model.tensor(base + "cls_token", dim), tokens, 1), position);
    }

    Tensor transform(Tensor x, const string &base, int i, Positions pos = {}) {
        auto block = base + "blocks." + std::to_string(i) + ".";
        auto a = attention(norm(x, block + "norm1"), block + "attn", pos);
        x = ggml_add(c, x, ggml_mul(c, a, model.tensor(block + "ls1.gamma", dim)));
        auto hidden = affine(norm(x, block + "norm2"), block + "mlp.fc1", 4 * dim);
        auto b = affine(ggml_gelu_erf(c, hidden), block + "mlp.fc2", dim);
        x = ggml_add(c, x, ggml_mul(c, b, model.tensor(block + "ls2.gamma", dim)));
        return x;
    }

    std::array<Tensor, 4> encode(Tensor &cls, const string &base, int layers, Tensor image) {
        auto x = embed(base, image);
        std::array<Tensor, 4> features{};
        for (int i = 0; i < layers; ++i) {
            x = transform(x, base, i);
            if ((i + 1) % (layers / 4) != 0) continue;
            auto output = norm(x, base + "norm");
            cls = ggml_view_1d(c, output, dim, 0);
            auto spatial = ggml_view_3d(c, output, dim, w, h, output->nb[1], w * output->nb[1], output->nb[1]);
            features[i / (layers / 4)] = spatial;
        }
        return features;
    }

    Tensor transpose_conv(Tensor x, const string &name, int out, int stride) {
        int in = x->ne[0], width = x->ne[1], height = x->ne[2];
        // Kernel size equals stride, so the subpixels do not overlap.
        auto weight = model.matrix(name + ".weight", stride, stride, out, in);
        int pixels = stride * stride;
        auto matrix = ggml_cont(c, ggml_transpose(c, ggml_reshape_2d(c, weight, pixels * out, in)));
        auto y = ggml_mul_mat(c, matrix, ggml_reshape_2d(c, x, in, width * height));
        y = ggml_reshape_4d(c, y, pixels, out, width, height);
        y = ggml_cont(c, ggml_permute(c, y, 1, 0, 2, 3));
        y = ggml_reshape_4d(c, y, stride * out, stride, width, height);
        y = ggml_cont(c, ggml_permute(c, y, 0, 2, 1, 3));
        return ggml_add(c, ggml_reshape_3d(c, y, out, stride * width, stride * height), model.tensor(name + ".bias", out));
    }
};
}
