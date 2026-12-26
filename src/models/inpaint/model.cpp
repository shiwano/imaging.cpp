#include "model.hpp"
#include "modules/conv.hpp"
#include "modules/linear.hpp"
#include "modules/norm.hpp"
#include <algorithm>
#include <cmath>

namespace inpaint {
namespace {
using T = ggml_tensor *;
using std::string;
using namespace imaging;

struct Model final : Network {
    T data, output;
    std::vector<std::pair<T, std::vector<int32_t>>> indices;
    T counts = nullptr;
    std::vector<float> divisors;
    std::array<T, 9> patches{};
    T temporal, temporal_inv, spatial, spatial_inv;
    int nx, ny, frames, windows;

    T index(std::vector<int32_t> values) {
        auto t = ggml_new_tensor_1d(c, GGML_TYPE_I32, values.size());
        ggml_set_input(t);
        indices.emplace_back(t, std::move(values));
        return t;
    }

    T gather(T x, T ids) { return ggml_get_rows(c, rows(c, x), ids); }

    T slice(T x, int axis, int start, int len) {
        int64_t n[4];
        std::copy_n(x->ne, 4, n);
        n[axis] = len;
        return ggml_cont(c,
                         ggml_view_4d(c, x, n[0], n[1], n[2], n[3], x->nb[1], x->nb[2], x->nb[3], start * x->nb[axis]));
    }

    T activate(T x) { return ggml_leaky_relu(c, x, .2f, false); }

    T conv(T x, const string &p, int out, int stride = 1, int kernel = 3, int dilation = 1, bool last = false) {
        int pad = kernel / 2 * dilation;
        if (kernel == 5) {
            std::vector<int32_t> ids;
            int a = x->ne[0], b = x->ne[1];
            for (int t = 0; t < x->ne[3]; ++t)
                for (int y = -2; y < b + 2; ++y)
                    for (int i = -2; i < a + 2; ++i)
                        ids.push_back((t * b + std::clamp(y, 0, b - 1)) * a + std::clamp(i, 0, a - 1));
            auto padded = gather(interleaved(c, x), index(std::move(ids)));
            x = planar(c, ggml_reshape_4d(c, padded, x->ne[2], a + 4, b + 4, x->ne[3]));
            pad = 0;
        }
        auto weight = model.matrix(p + ".weight", kernel, kernel, x->ne[2], out);
        auto col = ggml_im2col(c, weight, x, stride, stride, pad, pad, dilation, dilation, true, GGML_TYPE_F32);
        auto v = ggml_mul_mat(c, ggml_reshape_2d(c, weight, col->ne[0], out), rows(c, col));
        v = ggml_add(c, v, model.tensor(p + ".bias", out));
        if (!last) v = activate(v);
        return planar(c, ggml_reshape_4d(c, v, out, col->ne[1], col->ne[2], col->ne[3]));
    }

    T time_conv(T x, const string &name, bool collapse) {
        int ch = x->ne[2];
        auto flat = ggml_reshape_3d(c, x, x->ne[0], x->ne[1], 3 * ch);
        if (!collapse) {
            auto z = ggml_pad_ext(c, flat, 0, 0, 0, 0, ch, ch, 0, 0);
            flat = ggml_concat(c, ggml_concat(c, slice(z, 2, 0, 3 * ch), flat, 3), slice(z, 2, 2 * ch, 3 * ch), 3);
        }
        return conv(flat, "lafc." + name, ch, 1, 1);
    }

    T p3d(T x, const string &name, int ch, int stride, int k = 3) {
        auto y = conv(x, "lafc." + name + ".conv1", ch, stride, k);
        y = time_conv(y, name + ".conv2", false);
        return stride == 1 && k == 3 ? ggml_add(c, x, y) : y;
    }

    T up(T x) { return ggml_upscale(c, x, 2, GGML_SCALE_MODE_NEAREST); }

    T lafc() {
        auto a = p3d(p3d(data, "encoder2.1", 48, 1, 5), "encoder2.2", 96, 2);
        auto b = p3d(p3d(a, "encoder4.0", 96, 1), "encoder4.1", 192, 2);
        auto v = time_conv(p3d(b, "res_blocks.0", 192, 1), "condense4_post", true);
        for (int i = 0; i < 4; ++i) v = conv(v, "lafc.middle." + std::to_string(i), 192, 1, 3, 8 >> i);
        v = ggml_concat(c, v, time_conv(b, "condense4_pre", true), 2);
        v = conv(up(v), "lafc.decoder2.0.conv", 96);
        v = conv(conv(v, "lafc.decoder2.1", 96), "lafc.decoder2.2", 96);
        v = ggml_concat(c, v, time_conv(a, "condense2", true), 2);
        v = conv(up(v), "lafc.decoder.0.conv", 48);
        return conv(conv(v, "lafc.decoder.1", 24), "lafc.decoder.2", 2, 1, 3, 1, true);
    }

    T encode(T x) {
        const string base = "fgt.frame_endoder.layers.";
        for (int i = 0; i < 4; ++i)
            x = conv(x, base + std::to_string(i * 2), i < 2 ? 64 : i == 2 ? 128 : 256, i % 2 ? 1 : 2);
        auto skip = x;
        int channels[] = {384, 512, 384, 256, 128};
        for (int i = 0; i < 5; ++i) {
            int groups = i == 4 ? 1 : 1 << i;
            int out = channels[i] / groups, in = x->ne[2] / groups;
            string p = base + std::to_string(8 + 2 * i);
            auto k = model.matrix(p + ".weight", 3, 3, in + (i ? 256 / groups : 0), out * groups);
            T y = nullptr;
            for (int j = 0; j < groups; ++j) {
                auto part = groups == 1 ? x : slice(x, 2, j * in, in);
                if (i) part = ggml_concat(c, slice(skip, 2, j * 256 / groups, 256 / groups), part, 2);
                auto kernel = ggml_view_2d(c, k, k->ne[2] * 9, out, k->nb[3], j * out * k->nb[3]);
                auto col = ggml_im2col(c, k, part, 1, 1, 1, 1, 1, 1, true, GGML_TYPE_F32);
                auto block = ggml_mul_mat(c, kernel, rows(c, col));
                y = y ? ggml_concat(c, y, block, 0) : block;
            }
            y = activate(ggml_add(c, y, model.tensor(p + ".bias", out * groups)));
            x = planar(c, ggml_reshape_4d(c, y, out * groups, width / 4, height / 4, frames));
        }
        return x;
    }

    void layouts() {
        int n = nx * ny * frames;
        int gx = (nx + 7) / 8, gy = (ny + 7) / 8;
        windows = gx * gy * frames;
        std::vector<int32_t> a(n), b(n), d(64 * windows, n), e(n);
        // A pixel belongs to at most 3 × 3 overlapping 7 × 7 patches at stride 3.
        std::array<std::vector<int32_t>, 9> ids;
        int area = width * height / 16 * frames;
        for (auto &v : ids) v.resize(area, n * 49);
        divisors.resize(area);
        for (int t = 0; t < frames; ++t)
            for (int y = 0; y < ny; ++y)
                for (int x = 0; x < nx; ++x) {
                    int i = (t * ny + y) * nx + x;
                    int quad = (y / (ny / 2)) * 2 + x / (nx / 2);
                    int j = ((quad * frames + t) * (ny / 2) + y % (ny / 2)) * (nx / 2) + x % (nx / 2);
                    a[j] = i;
                    b[i] = j;
                    int pos = (((t * gy + y / 8) * gx + x / 8) * 8 + y % 8) * 8 + x % 8;
                    d[pos] = i;
                    e[i] = pos;
                    for (int k = 0; k < 49; ++k) {
                        int u = x * 3 + k % 7 - 3, v = y * 3 + k / 7 - 3;
                        if (u < 0 || u >= width / 4 || v < 0 || v >= height / 4) continue;
                        int p = (t * height / 4 + v) * width / 4 + u;
                        ids[int(divisors[p]++)][p] = i * 49 + k;
                    }
                }
        temporal = index(std::move(a));
        temporal_inv = index(std::move(b));
        spatial = index(std::move(d));
        spatial_inv = index(std::move(e));
        for (int i = 0; i < 9; ++i) patches[i] = index(std::move(ids[i]));
        counts = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, area);
        ggml_set_input(counts);
    }

    T fold(T x, int channels) {
        auto z = ggml_reshape_3d(c, x, 49, channels, ggml_nrows(x));
        z = ggml_cont(c, ggml_transpose(c, z));
        z = ggml_pad(c, rows(c, z), 0, 1, 0, 0);
        T sum = nullptr;
        for (auto ids : patches) {
            auto v = gather(z, ids);
            sum = sum ? ggml_add(c, sum, v) : v;
        }
        if (channels == 40) sum = ggml_div(c, sum, counts);
        return planar(c, ggml_reshape_4d(c, sum, channels, width / 4, height / 4, frames));
    }

    T depthwise(T x, const string &name, int k, int pad, int stride) {
        int ch = x->ne[0];
        auto kernel = model.matrix(name + ".weight", k, k, 1, ch);
        auto y = ggml_conv_2d_dw_direct(c, kernel, planar(c, x), stride, stride, pad, pad, 1, 1);
        return ggml_add(c, interleaved(c, y), model.tensor(name + ".bias", ch));
    }

    T attention(T q, T k, T v, const string &p, int groups) {
        auto split = [&](T x, const string &key) {
            auto y = linear(c, model, x, p + key + "_embedding", 512);
            y = ggml_reshape_4d(c, y, 128, 4, ggml_nrows(y) / groups, groups);
            return ggml_cont(c, ggml_permute(c, y, 0, 2, 1, 3));
        };
        auto query = split(q, "query"), key = split(k, "key"), value = split(v, "value");
        auto score = ggml_soft_max(c, ggml_scale(c, ggml_mul_mat(c, key, query), 1.f / std::sqrt(128.f)));
        auto y = ggml_mul_mat(c, ggml_cont(c, ggml_transpose(c, value)), score);
        return ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, y, 0, 2, 1, 3)), 512, ggml_nrows(q));
    }

    T norm(T x, const string &p) { return layer_norm(c, model, x, p, 1e-5f); }

    T layer(T x, T flow, int i) {
        bool time = !flow;
        string base = string(time ? "fgt.t" : "fgt.s") + std::to_string(i) + ".";
        string p = base + "attention.";
        T y;
        if (time) {
            auto q = gather(norm(x, base + "norm1"), temporal);
            y = gather(attention(q, q, q, p, 4), temporal_inv);
        } else {
            auto partition = [&](T z) { return gather(ggml_pad(c, z, 0, 1, 0, 0), spatial); };
            auto a = partition(x), f = partition(flow);
            auto gate = ggml_sigmoid(c, linear(c, model, ggml_concat(c, a, f, 0), p + "reweightFlow.0", 256));
            auto q = ggml_concat(c, a, ggml_mul(c, f, gate), 0);
            auto context = [&](T z, const string &key) {
                int ch = z->ne[0], gx = (nx + 7) / 8, gy = (ny + 7) / 8;
                auto grid = ggml_reshape_4d(c, z, ch * 8, 8, gx, gy * frames);
                grid = ggml_cont(c, ggml_permute(c, grid, 0, 2, 1, 3));
                grid = ggml_reshape_4d(c, grid, ch, 8 * gx, 8 * gy, frames);
                auto g = depthwise(grid, p + "global_extract_" + key, 4, 0, 4);
                g = ggml_reshape_4d(c, g, ch, gx * gy * 4, 1, frames);
                g = ggml_repeat_4d(c, g, ch, gx * gy * 4, gx * gy, frames);
                return rows(c, ggml_concat(c, ggml_reshape_4d(c, z, ch, 64, gx * gy, frames), g, 1));
            };
            y = attention(norm(q, p + "q_norm"), norm(context(q, "k"), p + "k_norm"),
                          norm(context(a, "v"), p + "v_norm"), p, windows);
            y = gather(y, spatial_inv);
        }
        x = ggml_add(c, x, linear(c, model, y, p + "output_linear", 512));
        y = linear(c, model, norm(x, base + (time ? "norm2" : "norm")), base + "ffn.conv1", 1960);
        auto map = fold(y, 40);
        auto shape = ggml_new_tensor_4d(c, GGML_TYPE_F32, 7, 7, 40, 1);
        auto col = ggml_im2col(c, shape, map, 3, 3, 3, 3, 1, 1, true, GGML_TYPE_F32);
        return ggml_add(c, x, linear(c, model, ggml_relu(c, rows(c, col)), base + "ffn.conv2.2", 512));
    }

    T fgt() {
        layouts();
        auto encoded = encode(slice(data, 2, 0, 4));
        auto flow = conv(slice(data, 2, 4, 2), "fgt.flow_encoder.1", 64, 1, 5);
        for (int i = 2; i <= 4; ++i) flow = conv(flow, "fgt.flow_encoder." + std::to_string(i), 128, i % 2 ? 1 : 2);
        flow = rows(c, interleaved(c, conv(flow, "fgt.f_patch2vec", 256, 3, 7, 1, true)));
        auto x = rows(c, interleaved(c, conv(encoded, "fgt.patch2vec", 512, 3, 7, 1, true)));
        for (int i = 0; i < 4; ++i) {
            x = layer(x, nullptr, i);
            if (!i) {
                auto grid = ggml_reshape_4d(c, x, 512, nx, ny, frames);
                x = ggml_add(c, x, rows(c, depthwise(grid, "fgt.add_pos_emb.proj", 3, 1, 1)));
            }
            x = layer(x, flow, i);
        }
        x = fold(linear(c, model, x, "fgt.vec2patch.embedding", 6272), 128);
        x = conv(up(ggml_add(c, x, encoded)), "fgt.decoder.layer1.conv", 128);
        x = conv(x, "fgt.decoder.layer2", 64);
        x = conv(up(x), "fgt.decoder.layer3.conv", 64);
        return ggml_tanh(c, conv(x, "fgt.decoder.final", 3, 1, 3, 1, true));
    }

    Model(const Weights &m, int a, int b, int t) : Network(m, a, b, t, 0), nx(a / 12), ny(b / 12), frames(t) {
        data = ggml_new_tensor_4d(c, GGML_TYPE_F32, a, b, t ? 6 : 3, t ? t : 3);
        ggml_set_input(data);
        output = t ? fgt() : lafc();
        ggml_build_forward_expand(graph, output);
    }
    void populate(const Weights &, const imaging_image &) override {
        if (input.size() != size_t(ggml_nelements(data))) throw std::logic_error("wrong inpainting input size");
        ggml_backend_tensor_set(data, input.data(), 0, ggml_nbytes(data));
        for (auto &[t, v] : indices) ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
        if (counts) ggml_backend_tensor_set(counts, divisors.data(), 0, ggml_nbytes(counts));
    }
    void read(imaging_result &r) const override {
        r.flow.resize(ggml_nelements(output));
        ggml_backend_tensor_get(output, r.flow.data(), 0, ggml_nbytes(output));
        for (float x : r.flow)
            if (!std::isfinite(x)) throw std::runtime_error("non-finite inpainting output");
    }
};
}
std::unique_ptr<Graph> build(const Weights &m, int a, int b, int t) {
    if (a < 24 || b < 24 || a > 432 || b > 432 || a % 24 || b % 24 || t < 0 || t > 45000 / (a / 12 * (b / 12)))
        throw std::invalid_argument("invalid FGT dimensions or attention window too large");
    return std::make_unique<Model>(m, a, b, t);
}
}
