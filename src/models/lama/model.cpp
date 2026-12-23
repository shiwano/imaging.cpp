#include "core/internal.hpp"
#include "io/image.hpp"
#include "modules/conv.hpp"
#include "modules/layout.hpp"
#include "modules/linear.hpp"
#include <algorithm>
#include <cmath>

namespace lama {
namespace {
using T = ggml_tensor *;
using std::string;

struct LaMa : Graph {
    int rw, rh, pw, ph;
    T input, output, forward_x, forward_y, inverse_y, inverse_x;
    std::map<std::array<int, 3>, T> indices;
    std::vector<uint8_t> source, mask;

    T parameter(int in, int out) {
        auto t = ggml_new_tensor_2d(c, GGML_TYPE_F32, in, out);
        ggml_set_input(t);
        return t;
    }

    T reflect(T x, int pad) {
        int d = x->ne[0], a = x->ne[1], b = x->ne[2];
        auto &order = indices[{a, b, pad}];
        if (!order) {
            order = ggml_new_tensor_1d(c, GGML_TYPE_I32, (a + 2 * pad) * (b + 2 * pad));
            ggml_set_input(order);
        }
        auto pixels = ggml_get_rows(c, ggml_reshape_2d(c, x, d, a * b), order);
        return imaging::planar(c, ggml_reshape_3d(c, pixels, d, a + 2 * pad, b + 2 * pad));
    }

    T conv(T x, const string &name, int out, int k = 3, int stride = 1) {
        return imaging::conv2d(c, model, x, name, out, {k, stride, 0}, false);
    }

    T activate(T x, const string &name) {
        x = ggml_mul(c, x, model.tensor(name + ".scale", x->ne[0]));
        return ggml_relu(c, ggml_add(c, x, model.tensor(name + ".shift", x->ne[0])));
    }

    T project(T x, const string &name, int out) { return imaging::linear(c, model, x, name, out, false); }

    T spectral(T x, const string &name) {
        int a = pw / 8, b = ph / 8, f = a / 2 + 1;
        auto reduced = activate(project(x, name + ".reduce", 192), name + ".reduce");
        auto y = ggml_mul_mat(c, forward_x, imaging::planar(c, reduced));
        y = ggml_reshape_4d(c, y, 2, f, b, 192);
        y = ggml_cont_2d(c, ggml_permute(c, y, 0, 2, 1, 3), 2 * b, f * 192);
        y = ggml_reshape_4d(c, ggml_mul_mat(c, forward_y, y), 2, b, f, 192);
        y = ggml_cont_3d(c, ggml_permute(c, y, 0, 3, 2, 1), 384, f, b);
        y = activate(project(y, name + ".fourier", 384), name + ".fourier");
        y = ggml_reshape_4d(c, y, 2, 192, f, b);
        y = ggml_cont_2d(c, ggml_permute(c, y, 0, 3, 2, 1), 2 * b, f * 192);
        y = ggml_reshape_4d(c, ggml_mul_mat(c, inverse_y, y), 2, b, f, 192);
        y = ggml_cont_3d(c, ggml_permute(c, y, 0, 2, 1, 3), 2 * f, b, 192);
        y = ggml_mul_mat(c, inverse_x, y);
        y = imaging::interleaved(c, y);
        return project(ggml_add(c, y, reduced), name + ".expand", 384);
    }

    T upsample(T x, const string &name, int d) {
        int a = x->ne[1], b = x->ne[2];
        auto y = conv(ggml_pad(c, imaging::planar(c, x), 1, 1, 0, 0), name, 4 * d, 2);
        y = ggml_reshape_4d(c, y, 2 * d, 2, a, b);
        y = ggml_cont_3d(c, ggml_permute(c, y, 0, 2, 1, 3), d, 2 * a, 2 * b);
        return activate(ggml_add(c, y, model.tensor(name + ".bias", d)), name);
    }

    LaMa(const Weights &model, int width, int height) : Graph(model, width, height, 0, 0) {
        double scale = std::min(1., 512. / std::max(width, height));
        rw = std::max(1, int(width * scale + .5));
        rh = std::max(1, int(height * scale + .5));
        pw = std::max(16, (rw + 7) / 8 * 8);
        ph = std::max(16, (rh + 7) / 8 * 8);
        int a = pw / 8, b = ph / 8;
        forward_x = parameter(a, 2 * (a / 2 + 1));
        inverse_x = parameter(2 * (a / 2 + 1), a);
        forward_y = parameter(2 * b, 2 * b);
        inverse_y = parameter(2 * b, 2 * b);
        input = ggml_new_tensor_3d(c, GGML_TYPE_F32, 4, pw, ph);
        ggml_set_input(input);
        auto x = activate(conv(reflect(input, 3), "encoder.1", 64, 7), "encoder.1");
        x = activate(conv(reflect(x, 1), "encoder.2", 128, 3, 2), "encoder.2");
        x = activate(conv(reflect(x, 1), "encoder.3", 256, 3, 2), "encoder.3");
        x = reflect(x, 1);
        auto l = activate(conv(x, "encoder.4", 128, 3, 2), "encoder.4");
        auto g = activate(conv(x, "global", 384, 3, 2), "global");
        for (int i = 0; i < 18; ++i) {
            auto local = l, global = g;
            for (int j = 1; j <= 2; ++j) {
                string p = "blocks." + std::to_string(i) + "." + std::to_string(j);
                auto left = reflect(l, 1), right = reflect(g, 1);
                auto ll = conv(left, p + ".l2l", 128), gl = conv(right, p + ".g2l", 128);
                auto lg = conv(left, p + ".l2g", 384), gg = spectral(g, p);
                l = activate(ggml_add(c, ll, gl), p + ".local");
                g = activate(ggml_add(c, lg, gg), p + ".global");
            }
            l = ggml_add(c, l, local);
            g = ggml_add(c, g, global);
        }
        x = upsample(ggml_concat(c, l, g, 0), "decoder.0", 256);
        x = upsample(x, "decoder.1", 128);
        x = reflect(upsample(x, "decoder.2", 64), 3);
        T rows = nullptr;
        for (int y = 0; y < ph; y += 32) {
            int n = std::min(32, ph - y);
            auto part = ggml_view_3d(c, x, pw + 6, n + 6, 64, x->nb[1], x->nb[2], y * x->nb[1]);
            auto rgb = conv(ggml_cont(c, part), "rgb", 3, 7);
            rows = rows ? ggml_concat(c, rows, rgb, 2) : rgb;
        }
        output = ggml_sigmoid(c, ggml_add(c, rows, model.tensor("rgb.bias", 3)));
        ggml_set_output(output);
        ggml_build_forward_expand(graph, output);
    }

    void transforms() {
        int a = pw / 8, b = ph / 8, f = a / 2 + 1;
        constexpr double tau = 6.283185307179586;
        std::vector<float> fx(2 * f * a), ix(fx.size()), fy(4 * b * b), iy(fy.size());
        for (int k = 0; k < f; ++k)
            for (int i = 0; i < a; ++i) {
                double angle = tau * i * k / a;
                float re = std::cos(angle) / std::sqrt(a), im = -std::sin(angle) / std::sqrt(a);
                int factor = k == 0 || 2 * k == a ? 1 : 2;
                fx[2 * k * a + i] = re;
                fx[(2 * k + 1) * a + i] = im;
                ix[2 * (i * f + k)] = factor * re;
                ix[2 * (i * f + k) + 1] = factor * im;
            }
        for (int k = 0; k < b; ++k)
            for (int i = 0; i < b; ++i) {
                double angle = tau * i * k / b;
                float re = std::cos(angle) / std::sqrt(b), im = -std::sin(angle) / std::sqrt(b);
                int p = 4 * k * b + 2 * i;
                fy[p] = iy[p] = fy[p + 2 * b + 1] = iy[p + 2 * b + 1] = re;
                fy[p + 1] = iy[p + 2 * b] = -im;
                fy[p + 2 * b] = iy[p + 1] = im;
            }
        ggml_backend_tensor_set(forward_x, fx.data(), 0, ggml_nbytes(forward_x));
        ggml_backend_tensor_set(inverse_x, ix.data(), 0, ggml_nbytes(inverse_x));
        ggml_backend_tensor_set(forward_y, fy.data(), 0, ggml_nbytes(forward_y));
        ggml_backend_tensor_set(inverse_y, iy.data(), 0, ggml_nbytes(inverse_y));
    }

    void configure(const Weights &, const imaging_request &request) override {
        transforms();
        for (auto &[key, order] : indices) {
            auto [a, b, pad] = key;
            auto mirror = [](int x, int n) { return std::min(std::abs(x), 2 * n - 2 - x); };
            std::vector<int32_t> pixels;
            for (int j = -pad; j < b + pad; ++j)
                for (int i = -pad; i < a + pad; ++i) pixels.push_back(mirror(j, b) * a + mirror(i, a));
            ggml_backend_tensor_set(order, pixels.data(), 0, ggml_nbytes(order));
        }
        auto &m = request.mask;
        mask.resize(size_t(width) * height);
        for (int y = 0; y < height; ++y) std::copy_n(m.data + y * m.stride, width, mask.data() + size_t(y) * width);
    }

    void populate(const Weights &, const imaging_image &image) override {
        source = imaging::rgb8(image);
        auto rgb = imaging::resize_rgb(source, width, height, rw, rh, false);
        std::vector<uint8_t> holes(rw * rh);
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x)
                if (mask[size_t(y) * width + x]) holes[(int64_t(y) * rh / height) * rw + int64_t(x) * rw / width] = 1;
        auto symmetric = [](int i, int n) {
            i %= 2 * n;
            return std::min(i, 2 * n - 1 - i);
        };
        std::vector<float> data(4 * pw * ph);
        for (int y = 0; y < ph; ++y)
            for (int x = 0; x < pw; ++x) {
                int i = symmetric(y, rh) * rw + symmetric(x, rw), p = 4 * (y * pw + x);
                if (holes[i])
                    data[p + 3] = 1;
                else
                    for (int k = 0; k < 3; ++k) data[p + k] = rgb[3 * i + k] / 255.f;
            }
        ggml_backend_tensor_set(input, data.data(), 0, ggml_nbytes(input));
    }

    void read(imaging_result &r) const override {
        std::vector<float> values(3 * pw * ph);
        ggml_backend_tensor_get(output, values.data(), 0, ggml_nbytes(output));
        std::vector<uint8_t> rgb(3 * rw * rh);
        for (int y = 0; y < rh; ++y)
            for (int x = 0; x < 3 * rw; ++x) {
                float v = values[y * 3 * pw + x];
                if (!std::isfinite(v)) throw std::runtime_error("non-finite LaMa output");
                rgb[y * 3 * rw + x] = uint8_t(std::clamp(v, 0.f, 1.f) * 255 + .5f);
            }
        r.image = imaging::resize_rgb(rgb, rw, rh, width, height, false);
        for (size_t i = 0; i < mask.size(); ++i)
            if (!mask[i]) std::copy_n(source.data() + 3 * i, 3, r.image.data() + 3 * i);
    }
};
}

void run(imaging_session &session, const imaging_request &request, imaging_result &result) {
    const auto &mask = request.mask;
    if (!mask.data) throw std::invalid_argument("LaMa requires a mask");
    int left = 0, top = 0, right = mask.width, bottom = mask.height;
    if (int pad = request.crop_padding) {
        left = mask.width;
        top = mask.height;
        right = bottom = 0;
        for (int y = 0; y < mask.height; ++y) {
            request.check_cancelled();
            auto row = mask.data + y * mask.stride;
            for (int x = 0; x < mask.width; ++x) {
                if (!row[x]) continue;
                left = std::min(left, x);
                top = std::min(top, y);
                right = std::max(right, x + 1);
                bottom = y + 1;
            }
        }
        if (!right) {
            result.image = imaging::rgb8(request.image);
            return;
        }
        left = std::max(0, left - pad);
        top = std::max(0, top - pad);
        right = std::min(mask.width, right + pad);
        bottom = std::min(mask.height, bottom + pad);
    }

    int width = right - left, height = bottom - top;
    session.prepare(width, height, 0, 0);
    if (width == mask.width && height == mask.height) {
        session.plan->configure(*session.model, request);
        return session.compute(request, request.image, result);
    }

    result.image = imaging::rgb8(request.image);
    size_t stride = size_t(result.width) * 3;
    size_t offset = top * stride + 3 * left;
    size_t mask_offset = top * mask.stride + left;
    imaging_request crop;
    crop.mask = {mask.data + mask_offset, mask.size - mask_offset, mask.stride, width, height, IMAGING_GRAY8};
    crop.image = {result.image.data() + offset, result.image.size() - offset, stride, width, height, IMAGING_RGB8};
    session.plan->configure(*session.model, crop);
    imaging_result filled{};
    session.compute(request, crop.image, filled);
    for (int y = 0; y < height; ++y)
        std::copy_n(filled.image.data() + 3 * y * width, 3 * width, result.image.data() + offset + y * stride);
}

std::unique_ptr<Graph> build(const Weights &model, int width, int height) {
    return std::make_unique<LaMa>(model, width, height);
}
}
