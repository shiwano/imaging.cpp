#include "io/image.hpp"
#include "modules/conv.hpp"
#include <algorithm>
#include <cmath>

namespace rife {
namespace {
using T = ggml_tensor *;

struct IFNet : Graph {
    int pw, ph;
    T first, second, grid, output;

    T slice(T x, int start, int count) {
        return ggml_view_3d(c, x, pw, ph, count, x->nb[1], x->nb[2], start * x->nb[2]);
    }

    T join(T a, T b) { return ggml_concat(c, a, b, 2); }

    T resize(T x, int cols, int rows) {
        if (x->ne[0] == cols && x->ne[1] == rows) return x;
        return ggml_interpolate(c, x, cols, rows, x->ne[2], 1, GGML_SCALE_MODE_BILINEAR);
    }

    T conv(T x, const std::string &name, int channels, int stride = 1) {
        auto y = imaging::conv3x3(c, model, x, name, channels, stride);
        return imaging::planar(c, ggml_leaky_relu(c, y, .2f, false));
    }

    T up(T x, const std::string &name, int channels) {
        return imaging::pixel_shuffle_2x(c, imaging::conv3x3(c, model, x, name, channels * 4));
    }

    T encode(T x) {
        auto y = conv(x, "encode.cnn0", 16, 2);
        y = conv(y, "encode.cnn1", 16);
        y = conv(y, "encode.cnn2", 16);
        return join(x, imaging::planar(c, up(y, "encode.cnn3", 4)));
    }

    T block(T x, T flow, int stage, int channels) {
        int scale = 16 >> stage;
        auto prefix = "block" + std::to_string(stage) + ".";
        x = resize(x, pw / scale, ph / scale);
        if (flow) x = join(x, ggml_scale(c, resize(flow, pw / scale, ph / scale), 1.f / scale));
        x = conv(x, prefix + "conv0.0.0", channels / 2, 2);
        x = conv(x, prefix + "conv0.1.0", channels, 2);
        for (int i = 0; i < 8; ++i) {
            auto name = prefix + "convblock." + std::to_string(i);
            auto y = imaging::conv3x3(c, model, x, name + ".conv", channels);
            y = ggml_mul(c, y, model.tensor(name + ".beta", channels));
            y = ggml_add(c, y, ggml_permute(c, x, 1, 2, 0, 3));
            x = imaging::planar(c, ggml_leaky_relu(c, y, .2f, false));
        }
        auto y = imaging::pixel_shuffle_2x(c, up(x, prefix + "lastconv.0", 52));
        return resize(imaging::planar(c, y), pw, ph);
    }

    T warp(T pixels, T flow) {
        int n = pw * ph;
        auto xy = ggml_add(c, grid, flow);
        auto x = ggml_clamp(c, ggml_view_1d(c, xy, n, 0), 0, pw - 1);
        auto y = ggml_clamp(c, ggml_view_1d(c, xy, n, xy->nb[2]), 0, ph - 1);
        auto left = ggml_floor(c, x), top = ggml_floor(c, y);
        auto right = ggml_clamp(c, ggml_scale_bias(c, left, 1, 1), 0, pw - 1);
        auto bottom = ggml_clamp(c, ggml_scale_bias(c, top, 1, 1), 0, ph - 1);
        auto dx = ggml_sub(c, x, left), dy = ggml_sub(c, y, top);
        auto data = imaging::rows(c, imaging::interleaved(c, pixels));
        T sum = nullptr;
        for (int i = 0; i < 4; ++i) {
            auto index = ggml_add(c, ggml_scale(c, i / 2 ? bottom : top, pw), i % 2 ? right : left);
            auto sample = ggml_get_rows(c, data, ggml_cast(c, index, GGML_TYPE_I32));
            auto wx = i % 2 ? dx : ggml_scale_bias(c, dx, -1, 1);
            auto wy = i / 2 ? dy : ggml_scale_bias(c, dy, -1, 1);
            auto part = ggml_mul(c, sample, ggml_reshape_2d(c, ggml_mul(c, wx, wy), 1, n));
            sum = sum ? ggml_add(c, sum, part) : part;
        }
        return imaging::planar(c, ggml_reshape_3d(c, sum, pixels->ne[2], pw, ph));
    }

    IFNet(const Weights &model, int width, int height)
        : Graph(model, width, height, 0, 0), pw((width + 127) & ~127), ph((height + 127) & ~127) {
        first = ggml_new_tensor_3d(c, GGML_TYPE_F32, width, height, 3);
        second = ggml_dup_tensor(c, first);
        grid = ggml_new_tensor_3d(c, GGML_TYPE_F32, pw, ph, 2);
        for (auto t : {first, second, grid}) ggml_set_input(t);
        auto a = encode(ggml_pad(c, first, pw - width, ph - height, 0, 0));
        auto b = encode(ggml_pad(c, second, pw - width, ph - height, 0, 0));
        auto time = ggml_scale_bias(c, slice(grid, 0, 1), 0, .5f);
        T flow = nullptr, prediction = nullptr, u = a, v = b;
        const int channels[] = {192, 128, 96, 64, 32};
        for (int i = 0; i < 5; ++i) {
            auto rgb = join(slice(u, 0, 3), slice(v, 0, 3));
            auto features = join(slice(u, 3, 4), slice(v, 3, 4));
            auto input = join(join(rgb, features), time);
            if (prediction) input = join(input, slice(prediction, 4, 9));
            prediction = block(input, flow, i, channels[i]);
            auto delta = ggml_scale(c, slice(prediction, 0, 4), 16 >> i);
            flow = flow ? ggml_add(c, flow, delta) : delta;
            u = warp(i == 4 ? slice(a, 0, 3) : a, slice(flow, 0, 2));
            v = warp(i == 4 ? slice(b, 0, 3) : b, slice(flow, 2, 2));
        }
        auto mask = ggml_sigmoid(c, slice(prediction, 4, 1));
        auto rgb = ggml_add(c, ggml_mul(c, u, mask), ggml_mul(c, v, ggml_scale_bias(c, mask, -1, 1)));
        output = imaging::interleaved(c, rgb);
        ggml_set_output(output);
        ggml_build_forward_expand(graph, output);
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_MUL_MAT) ggml_prec_set_acc(node, GGML_PREC_F32);
        }
    }

    void configure(const Weights &, const imaging_request &request) override {
        auto &f = request.chunks.back();
        auto offset = (f.count - 1) * f.frame_stride;
        auto pixels =
            imaging::planar_rgb({f.data + offset, f.size - offset, f.row_stride, width, height, IMAGING_RGB8});
        ggml_backend_tensor_set(second, pixels.data(), 0, ggml_nbytes(second));
    }

    void populate(const Weights &, const imaging_image &image) override {
        auto pixels = imaging::planar_rgb(image);
        ggml_backend_tensor_set(first, pixels.data(), 0, ggml_nbytes(first));
        std::vector<float> coords(ggml_nelements(grid));
        for (int i = 0; i < pw * ph; ++i) {
            coords[i] = i % pw;
            coords[i + pw * ph] = i / pw;
        }
        ggml_backend_tensor_set(grid, coords.data(), 0, ggml_nbytes(grid));
    }

    void read(imaging_result &result) const override {
        std::vector<float> values(ggml_nelements(output));
        ggml_backend_tensor_get(output, values.data(), 0, ggml_nbytes(output));
        result.image.resize(size_t(width) * height * 3);
        for (int y = 0; y < height; ++y) {
            auto row = values.data() + y * output->ne[1] * 3;
            for (int i = 0; i < width * 3; ++i)
                result.image[y * width * 3 + i] = uint8_t(std::nearbyint(std::clamp(row[i], 0.f, 1.f) * 255));
        }
    }
};
}

std::unique_ptr<Graph> build(const Weights &model, int width, int height) {
    return std::make_unique<IFNet>(model, width, height);
}
}
