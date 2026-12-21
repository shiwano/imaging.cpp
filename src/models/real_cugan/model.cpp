#include "modules/conv.hpp"
#include <algorithm>
#include <cmath>

namespace real_cugan {
namespace {
using Means = std::array<std::vector<float>, 4>;

int reflect(int x, int length) {
    if (length == 1) return 0;
    int period = 2 * (length - 1);
    x = std::abs(x) % period;
    return std::min(x, period - x);
}

struct UpCunet : Graph {
    int scale, pad, left = 0, top = 0;
    ggml_tensor *rgb, *output, *mask = nullptr;
    ggml_tensor *means[4]{};
    Means averages;
    std::vector<float> pixels;
    mutable std::vector<double> sums;
    size_t count = 0;

    ggml_tensor *crop(ggml_tensor *x, int n) {
        return ggml_cont(c, ggml_view_3d(c, x, x->ne[0] - 2 * n, x->ne[1] - 2 * n, x->ne[2],
                                         x->nb[1], x->nb[2], n * (x->nb[0] + x->nb[1])));
    }

    ggml_tensor *conv(ggml_tensor *x, const std::string &name, int out, int stride = 1) {
        auto y = imaging::conv2d(c, model, x, name, out, {stride == 2 ? 2 : 3, stride, 0}, true);
        return imaging::planar(c, ggml_leaky_relu(c, y, .1f, false));
    }

    ggml_tensor *up(ggml_tensor *x, const std::string &name) {
        auto y = imaging::conv1x1(c, model, imaging::interleaved(c, x), name, 4 * x->ne[2]);
        return imaging::planar(c, imaging::pixel_shuffle_2x(c, ggml_leaky_relu(c, y, .1f, false)));
    }

    ggml_tensor *block(ggml_tensor *x, const std::string &name, int mid, int out, int index = -1) {
        x = conv(conv(x, name + ".conv.0", mid), name + ".conv.2", out);
        if (index < 0) return x;
        ggml_tensor *avg;
        if (w < 0 || index == w) {
            auto features = ggml_reshape_2d(c, x, x->ne[0] * x->ne[1], out);
            if (index == w) {
                mask = ggml_new_tensor_2d(c, GGML_TYPE_F32, x->ne[0], x->ne[1]);
                ggml_set_input(mask);
                output = ggml_sum_rows(c, ggml_mul(c, features, ggml_reshape_1d(c, mask, features->ne[0])));
                return nullptr;
            }
            avg = ggml_reshape_1d(c, ggml_mean(c, features), out);
        } else {
            avg = means[index] = ggml_new_tensor_1d(c, GGML_TYPE_F32, out);
            ggml_set_input(avg);
        }
        auto y = imaging::conv1x1(c, model, avg, name + ".seblock.conv1", out / 8);
        y = imaging::conv1x1(c, model, ggml_relu(c, y), name + ".seblock.conv2", out);
        return ggml_mul(c, x, ggml_reshape_3d(c, ggml_sigmoid(c, y), 1, 1, out));
    }

    void network() {
        int channels = scale == 2 ? 3 : 64;
        auto a = block(rgb, "unet1.conv1", 32, 64);
        auto b = block(conv(a, "unet1.conv1_down", 64, 2), "unet1.conv2", 128, 64, 0);
        if (!b) return;
        auto x = conv(ggml_add(c, crop(a, 4), up(b, "unet1.conv2_up")), "unet1.conv3", 64);
        x = imaging::conv2d(c, model, x, "unet1.conv_bottom", 4 * channels, {2, 1, 1}, true);
        auto base = crop(imaging::planar(c, imaging::pixel_shuffle_2x(c, x)), 3);

        a = block(base, "unet2.conv1", 32, 64);
        b = block(conv(a, "unet2.conv1_down", 64, 2), "unet2.conv2", 64, 128, 1);
        if (!b) return;
        x = block(conv(b, "unet2.conv2_down", 128, 2), "unet2.conv3", 256, 128, 2);
        if (!x) return;
        x = block(ggml_add(c, crop(b, 4), up(x, "unet2.conv3_up")), "unet2.conv4", 64, 64, 3);
        if (!x) return;
        x = conv(ggml_add(c, crop(a, 16), up(x, "unet2.conv4_up")), "unet2.conv5", 64);
        x = imaging::conv2d(c, model, x, "unet2.conv_bottom", channels, {3, 1, 0}, true);
        x = ggml_add(c, crop(base, 20), imaging::planar(c, x));
        if (scale == 4) {
            x = imaging::conv2d(c, model, x, "conv_final", 12, {3, 1, 0}, true);
            x = crop(imaging::planar(c, x), 1);
            x = imaging::planar(c, imaging::pixel_shuffle_2x(c, imaging::interleaved(c, x)));
        }
        output = x;
    }

    UpCunet(const Weights &model, int width, int height, int scale, int pass)
        : Graph(model, width, height, pass, 0), scale(scale), pad(scale == 2 ? 18 : 19) {
        rgb = ggml_new_tensor_3d(c, GGML_TYPE_F32, width + 2 * pad, height + 2 * pad, 3);
        ggml_set_input(rgb);
        network();
        ggml_set_output(output);
        ggml_build_forward_expand(graph, output);
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_MUL_MAT) ggml_prec_set_acc(node, GGML_PREC_F32);
        }
    }

    void populate(const Weights &, const imaging_image &image) override {
        int channels = image.format == IMAGING_RGB8 ? 3 : image.format == IMAGING_RGBA8 ? 4 : 1;
        int cols = rgb->ne[0], rows = rgb->ne[1];
        pixels.resize(ggml_nelements(rgb));
        for (int y = 0; y < rows; ++y) {
            auto row = image.data + reflect(top + y - pad, image.height) * image.stride;
            for (int x = 0; x < cols; ++x) {
                auto p = row + reflect(left + x - pad, image.width) * channels;
                for (int k = 0; k < 3; ++k)
                    pixels[(k * rows + y) * cols + x] = p[channels == 1 ? 0 : k] / 255.f;
            }
        }
        ggml_backend_tensor_set(rgb, pixels.data(), 0, ggml_nbytes(rgb));
        for (int i = 0; i < w; ++i)
            ggml_backend_tensor_set(means[i], averages[i].data(), 0, ggml_nbytes(means[i]));
        if (!mask) return;

        // Count each SE feature once, including the outer halo of the full image.
        int divisor = w == 0 || w == 2 ? 2 : 1;
        auto range = [&](int start, int size, int length, int features) {
            int margin = (features - size / divisor) / 2;
            int end = start + size >= length ? features - (start + size - ((length + 1) & ~1)) / divisor
                                            : margin + size / divisor;
            return std::pair<int, int>{start ? margin : 0, end};
        };
        auto [x0, x1] = range(left, width, image.width, mask->ne[0]);
        auto [y0, y1] = range(top, height, image.height, mask->ne[1]);
        std::vector<float> weights(ggml_nelements(mask));
        for (int y = y0; y < y1; ++y)
            std::fill_n(weights.data() + y * mask->ne[0] + x0, x1 - x0, 1.f);
        count += (x1 - x0) * (y1 - y0);
        ggml_backend_tensor_set(mask, weights.data(), 0, ggml_nbytes(mask));
    }

    void read(imaging_result &result) const override {
        std::vector<float> values(ggml_nelements(output));
        ggml_backend_tensor_get(output, values.data(), 0, ggml_nbytes(output));
        if (mask) {
            for (size_t i = 0; i < values.size(); ++i) sums[i] += values[i];
            return;
        }
        int cols = rgb->ne[0], rows = rgb->ne[1];
        for (int y = 0; y < std::min(height * scale, result.height - top * scale); ++y) {
            for (int x = 0; x < std::min(width * scale, result.width - left * scale); ++x) {
                size_t dst = size_t(top * scale + y) * result.width + left * scale + x;
                for (int k = 0; k < 3; ++k) {
                    float v = values[(k * height * scale + y) * width * scale + x];
                    if (scale == 4) v += pixels[(k * rows + pad + y / 4) * cols + pad + x / 4];
                    result.image[3 * dst + k] = uint8_t(std::nearbyint(std::clamp(v, 0.f, 1.f) * 255));
                }
            }
        }
    }
};
}

std::unique_ptr<Graph> build(const Weights &model, int width, int height, int scale, int pass) {
    return std::make_unique<UpCunet>(model, width, height, scale, pass);
}

void upscale(imaging_session &session, const imaging_request &request, imaging_result &result) {
    auto &image = request.image;
    int scale = session.model->sr.scale;
    result.width = image.width * scale;
    result.height = image.height * scale;
    if (size_t(result.width) > result.image.max_size() / 3 / result.height) throw std::bad_alloc();
    result.image.resize(size_t(result.width) * result.height * 3);
    auto tile_size = [](int n) {
        int tiles = (n + 255) / 256;
        return 2 * ((n + 2 * tiles - 1) / (2 * tiles));
    };
    int width = tile_size(image.width), height = tile_size(image.height);
    int tiles = ((image.width + width - 1) / width) * ((image.height + height - 1) / height);
    Means averages;
    size_t step = 0, total = tiles == 1 ? 1 : tiles * 5;
    // Each SE block needs the preceding global means. Recompute prefixes to bound workspace.
    for (int pass = tiles == 1 ? -1 : 0; pass <= 4; ++pass) {
        session.prepare(width, height, pass, 0);
        auto &plan = static_cast<UpCunet &>(*session.plan);
        plan.averages = averages;
        plan.count = 0;
        if (plan.mask) plan.sums.assign(ggml_nelements(plan.output), 0);
        for (int y = 0; y < image.height; y += height) {
            for (int x = 0; x < image.width; x += width) {
                plan.left = x;
                plan.top = y;
                session.compute(request, image, result, step, total);
                if (++step < total) request.report(float(step) / total);
            }
        }
        if (!plan.mask) break;
        for (double v : plan.sums) averages[pass].push_back(float(v / plan.count));
    }
}
}
