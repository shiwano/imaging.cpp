#include "io/image.hpp"
#include "modules/conv.hpp"
#include <algorithm>
#include <cmath>

namespace anyline {
namespace {
std::vector<float> resize(const imaging_image &image, int width, int height, int stride, int rows);
std::vector<uint8_t> lineart(const std::vector<float> &pixels, int width, int height, int stride, int rows,
                             const imaging_request::LineartParams &params);

struct Anyline : Graph {
    ggml_tensor *rgb, *output;
    std::vector<uint8_t> fine;
    imaging_request::LineartParams params;

    ggml_tensor *smish(ggml_tensor *x) {
        auto y = ggml_scale_bias(c, ggml_sigmoid(c, x), 1, 1);
        return ggml_mul(c, x, ggml_tanh(c, ggml_log(c, y)));
    }

    ggml_tensor *up(ggml_tensor *x, int level) {
        auto name = "up_block_" + std::to_string(level) + ".features.";
        int kernel = level == 3 ? 3 : 1;
        for (int i = 0; i < (level == 3 ? 2 : 1); ++i) {
            int channels = level == 3 && !i ? 16 : 1;
            x = smish(imaging::conv1x1(c, model, x, name + std::to_string(3 * i), channels));
            auto y = imaging::conv2d(c, model, imaging::planar(c, x), name + std::to_string(3 * i + 2), 4 * channels,
                                     {kernel, 1, kernel / 2}, true);
            int cols = x->ne[1], rows = x->ne[2];
            y = imaging::interleaved(c, ggml_reshape_4d(c, y, 2, 2, channels, cols * rows));
            y = ggml_reshape_4d(c, y, 2 * channels, 2, cols, rows);
            y = ggml_cont(c, ggml_permute(c, y, 0, 2, 1, 3));
            x = ggml_reshape_3d(c, y, channels, 2 * cols, 2 * rows);
        }
        return x;
    }

    ggml_tensor *depthwise(ggml_tensor *x, const std::string &name) {
        auto weight = model.matrix(name + ".weight", 3, 3, 1, 24);
        auto y = ggml_conv_2d_dw_direct(c, weight, x, 1, 1, 1, 1, 1, 1);
        return ggml_add(c, imaging::interleaved(c, y), model.tensor(name + ".bias", 24));
    }

    Anyline(const Weights &model, int width, int height) : Graph(model, width, height, 0, 0) {
        int cols = (width + 63) & ~63, rows = (height + 63) & ~63;
        rgb = ggml_new_tensor_3d(c, GGML_TYPE_F32, cols, rows, 3);
        ggml_set_input(rgb);
        auto x = smish(imaging::conv3x3(c, model, rgb, "block_1.conv1", 16, 2));
        auto first = smish(imaging::conv3x3(c, model, imaging::planar(c, x), "block_1.conv2", 16));
        auto side = imaging::conv2d(c, model, imaging::planar(c, first), "side_1.conv", 32, {1, 2, 0}, true);
        x = smish(imaging::conv3x3(c, model, imaging::planar(c, first), "block_2.conv1", 32));
        auto second = imaging::conv3x3(c, model, imaging::planar(c, x), "block_2.conv2", 32);
        auto pooled = ggml_pool_2d(c, imaging::planar(c, second), GGML_OP_POOL_MAX, 3, 3, 2, 2, 1, 1);
        auto down = imaging::interleaved(c, pooled);
        auto skip = imaging::conv1x1(c, model, down, "pre_dense_3.conv", 48);
        x = smish(ggml_add(c, down, side));
        x = smish(imaging::conv2d(c, model, imaging::planar(c, x), "dblock_3.denselayer1.conv1", 48, {3, 1, 2}, true));
        x = imaging::conv2d(c, model, imaging::planar(c, x), "dblock_3.denselayer1.conv2", 48, {3, 1, 0}, true);
        auto third = ggml_scale(c, ggml_add(c, x, skip), .5f);
        auto edges = ggml_concat(c, ggml_concat(c, up(first, 1), up(second, 2), 0), up(third, 3), 0);
        auto grouped = ggml_reshape_3d(c, imaging::planar(c, smish(edges)), cols * rows, 1, 3);
        auto expanded = ggml_repeat_4d(c, grouped, cols * rows, 8, 3, 1);
        auto attention = depthwise(ggml_reshape_3d(c, expanded, cols, rows, 24), "block_cat.DWconv1");
        auto residual = depthwise(imaging::planar(c, smish(attention)), "block_cat.DWconv2");
        auto fused = smish(ggml_sum_rows(c, ggml_add(c, attention, residual)));
        output = ggml_sigmoid(c, ggml_scale(c, ggml_add(c, ggml_sum_rows(c, edges), fused), .25f));
        ggml_set_output(output);
        ggml_build_forward_expand(graph, output);
    }

    void configure(const Weights &, const imaging_request &request) override { params = request.lineart; }

    void populate(const Weights &, const imaging_image &image) override {
        auto pixels = resize(image, width, height, rgb->ne[0], rgb->ne[1]);
        ggml_backend_tensor_set(rgb, pixels.data(), 0, ggml_nbytes(rgb));
        fine = lineart(pixels, width, height, rgb->ne[0], rgb->ne[1], params);
    }

    void read(imaging_result &result) const override {
        std::vector<float> edges(ggml_nelements(output));
        ggml_backend_tensor_get(output, edges.data(), 0, ggml_nbytes(output));
        result.image.resize(width * height);
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x) {
                int i = y * width + x;
                int step = int(edges[y * rgb->ne[0] + x] * 3);
                int base = step == 0 ? 0 : step == 1 ? 127 : 255;
                result.image[i] = base + ((255 - base) * fine[i] + 127) / 255;
            }
    }
};

struct Tap {
    int index;
    float weight;
};

std::vector<std::vector<Tap>> axis(int src, int dst) {
    std::vector<std::vector<Tap>> taps(dst);
    double scale = double(src) / dst;
    for (int i = 0; i < dst; ++i) {
        if (src <= dst) {
            float center = float((i + .5) * scale - .5);
            int start = int(std::floor(center)) - 1;
            for (int j = start; j < start + 4; ++j)
                taps[i].push_back({std::clamp(j, 0, src - 1), imaging::cubic(center - j)});
        } else {
            double a = i * scale, b = (i + 1) * scale;
            for (int j = int(a); j < b && j < src; ++j)
                taps[i].push_back({j, float((std::min(b, j + 1.) - std::max(a, double(j))) / scale)});
        }
    }
    return taps;
}

std::vector<float> resize(const imaging_image &image, int width, int height, int stride, int rows) {
    auto horizontal = axis(image.width, width), vertical = axis(image.height, height);
    auto src = imaging::rgb8(image);
    bool half = image.width == 2 * width && image.height == 2 * height;
    int plane = stride * rows;
    std::vector<float> pixels(3 * plane);
    for (int y = 0; y < height; ++y) {
        for (auto [sy, wy] : vertical[y]) {
            auto row = src.data() + sy * image.width * 3;
            for (int x = 0; x < width; ++x) {
                float sum[3]{};
                for (auto [sx, wx] : horizontal[x])
                    for (int k = 0; k < 3; ++k) sum[k] += row[sx * 3 + k] * wx;
                for (int k = 0; k < 3; ++k) pixels[k * plane + y * stride + x] += sum[k] * wy;
            }
        }
        for (int k = 0; k < 3; ++k) {
            auto row = pixels.data() + k * plane + y * stride;
            // OpenCV's 2x2 INTER_AREA fast path rounds half values up.
            for (int x = 0; x < width; ++x)
                row[x] = half ? std::floor(row[x] + .5f) : std::clamp(std::nearbyint(row[x]), 0.f, 255.f);
            std::fill(row + width, row + stride, row[width - 1]);
        }
    }
    for (int k = 0; k < 3; ++k)
        for (int y = height; y < rows; ++y) {
            auto row = pixels.data() + k * plane + y * stride;
            std::copy_n(row - stride, stride, row);
        }
    return pixels;
}

int reflect(int i, int n) {
    return i < 0 ? -i : i >= n ? 2 * n - 2 - i : i;
}

std::vector<uint8_t> lineart(const std::vector<float> &pixels, int width, int height, int stride, int rows,
                             const imaging_request::LineartParams &params) {
    float kernel[17], sum = 0;
    for (int i = -8; i <= 8; ++i) sum += kernel[i + 8] = std::exp(-i * i / 8.f);
    for (auto &v : kernel) v /= sum;
    int plane = stride * rows;
    std::vector<float> tmp(plane), blurred(stride), intensity(plane, 255);
    for (int k = 0; k < 3; ++k) {
        auto src = pixels.data() + k * plane;
        for (int y = 0; y < rows; ++y) {
            int offset = y * stride;
            std::fill_n(tmp.data() + offset, stride, 0.f);
            for (int j = -8; j <= 8; ++j) {
                int start = std::max(0, -j), end = std::min(stride, stride - j);
                for (int x = 0; x < start; ++x) tmp[offset + x] += kernel[j + 8] * src[offset + reflect(x + j, stride)];
                for (int x = start; x < end; ++x) tmp[offset + x] += kernel[j + 8] * src[offset + x + j];
                for (int x = end; x < stride; ++x)
                    tmp[offset + x] += kernel[j + 8] * src[offset + reflect(x + j, stride)];
            }
        }
        for (int y = 0; y < rows; ++y) {
            std::fill(blurred.begin(), blurred.end(), 0);
            for (int j = -8; j <= 8; ++j) {
                auto row = tmp.data() + reflect(y + j, rows) * stride;
                for (int x = 0; x < stride; ++x) blurred[x] += row[x] * kernel[j + 8];
            }
            for (int x = 0; x < stride; ++x) {
                int i = y * stride + x;
                intensity[i] = std::min(intensity[i], blurred[x] - src[i]);
            }
        }
    }
    tmp.clear();
    for (float v : intensity)
        if (v > 3) tmp.push_back(v);
    float divisor = 16;
    if (!tmp.empty()) {
        auto mid = tmp.begin() + tmp.size() / 2;
        std::nth_element(tmp.begin(), mid, tmp.end());
        float median = tmp.size() % 2 ? *mid : (*mid + *std::max_element(tmp.begin(), mid)) / 2;
        divisor = std::max(divisor, median);
    }
    std::vector<uint8_t> fine(width * height);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
            auto value = uint8_t(std::clamp(intensity[y * stride + x] / divisor * 127, 0.f, 255.f));
            if (value >= params.lower_bound && value <= params.upper_bound) fine[y * width + x] = value;
        }

    if (params.min_size <= 1) return fine;
    std::vector<uint8_t> visited(fine.size());
    std::vector<int> component;
    auto visit = [&](int i) {
        if (fine[i] && !visited[i]) {
            visited[i] = 1;
            component.push_back(i);
        }
    };
    for (int i = 0; i < width * height; ++i) {
        if (!fine[i] || visited[i]) continue;
        component.clear();
        visit(i);
        for (size_t j = 0; j < component.size(); ++j) {
            int p = component[j];
            if (p % width) visit(p - 1);
            if (p % width != width - 1) visit(p + 1);
            if (p >= width) visit(p - width);
            if (p < width * (height - 1)) visit(p + width);
        }
        if (component.size() < size_t(params.min_size))
            for (int p : component) fine[p] = 0;
    }
    return fine;
}
}

std::unique_ptr<Graph> build(const Weights &model, int width, int height) {
    return std::make_unique<Anyline>(model, width, height);
}
}
