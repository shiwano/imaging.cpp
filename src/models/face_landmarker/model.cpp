#include "modules/conv.hpp"
#include <algorithm>
#include <cmath>

namespace face_landmarker {
namespace {
using T = ggml_tensor *;

struct Crop {
    float x, y, side, cosine, sine;

    std::array<float, 2> project(float u, float v) const {
        return {x + side * (cosine * u - sine * v), y + side * (sine * u + cosine * v)};
    }
};

struct Network : Graph {
    std::string prefix;
    int conv = 0, activation = 0;
    T input;

    Network(const Weights &m, const char *name, int edge)
        : Graph(m, edge, edge, 0, 0), prefix(name), input(edge ? ggml_new_tensor_3d(c, GGML_TYPE_F32, edge, edge, 3)
                                                               : ggml_new_tensor_2d(c, GGML_TYPE_F32, 146, 2)) {
        ggml_set_input(input);
    }

    T output(T x) {
        ggml_set_output(x);
        int start = ggml_graph_n_nodes(graph);
        ggml_build_forward_expand(graph, x);
        for (int i = start; i < ggml_graph_n_nodes(graph); ++i) {
            auto node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_MUL_MAT) ggml_prec_set_acc(node, GGML_PREC_F32);
        }
        return x;
    }

    std::string layer() { return prefix + ".conv" + std::to_string(conv++); }

    T linear(T x, int channels) { return imaging::conv1x1(c, model, x, layer(), channels); }

    T prelu(T x) {
        auto slope = model.tensor("mesh.prelu" + std::to_string(activation++), x->ne[0]);
        auto positive = ggml_relu(c, x);
        return ggml_add(c, positive, ggml_mul(c, ggml_sub(c, x, positive), slope));
    }

    T depthwise(T x, int stride = 1) {
        auto name = layer();
        int channels = x->ne[0];
        auto kernel = model.matrix(name + ".weight", 3, 3, 1, channels);
        auto y = imaging::planar(c, x);
        if (stride == 2) y = ggml_pad(c, y, 1, 1, 0, 0);
        int pad = stride == 1;
        y = ggml_conv_2d_dw_direct(c, kernel, y, stride, stride, pad, pad, 1, 1);
        return ggml_add(c, imaging::interleaved(c, y), model.tensor(name + ".bias", channels));
    }

    T skip(T x, bool down, int channels) {
        if (down)
            x = imaging::interleaved(c, ggml_pool_2d(c, imaging::planar(c, x), GGML_OP_POOL_MAX, 2, 2, 2, 2, 0, 0));
        return channels == x->ne[0] ? x : ggml_pad(c, x, channels - x->ne[0], 0, 0, 0);
    }

    void sample(const imaging_image &image, Crop crop, bool detector) {
        int channels = image.format == IMAGING_RGB8 ? 3 : image.format == IMAGING_RGBA8 ? 4 : 1;
        std::vector<float> data(3 * width * height);
        auto pixel = [&](int x, int y, int k) -> int {
            if (detector && (x < 0 || x >= image.width || y < 0 || y >= image.height)) return 0;
            size_t row = std::clamp(y, 0, image.height - 1);
            size_t col = std::clamp(x, 0, image.width - 1);
            return image.data[row * image.stride + col * channels + (channels == 1 ? 0 : k)];
        };
        for (int j = 0; j < height; ++j) {
            for (int i = 0; i < width; ++i) {
                auto [u, v] = crop.project(float(i) / width - .5f, float(j) / height - .5f);
                // MediaPipe's OpenCV warp uses 32 interpolation phases per pixel.
                auto phase = [](float p, int n) {
                    if (!std::isfinite(p)) throw std::runtime_error("invalid face crop");
                    return std::nearbyint(std::clamp(double(p), -1., double(n)) * 32) / 32;
                };
                double px = phase(u, image.width), py = phase(v, image.height);
                int x = std::floor(px), y = std::floor(py);
                int a = (px - x) * 32, b = (py - y) * 32;
                for (int k = 0; k < 3; ++k) {
                    int top = pixel(x, y, k) * (32 - a) + pixel(x + 1, y, k) * a;
                    int bottom = pixel(x, y + 1, k) * (32 - a) + pixel(x + 1, y + 1, k) * a;
                    int value = (top * (32 - b) + bottom * b + 512) / 1024;
                    data[(k * height + j) * width + i] = detector ? value / 127.5f - 1 : value / 255.f;
                }
            }
        }
        ggml_backend_tensor_set(input, data.data(), 0, ggml_nbytes(input));
    }
};

struct Candidate {
    float score;
    std::array<float, 8> box;

    bool overlaps(const Candidate &other) const {
        auto extent = [&](int i) {
            float a = box[i + 2] / 2, b = other.box[i + 2] / 2, d = other.box[i] - box[i];
            return std::max(0.f, std::min(a, d + b) - std::max(-a, d - b));
        };
        float area = extent(0) * extent(1);
        return area > .3f * (box[2] * box[3] + other.box[2] * other.box[3] - area);
    }
};

struct Detector : Network {
    T logits[2], boxes[2];
    Crop frame{};
    float threshold = .5f;
    mutable std::optional<Crop> face;

    Detector(const Weights &m) : Network(m, "detector", 128) {
        auto padded = ggml_pad_ext(c, input, 1, 2, 1, 2, 0, 0, 0, 0);
        auto x = ggml_relu(c, imaging::conv2d(c, model, padded, layer(), 24, {5, 2, 0}, true));
        T features[2]{};
        for (int channels : {24, 28, 32, 36, 42, 48, 56, 64, 72, 80, 88, 96, 96, 96, 96, 96}) {
            bool down = channels == 32 || channels == 48 || (channels == 96 && x->ne[0] == 88);
            auto y = linear(depthwise(x, down ? 2 : 1), channels);
            x = ggml_relu(c, ggml_add(c, y, skip(x, down, channels)));
            if (channels == 88) features[0] = x;
        }
        features[1] = x;
        for (int i = 0; i < 2; ++i) logits[i] = output(linear(features[i], i ? 6 : 2));
        for (int i = 0; i < 2; ++i) boxes[i] = output(linear(features[i], i ? 96 : 32));
    }

    void populate(const Weights &, const imaging_image &image) override {
        frame = {image.width * .5f, image.height * .5f, float(std::max(image.width, image.height)), 1, 0};
        sample(image, frame, true);
    }

    void read(imaging_result &) const override {
        std::vector<Candidate> candidates;
        for (int level = 0; level < 2; ++level) {
            int grid = level ? 8 : 16, anchors = level ? 6 : 2;
            std::vector<float> scores(grid * grid * anchors), raw(16 * scores.size());
            ggml_backend_tensor_get(logits[level], scores.data(), 0, ggml_nbytes(logits[level]));
            ggml_backend_tensor_get(boxes[level], raw.data(), 0, ggml_nbytes(boxes[level]));
            for (size_t i = 0; i < scores.size(); ++i) {
                float s = 1 / (1 + std::exp(-scores[i]));
                if (!(s >= threshold && s > 0)) continue;
                Candidate candidate{s, {}};
                auto &b = candidate.box;
                for (int j = 0; j < 8; ++j) {
                    b[j] = raw[i * 16 + j] / 128;
                    if (j != 2 && j != 3) b[j] += ((j % 2 ? i / anchors / grid : i / anchors % grid) + .5f) / grid;
                }
                if (b[2] > 0 && b[3] > 0) candidates.push_back(candidate);
            }
        }
        if (candidates.empty()) return;
        auto best =
            std::max_element(candidates.begin(), candidates.end(), [](auto &a, auto &b) { return a.score < b.score; });
        float sum = 0;
        std::array<float, 8> b{};
        for (auto &item : candidates) {
            if (!best->overlaps(item)) continue;
            sum += item.score;
            for (int j = 0; j < 8; ++j) b[j] += item.score * item.box[j];
        }
        if (!(sum > 0)) return;
        for (float &v : b) {
            v /= sum;
            if (!std::isfinite(v)) return;
        }
        auto [x, y] = frame.project(b[0] - .5f, b[1] - .5f);
        float angle = std::atan2(b[7] - b[5], b[6] - b[4]);
        face = Crop{x, y, frame.side * 1.5f * std::max(b[2], b[3]), std::cos(angle), std::sin(angle)};
    }
};

struct Mesh : Network {
    Crop crop{};
    float threshold = .5f;
    T presence, points;

    Mesh(const Weights &m) : Network(m, "mesh", 256) {
        auto x = prelu(imaging::conv2d(c, model, ggml_pad(c, input, 1, 1, 0, 0), layer(), 16, {3, 2, 0}, true));
        for (int stage = 0; stage < 7; ++stage) {
            int channels = std::min(128, 16 << stage);
            for (int block = 0; block < (stage ? 5 : 4); ++block) {
                bool down = stage && !block;
                auto y = down ? imaging::conv2d(c, model, imaging::planar(c, x), layer(), channels / 2, {2, 2, 0}, true)
                              : linear(x, channels / 2);
                y = linear(depthwise(prelu(y)), channels);
                x = prelu(ggml_add(c, y, skip(x, down, channels)));
            }
        }
        x = imaging::planar(c, x);
        presence = output(imaging::conv2d(c, model, x, layer(), 1, {2, 1, 0}, true));
        points = output(imaging::conv2d(c, model, x, layer(), 1434, {2, 1, 0}, true));
    }

    void populate(const Weights &, const imaging_image &image) override { sample(image, crop, false); }

    void read(imaging_result &result) const override {
        float logit;
        ggml_backend_tensor_get(presence, &logit, 0, sizeof(float));
        if (!(1 / (1 + std::exp(-logit)) > threshold)) return;
        result.landmarks.resize(1434);
        ggml_backend_tensor_get(points, result.landmarks.data(), 0, ggml_nbytes(points));
        float z_scale = crop.side * std::hypot(crop.cosine / result.width, crop.sine / result.height) / 256;
        for (int i = 0; i < 478; ++i) {
            auto p = result.landmarks.data() + 3 * i;
            auto [x, y] = crop.project(p[0] / 256 - .5f, p[1] / 256 - .5f);
            p[0] = x / result.width;
            p[1] = y / result.height;
            p[2] *= z_scale;
            if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]))
                throw std::runtime_error("invalid face landmarks");
        }
    }
};

struct Blend : Network {
    T scores;
    std::array<float, 292> xy{};

    Blend(const Weights &m) : Network(m, "blend", 0) {
        auto transpose = [&](T x) { return ggml_cont(c, ggml_transpose(c, x)); };
        auto x = linear(transpose(linear(input, 96)), 64);
        x = ggml_concat(c, model.tensor("blend.token", 64), x, 1);
        for (int i = 0; i < 8; ++i) {
            auto y = ggml_mul(c, ggml_norm(c, x, 1.01327896e-6f), model.tensor("blend.norm" + std::to_string(i), 64));
            if (i % 2 == 0) y = transpose(y);
            y = linear(ggml_relu(c, linear(y, i % 2 ? 256 : 384)), i % 2 ? 64 : 97);
            x = ggml_add(c, x, i % 2 ? y : transpose(y));
        }
        scores = output(ggml_sigmoid(c, linear(ggml_view_1d(c, x, 64, 0), 52)));
    }

    void normalize(const imaging_result &result) {
        static constexpr std::array<int, 146> kLandmarksSubsetIdxs = {
            0,   1,   4,   5,   6,   7,   8,   10,  13,  14,  17,  21,  33,  37,  39,  40,  46,  52,  53,  54,  55,
            58,  61,  63,  65,  66,  67,  70,  78,  80,  81,  82,  84,  87,  88,  91,  93,  95,  103, 105, 107, 109,
            127, 132, 133, 136, 144, 145, 146, 148, 149, 150, 152, 153, 154, 155, 157, 158, 159, 160, 161, 162, 163,
            168, 172, 173, 176, 178, 181, 185, 191, 195, 197, 234, 246, 249, 251, 263, 267, 269, 270, 276, 282, 283,
            284, 285, 288, 291, 293, 295, 296, 297, 300, 308, 310, 311, 312, 314, 317, 318, 321, 323, 324, 332, 334,
            336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382, 384, 385, 386, 387, 388, 389,
            390, 397, 398, 400, 402, 405, 409, 415, 454, 466, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477};
        for (int axis = 0; axis < 2; ++axis) {
            float sum = 0;
            auto v = xy.data() + 146 * axis;
            for (int i = 0; i < 146; ++i) {
                v[i] = result.landmarks[3 * kLandmarksSubsetIdxs[i] + axis] * (axis ? result.height : result.width);
                sum += v[i];
            }
            for (int i = 0; i < 146; ++i) v[i] -= sum / 146;
        }
        float radius = 0;
        for (int i = 0; i < 146; ++i) radius += std::hypot(xy[i], xy[i + 146]);
        if (!(radius > 0 && std::isfinite(radius))) throw std::runtime_error("invalid face landmarks");
        for (auto &v : xy) v *= 73 / radius;
    }

    void populate(const Weights &, const imaging_image &) override {
        ggml_backend_tensor_set(input, xy.data(), 0, ggml_nbytes(input));
    }

    void read(imaging_result &result) const override {
        result.blendshapes.resize(52);
        ggml_backend_tensor_get(scores, result.blendshapes.data(), 0, ggml_nbytes(scores));
        for (float v : result.blendshapes)
            if (!std::isfinite(v)) throw std::runtime_error("invalid blendshape");
    }
};
}

void validate(const Weights &m) {
    (void)Detector{m};
    (void)Mesh{m};
    (void)Blend{m};
}

void run(imaging_session &s, const imaging_request &request, imaging_result &result) {
    const Weights &m = s.device_model ? *s.device_model : static_cast<const Weights &>(*s.model);
    auto detector = std::make_unique<Detector>(m);
    detector->threshold = request.score_threshold;
    auto &d = *detector;
    s.install(std::move(detector));
    s.compute(request, request.image, result, 0, 3);
    if (!d.face) return;
    auto mesh = std::make_unique<Mesh>(m);
    mesh->crop = *d.face;
    mesh->threshold = request.score_threshold;
    s.install(std::move(mesh));
    s.compute(request, request.image, result, 1, 3);
    if (result.landmarks.empty()) return;
    auto blend = std::make_unique<Blend>(m);
    blend->normalize(result);
    s.install(std::move(blend));
    s.compute(request, request.image, result, 2, 3);
}
}
