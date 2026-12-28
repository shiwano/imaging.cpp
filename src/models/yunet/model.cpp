#include "io/image.hpp"
#include "modules/conv.hpp"
#include <algorithm>
#include <cmath>

namespace yunet {
namespace {
struct Face {
    imaging_face data;
    int x, y, w, h;

    bool overlaps(const Face &b) const {
        int dx = std::max(0, std::min(x + w, b.x + b.w) - std::max(x, b.x));
        int dy = std::max(0, std::min(y + h, b.y + b.h) - std::max(y, b.y));
        double intersection = double(dx) * dy;
        double area = double(w) * h + double(b.w) * b.h - intersection;
        return !area || float(intersection / area) > .3f;
    }
};

struct YuNet : Graph {
    struct Level {
        ggml_tensor *cls, *obj, *box, *points;
    };
    Level levels[3];
    ggml_tensor *input;
    float threshold = .9f;

    ggml_tensor *block(ggml_tensor *x, const std::string &name, int channels, bool relu = true) {
        x = imaging::conv1x1(c, model, x, name + ".conv1", channels);
        auto kernel = model.matrix(name + ".conv2.weight", 3, 3, 1, channels);
        x = ggml_conv_2d_dw_direct(c, kernel, imaging::planar(c, x), 1, 1, 1, 1, 1, 1);
        x = ggml_add(c, imaging::interleaved(c, x), model.tensor(name + ".conv2.bias", channels));
        return relu ? ggml_relu(c, x) : x;
    }

    YuNet(const Weights &model, int width, int height) : Graph(model, width, height, 0, 0) {
        int pw = (width + 31) / 32 * 32, ph = (height + 31) / 32 * 32;
        if (int64_t(pw / 4 + 2) * (ph / 4 + 2) * 64 > INT32_MAX)
            throw std::invalid_argument("image too large for YuNet depthwise convolution");
        input = ggml_new_tensor_3d(c, GGML_TYPE_F32, pw, ph, 3);
        ggml_set_input(input);
        auto x = ggml_relu(c, imaging::conv3x3(c, model, input, "stem", 16, 2));
        ggml_tensor *features[3];
        for (int i = 0; i < 6; ++i) {
            auto name = "backbone.model" + std::to_string(i);
            if (i == 1 || i >= 3) {
                x = ggml_pool_2d(c, imaging::planar(c, x), GGML_OP_POOL_MAX, 2, 2, 2, 2, 0, 0);
                x = imaging::interleaved(c, x);
            }
            if (i) x = block(x, name + ".conv1", i == 1 ? 16 : i == 2 ? 32 : 64);
            x = block(x, name + ".conv2", i == 0 ? 16 : i == 1 ? 32 : 64);
            if (i >= 3) features[i - 3] = x;
        }
        for (int i = 2; i >= 0; --i) {
            auto index = std::to_string(i);
            if (i < 2) {
                auto up = ggml_upscale(c, imaging::planar(c, x), 2, GGML_SCALE_MODE_NEAREST);
                x = ggml_add(c, features[i], imaging::interleaved(c, up));
            }
            x = block(x, "neck.lateral_convs." + index, 64);
            auto head = [&](const std::string &key, int channels) {
                auto y = block(x, "bbox_head.multi_level_" + key + "." + index, channels, false);
                if (channels == 1) y = ggml_sigmoid(c, y);
                ggml_set_output(y);
                ggml_build_forward_expand(graph, y);
                return y;
            };
            levels[i] = {head("cls", 1), head("obj", 1), head("bbox", 4), head("kps", 10)};
        }
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_MUL_MAT) ggml_prec_set_acc(node, GGML_PREC_F32);
        }
    }

    void configure(const Weights &, const imaging_request &request) override {
        threshold = request.threshold_set ? request.score_threshold : .9f;
    }

    void populate(const Weights &, const imaging_image &image) override {
        auto rgb = imaging::rgb8(image);
        std::vector<float> pixels(ggml_nelements(input));
        for (int k = 0; k < 3; ++k)
            for (int y = 0; y < height; ++y) {
                auto row = pixels.data() + (k * input->ne[1] + y) * input->ne[0];
                for (int x = 0; x < width; ++x) row[x] = rgb[3 * (y * width + x) + 2 - k];
            }
        ggml_backend_tensor_set(input, pixels.data(), 0, ggml_nbytes(input));
    }

    static std::vector<float> values(ggml_tensor *t) {
        std::vector<float> data(ggml_nelements(t));
        ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
        return data;
    }

    void read(imaging_result &result) const override {
        std::vector<Face> faces;
        for (int i = 0; i < 3; ++i) {
            auto &level = levels[i];
            auto cls = values(level.cls), obj = values(level.obj);
            auto boxes = values(level.box), points = values(level.points);
            int cols = level.box->ne[1], stride = 8 << i;
            for (size_t j = 0; j < cls.size(); ++j) {
                float score = std::sqrt(cls[j] * obj[j]);
                if (score < threshold) continue;
                auto b = boxes.data() + 4 * j;
                float col = float(j % cols), row = float(j / cols);
                float w = std::exp(b[2]) * stride, h = std::exp(b[3]) * stride;
                float x = (col + b[0]) * stride - w / 2, y = (row + b[1]) * stride - h / 2;
                if (!(std::abs(x) < 1e9f && std::abs(y) < 1e9f && w < 1e9f && h < 1e9f && std::isfinite(score)))
                    throw std::runtime_error("invalid YuNet detection");
                // FaceDetectorYN truncates xywh to Rect2i only for NMS.
                Face face{{x, y, x + w, y + h, {}, score}, int(x), int(y), int(w), int(h)};
                for (int k = 0; k < 10; ++k) {
                    float p = (points[10 * j + k] + (k % 2 ? row : col)) * stride;
                    if (!std::isfinite(p)) throw std::runtime_error("invalid YuNet landmark");
                    face.data.landmarks[k / 2][k % 2] = p;
                }
                faces.push_back(face);
            }
        }
        std::stable_sort(faces.begin(), faces.end(),
                         [](const Face &a, const Face &b) { return a.data.score > b.data.score; });
        if (faces.size() > 5000) faces.resize(5000);
        std::vector<const Face *> kept;
        for (auto &face : faces) {
            if (faces.size() > 1 && face.data.score <= threshold) break;
            if (std::any_of(kept.begin(), kept.end(), [&](const Face *b) { return face.overlaps(*b); })) continue;
            kept.push_back(&face);
            result.faces.push_back(face.data);
        }
    }
};
}

std::unique_ptr<Graph> build(const Weights &model, int width, int height) {
    return std::make_unique<YuNet>(model, width, height);
}
}
