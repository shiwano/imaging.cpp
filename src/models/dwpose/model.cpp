#include "io/image.hpp"
#include "modules/conv.hpp"
#include <algorithm>
#include <cmath>

namespace dwpose {
namespace {
struct DWPose : Graph {
    ggml_tensor *input, *sim_x, *sim_y;
    double cx, cy, scale;
    const bool is_rtmw;
    const int crop_w, crop_h, stem;

    ggml_tensor *pointwise(ggml_tensor *x, const std::string &name, int channels) {
        return ggml_silu(c, imaging::conv1x1(c, model, x, name, channels));
    }

    ggml_tensor *conv(ggml_tensor *x, const std::string &name, int channels, int stride = 1) {
        return ggml_silu(c, imaging::conv3x3(c, model, imaging::planar(c, x), name, channels, stride));
    }

    ggml_tensor *pyramid(ggml_tensor *x, int dim) {
        auto y = imaging::planar(c, pointwise(x, "backbone.stage4.1.conv1", dim));
        auto z = y;
        for (int k : {5, 9, 13}) {
            auto pooled = ggml_pool_2d(c, y, GGML_OP_POOL_MAX, k, k, 1, 1, k / 2, k / 2);
            z = ggml_concat(c, z, pooled, 2);
        }
        return pointwise(imaging::interleaved(c, z), "backbone.stage4.1.conv2", 2 * dim);
    }

    ggml_tensor *stage(ggml_tensor *x, int i, int blocks) {
        int dim = stem << i;
        auto name = "backbone.stage" + std::to_string(i);
        x = conv(x, name + ".0", 2 * dim, 2);
        if (i == 4) x = pyramid(x, dim);
        name += i == 4 ? ".2." : ".1.";
        return csp(x, name, dim, blocks, i != 4, true);
    }

    ggml_tensor *csp(ggml_tensor *x, const std::string &name, int dim, int blocks, bool residual, bool attention) {
        auto y = pointwise(x, name + "main_conv", dim);
        for (int j = 0; j < blocks; ++j) {
            auto block = name + "blocks." + std::to_string(j);
            auto z = conv(y, block + ".conv1", dim);
            auto dw = block + ".conv2.depthwise_conv";
            auto kernel = model.matrix(dw + ".weight", 5, 5, 1, dim);
            z = ggml_conv_2d_dw_direct(c, kernel, imaging::planar(c, z), 1, 1, 2, 2, 1, 1);
            z = ggml_silu(c, ggml_add(c, imaging::interleaved(c, z), model.tensor(dw + ".bias", dim)));
            z = pointwise(z, block + ".conv2.pointwise_conv", dim);
            y = residual ? ggml_add(c, y, z) : z;
        }
        y = ggml_concat(c, y, pointwise(x, name + "short_conv", dim), 0);
        if (attention) {
            auto spatial = ggml_cont(c, ggml_transpose(c, imaging::rows(c, y)));
            auto avg = ggml_reshape_1d(c, ggml_mean(c, spatial), 2 * dim);
            auto gate = ggml_hardsigmoid(c, imaging::conv1x1(c, model, avg, name + "attention.fc", 2 * dim));
            y = ggml_mul(c, y, gate);
        }
        return pointwise(y, name + "final_conv", 2 * dim);
    }

    ggml_tensor *rtmw_features(ggml_tensor *low, ggml_tensor *mid, ggml_tensor *high) {
        auto top_down = [&](ggml_tensor *x, ggml_tensor *skip, const std::string &index) {
            auto up = ggml_upscale(c, imaging::planar(c, x), 2, GGML_SCALE_MODE_NEAREST);
            auto joined = ggml_concat(c, imaging::interleaved(c, up), skip, 0);
            return csp(joined, "neck.top_down_blocks." + index + ".", x->ne[0] / 2, 2, false, false);
        };
        auto bottom_up = [&](ggml_tensor *x, ggml_tensor *skip, const std::string &index) {
            auto down = conv(x, "neck.downsamples." + index, x->ne[0], 2);
            auto joined = ggml_concat(c, down, skip, 0);
            return csp(joined, "neck.bottom_up_blocks." + index + ".", x->ne[0], 2, false, false);
        };
        high = pointwise(high, "neck.reduce_layers.0", 512);
        mid = pointwise(top_down(high, mid, "0"), "neck.reduce_layers.1", 256);
        low = top_down(mid, low, "1");
        mid = bottom_up(low, mid, "0");
        high = bottom_up(mid, high, "1");

        auto project = [&](ggml_tensor *x, const char *layer, const char *norm, const char *weight) {
            auto y = imaging::conv2d(c, model, imaging::planar(c, x), layer, 133, {7, 1, 3}, true);
            int n = x->ne[1] * x->ne[2];
            y = ggml_reshape_2d(c, imaging::planar(c, ggml_relu(c, y)), n, 133);
            return ggml_mul_mat(c, model.matrix(weight, n, 128), normalize(y, norm));
        };
        auto top = project(high, "head.final_layer", "head.mlp.0.g", "head.mlp.1.weight");
        auto up = imaging::planar(c, imaging::pixel_shuffle_2x(c, high));
        auto dec = ggml_relu(c, imaging::conv2d(c, model, up, "head.conv_dec", 256, {7, 1, 3}, true));
        auto bottom = project(ggml_concat(c, dec, mid, 0), "head.final_layer2", "head.mlp2.0.g", "head.mlp2.1.weight");
        return ggml_concat(c, top, bottom, 0);
    }

    ggml_tensor *normalize(ggml_tensor *x, const char *name) {
        auto rms = ggml_sqrt(c, ggml_mean(c, ggml_sqr(c, x)));
        auto denom = is_rtmw ? ggml_scale_bias(c, rms, 1.f, 1e-5f) : ggml_clamp(c, rms, 1e-5f, 1e30f);
        return ggml_mul(c, ggml_div(c, x, denom), model.tensor(name, 1));
    }

    ggml_tensor *dwpose_features(ggml_tensor *x) {
        x = imaging::conv2d(c, model, imaging::planar(c, x), "head.final_layer", 133, {7, 1, 3}, true);
        int n = x->ne[1] * x->ne[2];
        x = ggml_reshape_2d(c, imaging::planar(c, x), n, 133);
        return ggml_mul_mat(c, model.matrix("head.mlp.1.weight", n, 256), normalize(x, "head.mlp.0.g"));
    }

    ggml_tensor *gau(ggml_tensor *x) {
        auto uv = ggml_mul_mat(c, model.matrix("head.gau.uv.weight", 256, 1152), normalize(x, "head.gau.ln.g"));
        uv = ggml_silu(c, uv);
        auto slice = [&](int offset, int n) {
            return ggml_cont(c, ggml_view_2d(c, uv, n, 133, uv->nb[1], offset * uv->nb[0]));
        };
        auto base = slice(1024, 128);
        auto project = [&](int i) {
            auto row = [&](const char *key) {
                auto t = model.tensor(key, 128, 2);
                return ggml_view_1d(c, t, 128, i * t->nb[1]);
            };
            return ggml_add(c, ggml_mul(c, base, row("head.gau.gamma")), row("head.gau.beta"));
        };
        auto qk = ggml_mul_mat(c, project(1), project(0));
        auto kernel = ggml_sqr(c, ggml_relu(c, ggml_scale(c, qk, 1.f / std::sqrt(128.f))));
        auto v = ggml_cont(c, ggml_transpose(c, slice(512, 512)));
        auto gated = ggml_mul(c, slice(0, 512), ggml_mul_mat(c, v, kernel));
        auto y = ggml_mul_mat(c, model.matrix("head.gau.o.weight", 512, 256), gated);
        return ggml_add(c, y, ggml_mul(c, x, model.tensor("head.gau.res_scale.scale", 256)));
    }

    DWPose(const Weights &m, int width, int height, const std::string &arch)
        : Graph(m, width, height, 0, 0), is_rtmw(arch == "rtmw-l-384"), crop_w(arch == "rtmpose-m-256" ? 192 : 288),
          crop_h(crop_w * 4 / 3), stem(arch == "rtmpose-m-256" ? 24 : 32) {
        int blocks = arch == "rtmpose-m-256" ? 2 : 3;
        input = ggml_new_tensor_3d(c, GGML_TYPE_F32, crop_w, crop_h, 3);
        ggml_set_input(input);
        auto x = ggml_silu(c, imaging::conv3x3(c, m, input, "backbone.stem.0", stem, 2));
        x = conv(x, "backbone.stem.1", stem);
        x = conv(x, "backbone.stem.2", 2 * stem);
        auto low = stage(stage(x, 1, blocks), 2, 2 * blocks);
        auto mid = stage(low, 3, 2 * blocks);
        auto high = stage(mid, 4, blocks);
        x = gau(is_rtmw ? rtmw_features(low, mid, high) : dwpose_features(high));
        sim_x = ggml_mul_mat(c, m.matrix("head.cls_x.weight", 256, 2 * crop_w), x);
        sim_y = ggml_mul_mat(c, m.matrix("head.cls_y.weight", 256, 2 * crop_h), x);
        for (auto t : {sim_x, sim_y}) {
            ggml_set_output(t);
            ggml_build_forward_expand(graph, t);
        }
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto t = ggml_graph_node(graph, i);
            if (t->op == GGML_OP_MUL_MAT) ggml_prec_set_acc(t, GGML_PREC_F32);
        }
    }

    void populate(const Weights &, const imaging_image &image) override {
        constexpr float mean[] = {123.675f, 116.28f, 103.53f}, stddev[] = {58.395f, 57.12f, 57.375f};
        int channels = image.format == IMAGING_GRAY8 ? 1 : image.format == IMAGING_RGB8 ? 3 : 4;
        std::vector<float> pixels(ggml_nelements(input));
        for (int y = 0; y < crop_h; ++y) {
            // Match warpAffine's 10-bit coordinates and 5-bit linear interpolation table.
            int fy = (int(std::nearbyint((cy + (y - crop_h / 2) * scale) * 1024)) + 16) >> 5;
            int iy = fy >> 5, dy = fy & 31;
            for (int x = 0; x < crop_w; ++x) {
                int fx = (int(std::nearbyint((cx - crop_w / 2 * scale) * 1024)) +
                          int(std::nearbyint(x * scale * 1024)) + 16) >>
                         5;
                int ix = fx >> 5, dx = fx & 31;
                for (int k = 0; k < 3; ++k) {
                    auto sample = [&](int a, int b) {
                        if (a < 0 || b < 0 || a >= width || b >= height) return 0;
                        return int(image.data[b * image.stride + a * channels + (channels == 1 ? 0 : k)]);
                    };
                    int top = sample(ix, iy) * (32 - dx) + sample(ix + 1, iy) * dx;
                    int bottom = sample(ix, iy + 1) * (32 - dx) + sample(ix + 1, iy + 1) * dx;
                    int v = (top * (32 - dy) + bottom * dy + 512) >> 10;
                    pixels[(k * crop_h + y) * crop_w + x] = (v - mean[k]) / stddev[k];
                }
            }
        }
        ggml_backend_tensor_set(input, pixels.data(), 0, ggml_nbytes(input));
    }

    void read(imaging_result &result) const override {
        auto peaks = [](ggml_tensor *t) {
            std::vector<float> data(ggml_nelements(t));
            ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
            std::array<std::pair<int, float>, 133> out;
            for (int i = 0; i < 133; ++i) {
                auto start = data.data() + i * t->ne[0];
                auto peak = std::max_element(start, start + t->ne[0]);
                if (!std::isfinite(*peak)) throw std::runtime_error("invalid SimCC prediction");
                out[i] = {int(peak - start), *peak};
            }
            return out;
        };
        auto x = peaks(sim_x), y = peaks(sim_y);
        for (int i = 0; i < 133; ++i) {
            float score = std::min(x[i].second, y[i].second);
            result.poses.push_back(cx + ((score > 0 ? x[i].first : -1) * .5 - crop_w / 2) * scale);
            result.poses.push_back(cy + ((score > 0 ? y[i].first : -1) * .5 - crop_h / 2) * scale);
            result.poses.push_back(is_rtmw ? std::clamp(score / 8.f, 0.f, 1.f) : score);
        }
    }
};
}

std::unique_ptr<Graph> build(const Weights &model, int width, int height, const std::string &arch) {
    return std::make_unique<DWPose>(model, width, height, arch);
}

void run(imaging_session &session, const imaging_request &request, imaging_result &result) {
    session.prepare(result.width, result.height, 0, 0);
    auto &plan = static_cast<DWPose &>(*session.plan);
    const auto &boxes = request.pose_boxes;
    size_t count = std::max<size_t>(1, boxes.size());
    for (size_t i = 0; i < count; ++i) {
        auto [x0, y0, x1, y1] = boxes.empty() ? std::array<int, 4>{0, 0, result.width, result.height} : boxes[i];
        plan.cx = (x0 + x1) * .5;
        plan.cy = (y0 + y1) * .5;
        plan.scale = 1.25 * std::max(double(x1 - x0) / plan.crop_w, double(y1 - y0) / plan.crop_h);
        session.compute(request, request.image, result, i, count);
    }
    render(result, request.pose_parts, request.threshold_set ? request.score_threshold : .3f);
}
}
