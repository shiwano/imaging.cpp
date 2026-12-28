#include "blocks/dpt.hpp"
#include "modules/conv.hpp"
#include "modules/layout.hpp"
#include "modules/linear.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace depth_anything3 {
namespace {
void resize_pixels(std::vector<float> &pixels, int width, int height, int w, int h) {
    if (width == w && height == h) return;
    bool up = w > width || h > height;
    // OpenCV falls back to 11-bit interpolation coefficients for single rows and columns.
    bool fixed = up && (width == 1 || height == 1);
    auto pass = [&](int src, int dst, int rows) {
        std::vector<float> out(size_t(dst) * rows * 3);
        double scale = double(src) / dst;
        for (int x = 0; x < dst; ++x) {
            double start = x * scale, end = (x + 1) * scale;
            double center = (x + .5) * scale - .5;
            int first = up ? int(std::floor(center)) - 1 : int(start);
            int last = up ? first + 4 : std::min(src, int(std::ceil(end)));
            for (int i = first; i < last; ++i) {
                float weight =
                    up ? imaging::cubic(center - i) : (std::min(end, i + 1.) - std::max(start, double(i))) / scale;
                if (fixed) weight = std::nearbyint(weight * 2048.f) / 2048.f;
                int j = std::clamp(i, 0, src - 1);
                for (int k = 0; k < 3; ++k)
                    for (int y = 0; y < rows; ++y)
                        out[(k * dst + x) * rows + y] += weight * pixels[(k * rows + y) * src + j];
            }
        }
        pixels.swap(out);
    };
    pass(width, w, height);
    pass(height, h, w);
    for (auto &p : pixels) p = std::clamp(std::nearbyint(p * 255.f), 0.f, 255.f) / 255.f;
}

struct DepthGraph : imaging::DPT {
    struct View {
        Tensor input, maps, fov, translation, quaternion;
        std::array<Tensor, 4> levels;
        bool repeated = false;
    };
    std::vector<View> views;
    std::array<Tensor, 3> coords;
    std::vector<Positions> grids;

    Tensor add_uv(Tensor x) {
        int n = x->ne[0] / 2, cols = x->ne[1], rows = x->ne[2];
        auto u = ggml_new_tensor_2d(c, GGML_TYPE_F32, n, cols);
        auto v = ggml_new_tensor_3d(c, GGML_TYPE_F32, n, 1, rows);
        ggml_set_input(u);
        ggml_set_input(v);
        grids.push_back({u, v});
        auto horizontal = ggml_repeat_4d(c, u, n, cols, rows, 1);
        auto vertical = ggml_repeat_4d(c, v, n, cols, rows, 1);
        return ggml_add(c, x, ggml_concat(c, horizontal, vertical, 0));
    }

    static void set_axis(Tensor axis, float diagonal) {
        int n = axis->ne[0], length = ggml_nrows(axis);
        std::vector<float> data(ggml_nelements(axis));
        for (int j = 0; j < n / 2; ++j) {
            float frequency = std::pow(100.f, -2.f * j / n);
            for (int i = 0; i < length; ++i) {
                float angle = (2 * i + 1 - length) / diagonal * frequency;
                data[i * n + j] = .1f * std::sin(angle);
                data[i * n + j + n / 2] = .1f * std::cos(angle);
            }
        }
        ggml_backend_tensor_set(axis, data.data(), 0, ggml_nbytes(axis));
    }

    DepthGraph(const Weights &m, int width, int height, int cols, int rows, bool base, int frames = 0)
        : DPT(m, width, height, cols, rows, base ? 768 : 384, "pretrained.", true), views(std::max(1, frames)) {
        reconstruction_views = frames;
        int n = w * h + 1;
        for (int i = 0; i < 3; ++i) {
            coords[i] = ggml_new_tensor_1d(c, GGML_TYPE_I32, i == 2 ? n * views.size() : n);
            ggml_set_input(coords[i]);
        }
        const string prefix = "pretrained.";
        auto cameras = model.tensor(prefix + "camera_token", dim, 2);
        std::vector<Tensor> tokens;
        for (auto &view : views) {
            view.input = tokens.empty() ? rgb : ggml_dup_tensor(c, rgb);
            ggml_set_input(view.input);
            auto x = embed(prefix, view.input);
            for (int i = 0; i < 4; ++i) x = transform(x, prefix, i);
            auto camera = ggml_view_1d(c, cameras, dim, tokens.empty() ? 0 : cameras->nb[1]);
            auto patches = ggml_view_2d(c, x, dim, w * h, x->nb[1], x->nb[1]);
            tokens.push_back(ggml_concat(c, camera, patches, 1));
        }
        for (int i = 0; i < 4; ++i) {
            Tensor joint = nullptr;
            for (auto &x : tokens) {
                x = transform(x, prefix, 4 + 2 * i, {coords[0], coords[1]});
                joint = joint ? ggml_concat(c, joint, x, 1) : x;
            }
            joint = transform(joint, prefix, 5 + 2 * i, {coords[2], coords[2]});
            for (size_t j = 0; j < views.size(); ++j) {
                auto local = tokens[j];
                auto x = views.size() == 1 ? joint : ggml_view_2d(c, joint, dim, n, joint->nb[1], j * n * joint->nb[1]);
                tokens[j] = x;
                if (i == 3) {
                    auto cls = ggml_concat(c, ggml_view_1d(c, local, dim, 0), ggml_view_1d(c, x, dim, 0), 0);
                    auto a = ggml_relu(c, imaging::linear(c, model, cls, "cam_dec.backbone.0", 2 * dim));
                    auto b = ggml_relu(c, imaging::linear(c, model, a, "cam_dec.backbone.2", 2 * dim));
                    auto output = [&](Tensor t) {
                        ggml_set_output(t);
                        ggml_build_forward_expand(graph, t);
                        return t;
                    };
                    views[j].fov = output(ggml_relu(c, imaging::linear(c, model, b, "cam_dec.fc_fov.0", 2)));
                    if (frames) {
                        views[j].translation = output(imaging::linear(c, model, b, "cam_dec.fc_t", 3));
                        views[j].quaternion = output(imaging::linear(c, model, b, "cam_dec.fc_qvec", 4));
                    }
                }
                auto merged = ggml_concat(c, local, norm(x, prefix + "norm", 1e-5f), 0);
                auto spatial = ggml_view_3d(c, merged, 2 * dim, w, h, merged->nb[1], w * merged->nb[1], merged->nb[1]);
                auto features = norm(spatial, "head.norm", 1e-5f);
                views[j].levels[i] =
                    add_uv(imaging::conv1x1(c, model, features, "head.projects." + std::to_string(i), (dim / 8) << i));
            }
        }
        for (auto &view : views) {
            auto y = add_uv(fuse(view.levels, dim / 6));
            y = ggml_relu(c, conv(y, "head.scratch.output_conv2.0", 32));
            y = ggml_exp(c, imaging::conv1x1(c, model, y, "head.scratch.output_conv2.2", 2));
            view.maps = resize(imaging::planar(c, y), width, height);
            ggml_set_output(view.maps);
            ggml_build_forward_expand(graph, view.maps);
        }
    }

    void set_image(Tensor input, const imaging_image &image) {
        auto pixels = imaging::planar_rgb(image);
        double scale = 14. * std::max(w, h) / std::max(width, height);
        int a = std::nearbyint(width * scale), b = std::nearbyint(height * scale);
        resize_pixels(pixels, width, height, a, b);
        resize_pixels(pixels, a, b, w * 14, h * 14);
        constexpr float mean[] = {.485f, .456f, .406f}, sd[] = {.229f, .224f, .225f};
        for (size_t i = 0; i < pixels.size(); ++i) {
            int k = i / (pixels.size() / 3);
            pixels[i] = (pixels[i] - mean[k]) / sd[k];
        }
        ggml_backend_tensor_set(input, pixels.data(), 0, ggml_nbytes(input));
    }

    void populate(const Weights &host, const imaging_image &image) override {
        set_position(host, "pretrained.");
        if (!reconstruction_views) set_image(rgb, image);
        std::vector<int32_t> pos(w * h + 1);
        for (int k = 0; k < 3; ++k) {
            for (int i = 0; i < w * h; ++i) pos[i + 1] = 1 + (k == 0 ? i / w : k == 1 ? i % w : 0);
            for (size_t j = 0; j < (k == 2 ? views.size() : 1); ++j) {
                size_t bytes = pos.size() * sizeof(int32_t);
                ggml_backend_tensor_set(coords[k], pos.data(), j * bytes, bytes);
            }
        }
        for (auto [u, v] : grids) {
            float diagonal = std::hypot(float(u->ne[1]), float(v->ne[2]));
            set_axis(u, diagonal);
            set_axis(v, diagonal);
        }
    }

    std::array<float, 9> intrinsics(Tensor fov) const {
        float angles[2];
        ggml_backend_tensor_get(fov, angles, 0, sizeof(angles));
        float cx = width * .5f, cy = height * .5f;
        float fx = cx / std::max(std::tan(angles[1] * .5f), 1e-6f);
        float fy = cy / std::max(std::tan(angles[0] * .5f), 1e-6f);
        return {fx, 0, cx, 0, fy, cy, 0, 0, 1};
    }

    void read_video(imaging_result &r) const;

    void read(imaging_result &r) const override {
        if (reconstruction_views) return read_video(r);
        auto maps = views.front().maps;
        r.intrinsics = intrinsics(views.front().fov);
        float fx = r.intrinsics[0], fy = r.intrinsics[4], cx = r.intrinsics[2], cy = r.intrinsics[5];
        size_t count = size_t(width) * height, bytes = count * sizeof(float);
        r.depth.resize(count);
        r.confidence.resize(count);
        r.points.resize(3 * count);
        ggml_backend_tensor_get(maps, r.depth.data(), 0, bytes);
        ggml_backend_tensor_get(maps, r.confidence.data(), bytes, bytes);
        for (size_t i = 0; i < count; ++i) {
            float z = r.depth[i];
            r.confidence[i] += 1;
            r.points[3 * i] = (i % width + .5f - cx) * z / fx;
            r.points[3 * i + 1] = (i / width + .5f - cy) * z / fy;
            r.points[3 * i + 2] = z;
        }
    }
};

using Rotation = std::array<double, 9>;
using Pose = std::array<float, 12>;

Rotation rotation(ggml_tensor *tensor) {
    std::array<float, 4> q;
    ggml_backend_tensor_get(tensor, q.data(), 0, sizeof(q));
    auto [x, y, z, w] = q;
    double norm = x * x + y * y + z * z + w * w;
    if (!(norm > 0) || !std::isfinite(norm)) throw std::runtime_error("invalid DA3 quaternion");
    double s = 2 / norm;
    return {1 - s * (y * y + z * z), s * (x * y - z * w),     s * (x * z + y * w),
            s * (x * y + z * w),     1 - s * (x * x + z * z), s * (y * z - x * w),
            s * (x * z - y * w),     s * (y * z + x * w),     1 - s * (x * x + y * y)};
}

void DepthGraph::read_video(imaging_result &r) const {
    const size_t pixels = size_t(width) * height, bytes = pixels * sizeof(float);
    const Pose identity{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    const bool overlap = !r.cameras.empty();
    const Pose anchor = overlap ? r.cameras.back().extrinsics : identity;
    auto reference = rotation(views[0].quaternion);
    float origin[3];
    ggml_backend_tensor_get(views[0].translation, origin, 0, sizeof(origin));
    float scale = 1;
    if (overlap) {
        std::vector<float> ratios(pixels);
        ggml_backend_tensor_get(views[0].maps, ratios.data(), 0, bytes);
        auto previous = r.depth.data() + r.depth.size() - pixels;
        for (size_t i = 0; i < pixels; ++i) {
            ratios[i] = previous[i] / ratios[i];
            if (!std::isfinite(ratios[i]) || ratios[i] <= 0) throw std::runtime_error("invalid DA3 overlap depth");
        }
        auto middle = ratios.begin() + pixels / 2;
        std::nth_element(ratios.begin(), middle, ratios.end());
        scale = *middle;
    }
    for (size_t j = overlap; j < views.size(); ++j) {
        const auto &view = views[j];
        size_t offset = r.depth.size();
        r.depth.resize(offset + pixels);
        r.points.resize(3 * (offset + pixels));
        for (auto prefix : {"depth_", "points_", "intrinsics_", "extrinsics_"})
            r.depth_names.push_back(prefix + std::to_string(r.cameras.size()));
        if (view.repeated) {
            std::copy_n(r.depth.data() + offset - pixels, pixels, r.depth.data() + offset);
            std::copy_n(r.points.data() + 3 * (offset - pixels), 3 * pixels, r.points.data() + 3 * offset);
            r.cameras.push_back(r.cameras.back());
            continue;
        }
        auto k = intrinsics(view.fov);
        Pose pose = identity;
        if (j) {
            // CameraDec predicts camera-to-window. Compose inverse(view) * reference * anchor.
            auto current = rotation(view.quaternion);
            float center[3];
            ggml_backend_tensor_get(view.translation, center, 0, sizeof(center));
            for (int row = 0; row < 3; ++row) {
                for (int col = 0; col < 4; ++col) {
                    double value = 0;
                    for (int a = 0; a < 3; ++a) {
                        double v = col == 3 ? scale * (origin[a] - center[a]) : 0;
                        for (int b = 0; b < 3; ++b) v += reference[3 * a + b] * anchor[4 * b + col];
                        value += current[3 * a + row] * v;
                    }
                    pose[4 * row + col] = float(value);
                }
            }
        }
        ggml_backend_tensor_get(view.maps, r.depth.data() + offset, 0, bytes);
        for (size_t i = 0; i < pixels; ++i) {
            float z = (r.depth[offset + i] *= scale);
            float x = (i % width + .5f - k[2]) * z / k[0] - pose[3];
            float y = (i / width + .5f - k[5]) * z / k[4] - pose[7];
            for (int a = 0; a < 3; ++a)
                r.points[3 * (offset + i) + a] = pose[a] * x + pose[4 + a] * y + pose[8 + a] * (z - pose[11]);
        }
        r.cameras.push_back({k, pose});
    }
}
}

void reconstruct(imaging_session &session, const imaging_request &request, imaging_result &result, int cols, int rows) {
    std::vector<imaging_image> frames;
    for (const auto &chunk : request.chunks) {
        for (int i = 0; i < chunk.count; ++i) {
            size_t offset = i * chunk.frame_stride;
            frames.push_back(
                {chunk.data + offset, chunk.size - offset, chunk.row_stride, chunk.width, chunk.height, IMAGING_RGB8});
        }
    }
    size_t pixels = size_t(result.width) * result.height;
    if (frames.size() > result.points.max_size() / 3 / pixels) throw std::invalid_argument("reconstruction too large");
    result.depth.reserve(frames.size() * pixels);
    result.points.reserve(frames.size() * pixels * 3);
    result.cameras.reserve(frames.size());
    result.depth_names.reserve(frames.size() * 4);
    size_t step = request.window - 1;
    size_t windows = std::max<size_t>(1, (frames.size() - 1 + step - 1) / step);
    const Weights &weights =
        session.device_model ? *session.device_model : static_cast<const Weights &>(*session.model);
    for (size_t i = 0; i < windows; ++i) {
        request.check_cancelled();
        size_t start = i * step;
        int count = int(std::min<size_t>(request.window, frames.size() - start));
        auto &plan = session.plan;
        if (!plan || plan->reconstruction_views != count || plan->width != result.width ||
            plan->height != result.height || plan->w != cols || plan->h != rows)
            session.install(
                std::make_unique<DepthGraph>(weights, result.width, result.height, cols, rows, false, count));
        auto &graph = static_cast<DepthGraph &>(*plan);
        for (int j = 0; j < count; ++j) {
            auto &view = graph.views[j];
            const auto &frame = frames[start + j];
            graph.set_image(view.input, frame);
            if (!j) continue;
            const auto &previous = frames[start + j - 1];
            view.repeated = true;
            for (int y = 0; y < frame.height; ++y) {
                if (std::memcmp(frame.data + y * frame.stride, previous.data + y * previous.stride, frame.width * 3)) {
                    view.repeated = false;
                    break;
                }
            }
        }
        session.compute(request, frames[start], result, i, windows);
    }
}

std::unique_ptr<Graph> build(const Weights &model, int width, int height, int cols, int rows, bool base) {
    return std::make_unique<DepthGraph>(model, width, height, cols, rows, base);
}
}
