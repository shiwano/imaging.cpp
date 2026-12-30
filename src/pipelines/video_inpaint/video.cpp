#include "sample.hpp"
#include "io/image.hpp"
#include "models/fgt/model.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <future>
#include <limits>

namespace video_inpaint {
namespace {
using Bytes = std::vector<uint8_t>;
using Field = std::vector<float>;
constexpr int copy_reach = 48;
constexpr float color_tolerance = 24;

struct Frame {
    Bytes rgb, mask, expanded, holes, filled;
    Field flow[2];
};

Bytes dilate(Bytes mask, int w, int h, int iterations) {
    auto next = mask;
    while (iterations--) {
        for (int i = 0; i < w * h; ++i)
            next[i] = mask[i] || (i % w && mask[i - 1]) || (i % w < w - 1 && mask[i + 1]) || (i >= w && mask[i - w]) ||
                      (i + w < w * h && mask[i + w]);
        mask.swap(next);
    }
    return mask;
}

uint8_t byte(float v) {
    return uint8_t(std::clamp(v + .5f, 0.f, 255.f));
}

struct Video {
    imaging_session &s;
    const imaging_request &request;
    int w, h, n, length;
    bool use_fgt;
    std::vector<Frame> frames;

    Video(imaging_session &session, const imaging_request &q, imaging_result &r)
        : s(session), request(q), w(r.width), h(r.height), length(0), use_fgt(s.model->family == Family::FGT) {
        if (!s.flow_session || q.masks.empty())
            throw std::invalid_argument("video.inpaint requires a flow model and masks");
        for (auto &chunk : q.chunks) length += chunk.count;
        size_t size = size_t(w) * h * 3;
        if (size > r.image.max_size() / length) throw std::invalid_argument("video too large");
        r.frame_count = length;
        r.image.resize(size * length);
        frames.resize(length);
        if (use_fgt) {
            double scale = std::min({1., 432. / w, 432. / h, std::sqrt(432. * 240 / (w * h))});
            w = std::max(24, int(w * scale / 24 + .5) * 24);
            h = std::max(24, int(h * scale / 24 + .5) * 24);
        }
        n = w * h;
        int t = 0;
        for (auto &chunk : q.chunks)
            for (int j = 0; j < chunk.count; ++j, ++t) {
                q.check_cancelled();
                auto dst = r.image.data() + t * size;
                for (int y = 0; y < r.height; ++y)
                    std::copy_n(chunk.data + j * chunk.frame_stride + y * chunk.row_stride, r.width * 3,
                                dst + y * r.width * 3);
            }
        t = 0;
        for (auto &chunk : q.masks)
            for (int j = 0; j < chunk.count; ++j, ++t) {
                q.check_cancelled();
                auto &a = frames[t];
                a.mask.resize(size / 3);
                for (int y = 0; y < r.height; ++y)
                    std::copy_n(chunk.data + j * chunk.frame_stride + y * chunk.row_stride, r.width,
                                a.mask.data() + y * r.width);
                a.mask = dilate(std::move(a.mask), r.width, r.height, 4);
                a.holes.assign(n, 0);
                for (int y = 0; y < r.height; ++y)
                    for (int x = 0; x < r.width; ++x)
                        if (a.mask[y * r.width + x]) a.holes[(y * h / r.height) * w + x * w / r.width] = 1;
                if (w > r.width || h > r.height)
                    for (int y = 0; y < h; ++y)
                        for (int x = 0; x < w; ++x)
                            a.holes[y * w + x] |= a.mask[(y * r.height / h) * r.width + x * r.width / w];
                a.expanded = dilate(a.holes, w, h, 8);
                auto src = r.image.data() + t * size;
                a.rgb.assign(src, src + size);
                if (w != r.width || h != r.height) a.rgb = imaging::resize_rgb(a.rgb, r.width, r.height, w, h, false);
                a.filled = a.rgb;
            }
    }

    template <class F> void neighbors(int i, F fn) const {
        if (i % w) fn(i - 1);
        if (i % w < w - 1) fn(i + 1);
        if (i >= w) fn(i - w);
        if (i + w < n) fn(i + w);
    }

    template <class Boundary> bool solve(const std::vector<int> &pixels, Field &values, Boundary rhs) {
        std::vector<double> p(n), r(n), ap(n), solution(n);
        double rr = 0;
        for (int i : pixels) {
            neighbors(i, [&](int j) { r[i] += rhs(j); });
            p[i] = r[i];
            rr += r[i] * r[i];
        }
        double stop = rr * 1e-16;
        for (int k = 0; rr > stop; ++k) {
            request.check_cancelled();
            if (k == 4096) return false;
            double pap = 0;
            for (int i : pixels) {
                double val = 0;
                neighbors(i, [&](int j) { val += p[i] - p[j]; });
                ap[i] = val;
                pap += val * p[i];
            }
            if (!(pap > 0)) return false;
            double next = 0;
            for (int i : pixels) {
                solution[i] += rr / pap * p[i];
                r[i] -= rr / pap * ap[i];
                next += r[i] * r[i];
            }
            if (!std::isfinite(next)) return false;
            for (int i : pixels) p[i] = r[i] + next / rr * p[i];
            rr = next;
        }
        for (int i : pixels) values[i] = float(solution[i]);
        return true;
    }

    void diffuse(Field &v, const Bytes &mask) {
        std::vector<int> pixels;
        for (int i = 0; i < n; ++i)
            if (mask[i]) pixels.push_back(i);
        Field values(n);
        for (int ch = 0; ch < 2; ++ch) {
            auto u = v.data() + n * ch;
            if (!solve(pixels, values, [&](int j) { return mask[j] ? 0.f : u[j]; }))
                throw std::runtime_error("flow interpolation failed to converge");
            for (int i : pixels) u[i] = values[i];
        }
    }

    Field infer(int t, Field input) {
        s.prepare(w, h, t, 0);
        auto &net = static_cast<fgt::Network &>(*s.plan);
        net.input.swap(input);
        imaging_result out{};
        s.compute(request, {}, out, 0, 0);
        Field{}.swap(net.input);
        return std::move(out.flow);
    }

    void flows() {
        int a = use_fgt ? 2 * w : w, b = use_fgt ? 2 * h : h;
        auto &raft = *s.flow_session;
        if (length == 1) return;
        raft.prepare(a, b, request.iterations, 0);
        for (int d = 0; d < 2; ++d) {
            int start = d ? 0 : 1;
            std::vector<Field> raw(length - 1);
            for (int j = 0; j < length - 1; ++j) {
                request.report(.35f * (d + float(j + 1) / length));
                int t = start + j;
                auto &first = frames[t].rgb;
                auto &second = frames[t + (d ? 1 : -1)].rgb;
                Bytes larger_first, larger_second;
                if (use_fgt) {
                    larger_first = imaging::resize_rgb(first, w, h, a, b, false);
                    larger_second = imaging::resize_rgb(second, w, h, a, b, false);
                }
                auto &src = use_fgt ? larger_first : first;
                auto &dst = use_fgt ? larger_second : second;
                imaging_request pair;
                pair.chunks.push_back(
                    {dst.data(), dst.size(), size_t(3 * a), dst.size(), a, b, 1, IMAGING_FRAMES_RGB8});
                raft.plan->configure(*raft.model, pair);
                imaging_result result{};
                raft.compute(request, {src.data(), src.size(), size_t(3 * a), a, b, IMAGING_RGB8}, result, 0, 0);
                auto &flow = raw[j];
                if (!use_fgt)
                    flow = std::move(result.flow);
                else {
                    flow.resize(n * 2);
                    for (int i = 0; i < n; ++i) {
                        Sample sample(a, b, 2 * (i % w) + .5f, 2 * (i / w) + .5f);
                        for (int k = 0; k < 2; ++k) flow[i + k * n] = sample.get(result.flow.data() + k * a * b) * .5f;
                    }
                }
                if (use_fgt) frames[t].flow[d] = flow;
                if (std::find(frames[t].expanded.begin(), frames[t].expanded.end(), 1) != frames[t].expanded.end())
                    diffuse(flow, frames[t].expanded);
                if (!use_fgt) frames[t].flow[d] = std::move(flow);
            }
            if (!use_fgt) continue;
            for (int j = 0; j < length - 1; ++j) {
                auto &frame = frames[start + j];
                if (std::find(frame.expanded.begin(), frame.expanded.end(), 1) == frame.expanded.end()) continue;
                Field input;
                for (int offset : {-3, 0, 3}) {
                    int k = 0;
                    if (length > 2) {
                        int64_t period = 2LL * (length - 2);
                        k = int(std::abs(int64_t(j) + offset) % period);
                        k = int(std::min<int64_t>(k, period - k));
                    }
                    input.insert(input.end(), raw[k].begin(), raw[k].end());
                    auto &mask = frames[start + k].expanded;
                    input.insert(input.end(), mask.begin(), mask.end());
                }
                auto completed = infer(0, std::move(input));
                for (int i = 0; i < n * 2; ++i)
                    if (frame.expanded[i % n]) frame.flow[d][i] = completed[i];
            }
        }
    }

    Sample at(float x, float y) const { return {w, h, std::clamp(x, 0.f, w - 1.f), std::clamp(y, 0.f, h - 1.f)}; }

    // Moves a working-resolution position to the adjacent frame. Returns the round-trip error or -1 if unreliable.
    float follow(int t, int d, float &x, float &y) const {
        auto &flow = frames[t].flow[d];
        auto &inverse = frames[t + (d ? 1 : -1)].flow[1 - d];
        const auto from = at(x, y);
        float dx = from.get(flow.data()), dy = from.get(flow.data() + n);
        x += dx;
        y += dy;
        // FGT positions are original pixel centers, which extend past the outermost working centers.
        const float margin = use_fgt ? .5f : 0;
        if (!(x >= -margin && x <= w - 1 + margin && y >= -margin && y <= h - 1 + margin)) return -1;
        const auto to = at(x, y);
        float error = std::hypot(dx + to.get(inverse.data()), dy + to.get(inverse.data() + n));
        return error < 1.f ? error : -1;
    }

    void propagate(int t) {
        auto &a = frames[t];
        auto unknown = a.holes;
        for (int i = 0; i < n; ++i) {
            if (!a.holes[i]) continue;
            for (int d = 0; d < 2 && unknown[i]; ++d) {
                float x = i % w, y = i / w;
                int j = t, step = d ? 1 : -1;
                for (int k = 0; k < 5 && j + step >= 0 && j + step < length; ++k) {
                    if (follow(j, d, x, y) < 0) break;
                    j += step;
                    auto &src = frames[j];
                    Sample sample(w, h, x, y);
                    if (sample.masked(src.holes.data())) continue;
                    for (int ch = 0; ch < 3; ++ch) a.filled[3 * i + ch] = byte(sample.get(src.rgb.data() + ch, 3));
                    unknown[i] = 0;
                    break;
                }
            }
        }
        pending.push_back(std::move(unknown));
    }

    std::vector<Bytes> pending;

    void lama(int t) {
        auto &a = frames[t];
        auto &mask = pending[t];
        if (std::find(mask.begin(), mask.end(), 1) == mask.end()) return;
        imaging_request q;
        q.mask = {mask.data(), mask.size(), size_t(w), w, h, IMAGING_GRAY8};
        s.prepare(w, h, 0, 0);
        s.plan->configure(*s.model, q);
        imaging_result out{};
        s.compute(request, {a.filled.data(), a.filled.size(), size_t(w * 3), w, h, IMAGING_RGB8}, out, 0, 0);
        a.filled = std::move(out.image);
    }

    void complete() {
        std::vector<Field> averages(length);
        for (int center = 0; center < length; center += 5) {
            request.report(.7f + .2f * center / length);
            int first = std::max(0, center - 5), end = std::min(length, center + 6);
            std::vector<int> ids;
            bool needed = false;
            for (int i = first; i < end; ++i) {
                ids.push_back(i);
                needed |= std::find(pending[i].begin(), pending[i].end(), 1) != pending[i].end();
            }
            if (!needed) continue;
            for (int i = 0; i < length; i += 10)
                if (i < first || i >= end) ids.push_back(i);
            if (ids.size() > size_t(45000 / (w / 12 * (h / 12))))
                throw std::invalid_argument("FGT attention window too large");
            Field input;
            for (int i : ids) {
                auto &a = frames[i];
                for (int ch = 0; ch < 3; ++ch)
                    for (int p = 0; p < n; ++p) input.push_back(pending[i][p] ? 0 : a.filled[3 * p + ch] / 127.5f - 1);
                input.insert(input.end(), pending[i].begin(), pending[i].end());
                if (length == 1)
                    input.resize(input.size() + 2 * n);
                else {
                    auto &flow = frames[std::min(i, length - 2)].flow[1];
                    for (int ch = 0; ch < 2; ++ch) {
                        auto begin = flow.begin() + n * ch;
                        float scale = *std::max_element(begin, begin + n);
                        if (std::abs(scale) < 1e-6f) scale = 1;
                        for (int p = 0; p < n; ++p) input.push_back(begin[p] / scale);
                    }
                }
            }
            auto out = infer(int(ids.size()), std::move(input));
            for (int i = first; i < end; ++i) {
                auto &avg = averages[i];
                bool initial = avg.empty();
                if (initial) avg.resize(3 * n);
                for (int p = 0; p < n; ++p)
                    if (pending[i][p])
                        for (int ch = 0; ch < 3; ++ch) {
                            auto value =
                                uint8_t(std::clamp((out[((i - first) * 3 + ch) * n + p] + 1) * 127.5f, 0.f, 255.f));
                            auto &v = avg[3 * p + ch];
                            v = initial ? value : (v + value) * .5f;
                            frames[i].filled[3 * p + ch] = uint8_t(v);
                        }
            }
        }
    }

    template <class F> void parallel(int count, F fn) const {
        std::atomic<int> next{0};
        auto work = [&] {
            for (int i; (i = next++) < count;) fn(i);
        };
        std::vector<std::future<void>> tasks;
        for (int i = 1; i < s.options.threads; ++i) tasks.push_back(std::async(std::launch::async, work));
        work();
        for (auto &task : tasks) task.get();
    }

    // Frames are composited in order. Copies only read pixels outside the masks, which are never written.
    void composite(int t, imaging_result &r) {
        auto &a = frames[t];
        if (std::find(a.mask.begin(), a.mask.end(), 1) == a.mask.end()) return;
        const int width = r.width, height = r.height;
        const size_t area = size_t(width) * height;
        const float sx = float(w) / width, sy = float(h) / height;
        auto working = [&](int x, int y) { return std::array{(x + .5f) * sx - .5f, (y + .5f) * sy - .5f}; };
        auto original = [&](float x, float y) {
            return Sample(width, height, std::clamp((x + .5f) / sx - .5f, 0.f, width - 1.f),
                          std::clamp((y + .5f) / sy - .5f, 0.f, height - 1.f));
        };
        const auto fill =
            w == width && h == height ? a.filled : imaging::resize_rgb(a.filled, w, h, width, height, false);
        auto copies = fill;
        Bytes known(area);
        parallel(height, [&](int row) {
            for (int col = 0; col < width; ++col) {
                const size_t i = size_t(row) * width + col;
                known[i] = !a.mask[i];
                if (known[i]) continue;
                const auto start = working(col, row);
                const auto guide = at(start[0], start[1]);
                float best = std::numeric_limits<float>::infinity();
                for (int d = 0; d < 2; ++d) {
                    auto [x, y] = start;
                    float cost = 0;
                    int j = t, step = d ? 1 : -1;
                    for (int k = 0; k < copy_reach && j + step >= 0 && j + step < length; ++k) {
                        float error = follow(j, d, x, y);
                        if (error < 0) break;
                        j += step;
                        cost += error + .02f;
                        if (cost >= best) break;
                        auto &src = frames[j];
                        auto pixel = original(x, y);
                        if (pixel.masked(src.mask.data())) continue;
                        const auto color = at(x, y);
                        float difference = 0;
                        for (int ch = 0; ch < 3; ++ch)
                            difference +=
                                std::abs(color.get(src.rgb.data() + ch, 3) - guide.get(a.filled.data() + ch, 3));
                        if (difference > 3 * color_tolerance) continue;
                        for (int ch = 0; ch < 3; ++ch)
                            copies[3 * i + ch] = byte(pixel.get(r.image.data() + j * area * 3 + ch, 3));
                        known[i] = 1;
                        best = cost;
                        break;
                    }
                }
            }
        });

        const int radius = std::max(3, height / 135), side = 2 * radius + 1;
        std::vector<int> counts(area), columns(width);
        auto row_counts = [&](int y) { return counts.data() + size_t(std::clamp(y, 0, height - 1)) * width; };
        for (int y = 0; y < height; ++y) {
            auto src = known.data() + size_t(y) * width;
            auto at = [&](int x) { return src[std::clamp(x, 0, width - 1)]; };
            int sum = 0;
            for (int x = -radius; x <= radius; ++x) sum += at(x);
            for (int x = 0; x < width; ++x) {
                row_counts(y)[x] = sum;
                sum += at(x + radius + 1) - at(x - radius);
            }
        }
        for (int y = -radius; y <= radius; ++y)
            for (int x = 0; x < width; ++x) columns[x] += row_counts(y)[x];
        auto out = r.image.data() + t * area * 3;
        for (int row = 0; row < height; ++row) {
            for (int col = 0; col < width; ++col) {
                const size_t i = size_t(row) * width + col;
                if (!a.mask[i]) continue;
                float weight = known[i] ? std::max(0.f, 2.f * columns[col] / (side * side) - 1) : 0;
                float color[3], previous[3], difference = 0;
                for (int ch = 0; ch < 3; ++ch)
                    color[ch] = weight * copies[3 * i + ch] + (1 - weight) * fill[3 * i + ch];
                auto [x, y] = working(col, row);
                weight = 0;
                if (t && follow(t, 0, x, y) >= 0) {
                    auto pixel = original(x, y);
                    for (int ch = 0; ch < 3; ++ch) {
                        previous[ch] = pixel.get(out - area * 3 + ch, 3);
                        difference += std::abs(previous[ch] - color[ch]) / 3;
                    }
                    weight = .5f * std::clamp(2 - 2 * difference / color_tolerance, 0.f, 1.f);
                }
                for (int ch = 0; ch < 3; ++ch)
                    out[3 * i + ch] = byte(weight > 0 ? weight * previous[ch] + (1 - weight) * color[ch] : color[ch]);
            }
            for (int x = 0; x < width; ++x) columns[x] += row_counts(row + radius + 1)[x] - row_counts(row - radius)[x];
        }
    }

    void process(imaging_result &r) {
        if (std::none_of(frames.begin(), frames.end(),
                         [](const Frame &a) { return std::find(a.holes.begin(), a.holes.end(), 1) != a.holes.end(); }))
            return;
        flows();
        if (use_fgt) {
            for (auto &a : frames) pending.push_back(a.holes);
            complete();
            for (int i = 0; i < length; ++i) {
                request.report(.9f + .09f * i / length);
                composite(i, r);
            }
            return;
        }
        const int size = r.width * r.height;
        for (int i = 0; i < length; ++i) {
            request.report(.7f + .1f * i / length);
            propagate(i);
            lama(i);
        }
        for (int i = 0; i < length; ++i) {
            auto &a = frames[i];
            for (int j = 0; j < size; ++j)
                if (a.mask[j]) std::copy_n(a.filled.data() + 3 * j, 3, r.image.data() + (size_t(i) * size + j) * 3);
        }
    }
};
}

void run(imaging_session &session, const imaging_request &request, imaging_result &result) {
    Video(session, request, result).process(result);
}
}
