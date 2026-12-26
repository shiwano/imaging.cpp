#include "model.hpp"
#include "io/image.hpp"
#include <algorithm>
#include <cmath>

namespace inpaint {
namespace {
using Bytes = std::vector<uint8_t>;
using Field = std::vector<float>;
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

struct Sample {
    int i[4];
    float weight[4];
    Sample(int w, int h, float x, float y) {
        int a = int(x), b = int(y);
        x -= a;
        y -= b;
        i[0] = b * w + a;
        i[1] = i[0] + (a < w - 1);
        i[2] = i[0] + (b < h - 1 ? w : 0);
        i[3] = i[2] + (a < w - 1);
        weight[0] = (1 - x) * (1 - y);
        weight[1] = x * (1 - y);
        weight[2] = (1 - x) * y;
        weight[3] = x * y;
    }
    template <class V> float get(const V *v, int step = 1) const {
        float value = 0;
        for (int k = 0; k < 4; ++k) value += weight[k] * v[step * i[k]];
        return value;
    }
};

uint8_t byte(float v) {
    return uint8_t(std::clamp(v + .5f, 0.f, 255.f));
}

struct Video {
    imaging_session &s;
    const imaging_request &request;
    int w, h, n, length;
    bool fgt;
    std::vector<Frame> frames;

    Video(imaging_session &session, const imaging_request &q, imaging_result &r)
        : s(session), request(q), w(r.width), h(r.height), length(0), fgt(s.model->family == Family::FGT) {
        if (!s.flow_session || q.masks.empty())
            throw std::invalid_argument("video.inpaint requires RAFT Small and masks");
        for (auto &chunk : q.chunks) length += chunk.count;
        size_t size = size_t(w) * h * 3;
        if (size > r.image.max_size() / length) throw std::invalid_argument("video too large");
        r.frame_count = length;
        r.image.resize(size * length);
        frames.resize(length);
        if (fgt) {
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

    template <class Edge, class Boundary>
    bool solve(const std::vector<int> &pixels, Field &values, Edge weight, Boundary rhs) {
        std::vector<double> p(n), r(n), ap(n), solution(n);
        double rr = 0;
        for (int i : pixels) {
            neighbors(i, [&](int j) { r[i] += weight(i, j) * rhs(i, j); });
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
                neighbors(i, [&](int j) { val += weight(i, j) * (p[i] - p[j]); });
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
            if (!solve(pixels, values, [](int, int) { return 1; }, [&](int, int j) { return mask[j] ? 0.f : u[j]; }))
                throw std::runtime_error("flow interpolation failed to converge");
            for (int i : pixels) u[i] = values[i];
        }
    }

    Field infer(int t, Field input) {
        s.prepare(w, h, t, 0);
        auto &net = static_cast<Network &>(*s.plan);
        net.input.swap(input);
        imaging_result out{};
        s.compute(request, {}, out, 0, 0);
        Field{}.swap(net.input);
        return std::move(out.flow);
    }

    void flows() {
        int a = fgt ? 2 * w : w, b = fgt ? 2 * h : h;
        auto &raft = *s.flow_session;
        if (length == 1) return;
        raft.prepare(a, b, 0, 0);
        for (int d = 0; d < 2; ++d) {
            int start = d ? 0 : 1;
            std::vector<Field> raw(length - 1);
            for (int j = 0; j < length - 1; ++j) {
                request.report(.35f * (d + float(j + 1) / length));
                int t = start + j;
                auto &first = frames[t].rgb;
                auto &second = frames[t + (d ? 1 : -1)].rgb;
                Bytes larger_first, larger_second;
                if (fgt) {
                    larger_first = imaging::resize_rgb(first, w, h, a, b, false);
                    larger_second = imaging::resize_rgb(second, w, h, a, b, false);
                }
                auto &src = fgt ? larger_first : first;
                auto &dst = fgt ? larger_second : second;
                imaging_request pair;
                pair.chunks.push_back(
                    {dst.data(), dst.size(), size_t(3 * a), dst.size(), a, b, 1, IMAGING_FRAMES_RGB8});
                raft.plan->configure(*raft.model, pair);
                imaging_result result{};
                raft.compute(request, {src.data(), src.size(), size_t(3 * a), a, b, IMAGING_RGB8}, result, 0, 0);
                auto &flow = raw[j];
                if (!fgt)
                    flow = std::move(result.flow);
                else {
                    flow.resize(n * 2);
                    for (int i = 0; i < n; ++i) {
                        Sample sample(a, b, 2 * (i % w) + .5f, 2 * (i / w) + .5f);
                        for (int k = 0; k < 2; ++k) flow[i + k * n] = sample.get(result.flow.data() + k * a * b) * .5f;
                    }
                }
                if (fgt) frames[t].flow[d] = flow;
                if (std::find(frames[t].expanded.begin(), frames[t].expanded.end(), 1) != frames[t].expanded.end())
                    diffuse(flow, frames[t].expanded);
                if (!fgt) frames[t].flow[d] = std::move(flow);
            }
            if (!fgt) continue;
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

    void propagate(int t) {
        auto &a = frames[t];
        auto unknown = a.holes;
        for (int i = 0; i < n; ++i) {
            if (!a.holes[i]) continue;
            for (int d = 0; d < 2 && unknown[i]; ++d) {
                float x = i % w, y = i / w;
                int j = t, step = d ? 1 : -1;
                for (int k = 0; k < 5 && j + step >= 0 && j + step < length; ++k) {
                    auto &v = frames[j].flow[d];
                    Sample s0(w, h, x, y);
                    float dx = s0.get(v.data()), dy = s0.get(v.data() + n);
                    x += dx;
                    y += dy;
                    if (!(x >= 0 && x <= w - 1 && y >= 0 && y <= h - 1)) break;
                    j += step;
                    auto &src = frames[j];
                    Sample s1(w, h, x, y);
                    auto &inv = src.flow[1 - d];
                    float err = std::hypot(dx + s1.get(inv.data()), dy + s1.get(inv.data() + n));
                    if (!(err < 1.f)) break;
                    if (s1.get(src.holes.data()) > 0) continue;
                    for (int ch = 0; ch < 3; ++ch) a.filled[3 * i + ch] = byte(s1.get(src.rgb.data() + ch, 3));
                    unknown[i] = 0;
                    break;
                }
            }
        }
        pending.push_back(std::move(unknown));
    }

    std::vector<Bytes> pending;

    bool missing(const Frame &a, int i) const {
        return a.holes[i] || (i % w < w - 1 && a.holes[i + 1]) || (i + w < n && a.holes[i + w]);
    }

    void gradients(int t) {
        auto &a = frames[t];
        Bytes absent(n);
        std::vector<std::array<float, 6>> grad(n);
        for (int i = 0; i < n; ++i) {
            if (!missing(a, i)) continue;
            float total = 0;
            for (int d = 0; d < 2; ++d) {
                int j = t, p = i, step = d ? 1 : -1;
                float u = 0, v = 0, ex = 0, ey = 0;
                while (j + step >= 0 && j + step < length) {
                    auto &flow = frames[j].flow[d];
                    float x = p % w + flow[p], y = p / w + flow[n + p];
                    if (!(x >= 0 && x < w - 1 && y >= 0 && y < h - 1)) break;
                    auto &src = frames[j + step];
                    auto &other = src.flow[1 - d];
                    Sample back(w, h, std::nearbyint(32 * x) / 32, std::nearbyint(32 * y) / 32);
                    float dx = std::abs(flow[p] + back.get(other.data()));
                    float dy = std::abs(flow[n + p] + back.get(other.data() + n));
                    if (!(std::hypot(dx, dy) < 5)) break;
                    ex = std::max(ex, dx);
                    ey = std::max(ey, dy);
                    int ix = int(std::nearbyint(x)), iy = int(std::nearbyint(y));
                    if (ix >= w - 1 || iy >= h - 1) break;
                    p = iy * w + ix;
                    j += step;
                    u += x - ix;
                    v += y - iy;
                    if (missing(src, p)) continue;
                    x = std::nearbyint(32 * (ix + u)) / 32;
                    y = std::nearbyint(32 * (iy + v)) / 32;
                    if (x < 0 || x >= w - 1 || y < 0 || y >= h - 1) break;
                    Sample sample(w, h, x, y);
                    float weight = std::exp(-10 * std::hypot(ex, ey));
                    float available = 0;
                    for (int k = 0; k < 4; ++k) {
                        int q = sample.i[k];
                        if (q % w == w - 1 || q + w >= n || missing(src, q)) continue;
                        available += sample.weight[k];
                        for (int ch = 0; ch < 6; ++ch) {
                            int neighbor = q + (ch < 3 ? 1 : w);
                            int delta = src.rgb[3 * neighbor + ch % 3] - src.rgb[3 * q + ch % 3];
                            grad[i][ch] += weight * sample.weight[k] * delta;
                        }
                    }
                    if (!available) continue;
                    total += weight * available;
                    break;
                }
            }
            absent[i] = total == 0;
            if (total)
                for (float &g : grad[i]) g /= total;
        }

        std::vector<int> queue;
        Bytes exterior(n);
        auto visit = [&](int i) {
            if (!absent[i] && !exterior[i]) {
                exterior[i] = 1;
                queue.push_back(i);
            }
        };
        for (int i = 0; i < n; ++i)
            if (i < w || i >= n - w || i % w == 0 || i % w == w - 1) visit(i);
        for (size_t k = 0; k < queue.size(); ++k) neighbors(queue[k], visit);

        auto left = a.holes, right = a.holes;
        for (int i = 0; i < n; ++i)
            if ((i % w && !left[i - 1] && exterior[i - 1]) || (i >= w && !left[i - w] && exterior[i - w])) left[i] = 0;
        for (int i = n - 1; i >= 0; --i)
            if (exterior[i] && ((i % w < w - 1 && !right[i + 1]) || (i + w < n && !right[i + w]))) right[i] = 0;

        auto unknown = a.holes;
        std::vector<int> active;
        Field values(n);
        for (int i = 0; i < n; ++i)
            if (a.holes[i]) {
                active.push_back(i);
                unknown[i] = left[i] && right[i];
            }
        // Interior edges occur in both endpoint equations, boundary edges only once.
        auto weight = [&](int i, int j) {
            if (!exterior[std::min(i, j)]) return 0;
            return a.holes[j] ? 2 : 1;
        };
        for (int ch = 0; ch < 3; ++ch) {
            auto rhs = [&](int i, int j) {
                float g = grad[std::min(i, j)][ch + (std::abs(i - j) == 1 ? 0 : 3)];
                return (a.holes[j] ? 0.f : a.rgb[3 * j + ch]) + (i < j ? -g : g);
            };
            if (!solve(active, values, weight, rhs)) {
                unknown = a.holes;
                break;
            }
            for (int i : active)
                if (!unknown[i]) a.filled[3 * i + ch] = uint8_t(std::clamp(values[i], 0.f, 255.f));
        }
        pending.push_back(std::move(unknown));
    }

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
            request.report(.8f + .19f * center / length);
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

    void process(imaging_result &r) {
        if (std::none_of(frames.begin(), frames.end(),
                         [](const Frame &a) { return std::find(a.holes.begin(), a.holes.end(), 1) != a.holes.end(); }))
            return;
        flows();
        for (int i = 0; i < length; ++i) {
            request.report(.7f + .1f * i / length);
            if (fgt)
                gradients(i);
            else {
                propagate(i);
                lama(i);
            }
        }
        if (fgt) complete();
        int size = r.width * r.height;
        for (int i = 0; i < length; ++i) {
            auto &a = frames[i];
            auto &pixels = a.filled;
            if (w != r.width || h != r.height) pixels = imaging::resize_rgb(pixels, w, h, r.width, r.height, false);
            for (int j = 0; j < size; ++j)
                if (a.mask[j]) std::copy_n(pixels.data() + 3 * j, 3, r.image.data() + (size_t(i) * size + j) * 3);
        }
    }
};
}

void run(imaging_session &session, const imaging_request &request, imaging_result &result) {
    Video(session, request, result).process(result);
}
}
