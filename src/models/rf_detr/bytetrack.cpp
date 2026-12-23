#include "bytetrack.hpp"
#include <algorithm>
#include <climits>
#include <stdexcept>

namespace bytetrack {
namespace {
using Box = std::array<double, 4>;

Box measure(const imaging_detection &d) {
    double w = d.x1 - d.x0, h = d.y1 - d.y0;
    return {d.x0 + w / 2, d.y0 + h / 2, w / h, h};
}

Box box(const Track &t) {
    const auto &a = t.axes;
    double x = a[0].position, y = a[1].position, h = a[3].position, w = a[2].position * h;
    return {x - w / 2, y - h / 2, x + w / 2, y + h / 2};
}

double square(double x) {
    return x * x;
}

// ByteTrack's Kalman covariance splits into independent (position, velocity) blocks.
void predict(Track &t, bool lost) {
    if (lost) t.axes[3].velocity = 0;
    double h = t.axes[3].position;
    for (int i = 0; i < 4; ++i) {
        auto &a = t.axes[i];
        a.position += a.velocity;
        a.variance += 2 * a.covariance + a.velocity_variance + square(i == 2 ? .01 : h / 20);
        a.covariance += a.velocity_variance;
        a.velocity_variance += square(i == 2 ? .00001 : h / 160);
    }
}

void observe(Track &t, const imaging_detection &d, int frame) {
    auto z = measure(d);
    double h = t.axes[3].position;
    for (int i = 0; i < 4; ++i) {
        auto &a = t.axes[i];
        if (frame == t.start) {
            a = {z[i], 0, square(i == 2 ? .01 : z[3] / 10), 0, square(i == 2 ? .00001 : z[3] / 16)};
            continue;
        }
        double s = a.variance + square(i == 2 ? .1 : h / 20);
        double delta = (z[i] - a.position) / s;
        a.position += a.variance * delta;
        a.velocity += a.covariance * delta;
        a.velocity_variance -= square(a.covariance) / s;
        a.covariance -= a.variance * a.covariance / s;
        a.variance -= square(a.variance) / s;
    }
    t.last = frame;
    t.score = d.score;
    t.confirmed = frame == 1 || frame != t.start;
}

// Match cython_bbox's inclusive pixel convention for association only.
double iou(const Box &a, const Box &b) {
    double w = std::min(a[2], b[2]) - std::max(a[0], b[0]) + 1;
    double h = std::min(a[3], b[3]) - std::max(a[1], b[1]) + 1;
    if (w <= 0 || h <= 0) return 0;
    auto area = [](const Box &r) { return (r[2] - r[0] + 1) * (r[3] - r[1] + 1); };
    return w * h / (area(a) + area(b) - w * h);
}

// Rectangular Hungarian assignment with one dummy column per detection at the cost limit.
void associate(const std::vector<Track *> &pool, std::vector<const imaging_detection *> &detections, double limit,
               bool fuse, int frame) {
    if (pool.empty() || detections.empty()) return;
    int n = int(detections.size()), m = int(pool.size()) + n;
    std::vector<double> cost(size_t(n) * pool.size());
    for (int i = 0; i < n; ++i) {
        const auto &d = *detections[i];
        Box b{double(d.x0), double(d.y0), double(d.x1), double(d.y1)};
        for (size_t j = 0; j < pool.size(); ++j)
            cost[i * pool.size() + j] =
                pool[j]->label == d.class_id ? 1 - iou(box(*pool[j]), b) * (fuse ? d.score : 1) : 1;
    }
    std::vector<double> u(n + 1), v(m + 1), slack(m + 1);
    std::vector<int> row(m + 1), previous(m + 1);
    std::vector<bool> used(m + 1);
    for (int i = 1; i <= n; ++i) {
        auto first = cost.begin() + (i - 1) * pool.size();
        if (*std::min_element(first, first + pool.size()) > limit) continue;
        row[0] = i;
        std::fill(slack.begin(), slack.end(), 2);
        std::fill(used.begin(), used.end(), false);
        int col = 0;
        do {
            used[col] = true;
            int r = row[col], next = 0;
            double delta = 2;
            for (int j = 1; j <= m; ++j) {
                if (used[j]) continue;
                double c = j <= m - n ? cost[(r - 1) * pool.size() + j - 1] : (j == m - n + r ? limit : 1);
                double reduced = c - u[r] - v[j];
                if (reduced < slack[j]) {
                    slack[j] = reduced;
                    previous[j] = col;
                }
                if (slack[j] < delta) {
                    delta = slack[j];
                    next = j;
                }
            }
            for (int j = 0; j <= m; ++j) {
                if (used[j]) {
                    u[row[j]] += delta;
                    v[j] -= delta;
                } else
                    slack[j] -= delta;
            }
            col = next;
        } while (row[col]);
        while (col) {
            row[col] = row[previous[col]];
            col = previous[col];
        }
    }
    for (int j = 1; j <= m - n; ++j) {
        if (!row[j]) continue;
        auto &d = detections[row[j] - 1];
        observe(*pool[j - 1], *d, frame);
        d = nullptr;
    }
    detections.erase(std::remove(detections.begin(), detections.end(), nullptr), detections.end());
}
}

void Tracker::reset() {
    frame = last_id = 0;
    tracks.clear();
    output.clear();
}

void Tracker::update(const imaging_detection *data, size_t count) {
    if (frame == INT_MAX) throw std::overflow_error("frame limit exceeded");
    ++frame;
    output.clear();
    std::vector<const imaging_detection *> high, low;
    for (size_t i = 0; i < count; ++i) {
        if (data[i].score > score_threshold)
            high.push_back(data + i);
        else if (data[i].score > .1f && data[i].score < score_threshold)
            low.push_back(data + i);
    }
    std::vector<Track *> pool, pending;
    for (auto &t : tracks) {
        if (t.confirmed) {
            predict(t, t.last < frame - 1);
            pool.push_back(&t);
        } else
            pending.push_back(&t);
    }
    associate(pool, high, .8, true, frame);
    pool.clear();
    for (auto &t : tracks)
        if (t.confirmed && t.last == frame - 1) pool.push_back(&t);
    associate(pool, low, .5, false, frame);
    associate(pending, high, .7, true, frame);
    for (auto d : high) {
        if (d->score < score_threshold + .1f) continue;
        if (last_id == INT_MAX) throw std::overflow_error("track ID limit exceeded");
        tracks.push_back({{}, ++last_id, d->class_id, frame, frame, d->score, false});
        observe(tracks.back(), *d, frame);
    }
    std::vector<bool> remove(tracks.size());
    for (size_t i = 0; i < tracks.size(); ++i) {
        const auto &a = tracks[i];
        if (a.last != frame) {
            if (!a.confirmed || frame - a.last > max_lost_frames) remove[i] = true;
            continue;
        }
        for (size_t j = 0; j < tracks.size(); ++j) {
            const auto &b = tracks[j];
            if (b.last == frame || !b.confirmed || frame - b.last > max_lost_frames || a.label != b.label) continue;
            if (iou(box(a), box(b)) > .85) remove[a.last - a.start > b.last - b.start ? j : i] = true;
        }
    }
    size_t kept = 0;
    for (size_t i = 0; i < tracks.size(); ++i) {
        if (remove[i]) continue;
        const auto &t = tracks[i];
        if (t.confirmed && t.last == frame) {
            auto b = box(t);
            output.push_back({t.id, t.label, float(b[0]), float(b[1]), float(b[2]), float(b[3]), t.score});
        }
        tracks[kept++] = t;
    }
    tracks.resize(kept);
}
}
