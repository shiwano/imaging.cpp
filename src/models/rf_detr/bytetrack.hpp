#pragma once
#include "imaging.h"
#include <array>
#include <vector>

namespace bytetrack {
struct Axis {
    double position, velocity, variance, covariance, velocity_variance;
};

struct Track {
    std::array<Axis, 4> axes;
    int id, label, start, last;
    float score;
    bool confirmed;
};

struct Tracker {
    float score_threshold = .5f;
    int max_lost_frames = 30;
    int frame = 0, last_id = 0;
    std::vector<Track> tracks;
    std::vector<imaging_track> output;
    void reset();
    void update(const imaging_detection *data, size_t count);
};
}
