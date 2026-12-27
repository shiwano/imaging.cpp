#pragma once
#include "core/internal.hpp"

namespace fgt {
struct Network : Graph {
    using Graph::Graph;
    std::vector<float> input;
};
}
