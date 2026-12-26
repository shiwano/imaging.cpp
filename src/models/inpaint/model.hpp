#pragma once
#include "core/internal.hpp"

namespace inpaint {
struct Network : Graph {
    using Graph::Graph;
    std::vector<float> input;
};
}
