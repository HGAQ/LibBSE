#pragma once

#include "uniform_qmesh.h"

#include <map>
#include <stdexcept>

namespace libbse
{

// Hole k labels the pair basis. The resonant electron is at k+Q and
// the antiresonant electron at k-Q. All indices refer to the fine mesh.
class ExcitonMomentum
{
    using Point = std::array<double, 3>;
    Point q_{};
    std::vector<int> plus_, minus_;

public:
    ExcitonMomentum() = default;

    ExcitonMomentum(const std::vector<Point> &points, Point q)
    {
        for (double &x : q)
        {
            if (!std::isfinite(x)) throw std::invalid_argument("non-finite bse_q");
            x -= std::floor(x + 0.5);
        }
        // Preserve the original vertical path, including arbitrary k lists.
        if (q == Point{}) return;
        const auto shape = infer_uniform_qmesh(points);
        if (shape[0] == 0)
            throw std::invalid_argument("finite bse_q requires a complete uniform BSE k mesh");
        for (int d = 0; d < 3; ++d)
        {
            q_[d] = std::round(q[d] * shape[d]) / shape[d];
            if (std::abs(q_[d] - q[d]) > 1.e-8 || (q[d] != 0.0 && q_[d] == 0.0))
                throw std::invalid_argument("bse_q is not commensurate with the BSE k mesh");
        }

        // Work relative to one grid point so shifted grids and arbitrary
        // input order give the same permutation. Canonical keys are exact
        // integer mesh indices divided by the corresponding mesh sizes.
        const auto key = [&](Point p, const Point &shift) {
            for (int d = 0; d < 3; ++d) p[d] += shift[d] - points.front()[d];
            return canonical_uniform_q(p, shape);
        };
        std::map<Point, int> index;
        for (int k = 0; k < static_cast<int>(points.size()); ++k)
            if (!index.emplace(key(points[k], {}), k).second)
                throw std::invalid_argument("duplicate BSE k point");
        minus_.assign(points.size(), -1);
        for (int k = 0; k < static_cast<int>(points.size()); ++k)
        {
            const auto it = index.find(key(points[k], q_));
            if (it == index.end() || minus_[it->second] != -1)
                throw std::invalid_argument("bse_q must permute the BSE k mesh");
            plus_.push_back(it->second);
            minus_[it->second] = k;
        }
    }

    bool finite() const { return !plus_.empty(); }
    bool self_inverse() const { return plus_ == minus_; }
    bool same_pair(const ExcitonMomentum &other) const
    {
        return plus_ == other.plus_ || plus_ == other.minus_;
    }
    const Point &q() const { return q_; }
    int plus(int k) const { return finite() ? plus_.at(k) : k; }
    int minus(int k) const { return finite() ? minus_.at(k) : k; }
};

} // namespace libbse
