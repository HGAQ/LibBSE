#pragma once

#include "bse_types.h"

#include <memory>

namespace librpa_int
{
class Dataset;
}

namespace libbse
{
class NodeSharedCoulomb;
class NodeSharedCoefficients;

// shared_cut_coulomb: the node-shared cut Coulomb V(q) of read_dataset, if
// the reader kept it there instead of in Dataset::vq_cut. run_bse releases it.
// shared_real_coefficients: the same for the real RI tensors and
// Dataset::cs_data.
void run_bse(const InputParameters &options,
             const std::shared_ptr<librpa_int::Dataset> &dataset,
             NodeSharedCoulomb *shared_cut_coulomb = nullptr,
             NodeSharedCoefficients *shared_real_coefficients = nullptr);

} // namespace libbse
