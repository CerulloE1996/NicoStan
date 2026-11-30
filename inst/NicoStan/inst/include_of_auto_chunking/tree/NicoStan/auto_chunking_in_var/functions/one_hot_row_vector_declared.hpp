#pragma once
//// (what stan/math/prim/fun/one_hot_row_vector.hpp reads to fill itself chunk by chunk; defined in
////  functions/one_hot_row_vector.hpp, agent 056 of the one worker, 25 Nov 2026)
#include <stan/math/prim/fun/Eigen.hpp>

namespace nico {
namespace chunked_functions {

inline Eigen::Map<const Eigen::Matrix<double, 1, -1>> one_hot_row_vector_by_chunks(const int K,
                                                                                   const int k);

}  // namespace chunked_functions
}  // namespace nico
