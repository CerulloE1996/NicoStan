#pragma once
//// (what stan/math/prim/fun/divide_columns.hpp reads to run itself chunk by chunk; defined in
////  functions/divide_columns.hpp; out is stock's own result, made by stock's own line, filled in place)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <vector>

namespace nico {
namespace chunked_functions {

template <typename T_x, typename T_v>
void divide_columns_by_chunks(const std::vector<Eigen::Matrix<T_x, -1, 1>>& x,
                              const std::vector<T_v>& vec,
                              std::vector<Eigen::Matrix<stan::math::var, -1, 1>>& out);

}  // namespace chunked_functions
}  // namespace nico
