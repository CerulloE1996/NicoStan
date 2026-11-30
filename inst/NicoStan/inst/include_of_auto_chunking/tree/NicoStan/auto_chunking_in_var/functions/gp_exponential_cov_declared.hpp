#pragma once
//// (what stan/math/prim/fun/gp_exponential_cov.hpp reads to run itself chunk by chunk; defined in
////  functions/gp_exponential_cov.hpp (agent 087, 25 Nov))
#include <NicoStan/auto_chunking_in_var/functions/gp_dot_prod_cov_declared.hpp>
#include <vector>

namespace nico {
namespace chunked_functions {

template <typename R, typename T_x, typename T_s, typename T_l>
R gp_exponential_cov_by_chunks(const std::vector<T_x>& x,
                               const T_s& sigma,
                               const T_l& length_scale);
template <typename R, typename T_x1, typename T_x2, typename T_s, typename T_l>
R gp_exponential_cov_by_chunks(const std::vector<T_x1>& x1,
                               const std::vector<T_x2>& x2,
                               const T_s& sigma,
                               const T_l& length_scale);

}  // namespace chunked_functions
}  // namespace nico
