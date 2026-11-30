#pragma once
//// (what stan/math/prim/fun/gp_matern52_cov.hpp reads to run itself chunk by chunk; defined in
////  functions/gp_matern52_cov.hpp, on the shared route of functions/gp_matern32_cov.hpp)
#include <NicoStan/auto_chunking_in_var/functions/gp_matern32_cov_declared.hpp>

namespace nico {
namespace chunked_functions {

template <typename R, typename T_x, typename T_s, typename T_l>
R gp_matern52_cov_by_chunks(const std::vector<T_x>& x,
                            const T_s& sigma,
                            const T_l& length_scale);

}  // namespace chunked_functions
}  // namespace nico
