#pragma once
//// (what stan/math/rev/fun/gp_exp_quad_cov.hpp reads to run itself chunk by chunk; defined in
////  functions/gp_exp_quad_cov.hpp; cov is the caller's matrix of vars, filled in by reference with handles onto the
////  two stores of the evaluation)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/gp_dot_prod_cov_declared.hpp>
#include <vector>

namespace nico {
namespace chunked_functions {

template <typename Cov, typename T_x, typename T_sigma>
Cov gp_exp_quad_cov_by_chunks(const std::vector<T_x>& x,
                              const T_sigma sigma,
                              const stan::math::var length_scale);
//// (agent 087, 25 Nov: the forms of stan/math/prim/fun/gp_exp_quad_cov.hpp, x and x1, x2 data, sigma and l numbers
////  or vars, at least one a var; R the plain matrix of vars stock returns, held over the two stores of the evaluation)
template <typename R, typename T_x, typename T_sigma, typename T_l>
R gp_exp_quad_cov_of_data_points_by_chunks(const std::vector<T_x>& x,
                                           const T_sigma& sigma,
                                           const T_l& length_scale);
template <typename R, typename T_x1, typename T_x2, typename T_sigma, typename T_l>
R gp_exp_quad_cov_of_data_points_by_chunks(const std::vector<T_x1>& x1,
                                           const std::vector<T_x2>& x2,
                                           const T_sigma& sigma,
                                           const T_l& length_scale);

}  // namespace chunked_functions
}  // namespace nico
