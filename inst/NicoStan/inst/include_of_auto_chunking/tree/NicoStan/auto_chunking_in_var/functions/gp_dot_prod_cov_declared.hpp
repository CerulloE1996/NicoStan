#pragma once
//// (what stan/math/prim/fun/gp_dot_prod_cov.hpp reads to run itself chunk by chunk; defined in
////  functions/gp_dot_prod_cov.hpp, which also holds the two routes that functions/gp_exp_quad_cov.hpp and
////  functions/gp_exponential_cov.hpp share for their cross covariances (agent 087, 25 Nov))
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/gp_matern32_cov_declared.hpp>
#include <vector>

namespace nico {
namespace chunked_functions {

//// (the route takes the cross form when both sets of points are data and every parameter a number or a var, at least
////  one a var: functions/gp_matern32_cov_declared.hpp's test for each set)
template <typename T_x1, typename T_x2, typename... T_theta>
struct a_gp_cross_covariance_takes {

      static constexpr bool value = a_gp_covariance_takes<T_x1, T_theta...>::value
                                    && a_gp_covariance_takes<T_x2, T_theta...>::value;

};

//// (R: the plain matrix of vars stock returns, held over the two stores of the evaluation)
template <typename R, typename T_x, typename T_sigma>
R gp_dot_prod_cov_by_chunks(const std::vector<T_x>& x,
                            const T_sigma& sigma);
template <typename R, typename T_x1, typename T_x2, typename T_sigma>
R gp_dot_prod_cov_by_chunks(const std::vector<T_x1>& x1,
                            const std::vector<T_x2>& x2,
                            const T_sigma& sigma);

}  // namespace chunked_functions
}  // namespace nico
