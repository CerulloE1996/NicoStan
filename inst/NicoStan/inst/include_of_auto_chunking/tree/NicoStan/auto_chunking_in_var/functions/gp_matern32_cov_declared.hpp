#pragma once
//// (what stan/math/prim/fun/gp_matern32_cov.hpp reads to run itself chunk by chunk; defined in
////  functions/gp_matern32_cov.hpp, which also holds the one route and node of the covariances of data points that
////  functions/gp_matern52_cov.hpp and functions/gp_periodic_cov.hpp share)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <stan/math/prim/meta.hpp>
#include <type_traits>
#include <vector>

namespace nico {
namespace chunked_functions {

//// (the route takes: points x that are data, each a number or a column of numbers; every parameter a number or a var,
////  at least one a var, so the result is a matrix of vars)
template <typename T_x, typename... T_theta>
struct a_gp_covariance_takes {

      using D = std::decay_t<T_x>;
      static constexpr bool value = (std::is_same<D, double>::value
                                     || (stan::is_eigen_col_vector<D>::value
                                         && std::is_same<stan::value_type_t<D>, double>::value
                                         && std::is_same<D, stan::plain_type_t<D>>::value))
                                    && ((std::is_same<std::decay_t<T_theta>, double>::value
                                         || std::is_same<std::decay_t<T_theta>, stan::math::var>::value) && ...)
                                    && (std::is_same<std::decay_t<T_theta>, stan::math::var>::value || ...);

};

//// (R: the plain matrix of vars stock returns, held over the two stores of the evaluation)
template <typename R, typename T_x, typename T_s, typename T_l>
R gp_matern32_cov_by_chunks(const std::vector<T_x>& x,
                            const T_s& sigma,
                            const T_l& length_scale);

}  // namespace chunked_functions
}  // namespace nico
