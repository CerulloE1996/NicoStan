#ifndef STAN_MATH_PRIM_PROB_RAYLEIGH_LCCDF_HPP
#define STAN_MATH_PRIM_PROB_RAYLEIGH_LCCDF_HPP
#include <NicoStan/auto_chunking_in_var/hooks.hpp>

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/as_array_or_scalar.hpp>
#include <stan/math/prim/fun/as_value_column_array_or_scalar.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>

namespace stan {
namespace math {

#ifdef NICOSTAN_AUTO_CHUNKING
#ifndef NICOSTAN_FALLBACK_OF_NICO_UNHOOKED_RAYLEIGH_LCCDF
#define NICOSTAN_FALLBACK_OF_NICO_UNHOOKED_RAYLEIGH_LCCDF
template <typename... NicoArgs>
inline auto nico_unhooked_rayleigh_lccdf(const NicoArgs&... args) -> decltype(rayleigh_lccdf(args...)) {
  return rayleigh_lccdf(args...);
}
#endif
#endif
template <typename T_y, typename T_scale,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_scale>* = nullptr>
return_type_t<T_y, T_scale> rayleigh_lccdf(const T_y& y, const T_scale& sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_var::hook<::nico::chunked_var::tag_rayleigh_lccdf<0>, decltype(y), decltype(sigma)>::takes_over) {
    if (::nico::chunked_var::hook<::nico::chunked_var::tag_rayleigh_lccdf<0>, decltype(y), decltype(sigma)>::takes_over_now(y, sigma)) {
      return ::nico::chunked_var::hook<::nico::chunked_var::tag_rayleigh_lccdf<0>, decltype(y), decltype(sigma)>::apply(y, sigma);
    }
  }
  {
#endif
  using T_partials_return = partials_return_t<T_y, T_scale>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_sigma_ref = ref_type_if_not_constant_t<T_scale>;
  static constexpr const char* function = "rayleigh_lccdf";
  check_consistent_sizes(function, "Random variable", y, "Scale parameter",
                         sigma);

  T_y_ref y_ref = y;
  T_sigma_ref sigma_ref = sigma;

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) sigma_val = to_ref(as_value_column_array_or_scalar(sigma_ref));

  check_nonnegative(function, "Random variable", y_val);
  check_positive(function, "Scale parameter", sigma_val);

  if (size_zero(y, sigma)) {
    return 0;
  }

  auto ops_partials = make_partials_propagator(y_ref, sigma_ref);

  const auto& inv_sigma
      = to_ref_if<!is_constant_all<T_scale>::value>(inv(sigma_val));
  const auto& y_div_sigma_square
      = to_ref_if<!is_constant_all<T_y>::value>(y_val * inv_sigma * inv_sigma);
  const auto& y_square_div_sigma_square
      = to_ref_if<!is_constant_all<T_scale>::value>(y_val * y_div_sigma_square);
  T_partials_return ccdf_log = -0.5 * sum(y_square_div_sigma_square);

  if (!is_constant_all<T_y>::value) {
    partials<0>(ops_partials) = -y_div_sigma_square;
  }
  if (!is_constant_all<T_scale>::value) {
    partials<1>(ops_partials) = y_square_div_sigma_square * inv_sigma;
  }

  return ops_partials.build(ccdf_log);
#ifdef NICOSTAN_AUTO_CHUNKING
  }
#endif
}

#ifdef NICOSTAN_AUTO_CHUNKING
template <typename T_y, typename T_scale,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_scale>* = nullptr>
return_type_t<T_y, T_scale> nico_unhooked_rayleigh_lccdf(const T_y& y, const T_scale& sigma) {
  using T_partials_return = partials_return_t<T_y, T_scale>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_sigma_ref = ref_type_if_not_constant_t<T_scale>;
  static constexpr const char* function = "rayleigh_lccdf";
  check_consistent_sizes(function, "Random variable", y, "Scale parameter",
                         sigma);

  T_y_ref y_ref = y;
  T_sigma_ref sigma_ref = sigma;

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) sigma_val = to_ref(as_value_column_array_or_scalar(sigma_ref));

  check_nonnegative(function, "Random variable", y_val);
  check_positive(function, "Scale parameter", sigma_val);

  if (size_zero(y, sigma)) {
    return 0;
  }

  auto ops_partials = make_partials_propagator(y_ref, sigma_ref);

  const auto& inv_sigma
      = to_ref_if<!is_constant_all<T_scale>::value>(inv(sigma_val));
  const auto& y_div_sigma_square
      = to_ref_if<!is_constant_all<T_y>::value>(y_val * inv_sigma * inv_sigma);
  const auto& y_square_div_sigma_square
      = to_ref_if<!is_constant_all<T_scale>::value>(y_val * y_div_sigma_square);
  T_partials_return ccdf_log = -0.5 * sum(y_square_div_sigma_square);

  if (!is_constant_all<T_y>::value) {
    partials<0>(ops_partials) = -y_div_sigma_square;
  }
  if (!is_constant_all<T_scale>::value) {
    partials<1>(ops_partials) = y_square_div_sigma_square * inv_sigma;
  }

  return ops_partials.build(ccdf_log);
}
#endif

}  // namespace math
}  // namespace stan
#endif
