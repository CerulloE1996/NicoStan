#ifndef STAN_MATH_PRIM_PROB_PARETO_LCDF_HPP
#define STAN_MATH_PRIM_PROB_PARETO_LCDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/as_array_or_scalar.hpp>
#include <stan/math/prim/fun/as_value_column_array_or_scalar.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/log.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/log1m.hpp>
#endif
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/promote_scalar.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#endif
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_2_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

template <typename T_y, typename T_scale, typename T_shape,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_scale, T_shape>* = nullptr>
return_type_t<T_y, T_scale, T_shape> pareto_lcdf(const T_y& y,
                                                 const T_scale& y_min,
                                                 const T_shape& alpha) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/pareto_lcdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_scale, T_shape>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, y_min, alpha)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(y_min)
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)) {
      return ::nico::chunked_functions::pareto_lcdf_by_chunks(y, y_min, alpha);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_scale, T_shape> {
#endif

  using T_partials_return = partials_return_t<T_y, T_scale, T_shape>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_y_min_ref = ref_type_if_not_constant_t<T_scale>;
  using T_alpha_ref = ref_type_if_not_constant_t<T_shape>;
  using std::isinf;
  static constexpr const char* function = "pareto_lcdf";
  check_consistent_sizes(function, "Random variable", y, "Scale parameter",
                         y_min, "Shape parameter", alpha);

  if (size_zero(y, y_min, alpha)) {
    return 0;
  }

  T_y_ref y_ref = y;
  T_y_min_ref y_min_ref = y_min;
  T_alpha_ref alpha_ref = alpha;

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) y_min_val = to_ref(as_value_column_array_or_scalar(y_min_ref));
  decltype(auto) alpha_val = to_ref(as_value_column_array_or_scalar(alpha_ref));

  check_nonnegative(function, "Random variable", y_val);
  check_positive_finite(function, "Scale parameter", y_min_val);
  check_positive_finite(function, "Shape parameter", alpha_val);

  auto ops_partials = make_partials_propagator(y_ref, y_min_ref, alpha_ref);

  // Explicit return for extreme values
  // The gradients are technically ill-defined, but treated as zero
  if (sum(promote_scalar<int>(y_val < y_min_val))) {
    return ops_partials.build(negative_infinity());
  }
  if (sum(promote_scalar<int>(isinf(y_val)))) {
    return ops_partials.build(0.0);
  }

  const auto& log_quot
      = to_ref_if<!is_constant_all<T_y, T_scale, T_shape>::value>(
          log(y_min_val / y_val));
  const auto& exp_prod
      = to_ref_if<!is_constant_all<T_y, T_scale, T_shape>::value>(
          exp(alpha_val * log_quot));
  // TODO(Andrew) Further simplify derivatives and log1m_exp below
  T_partials_return P = sum(log1m(exp_prod));

  if (!is_constant_all<T_y, T_scale, T_shape>::value) {
    const auto& common_deriv = to_ref_if<(!is_constant_all<T_y, T_scale>::value
                                          && !is_constant_all<T_shape>::value)>(
        exp_prod / (1 - exp_prod));
    if (!is_constant_all<T_y, T_scale>::value) {
      const auto& y_min_inv = inv(y_min_val);
      auto common_deriv2 = to_ref_if<(!is_constant_all<T_y>::value
                                      && !is_constant_all<T_scale>::value)>(
          -alpha_val * y_min_inv * common_deriv);
      if (!is_constant_all<T_y>::value) {
        partials<0>(ops_partials) = -common_deriv2 * exp(log_quot);
      }
      if (!is_constant_all<T_scale>::value) {
        partials<1>(ops_partials) = std::move(common_deriv2);
      }
    }
    if (!is_constant_all<T_shape>::value) {
      partials<2>(ops_partials) = -common_deriv * log_quot;
    }
  }

  return ops_partials.build(P);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(y_min), decltype(alpha)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_pareto_lcdf>(y, y_min, alpha)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_pareto_lcdf, false>(
          [](const auto&... nico_a) { return pareto_lcdf(nico_a...); }, y, y_min, alpha);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(y_min), decltype(alpha)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return pareto_lcdf(nico_a...); }(y, y_min, alpha));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<T_y, T_scale, T_shape>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("pareto_lcdf", std::max(std::max(::nico::chunked_functions::elements_of_an_operand(y), ::nico::chunked_functions::elements_of_an_operand(y_min)), ::nico::chunked_functions::elements_of_an_operand(alpha)));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

}  // namespace math
}  // namespace stan
#endif
