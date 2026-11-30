#ifndef STAN_MATH_PRIM_PROB_LOGLOGISTIC_CDF_HPP
#define STAN_MATH_PRIM_PROB_LOGLOGISTIC_CDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/as_array_or_scalar.hpp>
#include <stan/math/prim/fun/as_value_column_array_or_scalar.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <stan/math/prim/fun/promote_scalar.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#endif
#include <cmath>
#include <iostream>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/loglogistic_cdf_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * The loglogistic cumulative distribution function for the specified
 * scalar(s) given the specified scales(s) and shape(s). y, alpha, or
 * beta can each be either a scalar or a vector. Any vector inputs
 * must be the same length.
 *
 *
 * @tparam T_y type of scalar.
 * @tparam T_scale type of scale parameter.
 * @tparam T_shape type of shape parameter.
 * @param y (Sequence of) scalar(s).
 * @param alpha (Sequence of) scale parameter(s)
 * for the loglogistic distribution.
 * @param beta (Sequence of) shape parameter(s) for the
 * loglogistic distribution.
 * @return The loglogistic cdf evaluated at the specified arguments.
 * @throw std::domain_error if any of the inputs are not positive or
 * if and of the parameters are not finite.
 */
template <typename T_y, typename T_scale, typename T_shape,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_scale, T_shape>* = nullptr>
return_type_t<T_y, T_scale, T_shape> loglogistic_cdf(const T_y& y,
                                                     const T_scale& alpha,
                                                     const T_shape& beta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/loglogistic_cdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_scale, T_shape>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, alpha, beta)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)
        && ::nico::chunked_functions::rows_are_read_by_chunks(beta)) {
      return ::nico::chunked_functions::loglogistic_cdf_by_chunks(y, alpha, beta);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("loglogistic_cdf",
                                                               static_cast<long>(max_size(y, alpha, beta)));
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_scale, T_shape> {
#endif

  using T_partials_return = partials_return_t<T_y, T_scale, T_shape>;
  using T_y_ref = ref_type_t<T_y>;
  using T_alpha_ref = ref_type_t<T_scale>;
  using T_beta_ref = ref_type_t<T_shape>;
  using std::pow;
  static constexpr const char* function = "loglogistic_cdf";
  check_consistent_sizes(function, "Random variable", y, "Scale parameter",
                         alpha, "Shape parameter", beta);
  T_y_ref y_ref = y;
  T_alpha_ref alpha_ref = alpha;
  T_beta_ref beta_ref = beta;

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    check_nonnegative(function, "Random variable", y_ref);
    check_positive_finite(function, "Scale parameter", alpha_ref);
    check_positive_finite(function, "Shape parameter", beta_ref);
    if (size_zero(y, alpha, beta)) {
      return 1.0;
    }
    auto ops_partials = make_partials_propagator(y_ref, alpha_ref, beta_ref);
    scalar_seq_view<T_y_ref> y_vec(y_ref);
    scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
    scalar_seq_view<T_beta_ref> beta_vec(beta_ref);
    const size_t N = max_size(y, alpha, beta);
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool a_is_vec = is_vector<T_scale>::value;
    constexpr bool b_is_vec = is_vector<T_shape>::value;
    const T_partials_return y_s
        = !y_is_vec ? value_of(y_vec[0]) : T_partials_return(0.0);
    if constexpr (!y_is_vec) {
      if (y_s == 0) {
        return ops_partials.build(0.0);
      }
    } else {
      for (size_t i = 0; i < stan::math::size(y); i++) {
        if (value_of(y_vec[i]) == 0) {
          return ops_partials.build(0.0);
        }
      }
    }
    const T_partials_return inv_y_s
        = !y_is_vec ? inv(y_s) : T_partials_return(0.0);
    const T_partials_return a_s
        = !a_is_vec ? value_of(alpha_vec[0]) : T_partials_return(0.0);
    const T_partials_return inv_a_s
        = !a_is_vec ? inv(a_s) : T_partials_return(0.0);
    const T_partials_return b_s
        = !b_is_vec ? value_of(beta_vec[0]) : T_partials_return(0.0);
    T_partials_return cdf(1.0);
    T_partials_return sum_dy(0.0), sum_da(0.0), sum_db(0.0);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return y_i = y_is_vec ? value_of(y_vec[i]) : y_s;
      const T_partials_return inv_y = y_is_vec ? inv(y_i) : inv_y_s;
      const T_partials_return alpha_i = a_is_vec ? value_of(alpha_vec[i]) : a_s;
      const T_partials_return inv_alpha = a_is_vec ? inv(alpha_i) : inv_a_s;
      const T_partials_return beta_i = b_is_vec ? value_of(beta_vec[i]) : b_s;
      const T_partials_return alpha_div_y = alpha_i * inv_y;
      const T_partials_return alpha_div_y_pow_beta = pow(alpha_div_y, beta_i);
      const T_partials_return prod_all = 1.0 / (1.0 + alpha_div_y_pow_beta);
      cdf *= prod_all;
      if constexpr (!is_constant_all<T_y, T_scale, T_shape>::value) {
        if constexpr (!is_constant_all<T_y, T_scale>::value) {
          const T_partials_return alpha_div_times_beta
              = alpha_div_y_pow_beta * beta_i * prod_all;
          if constexpr (!is_constant_all<T_y>::value) {
            const T_partials_return dy = alpha_div_times_beta * inv_y;
            if constexpr (y_is_vec) partials<0>(ops_partials)[i] += dy;
            else sum_dy += dy;
          }
          if constexpr (!is_constant_all<T_scale>::value) {
            const T_partials_return da = -alpha_div_times_beta * inv_alpha;
            if constexpr (a_is_vec) partials<1>(ops_partials)[i] += da;
            else sum_da += da;
          }
        }
        if constexpr (!is_constant_all<T_shape>::value) {
          const T_partials_return db
              = -multiply_log(alpha_div_y_pow_beta, alpha_div_y) * prod_all;
          if constexpr (b_is_vec) partials<2>(ops_partials)[i] += db;
          else sum_db += db;
        }
      }
    }
    if constexpr (!is_constant_all<T_y>::value) {
      if constexpr (y_is_vec) {
        for (size_t i = 0; i < stan::math::size(y); i++)
          partials<0>(ops_partials)[i] *= cdf;
      } else {
        partials<0>(ops_partials)[0] += sum_dy * cdf;
      }
    }
    if constexpr (!is_constant_all<T_scale>::value) {
      if constexpr (a_is_vec) {
        for (size_t i = 0; i < stan::math::size(alpha); i++)
          partials<1>(ops_partials)[i] *= cdf;
      } else {
        partials<1>(ops_partials)[0] += sum_da * cdf;
      }
    }
    if constexpr (!is_constant_all<T_shape>::value) {
      if constexpr (b_is_vec) {
        for (size_t i = 0; i < stan::math::size(beta); i++)
          partials<2>(ops_partials)[i] *= cdf;
      } else {
        partials<2>(ops_partials)[0] += sum_db * cdf;
      }
    }
    return ops_partials.build(cdf);
  }
#endif

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) alpha_val = to_ref(as_value_column_array_or_scalar(alpha_ref));
  decltype(auto) beta_val = to_ref(as_value_column_array_or_scalar(beta_ref));

  check_nonnegative(function, "Random variable", y_val);
  check_positive_finite(function, "Scale parameter", alpha_val);
  check_positive_finite(function, "Shape parameter", beta_val);

  if (size_zero(y, alpha, beta)) {
    return 1.0;
  }

  auto ops_partials = make_partials_propagator(y_ref, alpha_ref, beta_ref);

  if (sum(promote_scalar<int>(y_val == 0))) {
    return ops_partials.build(0.0);
  }

  const auto& alpha_div_y
      = to_ref_if<!is_constant_all<T_shape>::value>(alpha_val / y_val);
  const auto& alpha_div_y_pow_beta
      = to_ref_if<!is_constant_all<T_y, T_scale, T_shape>::value>(
          pow(alpha_div_y, beta_val));
  const auto& prod_all
      = to_ref_if<!is_constant_all<T_y, T_scale, T_shape>::value>(
          1 / (1 + alpha_div_y_pow_beta));

  T_partials_return cdf = prod(prod_all);

  if (!is_constant_all<T_y, T_scale, T_shape>::value) {
    const auto& prod_all_sq = to_ref_if<!is_constant_all<T_y>::value
                                            + !is_constant_all<T_scale>::value
                                            + !is_constant_all<T_shape>::value
                                        >= 2>(square(prod_all));
    const auto& cdf_div_elt = to_ref_if<!is_constant_all<T_y>::value
                                            + !is_constant_all<T_scale>::value
                                            + !is_constant_all<T_shape>::value
                                        >= 2>(cdf / prod_all);
    if (!is_constant_all<T_y, T_scale>::value) {
      const auto& alpha_div_times_beta = to_ref_if<
          !is_constant_all<T_y>::value + !is_constant_all<T_scale>::value == 2>(
          alpha_div_y_pow_beta * beta_val);
      if (!is_constant_all<T_y>::value) {
        const auto& y_deriv = alpha_div_times_beta / y_val * prod_all_sq;
        partials<0>(ops_partials) = y_deriv * cdf_div_elt;
      }
      if (!is_constant_all<T_scale>::value) {
        const auto& alpha_deriv
            = -alpha_div_times_beta / alpha_val * prod_all_sq;
        partials<1>(ops_partials) = alpha_deriv * cdf_div_elt;
      }
    }
    if (!is_constant_all<T_shape>::value) {
      const auto& beta_deriv
          = -multiply_log(alpha_div_y_pow_beta, alpha_div_y) * prod_all_sq;
      partials<2>(ops_partials) = beta_deriv * cdf_div_elt;
    }
  }

  return ops_partials.build(cdf);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(alpha), decltype(beta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_loglogistic_cdf>(y, alpha, beta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_loglogistic_cdf, false>(
          [](const auto&... nico_a) { return loglogistic_cdf(nico_a...); }, y, alpha, beta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(alpha), decltype(beta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return loglogistic_cdf(nico_a...); }(y, alpha, beta));
    } else {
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
