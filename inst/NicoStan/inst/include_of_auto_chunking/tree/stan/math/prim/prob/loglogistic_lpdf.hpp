#ifndef STAN_MATH_PRIM_PROB_LOGLOGISTIC_LPDF_HPP
#define STAN_MATH_PRIM_PROB_LOGLOGISTIC_LPDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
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
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/loglogistic_lpdf_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * The log of the loglogistic density for the specified scalar(s)
 * given the specified scales(s) and shape(s). y, alpha, or beta
 * can each be either a scalar or a vector. Any vector inputs
 * must be the same length.
 *
 * <p>The result log probability is defined to be the sum of the
 * log probabilities for each observation/scale/shape triple.
 *
 * @tparam T_y type of scalar.
 * @tparam T_scale type of scale parameter.
 * @tparam T_shape type of shape parameter.
 * @param y (Sequence of) scalar(s).
 * @param alpha (Sequence of) scale parameter(s)
 * for the loglogistic distribution.
 * @param beta (Sequence of) shape parameter(s) for the
 * loglogistic distribution.
 * @return The log of the product of the densities.
 * @throw std::domain_error if any of the inputs are not positive and finite.
 */
template <bool propto, typename T_y, typename T_scale, typename T_shape,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_scale, T_shape>* = nullptr>
return_type_t<T_y, T_scale, T_shape> loglogistic_lpdf(const T_y& y,
                                                      const T_scale& alpha,
                                                      const T_shape& beta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/loglogistic_lpdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_scale, T_shape>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, alpha, beta)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)
        && ::nico::chunked_functions::rows_are_read_by_chunks(beta)) {
      return ::nico::chunked_functions::loglogistic_lpdf_by_chunks<propto>(y, alpha, beta);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_scale, T_shape> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("loglogistic_lpdf", static_cast<long>(max_size(y, alpha, beta)));
#endif

  using T_partials_return = partials_return_t<T_y, T_scale, T_shape>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_scale_ref = ref_type_if_not_constant_t<T_scale>;
  using T_shape_ref = ref_type_if_not_constant_t<T_shape>;
  using std::pow;
  static constexpr const char* function = "loglogistic_lpdf";
  check_consistent_sizes(function, "Random variable", y, "Scale parameter",
                         alpha, "Shape parameter", beta);

  T_y_ref y_ref = y;
  T_scale_ref alpha_ref = alpha;
  T_shape_ref beta_ref = beta;

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    using std::log;
    check_positive_finite(function, "Random variable", y_ref);
    check_positive_finite(function, "Scale parameter", alpha_ref);
    check_positive_finite(function, "Shape parameter", beta_ref);
    if (size_zero(y, alpha, beta)) {
      return 0.0;
    }
    if constexpr (!include_summand<propto, T_y, T_scale, T_shape>::value) {
      return 0.0;
    }
    auto ops_partials = make_partials_propagator(y_ref, alpha_ref, beta_ref);
    const size_t N = max_size(y, alpha, beta);
    scalar_seq_view<std::decay_t<T_y_ref>> y_seq(y_ref);
    scalar_seq_view<std::decay_t<T_scale_ref>> alpha_seq(alpha_ref);
    scalar_seq_view<std::decay_t<T_shape_ref>> beta_seq(beta_ref);
    auto y_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_y_ref>::value) return y_seq.val(idx);
      else return value_of(y_seq[idx]);
    };
    auto alpha_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_scale_ref>::value) return alpha_seq.val(idx);
      else return value_of(alpha_seq[idx]);
    };
    auto beta_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_shape_ref>::value) return beta_seq.val(idx);
      else return value_of(beta_seq[idx]);
    };
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool a_is_vec = is_vector<T_scale>::value;
    constexpr bool b_is_vec = is_vector<T_shape>::value;
    constexpr bool ab_scalar = !a_is_vec && !b_is_vec;
    const T_partials_return y_s = y_at(0);
    const T_partials_return inv_y_s
        = (!y_is_vec && !is_constant_all<T_y>::value) ? inv(y_s)
                                                      : T_partials_return(0.0);
    const T_partials_return a_s = alpha_at(0);
    const T_partials_return b_s = beta_at(0);
    const T_partials_return inv_a_s = inv(a_s);
    const T_partials_return log_a_s
        = !a_is_vec ? log(a_s) : T_partials_return(0.0);
    const T_partials_return log_b_s
        = (!b_is_vec && include_summand<propto, T_scale, T_shape>::value)
              ? log(b_s)
              : T_partials_return(0.0);
    const T_partials_return inv_b_s
        = (!b_is_vec && !is_constant_all<T_shape>::value)
              ? inv(b_s)
              : T_partials_return(0.0);
    const T_partials_return log_y_s
        = !y_is_vec ? log(y_s) : T_partials_return(0.0);
    T_partials_return logp(0.0);
    if constexpr (include_summand<propto, T_scale, T_shape>::value
                  && ab_scalar) {
      logp += (log_b_s - b_s * log_a_s) * N;
    }
    T_partials_return sum_log_y(0.0);
    T_partials_return sum_dy(0.0);
    T_partials_return sum_da(0.0);
    T_partials_return sum_db(0.0);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return y_i = y_is_vec ? y_at(i) : y_s;
      const T_partials_return a_i = a_is_vec ? alpha_at(i) : a_s;
      const T_partials_return b_i = b_is_vec ? beta_at(i) : b_s;
      const T_partials_return inv_a_i = a_is_vec ? inv(a_i) : inv_a_s;
      const T_partials_return log_a_i = a_is_vec ? log(a_i) : log_a_s;
      const T_partials_return log_y_i = y_is_vec ? log(y_i) : log_y_s;
      const T_partials_return bm1 = b_i - 1.0;
      const T_partials_return log_y_m_a = log_y_i - log_a_i;
      const T_partials_return y_div_a_pb = exp(b_i * log_y_m_a);
      const T_partials_return l1_arg = 1.0 + y_div_a_pb;
      if constexpr (b_is_vec) {
        logp += bm1 * log_y_i;
      } else {
        sum_log_y += log_y_i;
      }
      logp -= 2.0 * log(l1_arg);
      if constexpr (include_summand<propto, T_scale, T_shape>::value
                    && !ab_scalar) {
        const T_partials_return log_b_i = b_is_vec ? log(b_i) : log_b_s;
        logp += log_b_i - b_i * log_a_i;
      }
      if constexpr (!is_constant_all<T_y, T_scale, T_shape>::value) {
        const T_partials_return two_p_over_l1 = 2.0 * y_div_a_pb / l1_arg;
        if constexpr (!is_constant_all<T_y, T_scale>::value) {
          const T_partials_return two_b_p = b_i * two_p_over_l1;
          if constexpr (!is_constant_all<T_y>::value) {
            if constexpr (y_is_vec) {
              partials<0>(ops_partials)[i] += (bm1 - two_b_p) / y_i;
            } else {
              sum_dy += (bm1 - two_b_p) * inv_y_s;
            }
          }
          if constexpr (!is_constant_all<T_scale>::value) {
            if constexpr (a_is_vec) {
              partials<1>(ops_partials)[i] += (two_b_p - b_i) * inv_a_i;
            } else {
              sum_da += two_b_p - b_i;
            }
          }
        }
        if constexpr (!is_constant_all<T_shape>::value) {
          const T_partials_return db_term = log_y_m_a * (1.0 - two_p_over_l1);
          if constexpr (b_is_vec) {
            partials<2>(ops_partials)[i] += inv(b_i) + db_term;
          } else {
            sum_db += db_term;
          }
        }
      }
    }
    if constexpr (!b_is_vec) {
      logp += (b_s - 1.0) * sum_log_y;
    }
    if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
      partials<0>(ops_partials)[0] += sum_dy;
    }
    if constexpr (!is_constant_all<T_scale>::value && !a_is_vec) {
      partials<1>(ops_partials)[0] += sum_da * inv_a_s;
    }
    if constexpr (!is_constant_all<T_shape>::value && !b_is_vec) {
      partials<2>(ops_partials)[0] += N * inv_b_s + sum_db;
    }
    return ops_partials.build(logp);
  }
#endif

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) alpha_val = to_ref(as_value_column_array_or_scalar(alpha_ref));
  decltype(auto) beta_val = to_ref(as_value_column_array_or_scalar(beta_ref));

  check_positive_finite(function, "Random variable", y_val);
  check_positive_finite(function, "Scale parameter", alpha_val);
  check_positive_finite(function, "Shape parameter", beta_val);

  if (size_zero(y, alpha, beta)) {
    return 0.0;
  }
  if (!include_summand<propto, T_y, T_scale, T_shape>::value) {
    return 0.0;
  }

  auto ops_partials = make_partials_propagator(y_ref, alpha_ref, beta_ref);

  const auto& inv_alpha
      = to_ref_if<!is_constant_all<T_y, T_scale>::value>(inv(alpha_val));
  const auto& y_div_alpha
      = to_ref_if<!is_constant_all<T_shape>::value>(y_val * inv_alpha);
  const auto& y_div_alpha_pow_beta
      = to_ref_if<!is_constant_all<T_shape>::value>(pow(y_div_alpha, beta_val));
  const auto& log1_arg
      = to_ref_if<!is_constant_all<T_y, T_scale, T_shape>::value>(
          1 + y_div_alpha_pow_beta);
  const auto& log_y = to_ref_if<!is_constant_all<T_shape>::value>(log(y_val));
  const auto& log_alpha
      = to_ref_if<include_summand<propto, T_scale, T_shape>::value>(
          log(alpha_val));
  const auto& beta_minus_one
      = to_ref_if<(include_summand<propto, T_scale, T_shape>::value
                   || !is_constant_all<T_y>::value)>(beta_val - 1.0);

  size_t N = max_size(y, alpha, beta);
  size_t N_alpha_beta = max_size(alpha, beta);

  T_partials_return logp = sum(beta_minus_one * log_y - 2.0 * log(log1_arg));

  if (include_summand<propto, T_scale, T_shape>::value) {
    logp += sum(N * (log(beta_val) - log_alpha - beta_minus_one * log_alpha)
                / N_alpha_beta);
  }

  if (!is_constant_all<T_y, T_scale, T_shape>::value) {
    const auto& two_inv_log1_arg
        = to_ref_if<!is_constant_all<T_y>::value
                        + !is_constant_all<T_scale>::value
                        + !is_constant_all<T_shape>::value
                    >= 2>(2.0 * inv(log1_arg));
    if (!is_constant_all<T_y, T_scale>::value) {
      const auto& y_pow_beta = to_ref_if<!is_constant_all<T_y, T_scale>::value>(
          pow(y_val, beta_val));
      const auto& inv_alpha_pow_beta
          = to_ref_if < !is_constant_all<T_y>::value
            && !is_constant_all<T_scale>::value > (pow(inv_alpha, beta_val));

      if (!is_constant_all<T_y>::value) {
        const auto& inv_y = inv(y_val);
        const auto& y_deriv = beta_minus_one * inv_y
                              - two_inv_log1_arg
                                    * (beta_val * inv_alpha_pow_beta)
                                    * y_pow_beta * inv_y;
        partials<0>(ops_partials) = y_deriv;
      }
      if (!is_constant_all<T_scale>::value) {
        const auto& alpha_deriv = -beta_val * inv_alpha
                                  - two_inv_log1_arg * y_pow_beta * (-beta_val)
                                        * inv_alpha_pow_beta * inv_alpha;
        partials<1>(ops_partials) = alpha_deriv;
      }
    }
    if (!is_constant_all<T_shape>::value) {
      const auto& beta_deriv
          = (1.0 * inv(beta_val)) + log_y - log_alpha
            - two_inv_log1_arg * y_div_alpha_pow_beta * log(y_div_alpha);
      partials<2>(ops_partials) = beta_deriv;
    }
  }
  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(alpha), decltype(beta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_loglogistic_lpdf>(y, alpha, beta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_loglogistic_lpdf, propto>(
          [](const auto&... nico_a) { return loglogistic_lpdf<propto>(nico_a...); }, y, alpha, beta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(alpha), decltype(beta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return loglogistic_lpdf<propto>(nico_a...); }(y, alpha, beta));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_scale, typename T_shape>
inline return_type_t<T_y, T_scale, T_shape> loglogistic_lpdf(
    const T_y& y, const T_scale& alpha, const T_shape& beta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (operands its own file takes: straight to loglogistic_lpdf<false>, whose entry runs them chunk by chunk)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_scale, T_shape>::value) {
    return loglogistic_lpdf<false>(y, alpha, beta);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_scale, T_shape> {
#endif

  return loglogistic_lpdf<false>(y, alpha, beta);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(alpha), decltype(beta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_loglogistic_lpdf>(y, alpha, beta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_loglogistic_lpdf, false>(
          [](const auto&... nico_a) { return loglogistic_lpdf(nico_a...); }, y, alpha, beta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(alpha), decltype(beta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return loglogistic_lpdf(nico_a...); }(y, alpha, beta));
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
