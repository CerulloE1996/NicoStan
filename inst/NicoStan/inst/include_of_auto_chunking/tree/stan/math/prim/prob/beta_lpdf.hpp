#ifndef STAN_MATH_PRIM_PROB_BETA_LPDF_HPP
#define STAN_MATH_PRIM_PROB_BETA_LPDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/as_value_column_array_or_scalar.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/multiply_log.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * The log of the beta density for the specified scalar(s) given the specified
 * sample stan::math::size(s). y, alpha, or beta can each either be scalar or a
 * vector. Any vector inputs must be the same length.
 *
 * <p> The result log probability is defined to be the sum of
 * the log probabilities for each observation/alpha/beta triple.
 *
 * Prior sample sizes, alpha and beta, must be greater than 0.
 *
 * @tparam T_y type of scalar outcome
 * @tparam T_scale_succ type of prior scale for successes
 * @tparam T_scale_fail type of prior scale for failures
 * @param y (Sequence of) scalar(s).
 * @param alpha (Sequence of) prior sample stan::math::size(s).
 * @param beta (Sequence of) prior sample stan::math::size(s).
 * @return The log of the product of densities.
 */
template <bool propto, typename T_y, typename T_scale_succ,
          typename T_scale_fail,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_scale_succ, T_scale_fail>* = nullptr>
return_type_t<T_y, T_scale_succ, T_scale_fail> beta_lpdf(
    const T_y& y, const T_scale_succ& alpha, const T_scale_fail& beta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/beta_lpdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_scale_succ, T_scale_fail>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, alpha, beta)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)
        && ::nico::chunked_functions::rows_are_read_by_chunks(beta)) {
      return ::nico::chunked_functions::beta_lpdf_by_chunks<propto>(y, alpha, beta);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_scale_succ, T_scale_fail> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  //// (cut SB5: only when stock's body makes something, its own include_summand test; under propto an all-data call
  ////  returns 0 and is never stopped)
  if constexpr (include_summand<propto, T_y, T_scale_succ, T_scale_fail>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("beta_lpdf", static_cast<long>(max_size(y, alpha, beta)));
  }
#endif

  using T_partials_return = partials_return_t<T_y, T_scale_succ, T_scale_fail>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_alpha_ref = ref_type_if_not_constant_t<T_scale_succ>;
  using T_beta_ref = ref_type_if_not_constant_t<T_scale_fail>;
  static constexpr const char* function = "beta_lpdf";
  check_consistent_sizes(function, "Random variable", y,
                         "First shape parameter", alpha,
                         "Second shape parameter", beta);
  if (size_zero(y, alpha, beta)) {
    return 0;
  }

  T_y_ref y_ref = y;
  T_alpha_ref alpha_ref = alpha;
  T_beta_ref beta_ref = beta;

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    using std::log;
    check_positive_finite(function, "First shape parameter", alpha_ref);
    check_positive_finite(function, "Second shape parameter", beta_ref);
    check_bounded(function, "Random variable", y_ref, 0, 1);
    if constexpr (!include_summand<propto, T_y, T_scale_succ, T_scale_fail>::value) {
      return 0;
    }
    const size_t N = max_size(y, alpha, beta);
    scalar_seq_view<std::decay_t<T_y_ref>> y_seq(y_ref);
    scalar_seq_view<std::decay_t<T_alpha_ref>> alpha_seq(alpha_ref);
    scalar_seq_view<std::decay_t<T_beta_ref>> beta_seq(beta_ref);
    auto y_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_y_ref>::value) return y_seq.val(idx);
      else return value_of(y_seq[idx]);
    };
    auto alpha_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_alpha_ref>::value) return alpha_seq.val(idx);
      else return value_of(alpha_seq[idx]);
    };
    auto beta_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_beta_ref>::value) return beta_seq.val(idx);
      else return value_of(beta_seq[idx]);
    };
    auto ops_partials = make_partials_propagator(y_ref, alpha_ref, beta_ref);
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool a_is_vec = is_vector<T_scale_succ>::value;
    constexpr bool b_is_vec = is_vector<T_scale_fail>::value;
    const T_partials_return y_s = y_at(0);
    const T_partials_return a_s = alpha_at(0);
    const T_partials_return b_s = beta_at(0);
    const T_partials_return inv_y_s
        = (!y_is_vec && !is_constant_all<T_y>::value) ? inv(y_s)
                                                      : T_partials_return(0.0);
    const T_partials_return inv_ym1_s
        = (!y_is_vec && !is_constant_all<T_y>::value) ? inv(y_s - 1.0)
                                                      : T_partials_return(0.0);
    constexpr bool need_log_y
        = include_summand<propto, T_y, T_scale_succ>::value
          || (include_summand<propto, T_scale_succ, T_scale_fail>::value
              && !is_constant_all<T_scale_succ>::value);
    constexpr bool need_log1m_y
        = include_summand<propto, T_y, T_scale_fail>::value
          || (include_summand<propto, T_scale_succ, T_scale_fail>::value
              && !is_constant_all<T_scale_fail>::value);
    const T_partials_return log_y_s
        = (!y_is_vec && need_log_y) ? log(y_s) : T_partials_return(0.0);
    const T_partials_return log1m_y_s
        = (!y_is_vec && need_log1m_y) ? log1m(y_s) : T_partials_return(0.0);
    const T_partials_return lg_a_s
        = (!a_is_vec && include_summand<propto, T_scale_succ>::value)
              ? lgamma(a_s)
              : T_partials_return(0.0);
    const T_partials_return lg_b_s
        = (!b_is_vec && include_summand<propto, T_scale_fail>::value)
              ? lgamma(b_s)
              : T_partials_return(0.0);
    constexpr bool ab_scalar = !a_is_vec && !b_is_vec;
    const T_partials_return lg_ab_s
        = (ab_scalar
           && include_summand<propto, T_scale_succ, T_scale_fail>::value)
              ? lgamma(a_s + b_s)
              : T_partials_return(0.0);
    const T_partials_return dig_ab_s
        = (ab_scalar && !is_constant_all<T_scale_succ, T_scale_fail>::value)
              ? digamma(a_s + b_s)
              : T_partials_return(0.0);
    const T_partials_return dig_a_s
        = (!a_is_vec && !is_constant_all<T_scale_succ>::value)
              ? digamma(a_s)
              : T_partials_return(0.0);
    const T_partials_return dig_b_s
        = (!b_is_vec && !is_constant_all<T_scale_fail>::value)
              ? digamma(b_s)
              : T_partials_return(0.0);
    T_partials_return logp(0.0);
    if constexpr (include_summand<propto, T_scale_succ>::value && !a_is_vec) {
      logp -= lg_a_s * N;
    }
    if constexpr (include_summand<propto, T_scale_fail>::value && !b_is_vec) {
      logp -= lg_b_s * N;
    }
    if constexpr (include_summand<propto, T_scale_succ, T_scale_fail>::value
                  && ab_scalar) {
      logp += lg_ab_s * N;
    }
    T_partials_return sum_log_y(0.0);
    T_partials_return sum_log1m_y(0.0);
    T_partials_return sum_dig_ab(0.0);
    T_partials_return sum_dy(0.0);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return y_i = y_is_vec ? y_at(i) : y_s;
      const T_partials_return a_i = a_is_vec ? alpha_at(i) : a_s;
      const T_partials_return b_i = b_is_vec ? beta_at(i) : b_s;
      T_partials_return log_y_i(0.0);
      if constexpr (need_log_y) {
        log_y_i = y_is_vec ? log(y_i) : log_y_s;
        if constexpr (!a_is_vec) {
          sum_log_y += log_y_i;
        }
      }
      T_partials_return log1m_y_i(0.0);
      if constexpr (need_log1m_y) {
        log1m_y_i = y_is_vec ? log1m(y_i) : log1m_y_s;
        if constexpr (!b_is_vec) {
          sum_log1m_y += log1m_y_i;
        }
      }
      if constexpr (include_summand<propto, T_scale_succ>::value && a_is_vec) {
        logp -= lgamma(a_i);
      }
      if constexpr (include_summand<propto, T_scale_fail>::value && b_is_vec) {
        logp -= lgamma(b_i);
      }
      if constexpr (include_summand<propto, T_y, T_scale_succ>::value
                    && a_is_vec) {
        logp += (a_i - 1.0) * log_y_i;
      }
      if constexpr (include_summand<propto, T_y, T_scale_fail>::value
                    && b_is_vec) {
        logp += (b_i - 1.0) * log1m_y_i;
      }
      if constexpr (!is_constant_all<T_y>::value) {
        if constexpr (y_is_vec) {
          const T_partials_return ym1 = y_i - 1.0;
          partials<0>(ops_partials)[i]
              += ((a_i - 1.0) * ym1 + (b_i - 1.0) * y_i) / (y_i * ym1);
        } else {
          sum_dy += (a_i - 1.0) * inv_y_s + (b_i - 1.0) * inv_ym1_s;
        }
      }
      if constexpr (include_summand<propto, T_scale_succ, T_scale_fail>::value) {
        if constexpr (!ab_scalar) {
          logp += lgamma(a_i + b_i);
        }
        if constexpr (!is_constant_all<T_scale_succ, T_scale_fail>::value) {
          if constexpr (ab_scalar) {
            // Both scalar partials computed in O(1) after the loop.
          } else {
            const T_partials_return dig_ab_i = digamma(a_i + b_i);
            if constexpr (!is_constant_all<T_scale_succ>::value) {
              if constexpr (a_is_vec) {
                partials<1>(ops_partials)[i]
                    += log_y_i + dig_ab_i - digamma(a_i);
              } else {
                sum_dig_ab += dig_ab_i;
              }
            }
            if constexpr (!is_constant_all<T_scale_fail>::value) {
              if constexpr (b_is_vec) {
                partials<2>(ops_partials)[i]
                    += log1m_y_i + dig_ab_i - digamma(b_i);
              } else if constexpr (is_constant_all<T_scale_succ>::value
                                   || a_is_vec) {
                sum_dig_ab += dig_ab_i;
              }
            }
          }
        }
      }
    }
    if constexpr (!a_is_vec) {
      if constexpr (include_summand<propto, T_y, T_scale_succ>::value) {
        logp += (a_s - 1.0) * sum_log_y;
      }
      if constexpr (include_summand<propto, T_scale_succ, T_scale_fail>::value
                    && !is_constant_all<T_scale_succ>::value) {
        if constexpr (ab_scalar) {
          partials<1>(ops_partials)[0] += sum_log_y + N * (dig_ab_s - dig_a_s);
        } else {
          partials<1>(ops_partials)[0] += sum_log_y + sum_dig_ab - N * dig_a_s;
        }
      }
    }
    if constexpr (!b_is_vec) {
      if constexpr (include_summand<propto, T_y, T_scale_fail>::value) {
        logp += (b_s - 1.0) * sum_log1m_y;
      }
      if constexpr (include_summand<propto, T_scale_succ, T_scale_fail>::value
                    && !is_constant_all<T_scale_fail>::value) {
        if constexpr (ab_scalar) {
          partials<2>(ops_partials)[0]
              += sum_log1m_y + N * (dig_ab_s - dig_b_s);
        } else {
          partials<2>(ops_partials)[0]
              += sum_log1m_y + sum_dig_ab - N * dig_b_s;
        }
      }
    }
    if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
      partials<0>(ops_partials)[0] += sum_dy;
    }
    return ops_partials.build(logp);
  }
#endif

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) alpha_val = to_ref(as_value_column_array_or_scalar(alpha_ref));
  decltype(auto) beta_val = to_ref(as_value_column_array_or_scalar(beta_ref));

  check_positive_finite(function, "First shape parameter", alpha_val);
  check_positive_finite(function, "Second shape parameter", beta_val);
  check_bounded(function, "Random variable", value_of(y_val), 0, 1);
  if (!include_summand<propto, T_y, T_scale_succ, T_scale_fail>::value) {
    return 0;
  }

  const auto& log_y = to_ref(log(y_val));
  const auto& log1m_y = to_ref(log1m(y_val));

  size_t N = max_size(y, alpha, beta);
  T_partials_return logp(0);
  if (include_summand<propto, T_scale_succ>::value) {
    logp -= sum(lgamma(alpha_val)) * N / max_size(alpha);
  }
  if (include_summand<propto, T_scale_fail>::value) {
    logp -= sum(lgamma(beta_val)) * N / max_size(beta);
  }
  if (include_summand<propto, T_y, T_scale_succ>::value) {
    logp += sum((alpha_val - 1.0) * log_y) * N / max_size(y, alpha);
  }
  if (include_summand<propto, T_y, T_scale_fail>::value) {
    logp += sum((beta_val - 1.0) * log1m_y) * N / max_size(y, beta);
  }

  auto ops_partials = make_partials_propagator(y_ref, alpha_ref, beta_ref);
  if (!is_constant_all<T_y>::value) {
    edge<0>(ops_partials).partials_
        = (alpha_val - 1) / y_val + (beta_val - 1) / (y_val - 1);
  }

  if (include_summand<propto, T_scale_succ, T_scale_fail>::value) {
    const auto& alpha_beta
        = to_ref_if<!is_constant_all<T_scale_succ, T_scale_fail>::value>(
            alpha_val + beta_val);
    logp += sum(lgamma(alpha_beta)) * N / max_size(alpha, beta);
    if (!is_constant_all<T_scale_succ, T_scale_fail>::value) {
      const auto& digamma_alpha_beta
          = to_ref_if < !is_constant_all<T_scale_succ>::value
            && !is_constant_all<T_scale_fail>::value > (digamma(alpha_beta));
      if (!is_constant_all<T_scale_succ>::value) {
        edge<1>(ops_partials).partials_
            = log_y + digamma_alpha_beta - digamma(alpha_val);
      }
      if (!is_constant_all<T_scale_fail>::value) {
        edge<2>(ops_partials).partials_
            = log1m_y + digamma_alpha_beta - digamma(beta_val);
      }
    }
  }
  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(alpha), decltype(beta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta_lpdf>(y, alpha, beta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta_lpdf, propto>(
          [](const auto&... nico_a) { return beta_lpdf<propto>(nico_a...); }, y, alpha, beta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(alpha), decltype(beta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return beta_lpdf<propto>(nico_a...); }(y, alpha, beta));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_scale_succ, typename T_scale_fail>
inline return_type_t<T_y, T_scale_succ, T_scale_fail> beta_lpdf(
    const T_y& y, const T_scale_succ& alpha, const T_scale_fail& beta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (operands its own file takes: straight to beta_lpdf<false>, whose entry runs them chunk by chunk)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_scale_succ, T_scale_fail>::value) {
    return beta_lpdf<false>(y, alpha, beta);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_scale_succ, T_scale_fail> {
#endif

  return beta_lpdf<false>(y, alpha, beta);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(alpha), decltype(beta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta_lpdf>(y, alpha, beta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta_lpdf, false>(
          [](const auto&... nico_a) { return beta_lpdf(nico_a...); }, y, alpha, beta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(alpha), decltype(beta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return beta_lpdf(nico_a...); }(y, alpha, beta));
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
