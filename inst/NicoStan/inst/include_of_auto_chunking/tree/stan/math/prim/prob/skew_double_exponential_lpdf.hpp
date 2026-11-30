#ifndef STAN_MATH_PRIM_PROB_SKEW_DOUBLE_EXPONENTIAL_LPDF_HPP
#define STAN_MATH_PRIM_PROB_SKEW_DOUBLE_EXPONENTIAL_LPDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_value_column_array_or_scalar.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/erf.hpp>
#include <stan/math/prim/fun/erfc.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/log.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/log1m.hpp>
#endif
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>

#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_2_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Returns the skew double exponential log probability density function. Given
 * containers of matching sizes, returns the log sum of densities.
 *
 * @tparam T_y type of real parameter.
 * @tparam T_loc type of location parameter.
 * @tparam T_scale type of scale parameter.
 * @tparam T_skewness type of skewness parameter.
 * @param y real parameter
 * @param mu location parameter
 * @param sigma scale parameter
 * @param tau skewness parameter
 * @return log probability or log sum of probabilities
 * @throw std::domain_error if mu is infinite or sigma is nonpositive or tau is
 *  not bound between 0.0 and 1.0
 * @throw std::invalid_argument if container sizes mismatch
 */
template <bool propto, typename T_y, typename T_loc, typename T_scale,
          typename T_skewness,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_loc, T_scale, T_skewness>* = nullptr>
return_type_t<T_y, T_loc, T_scale, T_skewness> skew_double_exponential_lpdf(
    const T_y& y, const T_loc& mu, const T_scale& sigma,
    const T_skewness& tau) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/skew_double_exponential_lpdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_loc, T_scale, T_skewness>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, mu, sigma, tau)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(mu)
        && ::nico::chunked_functions::rows_are_read_by_chunks(sigma)
        && ::nico::chunked_functions::rows_are_read_by_chunks(tau)) {
      return ::nico::chunked_functions::skew_double_exponential_lpdf_by_chunks<propto>(y, mu, sigma, tau);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_scale, T_skewness> {
  //// (cut SB6 (3): Stan's own whole body never runs above min(50, chunk_size) elements, by any path into it, under
  ////  stock's own include_summand test, so a propto all-data call returns 0)
  if constexpr (include_summand<propto, T_y, T_loc, T_scale, T_skewness>::value) {
    namespace ncf = ::nico::chunked_functions;
    ncf::stop_if_stans_whole_body_would_run("skew_double_exponential_lpdf", std::max(std::max(ncf::elements_of_an_operand(y),
                                                                                               ncf::elements_of_an_operand(mu)),
                                                                                      std::max(ncf::elements_of_an_operand(sigma),
                                                                                               ncf::elements_of_an_operand(tau))));
  }
#endif

  using T_partials_return = partials_return_t<T_y, T_loc, T_scale, T_skewness>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_mu_ref = ref_type_if_not_constant_t<T_loc>;
  using T_sigma_ref = ref_type_if_not_constant_t<T_scale>;
  using T_tau_ref = ref_type_if_not_constant_t<T_skewness>;
  static constexpr const char* function = "skew_double_exponential_lpdf";
  check_consistent_sizes(function, "Random variable", y, "Location parameter",
                         mu, "Shape parameter", sigma, "Skewness parameter",
                         tau);

  T_y_ref y_ref = y;
  T_mu_ref mu_ref = mu;
  T_sigma_ref sigma_ref = sigma;
  T_tau_ref tau_ref = tau;

  if (size_zero(y, mu, sigma, tau)) {
    return 0.0;
  }
  if (!include_summand<propto, T_y, T_loc, T_scale, T_skewness>::value) {
    return 0.0;
  }

  auto ops_partials
      = make_partials_propagator(y_ref, mu_ref, sigma_ref, tau_ref);

//// (the block of staging before the one density design, kept and not compiled: it made N-sized partials on the
////  arena through make_partials_propagator during sampling)
#if 0
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    using std::log;
    check_not_nan(function, "Random variable", y_ref);
    check_finite(function, "Location parameter", mu_ref);
    check_positive_finite(function, "Scale parameter", sigma_ref);
    check_bounded(function, "Skewness parameter", tau_ref, 0.0, 1.0);
    const size_t N = max_size(y, mu, sigma, tau);
    scalar_seq_view<std::decay_t<T_y_ref>> y_seq(y_ref);
    scalar_seq_view<std::decay_t<T_mu_ref>> mu_seq(mu_ref);
    scalar_seq_view<std::decay_t<T_sigma_ref>> sigma_seq(sigma_ref);
    scalar_seq_view<std::decay_t<T_tau_ref>> tau_seq(tau_ref);
    auto y_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_y_ref>::value) return y_seq.val(idx);
      else return value_of(y_seq[idx]);
    };
    auto mu_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_mu_ref>::value) return mu_seq.val(idx);
      else return value_of(mu_seq[idx]);
    };
    auto sigma_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_sigma_ref>::value) return sigma_seq.val(idx);
      else return value_of(sigma_seq[idx]);
    };
    auto tau_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_tau_ref>::value) return tau_seq.val(idx);
      else return value_of(tau_seq[idx]);
    };
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool mu_is_vec = is_vector<T_loc>::value;
    constexpr bool s_is_vec = is_vector<T_scale>::value;
    constexpr bool t_is_vec = is_vector<T_skewness>::value;
    const T_partials_return y_s = !y_is_vec ? y_at(0) : T_partials_return(0.0);
    const T_partials_return mu_s = !mu_is_vec ? mu_at(0) : T_partials_return(0.0);
    const T_partials_return s_s = sigma_at(0);
    const T_partials_return inv_s_s = inv(s_s);
    const T_partials_return log_s_s
        = (!s_is_vec && include_summand<propto, T_scale>::value)
              ? log(s_s)
              : T_partials_return(0.0);
    const T_partials_return t_s = tau_at(0);
    const T_partials_return log_t_s
        = (!t_is_vec && include_summand<propto, T_skewness>::value)
              ? (log(t_s) + log1m(t_s))
              : T_partials_return(0.0);
    const T_partials_return dt_const_s
        = (!t_is_vec && !is_constant_all<T_skewness>::value)
              ? ((1.0 - 2.0 * t_s) / (t_s * (1.0 - t_s)))
              : T_partials_return(0.0);
    T_partials_return logp(0.0);
    if constexpr (include_summand<propto>::value) {
      logp += N * LOG_TWO;
    }
    if constexpr (include_summand<propto, T_scale>::value && !s_is_vec) {
      logp -= log_s_s * N;
    }
    if constexpr (include_summand<propto, T_skewness>::value && !t_is_vec) {
      logp += log_t_s * N;
    }
    T_partials_return sum_expo(0.0);
    T_partials_return sum_dyl(0.0);
    T_partials_return sum_dt(0.0);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return s_i = s_is_vec ? sigma_at(i) : s_s;
      const T_partials_return inv_s_i = s_is_vec ? inv(s_i) : inv_s_s;
      const T_partials_return t_i = t_is_vec ? tau_at(i) : t_s;
      const T_partials_return y_i = y_is_vec ? y_at(i) : y_s;
      const T_partials_return mu_i = mu_is_vec ? mu_at(i) : mu_s;
      const T_partials_return diff = y_i - mu_i;
      const T_partials_return ds = sign(diff);
      const T_partials_return ds_lt_0 = step(-ds);
      const T_partials_return abs_over_s = fabs(diff) * inv_s_i;
      const T_partials_return expo_i = (ds_lt_0 + ds * t_i) * abs_over_s;
      if constexpr (s_is_vec) {
        logp -= 2.0 * expo_i;
        if constexpr (include_summand<propto, T_scale>::value) {
          logp -= log(s_i);
        }
        if constexpr (!is_constant_all<T_scale>::value) {
          partials<2>(ops_partials)[i] += (2.0 * expo_i - 1.0) * inv_s_i;
        }
      } else {
        sum_expo += expo_i;
      }
      if constexpr (include_summand<propto, T_skewness>::value && t_is_vec) {
        logp += log(t_i) + log1m(t_i);
      }
      if constexpr (!is_constant_all<T_y, T_loc>::value) {
        const T_partials_return d_yl
            = 2.0 * (ds_lt_0 + ds * t_i) * ds * inv_s_i;
        if constexpr (!is_constant_all<T_y>::value) {
          if constexpr (y_is_vec) {
            partials<0>(ops_partials)[i] += -d_yl;
          } else {
            sum_dyl += d_yl;
          }
        }
        if constexpr (!is_constant_all<T_loc>::value) {
          if constexpr (mu_is_vec) {
            partials<1>(ops_partials)[i] += d_yl;
          } else if constexpr (is_constant_all<T_y>::value || y_is_vec) {
            sum_dyl += d_yl;
          }
        }
      }
      if constexpr (!is_constant_all<T_skewness>::value) {
        const T_partials_return dt_term = (-2.0 * ds) * abs_over_s;
        if constexpr (t_is_vec) {
          partials<3>(ops_partials)[i]
              += (1.0 - 2.0 * t_i) / (t_i * (1.0 - t_i)) + dt_term;
        } else {
          sum_dt += dt_term;
        }
      }
    }
    if constexpr (!s_is_vec) {
      logp -= 2.0 * sum_expo;
      if constexpr (!is_constant_all<T_scale>::value) {
        partials<2>(ops_partials)[0] += (2.0 * sum_expo - N) * inv_s_s;
      }
    }
    if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
      partials<0>(ops_partials)[0] += -sum_dyl;
    }
    if constexpr (!is_constant_all<T_loc>::value && !mu_is_vec) {
      partials<1>(ops_partials)[0] += sum_dyl;
    }
    if constexpr (!is_constant_all<T_skewness>::value && !t_is_vec) {
      partials<3>(ops_partials)[0] += N * dt_const_s + sum_dt;
    }
    return ops_partials.build(logp);
  }
#endif

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) mu_val = to_ref(as_value_column_array_or_scalar(mu_ref));
  decltype(auto) sigma_val = to_ref(as_value_column_array_or_scalar(sigma_ref));
  decltype(auto) tau_val = to_ref(as_value_column_array_or_scalar(tau_ref));

  check_not_nan(function, "Random variable", y_val);
  check_finite(function, "Location parameter", mu_val);
  check_positive_finite(function, "Scale parameter", sigma_val);
  check_bounded(function, "Skewness parameter", tau_val, 0.0, 1.0);

  const auto& inv_sigma
      = to_ref_if<!is_constant_all<T_scale>::value>(inv(sigma_val));
  const auto& y_m_mu
      = to_ref_if<!is_constant_all<T_y, T_loc>::value>(y_val - mu_val);
  const auto& diff_sign = sign(y_m_mu);

  const auto& diff_sign_smaller_0 = step(-diff_sign);
  const auto& abs_diff_y_mu = fabs(y_m_mu);
  const auto& abs_diff_y_mu_over_sigma = abs_diff_y_mu * inv_sigma;
  const auto& expo = to_ref_if<!is_constant_all<T_skewness>::value>(
      (diff_sign_smaller_0 + diff_sign * tau_val) * abs_diff_y_mu_over_sigma);

  size_t N = max_size(y, mu, sigma, tau);
  T_partials_return logp = -2.0 * sum(expo);

  if (include_summand<propto>::value) {
    logp += N * LOG_TWO;
  }
  if (include_summand<propto, T_scale>::value) {
    logp -= sum(log(sigma_val)) * N / math::size(sigma);
  }
  if (include_summand<propto, T_skewness>::value) {
    logp += sum(log(tau_val) + log1m(tau_val)) * N / math::size(tau);
  }

  if (!is_constant_all<T_y, T_loc>::value) {
    const auto& deriv = to_ref_if<(!is_constant_all<T_y>::value
                                   && !is_constant_all<T_loc>::value)>(
        2.0 * (diff_sign_smaller_0 + diff_sign * tau_val) * diff_sign
        * inv_sigma);
    if (!is_constant_all<T_y>::value) {
      partials<0>(ops_partials) = -deriv;
    }
    if (!is_constant_all<T_loc>::value) {
      partials<1>(ops_partials) = deriv;
    }
  }
  if (!is_constant_all<T_scale>::value) {
    partials<2>(ops_partials) = -inv_sigma + 2.0 * expo * inv_sigma;
  }
  if (!is_constant_all<T_skewness>::value) {
    edge<3>(ops_partials).partials_
        = inv(tau_val) - inv(1.0 - tau_val)
          + (-1.0 * diff_sign) * 2.0 * abs_diff_y_mu_over_sigma;
  }

  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(sigma), decltype(tau)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_skew_double_exponential_lpdf>(y, mu, sigma, tau)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_skew_double_exponential_lpdf, propto>(
          [](const auto&... nico_a) { return skew_double_exponential_lpdf<propto>(nico_a...); }, y, mu, sigma, tau);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(sigma), decltype(tau)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return skew_double_exponential_lpdf<propto>(nico_a...); }(y, mu, sigma, tau));
    } else {
      //// (cut SB6 (3): the stop that stood here is now the lambda's first statement)
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_loc, typename T_scale, typename T_skewness>
return_type_t<T_y, T_loc, T_scale, T_skewness> skew_double_exponential_lpdf(
    const T_y& y, const T_loc& mu, const T_scale& sigma,
    const T_skewness& tau) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (operands its own file takes: straight to skew_double_exponential_lpdf<false>, whose entry runs them chunk by
  ////  chunk)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_loc, T_scale, T_skewness>::value) {
    return skew_double_exponential_lpdf<false>(y, mu, sigma, tau);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_scale, T_skewness> {
#endif

  return skew_double_exponential_lpdf<false>(y, mu, sigma, tau);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(sigma), decltype(tau)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_skew_double_exponential_lpdf>(y, mu, sigma, tau)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_skew_double_exponential_lpdf, false>(
          [](const auto&... nico_a) { return skew_double_exponential_lpdf(nico_a...); }, y, mu, sigma, tau);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(sigma), decltype(tau)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return skew_double_exponential_lpdf(nico_a...); }(y, mu, sigma, tau));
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
