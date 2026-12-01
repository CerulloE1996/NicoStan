#ifndef STAN_MATH_PRIM_PROB_SKEW_DOUBLE_EXPONENTIAL_LCCDF_HPP
#define STAN_MATH_PRIM_PROB_SKEW_DOUBLE_EXPONENTIAL_LCCDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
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

/** \ingroup prob_dists
 * Returns the skew double exponential log complementary cumulative density
 * function. Given containers of matching sizes, returns the log sum of
 * probabilities.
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
template <typename T_y, typename T_loc, typename T_scale, typename T_skewness,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_loc, T_scale, T_skewness>* = nullptr>
return_type_t<T_y, T_loc, T_scale, T_skewness> skew_double_exponential_lccdf(
    const T_y& y, const T_loc& mu, const T_scale& sigma,
    const T_skewness& tau) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/skew_double_exponential_lccdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_loc, T_scale, T_skewness>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, mu, sigma, tau)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(mu)
        && ::nico::chunked_functions::rows_are_read_by_chunks(sigma)
        && ::nico::chunked_functions::rows_are_read_by_chunks(tau)) {
      return ::nico::chunked_functions::skew_double_exponential_lccdf_by_chunks(y, mu, sigma, tau);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_scale, T_skewness> {
  if constexpr (!stan::is_constant_all<T_y, T_loc, T_scale, T_skewness>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("skew_double_exponential_lccdf", static_cast<long>(max_size(y, mu, sigma, tau)));
  }
#endif

  static constexpr const char* function = "skew_double_exponential_lccdf";
  using T_partials_return = partials_return_t<T_y, T_loc, T_scale, T_skewness>;
  check_consistent_sizes(function, "Random variable", y, "Location parameter",
                         mu, "Shape parameter", sigma, "Skewness parameter",
                         tau);

//// (the block of staging before the one density design, kept and not compiled: it made N-sized partials on the
////  arena through make_partials_propagator during sampling)
#if 0
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    using T_y_ref = ref_type_if_not_constant_t<T_y>;
    using T_mu_ref = ref_type_if_not_constant_t<T_loc>;
    using T_sigma_ref = ref_type_if_not_constant_t<T_scale>;
    using T_tau_ref = ref_type_if_not_constant_t<T_skewness>;
    T_y_ref y_ref = y;
    T_mu_ref mu_ref = mu;
    T_sigma_ref sigma_ref = sigma;
    T_tau_ref tau_ref = tau;
    check_not_nan(function, "Random variable", y_ref);
    check_finite(function, "Location parameter", mu_ref);
    check_positive_finite(function, "Scale parameter", sigma_ref);
    check_bounded(function, "Skewness parameter", tau_ref, 0.0, 1.0);
    if (size_zero(y, mu, sigma, tau)) {
      return 0.0;
    }
    auto ops_partials
        = make_partials_propagator(y_ref, mu_ref, sigma_ref, tau_ref);
    scalar_seq_view<T_y_ref> y_vec(y_ref);
    scalar_seq_view<T_mu_ref> mu_vec(mu_ref);
    scalar_seq_view<T_sigma_ref> sigma_vec(sigma_ref);
    scalar_seq_view<T_tau_ref> tau_vec(tau_ref);
    const size_t N = max_size(y, mu, sigma, tau);
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool mu_is_vec = is_vector<T_loc>::value;
    constexpr bool sig_is_vec = is_vector<T_scale>::value;
    constexpr bool tau_is_vec = is_vector<T_skewness>::value;
    const T_partials_return y_s
        = !y_is_vec ? value_of(y_vec[0]) : T_partials_return(0.0);
    const T_partials_return mu_s
        = !mu_is_vec ? value_of(mu_vec[0]) : T_partials_return(0.0);
    const T_partials_return sigma_s
        = !sig_is_vec ? value_of(sigma_vec[0]) : T_partials_return(1.0);
    const T_partials_return inv_sigma_s
        = !sig_is_vec ? inv(sigma_s) : T_partials_return(0.0);
    const T_partials_return tau_s
        = !tau_is_vec ? value_of(tau_vec[0]) : T_partials_return(0.5);
    const T_partials_return inv_tau_m1_s
        = !tau_is_vec ? inv(tau_s - 1.0) : T_partials_return(0.0);
    const T_partials_return log1m_tau_s
        = !tau_is_vec ? log1m(tau_s) : T_partials_return(0.0);
    T_partials_return cdf_log(0.0);
    T_partials_return sum_dy(0.0), sum_dmu(0.0), sum_dsig(0.0), sum_dtau(0.0);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return y_dbl = y_is_vec ? value_of(y_vec[i]) : y_s;
      const T_partials_return mu_dbl = mu_is_vec ? value_of(mu_vec[i]) : mu_s;
      const T_partials_return sigma_dbl
          = sig_is_vec ? value_of(sigma_vec[i]) : sigma_s;
      const T_partials_return inv_sigma_i
          = sig_is_vec ? inv(sigma_dbl) : inv_sigma_s;
      const T_partials_return tau_dbl
          = tau_is_vec ? value_of(tau_vec[i]) : tau_s;
      const T_partials_return y_m_mu = y_dbl - mu_dbl;
      const T_partials_return diff_sign = sign(y_m_mu);
      const T_partials_return diff_sign_smaller_0 = step(-diff_sign);
      const T_partials_return abs_diff_y_mu_over_sigma
          = fabs(y_m_mu) * inv_sigma_i;
      const T_partials_return expo
          = (diff_sign_smaller_0 + diff_sign * tau_dbl)
            * abs_diff_y_mu_over_sigma;
      if (y_dbl <= mu_dbl) {
        const T_partials_return exp_m2_expo = exp(-2.0 * expo);
        cdf_log += log1m(tau_dbl * exp_m2_expo);
        if constexpr (!is_constant_all<T_y, T_loc, T_scale, T_skewness>::value) {
          if (y_dbl < mu_dbl) {
            const T_partials_return inv_exp_2_expo_tau
                = exp_m2_expo / (1.0 - tau_dbl * exp_m2_expo);
            const T_partials_return tau_m1_tau = (tau_dbl - 1.0) * tau_dbl;
            const T_partials_return rep_deriv
                = 2.0 * tau_m1_tau * inv_sigma_i * inv_exp_2_expo_tau;
            if constexpr (!is_constant_all<T_y>::value) {
              if constexpr (y_is_vec) partials<0>(ops_partials)[i] += rep_deriv;
              else sum_dy += rep_deriv;
            }
            if constexpr (!is_constant_all<T_loc>::value) {
              if constexpr (mu_is_vec) partials<1>(ops_partials)[i] -= rep_deriv;
              else sum_dmu -= rep_deriv;
            }
            if constexpr (!is_constant_all<T_scale>::value) {
              const T_partials_return dsig
                  = -2.0 * tau_m1_tau * y_m_mu * inv_sigma_i * inv_sigma_i
                    * inv_exp_2_expo_tau;
              if constexpr (sig_is_vec) partials<2>(ops_partials)[i] += dsig;
              else sum_dsig += dsig;
            }
            if constexpr (!is_constant_all<T_skewness>::value) {
              const T_partials_return dtau
                  = -(sigma_dbl + 2.0 * tau_dbl * y_m_mu * diff_sign)
                    * inv_sigma_i * inv_exp_2_expo_tau;
              if constexpr (tau_is_vec) partials<3>(ops_partials)[i] += dtau;
              else sum_dtau += dtau;
            }
          } else {
            const T_partials_return rep_deriv = -2.0 * inv_sigma_i * tau_dbl;
            if constexpr (!is_constant_all<T_y>::value) {
              if constexpr (y_is_vec) partials<0>(ops_partials)[i] += rep_deriv;
              else sum_dy += rep_deriv;
            }
            if constexpr (!is_constant_all<T_loc>::value) {
              if constexpr (mu_is_vec) partials<1>(ops_partials)[i] -= rep_deriv;
              else sum_dmu -= rep_deriv;
            }
            if constexpr (!is_constant_all<T_scale>::value) {
              const T_partials_return dsig = 2.0 * inv_sigma_i * expo;
              if constexpr (sig_is_vec) partials<2>(ops_partials)[i] += dsig;
              else sum_dsig += dsig;
            }
            if constexpr (!is_constant_all<T_skewness>::value) {
              const T_partials_return inv_tm1
                  = tau_is_vec ? inv(tau_dbl - 1.0) : inv_tau_m1_s;
              const T_partials_return dtau
                  = inv_tm1 - 2.0 * inv_sigma_i * y_m_mu;
              if constexpr (tau_is_vec) partials<3>(ops_partials)[i] += dtau;
              else sum_dtau += dtau;
            }
          }
        }
      } else {
        cdf_log += (tau_is_vec ? log1m(tau_dbl) : log1m_tau_s) - 2.0 * expo;
        if constexpr (!is_constant_all<T_y, T_loc, T_scale, T_skewness>::value) {
          const T_partials_return rep_deriv = -2.0 * inv_sigma_i * tau_dbl;
          if constexpr (!is_constant_all<T_y>::value) {
            if constexpr (y_is_vec) partials<0>(ops_partials)[i] += rep_deriv;
            else sum_dy += rep_deriv;
          }
          if constexpr (!is_constant_all<T_loc>::value) {
            if constexpr (mu_is_vec) partials<1>(ops_partials)[i] -= rep_deriv;
            else sum_dmu -= rep_deriv;
          }
          if constexpr (!is_constant_all<T_scale>::value) {
            const T_partials_return dsig = 2.0 * inv_sigma_i * expo;
            if constexpr (sig_is_vec) partials<2>(ops_partials)[i] += dsig;
            else sum_dsig += dsig;
          }
          if constexpr (!is_constant_all<T_skewness>::value) {
            const T_partials_return inv_tm1
                = tau_is_vec ? inv(tau_dbl - 1.0) : inv_tau_m1_s;
            const T_partials_return dtau = inv_tm1 - 2.0 * inv_sigma_i * y_m_mu;
            if constexpr (tau_is_vec) partials<3>(ops_partials)[i] += dtau;
            else sum_dtau += dtau;
          }
        }
      }
    }
    if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
      partials<0>(ops_partials)[0] += sum_dy;
    }
    if constexpr (!is_constant_all<T_loc>::value && !mu_is_vec) {
      partials<1>(ops_partials)[0] += sum_dmu;
    }
    if constexpr (!is_constant_all<T_scale>::value && !sig_is_vec) {
      partials<2>(ops_partials)[0] += sum_dsig;
    }
    if constexpr (!is_constant_all<T_skewness>::value && !tau_is_vec) {
      partials<3>(ops_partials)[0] += sum_dtau;
    }
    return ops_partials.build(cdf_log);
  }
#endif

  auto&& y_ref = to_ref(y);
  auto&& mu_ref = to_ref(mu);
  auto&& sigma_ref = to_ref(sigma);
  auto&& tau_ref = to_ref(tau);

  auto&& y_val = as_value_array_or_scalar(y_ref);
  auto&& mu_val = as_value_array_or_scalar(mu_ref);
  auto&& sigma_val = as_value_array_or_scalar(sigma_ref);
  auto&& tau_val = as_value_array_or_scalar(tau_ref);

  check_not_nan(function, "Random variable", y_val);
  check_finite(function, "Location parameter", mu_val);
  check_positive_finite(function, "Scale parameter", sigma_val);
  check_bounded(function, "Skewness parameter", tau_val, 0.0, 1.0);
  if (size_zero(y, mu, sigma, tau)) {
    return 0.0;
  }

  auto ops_partials
      = make_partials_propagator(y_ref, mu_ref, sigma_ref, tau_ref);

  scalar_seq_view<std::decay_t<decltype(y_val)>> y_vec(y_val);
  scalar_seq_view<std::decay_t<decltype(mu_val)>> mu_vec(mu_val);
  scalar_seq_view<std::decay_t<decltype(sigma_val)>> sigma_vec(sigma_val);
  scalar_seq_view<std::decay_t<decltype(tau_val)>> tau_vec(tau_val);

  const auto N = max_size(y, mu, sigma, tau);
  auto inv_sigma_val = to_ref(inv(sigma_val));
  scalar_seq_view<decltype(inv_sigma_val)> inv_sigma(inv_sigma_val);

  T_partials_return cdf_log(0.0);
  for (int i = 0; i < N; ++i) {
    const T_partials_return y_dbl = y_vec[i];
    const T_partials_return mu_dbl = mu_vec[i];
    const T_partials_return sigma_dbl = sigma_vec[i];
    const T_partials_return tau_dbl = tau_vec[i];

    const T_partials_return y_m_mu = y_dbl - mu_dbl;
    const T_partials_return diff_sign = sign(y_m_mu);
    const T_partials_return diff_sign_smaller_0 = step(-diff_sign);
    const T_partials_return abs_diff_y_mu = fabs(y_m_mu);
    const T_partials_return abs_diff_y_mu_over_sigma
        = abs_diff_y_mu * inv_sigma[i];
    const T_partials_return expo = (diff_sign_smaller_0 + diff_sign * tau_dbl)
                                   * abs_diff_y_mu_over_sigma;
    const T_partials_return inv_exp_2_expo_tau
        = inv(exp(2.0 * (tau_dbl - 1.0) * y_m_mu * inv_sigma[i]) - tau_dbl);
    const T_partials_return tau_m1_tau = (tau_dbl - 1.0) * tau_dbl;

    const T_partials_return rep_deriv
        = y_dbl < mu_dbl ? 2.0 * tau_m1_tau * inv_sigma[i] * inv_exp_2_expo_tau
                         : -2.0 * inv_sigma[i] * tau_dbl;
    const T_partials_return sig_deriv
        = y_dbl < mu_dbl ? -2.0 * tau_m1_tau * y_m_mu * inv_sigma[i]
                               * inv_sigma[i] * inv_exp_2_expo_tau
                         : 2.0 * inv_sigma[i] * expo;
    const T_partials_return skew_deriv
        = y_dbl < mu_dbl ? -(sigma_dbl + 2.0 * tau_dbl * y_m_mu * diff_sign)
                               * inv_sigma[i] * inv_exp_2_expo_tau
                         : 1.0 / (tau_dbl - 1.0) - 2.0 * inv_sigma[i] * y_m_mu;

    if (y_dbl <= mu_dbl) {
      cdf_log += log1m(tau_dbl * exp(-2.0 * expo));
    } else {
      cdf_log += log1m(tau_dbl) - 2.0 * expo;
    }

    if (!is_constant_all<T_y>::value) {
      partials<0>(ops_partials)[i] += rep_deriv;
    }
    if (!is_constant_all<T_loc>::value) {
      partials<1>(ops_partials)[i] -= rep_deriv;
    }
    if (!is_constant_all<T_scale>::value) {
      partials<2>(ops_partials)[i] += sig_deriv;
    }
    if (!is_constant_all<T_skewness>::value) {
      partials<3>(ops_partials)[i] += skew_deriv;
    }
  }
  return ops_partials.build(cdf_log);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(sigma), decltype(tau)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_skew_double_exponential_lccdf>(y, mu, sigma, tau)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_skew_double_exponential_lccdf, false>(
          [](const auto&... nico_a) { return skew_double_exponential_lccdf(nico_a...); }, y, mu, sigma, tau);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(sigma), decltype(tau)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return skew_double_exponential_lccdf(nico_a...); }(y, mu, sigma, tau));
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
