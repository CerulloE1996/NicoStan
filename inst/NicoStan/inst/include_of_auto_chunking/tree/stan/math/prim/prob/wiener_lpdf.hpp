// Original code from which Stan's code is derived:
// Copyright (c) 2013, Joachim Vandekerckhove.
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted
// provided that the following conditions are met:
//
//   * Redistributions of source code must retain the above copyright notice,
//   * this list of conditions and the following disclaimer.
//   * Redistributions in binary form must reproduce the above copyright notice,
//   * this list of conditions and the following disclaimer in the
//   * documentation and/or other materials provided with the distribution.
//   * Neither the name of the University of California, Irvine nor the names
//   * of its contributors may be used to endorse or promote products derived
//   * from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF
// THE POSSIBILITY OF SUCH DAMAGE.

#ifndef STAN_MATH_PRIM_PROB_WIENER_LPDF_HPP
#define STAN_MATH_PRIM_PROB_WIENER_LPDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/wiener_lpdf_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/ceil.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/floor.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <stan/math/prim/fun/sqrt.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/functor/partials_propagator.hpp>
#endif
#include <algorithm>
#include <cmath>
#include <string>

namespace stan {
namespace math {

/** \ingroup prob_dists
 * The log of the first passage time density function for a (Wiener)
 *  drift diffusion model for the given \f$y\f$,
 * boundary separation \f$\alpha\f$, nondecision time \f$\tau\f$,
 * relative bias \f$\beta\f$, and drift rate \f$\delta\f$.
 * \f$\alpha\f$ and \f$\tau\f$ must be greater than 0, and
 * \f$\beta\f$ must be between 0 and 1. \f$y\f$ should contain
 * reaction times in seconds (strictly positive) with
 * upper-boundary responses.
 *
 * @tparam T_y type of scalar
 * @tparam T_alpha type of alpha parameter
 * @tparam T_tau type of tau parameter
 * @tparam T_beta type of beta parameter
 * @tparam T_delta type of delta parameter
 *
 * @param y A scalar variate.
 * @param alpha The boundary separation.
 * @param tau The nondecision time.
 * @param beta The relative bias.
 * @param delta The drift rate.
 * @return The log of the Wiener first passage time density of
 *  the specified arguments.
 */
template <bool propto, typename T_y, typename T_alpha, typename T_tau,
          typename T_beta, typename T_delta>
return_type_t<T_y, T_alpha, T_tau, T_beta, T_delta> wiener_lpdf(
    const T_y& y, const T_alpha& alpha, const T_tau& tau, const T_beta& beta,
    const T_delta& delta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/wiener_lpdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_alpha, T_tau, T_beta, T_delta>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, alpha, beta, tau, delta)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)
        && ::nico::chunked_functions::rows_are_read_by_chunks(tau)
        && ::nico::chunked_functions::rows_are_read_by_chunks(beta)
        && ::nico::chunked_functions::rows_are_read_by_chunks(delta)) {
      return ::nico::chunked_functions::wiener_lpdf_by_chunks<propto>(y, alpha, tau, beta, delta);
    }
  }
  //// (cut SB6 (1) and (2), cdb946f3's 01:0x / 01:1x: the stop inside the body, as gumbel_lpdf's, so a call the
  ////  every_call route below takes is never stopped, and under stock's own include_summand test (:381), so a propto
  ////  all-data call returns 0; it stood before the lambda)
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_alpha, T_tau, T_beta, T_delta> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  if constexpr (include_summand<propto, T_y, T_alpha, T_tau, T_beta, T_delta>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("wiener_lpdf",
                                                                  static_cast<long>(max_size(y, alpha, beta, tau, delta)));
  }
#endif

  using T_return_type = return_type_t<T_y, T_alpha, T_tau, T_beta, T_delta>;
  using T_y_ref = ref_type_t<T_y>;
  using T_alpha_ref = ref_type_t<T_alpha>;
  using T_tau_ref = ref_type_t<T_tau>;
  using T_beta_ref = ref_type_t<T_beta>;
  using T_delta_ref = ref_type_t<T_delta>;
  static constexpr const char* function = "wiener_lpdf";
  check_consistent_sizes(function, "Random variable", y, "Boundary separation",
                         alpha, "A-priori bias", beta, "Nondecision time", tau,
                         "Drift rate", delta);

  T_y_ref y_ref = y;
  T_alpha_ref alpha_ref = alpha;
  T_tau_ref tau_ref = tau;
  T_beta_ref beta_ref = beta;
  T_delta_ref delta_ref = delta;

//// (cut WB3: the whole-vector loop of our own writing, not Stan's own body (A1); kept, never compiled)
#if 0
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    check_positive(function, "Random variable", y_ref);
    check_positive_finite(function, "Boundary separation", alpha_ref);
    check_positive_finite(function, "Nondecision time", tau_ref);
    check_bounded(function, "A-priori bias", beta_ref, 0, 1);
    check_finite(function, "Drift rate", delta_ref);
    if (size_zero(y, alpha, beta, tau, delta)) {
      return 0;
    }
    const size_t N = max_size(y, alpha, beta, tau, delta);
    if (!N) {
      return 0.0;
    }
    scalar_seq_view<T_y_ref> y_vec(y_ref);
    scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
    scalar_seq_view<T_beta_ref> beta_vec(beta_ref);
    scalar_seq_view<T_tau_ref> tau_vec(tau_ref);
    scalar_seq_view<T_delta_ref> delta_vec(delta_ref);
    const size_t N_y_tau = max_size(y, tau);
    for (size_t i = 0; i < N_y_tau; i++) {
      if (y_vec[i] <= tau_vec[i]) {
        std::stringstream msg;
        msg << ", but must be greater than nondecision time = " << tau_vec[i];
        std::string msg_str(msg.str());
        throw_domain_error(function, "Random variable", y_vec[i], " = ",
                           msg_str.c_str());
      }
    }
    if constexpr (!include_summand<propto, T_y, T_alpha, T_tau, T_beta, T_delta>::value) {
      return 0;
    }
    static constexpr double WIENER_ERR = 0.000001;
    static constexpr double PI_TIMES_WIENER_ERR = pi() * WIENER_ERR;
    static constexpr double LOG_PI_LOG_WIENER_ERR = LOG_PI - 6 * LOG_TEN;
    static constexpr double TWO_TIMES_SQRT_TWO_PI_TIMES_WIENER_ERR
        = 2.0 * SQRT_TWO_PI * WIENER_ERR;
    static constexpr double LOG_TWO_OVER_TWO_PLUS_LOG_SQRT_PI
        = LOG_TWO / 2 + LOG_SQRT_PI;
    static constexpr double SQUARE_PI_OVER_TWO = (pi() * pi()) / 2;
    static constexpr double TWO_TIMES_LOG_SQRT_PI = 2.0 * LOG_SQRT_PI;
    auto ops_partials = make_partials_propagator(y_ref, alpha_ref, tau_ref,
                                                 beta_ref, delta_ref);
    constexpr bool need_y = !is_constant_all<T_y>::value;
    constexpr bool need_alpha = !is_constant_all<T_alpha>::value;
    constexpr bool need_tau = !is_constant_all<T_tau>::value;
    constexpr bool need_beta = !is_constant_all<T_beta>::value;
    constexpr bool need_delta = !is_constant_all<T_delta>::value;
    constexpr bool need_any = need_y || need_alpha || need_tau || need_beta || need_delta;
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool alpha_is_vec = is_vector<T_alpha>::value;
    constexpr bool tau_is_vec = is_vector<T_tau>::value;
    constexpr bool beta_is_vec = is_vector<T_beta>::value;
    constexpr bool delta_is_vec = is_vector<T_delta>::value;

    double lp_val = 0.0;
    const double pi_val = pi();
    double sum_dy = 0.0, sum_da = 0.0, sum_dtau = 0.0, sum_db = 0.0, sum_dd = 0.0;
    const double y_s = !y_is_vec ? value_of(y_vec[0]) : 0.0;
    const double a_s = !alpha_is_vec ? value_of(alpha_vec[0]) : 1.0;
    const double inv_a_s = !alpha_is_vec ? (1.0 / a_s) : 1.0;
    const double a2_s = a_s * a_s;
    const double inv_a2_s = inv_a_s * inv_a_s;
    const double log_a2_s = !alpha_is_vec ? std::log(a2_s) : 0.0;
    const double t_s = !tau_is_vec ? value_of(tau_vec[0]) : 0.0;
    const double b_s = !beta_is_vec ? value_of(beta_vec[0]) : 0.0;
    const double omb_s = 1.0 - b_s;
    const double d_s = !delta_is_vec ? value_of(delta_vec[0]) : 0.0;
    const double half_d2_s = 0.5 * d_s * d_s;

    if constexpr (!alpha_is_vec) {
      lp_val -= static_cast<double>(N) * log_a2_s;
    }
    if constexpr (!alpha_is_vec && !beta_is_vec && !delta_is_vec) {
      lp_val += static_cast<double>(N) * (d_s * a_s * omb_s);
    }

    for (size_t i = 0; i < N; i++) {
      const double y_i = y_is_vec ? value_of(y_vec[i]) : y_s;
      const double a_i = alpha_is_vec ? value_of(alpha_vec[i]) : a_s;
      const double inv_a_i = alpha_is_vec ? (1.0 / a_i) : inv_a_s;
      const double a2 = alpha_is_vec ? (a_i * a_i) : a2_s;
      const double inv_a2 = alpha_is_vec ? (inv_a_i * inv_a_i) : inv_a2_s;
      const double t_i = tau_is_vec ? value_of(tau_vec[i]) : t_s;
      const double b_i = beta_is_vec ? value_of(beta_vec[i]) : b_s;
      const double d_i = delta_is_vec ? value_of(delta_vec[i]) : d_s;
      const double half_d2 = delta_is_vec ? (0.5 * d_i * d_i) : half_d2_s;

      const double omb = beta_is_vec ? (1.0 - b_i) : omb_s;
      const double dt = y_i - t_i;
      const double x = dt * inv_a2;
      const double sx = std::sqrt(x);
      const double lx = std::log(x);
      const double oop = sx / pi_val;

      double kl;
      if (PI_TIMES_WIENER_ERR * x < 1.0) {
        kl = std::sqrt(-2.0 * SQRT_PI * (LOG_PI_LOG_WIENER_ERR + lx)) / sx;
        if (kl < oop) {
          kl = oop;
        }
      } else {
        kl = oop;
      }

      double ks;
      const double te0 = TWO_TIMES_SQRT_TWO_PI_TIMES_WIENER_ERR * sx;
      if (te0 < 1.0) {
        ks = 2.0 + sx * std::sqrt(-2.0 * std::log(te0));
        if (ks < sx + 1.0) {
          ks = sx + 1.0;
        }
      } else {
        ks = 2.0;
      }

      double tmp_val = 0.0;
      double dtmp_dx = 0.0;
      double dtmp_domb = 0.0;

      if (ks < kl) {
        const double K = std::ceil(ks);
        const double te1 = (K - 1.0) / 2.0;
        const int k_lo = -static_cast<int>(std::floor(te1));
        const int k_hi = static_cast<int>(std::ceil(te1));
        const double inv_x = 1.0 / x;
        const double inv_2x2 = 0.5 * inv_x * inv_x;
        double s = 0.0;
        double ds_dx = 0.0;
        double ds_domb = 0.0;
        for (int k = k_lo; k <= k_hi; k++) {
          const double w = omb + 2.0 * static_cast<double>(k);
          const double w2 = w * w;
          const double ek = std::exp(-w2 * 0.5 * inv_x);
          const double tk = w * ek;
          s += tk;
          if constexpr (need_any) {
            ds_dx += tk * w2 * inv_2x2;
            ds_domb += ek * (1.0 - w2 * inv_x);
          }
        }
        tmp_val = std::log(s) - LOG_TWO_OVER_TWO_PLUS_LOG_SQRT_PI - 1.5 * lx;
        if constexpr (need_any) {
          const double inv_s = 1.0 / s;
          dtmp_dx = ds_dx * inv_s - 1.5 * inv_x;
          dtmp_domb = ds_domb * inv_s;
        }
      } else {
        const int K = static_cast<int>(std::ceil(kl));
        double s = 0.0;
        double ds_dx = 0.0;
        double ds_domb = 0.0;
        for (int k = 1; k <= K; k++) {
          const double kd = static_cast<double>(k);
          const double k2 = kd * kd;
          const double ek = std::exp(-k2 * SQUARE_PI_OVER_TWO * x);
          const double ang = kd * pi_val * omb;
          const double sk = std::sin(ang);
          const double tk = kd * ek * sk;
          s += tk;
          if constexpr (need_any) {
            ds_dx -= k2 * SQUARE_PI_OVER_TWO * tk;
            ds_domb += k2 * pi_val * ek * std::cos(ang);
          }
        }
        tmp_val = std::log(s) + TWO_TIMES_LOG_SQRT_PI;
        if constexpr (need_any) {
          const double inv_s = 1.0 / s;
          dtmp_dx = ds_dx * inv_s;
          dtmp_domb = ds_domb * inv_s;
        }
      }

      if constexpr (alpha_is_vec || beta_is_vec || delta_is_vec) {
        lp_val += d_i * a_i * omb;
      }
      if constexpr (alpha_is_vec) {
        lp_val -= std::log(a2);
      }
      lp_val += -half_d2 * dt + tmp_val;

      if constexpr (need_any) {
        if constexpr (need_y) {
          const double dy = -half_d2 + dtmp_dx * inv_a2;
          if constexpr (y_is_vec) partials<0>(ops_partials)[i] = dy;
          else sum_dy += dy;
        }
        if constexpr (need_alpha) {
          const double da
              = d_i * omb - 2.0 * inv_a_i * (1.0 + dtmp_dx * x);
          if constexpr (alpha_is_vec) partials<1>(ops_partials)[i] = da;
          else sum_da += da;
        }
        if constexpr (need_tau) {
          const double dtau = half_d2 - dtmp_dx * inv_a2;
          if constexpr (tau_is_vec) partials<2>(ops_partials)[i] = dtau;
          else sum_dtau += dtau;
        }
        if constexpr (need_beta) {
          const double db = -d_i * a_i - dtmp_domb;
          if constexpr (beta_is_vec) partials<3>(ops_partials)[i] = db;
          else sum_db += db;
        }
        if constexpr (need_delta) {
          const double dd = a_i * omb - d_i * dt;
          if constexpr (delta_is_vec) partials<4>(ops_partials)[i] = dd;
          else sum_dd += dd;
        }
      }
    }
    if constexpr (need_y && !y_is_vec) partials<0>(ops_partials)[0] += sum_dy;
    if constexpr (need_alpha && !alpha_is_vec) partials<1>(ops_partials)[0] += sum_da;
    if constexpr (need_tau && !tau_is_vec) partials<2>(ops_partials)[0] += sum_dtau;
    if constexpr (need_beta && !beta_is_vec) partials<3>(ops_partials)[0] += sum_db;
    if constexpr (need_delta && !delta_is_vec) partials<4>(ops_partials)[0] += sum_dd;
    return ops_partials.build(lp_val);
  }
#endif

  check_positive(function, "Random variable", value_of(y_ref));
  check_positive_finite(function, "Boundary separation", value_of(alpha_ref));
  check_positive_finite(function, "Nondecision time", value_of(tau_ref));
  check_bounded(function, "A-priori bias", value_of(beta_ref), 0, 1);
  check_finite(function, "Drift rate", value_of(delta_ref));

  if (size_zero(y, alpha, beta, tau, delta)) {
    return 0;
  }

  T_return_type lp(0.0);

  size_t N = max_size(y, alpha, beta, tau, delta);
  if (!N) {
    return 0.0;
  }

  scalar_seq_view<T_y_ref> y_vec(y_ref);
  scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
  scalar_seq_view<T_beta_ref> beta_vec(beta_ref);
  scalar_seq_view<T_tau_ref> tau_vec(tau_ref);
  scalar_seq_view<T_delta_ref> delta_vec(delta_ref);
  size_t N_y_tau = max_size(y, tau);

  for (size_t i = 0; i < N_y_tau; ++i) {
    if (y_vec[i] <= tau_vec[i]) {
      std::stringstream msg;
      msg << ", but must be greater than nondecision time = " << tau_vec[i];
      std::string msg_str(msg.str());
      throw_domain_error(function, "Random variable", y_vec[i], " = ",
                         msg_str.c_str());
    }
  }

  if (!include_summand<propto, T_y, T_alpha, T_tau, T_beta, T_delta>::value) {
    return 0;
  }

  static constexpr double WIENER_ERR = 0.000001;
  static constexpr double PI_TIMES_WIENER_ERR = pi() * WIENER_ERR;
  static constexpr double LOG_PI_LOG_WIENER_ERR = LOG_PI - 6 * LOG_TEN;
  static constexpr double TWO_TIMES_SQRT_TWO_PI_TIMES_WIENER_ERR
      = 2.0 * SQRT_TWO_PI * WIENER_ERR;
  static constexpr double LOG_TWO_OVER_TWO_PLUS_LOG_SQRT_PI
      = LOG_TWO / 2 + LOG_SQRT_PI;
  // square(pi()) * 0.5
  static constexpr double SQUARE_PI_OVER_TWO = (pi() * pi()) / 2;
  static constexpr double TWO_TIMES_LOG_SQRT_PI = 2.0 * LOG_SQRT_PI;

  for (size_t i = 0; i < N; i++) {
    typename scalar_type<T_beta>::type one_minus_beta = 1.0 - beta_vec[i];
    typename scalar_type<T_alpha>::type alpha2 = square(alpha_vec[i]);
    T_return_type x = (y_vec[i] - tau_vec[i]) / alpha2;
    T_return_type kl, ks, tmp = 0;
    T_return_type k, K;
    T_return_type sqrt_x = sqrt(x);
    T_return_type log_x = log(x);
    T_return_type one_over_pi_times_sqrt_x = 1.0 / pi() * sqrt_x;

    // calculate number of terms needed for large t:
    // if error threshold is set low enough
    if (PI_TIMES_WIENER_ERR * x < 1) {
      // compute bound
      kl = sqrt(-2.0 * SQRT_PI * (LOG_PI_LOG_WIENER_ERR + log_x)) / sqrt_x;
      // ensure boundary conditions met
      kl = (kl > one_over_pi_times_sqrt_x) ? kl : one_over_pi_times_sqrt_x;
    } else {
      kl = one_over_pi_times_sqrt_x;  // set to boundary condition
    }
    // calculate number of terms needed for small t:
    // if error threshold is set low enough
    T_return_type tmp_expr0 = TWO_TIMES_SQRT_TWO_PI_TIMES_WIENER_ERR * sqrt_x;
    if (tmp_expr0 < 1) {
      // compute bound
      ks = 2.0 + sqrt_x * sqrt(-2 * log(tmp_expr0));
      // ensure boundary conditions are met
      T_return_type sqrt_x_plus_one = sqrt_x + 1.0;
      ks = (ks > sqrt_x_plus_one) ? ks : sqrt_x_plus_one;
    } else {     // if error threshold was set too high
      ks = 2.0;  // minimal kappa for that case
    }
    if (ks < kl) {   // small t
      K = ceil(ks);  // round to smallest integer meeting error
      T_return_type tmp_expr1 = (K - 1.0) / 2.0;
      T_return_type tmp_expr2 = ceil(tmp_expr1);
      for (k = -floor(tmp_expr1); k <= tmp_expr2; k++) {
        tmp += (one_minus_beta + 2.0 * k)
               * exp(-(square(one_minus_beta + 2.0 * k)) * 0.5 / x);
      }
      tmp = log(tmp) - LOG_TWO_OVER_TWO_PLUS_LOG_SQRT_PI - 1.5 * log_x;
    } else {         // if large t is better...
      K = ceil(kl);  // round to smallest integer meeting error
      for (k = 1; k <= K; ++k) {
        tmp += k * exp(-(square(k)) * (SQUARE_PI_OVER_TWO * x))
               * sin(k * pi() * one_minus_beta);
      }
      tmp = log(tmp) + TWO_TIMES_LOG_SQRT_PI;
    }

    // convert to f(t|v,a,w) and return result
    lp += delta_vec[i] * alpha_vec[i] * one_minus_beta
          - square(delta_vec[i]) * x * alpha2 / 2.0 - log(alpha2) + tmp;
  }
  return lp;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(alpha), decltype(tau), decltype(beta), decltype(delta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_wiener_lpdf>(y, alpha, tau, beta, delta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_wiener_lpdf, propto>(
          [](const auto&... nico_a) { return wiener_lpdf<propto>(nico_a...); }, y, alpha, tau, beta, delta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(alpha), decltype(tau), decltype(beta), decltype(delta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return wiener_lpdf<propto>(nico_a...); }(y, alpha, tau, beta, delta));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_alpha, typename T_tau, typename T_beta,
          typename T_delta>
inline return_type_t<T_y, T_alpha, T_tau, T_beta, T_delta> wiener_lpdf(
    const T_y& y, const T_alpha& alpha, const T_tau& tau, const T_beta& beta,
    const T_delta& delta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_alpha, T_tau, T_beta, T_delta> {
#endif

  return wiener_lpdf<false>(y, alpha, tau, beta, delta);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(alpha), decltype(tau), decltype(beta), decltype(delta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_wiener_lpdf>(y, alpha, tau, beta, delta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_wiener_lpdf, false>(
          [](const auto&... nico_a) { return wiener_lpdf(nico_a...); }, y, alpha, tau, beta, delta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(alpha), decltype(tau), decltype(beta), decltype(delta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return wiener_lpdf(nico_a...); }(y, alpha, tau, beta, delta));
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
