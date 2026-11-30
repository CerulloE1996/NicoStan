#ifndef STAN_MATH_PRIM_PROB_VON_MISES_LCCDF_HPP
#define STAN_MATH_PRIM_PROB_VON_MISES_LCCDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/fun/constants.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/modified_bessel_first_kind.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/von_mises_lccdf_declared.hpp>
#endif
#include <stan/math/prim/prob/von_mises_cdf.hpp>
#include <cmath>

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Calculates the log of the complement of the cumulative distribution
 * function of the von Mises distribution:
 *
 * \f$VonMisesLCCDF(x, \mu, \kappa) = \log ( 1.0 - \frac{1}{2\pi I_0(\kappa)}
 * \int_{-\pi}^x\f$ \f$e^{\kappa cos(t - \mu)} dt )\f$
 *
 * where
 *
 * \f$x \in [-\pi, \pi]\f$, \f$\mu \in \mathbb{R}\f$,
 * and \f$\kappa \in \mathbb{R}^+\f$.
 *
 * @param x Variate on the interval \f$[-pi, pi]\f$
 * @param mu The mean of the distribution
 * @param k The inverse scale of the distriubtion
 * @return The log of the von Mises cdf evaluated at the specified arguments
 * @tparam T_x Type of x
 * @tparam T_mu Type of mean parameter
 * @tparam T_k Type of inverse scale parameter
 */
template <typename T_x, typename T_mu, typename T_k>
inline return_type_t<T_x, T_mu, T_k> von_mises_lccdf(const T_x& x,
                                                     const T_mu& mu,
                                                     const T_k& k) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/von_mises_lccdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_x, T_mu, T_k>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(x, mu, k)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(x)
        && ::nico::chunked_functions::rows_are_read_by_chunks(mu)
        && ::nico::chunked_functions::rows_are_read_by_chunks(k)) {
      return ::nico::chunked_functions::von_mises_lccdf_by_chunks(x, mu, k);
    }
  }
  //// (cut SB6 (2), cdb946f3's 01:0x: the stop inside the body, as gumbel_lpdf's, so a call the every_call route
  ////  below takes is never stopped; it stood before the lambda)
  auto nico_body_of_the_call = [&]() -> return_type_t<T_x, T_mu, T_k> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("von_mises_lccdf",
                                                                static_cast<long>(max_size(x, mu, k)));
#endif

  using internal::von_mises_cdf_centered;
  const double pi = stan::math::pi();

  using T_return = return_type_t<T_x, T_mu, T_k>;
  using T_x_ref = ref_type_t<T_x>;
  using T_mu_ref = ref_type_t<T_mu>;
  using T_k_ref = ref_type_t<T_k>;
  static char const* function = "von_mises_lccdf";
  check_consistent_sizes(function, "Random variable", x, "Location parameter",
                         mu, "Scale parameter", k);

  T_x_ref x_ref = x;
  T_mu_ref mu_ref = mu;
  T_k_ref k_ref = k;

//// (agent 098, A1, #2's ruling 21:44: this in-body block of hand partials is kept under the never-defined macro,
////  never compiled; Stan's own body below runs every call the chunked route does not take)
#ifdef NICOSTAN_THE_HAND_PARTIALS_OF_BEFORE_THE_A1_RULING_OF_21_44
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    check_bounded(function, "Random variable", x_ref, -pi, pi);
    check_finite(function, "Location parameter", mu_ref);
    check_positive(function, "Scale parameter", k_ref);
    if (size_zero(x, mu, k)) {
      return 0.0;
    }
    scalar_seq_view<T_x_ref> x_vec(x_ref);
    scalar_seq_view<T_mu_ref> mu_vec(mu_ref);
    scalar_seq_view<T_k_ref> k_vec(k_ref);
    const size_t N = max_size(x, mu, k);
    const double inv_pi = 1.0 / pi;
    auto eval_centered = [&](double xv, double kv, double& f, double& df_dx,
                             double& df_dk) {
      auto eval_series = [&](double xs, double ks, double& fs, double& dxs,
                             double& dks) {
        const int p
            = static_cast<int>(28.0 + 0.5 * ks - 100.0 / (ks + 5.0) + 1.0);
        const double s = std::sin(xs);
        const double c = std::cos(xs);
        const double ds_dx = c;
        const double dc_dx = -s;
        double sn = std::sin(static_cast<double>(p) * xs);
        double cn = std::cos(static_cast<double>(p) * xs);
        double dsn_dx = static_cast<double>(p) * cn;
        double dcn_dx = -static_cast<double>(p) * sn;
        double R = 0.0;
        double dR_dx = 0.0;
        double dR_dk = 0.0;
        double V = 0.0;
        double dV_dx = 0.0;
        double dV_dk = 0.0;
        const double inv_k = 1.0 / ks;
        const double inv_k2 = inv_k * inv_k;
        for (int idx = 1; idx < p; idx++) {
          const double m = static_cast<double>(p - idx);
          const double sn_new = sn * c - cn * s;
          const double dsn_new
              = dsn_dx * c + sn * dc_dx - dcn_dx * s - cn * ds_dx;
          const double cn_new = cn * c + sn * s;
          const double dcn_new
              = dcn_dx * c + cn * dc_dx + dsn_dx * s + sn * ds_dx;
          sn = sn_new;
          dsn_dx = dsn_new;
          cn = cn_new;
          dcn_dx = dcn_new;
          const double denom = 2.0 * m * inv_k + R;
          const double d_denom_dx = dR_dx;
          const double d_denom_dk = -2.0 * m * inv_k2 + dR_dk;
          R = 1.0 / denom;
          const double R2 = R * R;
          dR_dx = -R2 * d_denom_dx;
          dR_dk = -R2 * d_denom_dk;
          const double inv_m = 1.0 / m;
          const double inner = sn * inv_m + V;
          V = R * inner;
          dV_dx = dR_dx * inner + R * (dsn_dx * inv_m + dV_dx);
          dV_dk = dR_dk * inner + R * dV_dk;
        }
        fs = 0.5 + (0.5 * xs + V) * inv_pi;
        dxs = (0.5 + dV_dx) * inv_pi;
        dks = dV_dk * inv_pi;
      };
      auto eval_norm = [&](double xs, double ks, double& fs, double& dxs,
                           double& dks) {
        const double I0 = modified_bessel_first_kind(0, ks);
        const double I1 = modified_bessel_first_kind(1, ks);
        const double b = SQRT_TWO_OVER_SQRT_PI * std::exp(ks) / I0;
        const double db_dk = b * (1.0 - I1 / I0);
        const double sh = std::sin(0.5 * xs);
        const double ch = std::cos(0.5 * xs);
        const double z = b * sh;
        fs = 0.5 * std::erfc(-z * INV_SQRT_TWO);
        const double phi_z = INV_SQRT_TWO_PI * std::exp(-0.5 * z * z);
        dxs = phi_z * (0.5 * b * ch);
        dks = phi_z * (db_dk * sh);
      };
      if (kv < 49.0) {
        eval_series(xv, kv, f, df_dx, df_dk);
        if (f < 0.0) {
          f = 0.0;
          df_dx = 0.0;
          df_dk = 0.0;
        } else if (f > 1.0) {
          f = 1.0;
          df_dx = 0.0;
          df_dk = 0.0;
        }
      } else if (kv < 50.0) {
        double f1 = 0.0;
        double dx1 = 0.0;
        double dk1 = 0.0;
        double f2 = 0.0;
        double dx2 = 0.0;
        double dk2 = 0.0;
        eval_series(xv, 49.0, f1, dx1, dk1);
        eval_norm(xv, 50.0, f2, dx2, dk2);
        f = (50.0 - kv) * f1 + (kv - 49.0) * f2;
        df_dx = (50.0 - kv) * dx1 + (kv - 49.0) * dx2;
        df_dk = f2 - f1;
      } else {
        eval_norm(xv, kv, f, df_dx, df_dk);
      }
    };

    auto ops_partials = make_partials_propagator(x_ref, mu_ref, k_ref);
    constexpr bool need_x = !is_constant_all<T_x>::value;
    constexpr bool need_mu = !is_constant_all<T_mu>::value;
    constexpr bool need_k = !is_constant_all<T_k>::value;
    constexpr bool need_any = need_x || need_mu || need_k;
    constexpr bool x_is_vec = is_vector<T_x>::value;
    constexpr bool mu_is_vec = is_vector<T_mu>::value;
    constexpr bool k_is_vec = is_vector<T_k>::value;

    const double x_s = !x_is_vec ? value_of(x_vec[0]) : 0.0;
    constexpr bool mk_scalar = !mu_is_vec && !k_is_vec;
    const double mu_s = !mu_is_vec ? value_of(mu_vec[0]) : 0.0;
    const double k_s = !k_is_vec ? value_of(k_vec[0]) : 0.0;
    double mu2_s = mu_s + pi;
    mu2_s = mu2_s - std::floor(mu2_s / TWO_PI) * TWO_PI - pi;
    const double cut_s = (mu2_s < 0.0) ? (mu2_s + pi) : (mu2_s - pi);
    const double bound_s = (mu2_s < 0.0) ? (-pi - mu2_s) : (pi - mu2_s);
    double fb_s = 0.0, dfb_dx_s = 0.0, dfb_dk_s = 0.0;
    if constexpr (mk_scalar) {
      eval_centered(bound_s, k_s, fb_s, dfb_dx_s, dfb_dk_s);
    }
    double res_val = 0.0;
    double sum_dx = 0.0, sum_dmu = 0.0, sum_dk = 0.0;
    for (size_t n = 0; n < N; n++) {
      const double x_n = x_is_vec ? value_of(x_vec[n]) : x_s;
      const double mu_n = mu_is_vec ? value_of(mu_vec[n]) : mu_s;
      const double k_n = k_is_vec ? value_of(k_vec[n]) : k_s;
      if (x_n == -pi) {
        res_val += 0.0;
      } else if (x_n == pi) {
        res_val += NEGATIVE_INFTY;
      } else {
        double x2 = x_n - mu_n + pi;
        x2 = x2 - std::floor(x2 / TWO_PI) * TWO_PI - pi;
        double cut, fb, dfb_dx, dfb_dk;
        if constexpr (mk_scalar) {
          cut = cut_s;
          fb = fb_s;
          dfb_dx = dfb_dx_s;
          dfb_dk = dfb_dk_s;
        } else {
          double mu2 = mu_n + pi;
          mu2 = mu2 - std::floor(mu2 / TWO_PI) * TWO_PI - pi;
          cut = (mu2 < 0.0) ? (mu2 + pi) : (mu2 - pi);
          const double bound_val = (mu2 < 0.0) ? (-pi - mu2) : (pi - mu2);
          fb = 0.0; dfb_dx = 0.0; dfb_dk = 0.0;
          eval_centered(bound_val, k_n, fb, dfb_dx, dfb_dk);
        }
        double fx = 0.0, dfx_dx = 0.0, dfx_dk = 0.0;
        eval_centered(x2, k_n, fx, dfx_dx, dfx_dk);
        double cdf_n = (x_n <= cut) ? (fx - fb) : (fx + 1.0 - fb);
        if (cdf_n < 0.0) {
          cdf_n = 0.0;
          res_val += log1m(cdf_n);
        } else {
          res_val += log1m(cdf_n);
          if constexpr (need_any) {
            const double m_inv_1mc = -1.0 / (1.0 - cdf_n);
            if constexpr (need_x) {
              const double g = dfx_dx * m_inv_1mc;
              if constexpr (x_is_vec) partials<0>(ops_partials)[n] = g;
              else sum_dx += g;
            }
            if constexpr (need_mu) {
              const double g = (-dfx_dx + dfb_dx) * m_inv_1mc;
              if constexpr (mu_is_vec) partials<1>(ops_partials)[n] = g;
              else sum_dmu += g;
            }
            if constexpr (need_k) {
              const double g = (dfx_dk - dfb_dk) * m_inv_1mc;
              if constexpr (k_is_vec) partials<2>(ops_partials)[n] = g;
              else sum_dk += g;
            }
          }
        }
      }
    }
    if constexpr (need_x && !x_is_vec) partials<0>(ops_partials)[0] += sum_dx;
    if constexpr (need_mu && !mu_is_vec) partials<1>(ops_partials)[0] += sum_dmu;
    if constexpr (need_k && !k_is_vec) partials<2>(ops_partials)[0] += sum_dk;
    return ops_partials.build(res_val);
  }
#endif

  check_bounded(function, "Random variable", value_of(x_ref), -pi, pi);
  check_finite(function, "Location parameter", value_of(mu_ref));
  check_positive(function, "Scale parameter", value_of(k_ref));

  if (size_zero(x, mu, k)) {
    return 0.0;
  }

  T_return res(0.0);

  scalar_seq_view<T_x_ref> x_vec(x_ref);
  scalar_seq_view<T_mu_ref> mu_vec(mu_ref);
  scalar_seq_view<T_k_ref> k_vec(k_ref);
  size_t N = max_size(x, mu, k);

  for (size_t n = 0; n < N; ++n) {
    auto x_n = x_vec[n];
    auto mu_n = mu_vec[n];
    auto k_n = k_vec[n];

    if (x_n == -pi) {
      res += 0.0;
    } else if (x_n == pi) {
      res += NEGATIVE_INFTY;
    } else {
      // shift x so that mean is 0
      T_return x2 = x_n - mu_n;

      // x2 is on an interval (2*n*pi, (2*n + 1)*pi), move it to (-pi, pi)
      x2 += pi;
      const auto x_floor = floor(x2 / TWO_PI);
      const auto x_modded = x2 - x_floor * TWO_PI;
      x2 = x_modded - pi;

      // mu is on an interval (2*n*pi, (2*n + 1)*pi), move it to (-pi, pi)
      T_return mu2 = mu_n + pi;
      const auto mu_floor = floor(mu2 / TWO_PI);
      const auto mu_modded = mu2 - mu_floor * TWO_PI;
      mu2 = mu_modded - pi;

      // find cut
      T_return cut, bound_val;
      if (mu2 < 0) {
        cut = mu2 + pi;
        bound_val = -pi - mu2;
      }
      if (mu2 >= 0) {
        cut = mu2 - pi;
        bound_val = pi - mu2;
      }

      T_return f_bound_val = von_mises_cdf_centered(bound_val, k_n);
      T_return cdf_n;
      if (x_n <= cut) {
        cdf_n = von_mises_cdf_centered(x2, k_n) - f_bound_val;
      } else {
        cdf_n = von_mises_cdf_centered(x2, k_n) + 1 - f_bound_val;
      }

      if (cdf_n < 0.0)
        cdf_n = 0.0;

      res += log1m(cdf_n);
    }
  }

  return res;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(mu), decltype(k)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_von_mises_lccdf>(x, mu, k)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_von_mises_lccdf, false>(
          [](const auto&... nico_a) { return von_mises_lccdf(nico_a...); }, x, mu, k);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(mu), decltype(k)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return von_mises_lccdf(nico_a...); }(x, mu, k));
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
