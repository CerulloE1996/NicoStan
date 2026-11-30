#ifndef STAN_MATH_PRIM_PROB_SCALED_INV_CHI_SQUARE_LPDF_HPP
#define STAN_MATH_PRIM_PROB_SCALED_INV_CHI_SQUARE_LPDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/grad_reg_inc_gamma.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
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
 * The log of a scaled inverse chi-squared density for y with the
 * specified degrees of freedom parameter and scale parameter.
 *
 \f{eqnarray*}{
 y &\sim& \mbox{\sf{Inv-}}\chi^2(\nu, s^2) \\
 \log (p (y \, |\, \nu, s)) &=& \log \left( \frac{(\nu / 2)^{\nu / 2}}{\Gamma
 (\nu / 2)} s^\nu y^{- (\nu / 2 + 1)} \exp^{-\nu s^2 / (2y)} \right) \\
 &=& \frac{\nu}{2} \log(\frac{\nu}{2}) - \log (\Gamma (\nu / 2)) + \nu \log(s) -
 (\frac{\nu}{2} + 1) \log(y) - \frac{\nu s^2}{2y} \\ & & \mathrm{ where } \; y >
 0 \f}
 *
 * @tparam T_y type of scalar
 * @tparam T_dof type of degrees of freedom
 * @tparam T_Scale type of scale
 * @param y A scalar variable.
 * @param nu Degrees of freedom.
 * @param s Scale parameter.
 * @throw std::domain_error if nu is not greater than 0
 * @throw std::domain_error if s is not greater than 0.
 * @throw std::domain_error if y is not greater than 0.
 */
template <bool propto, typename T_y, typename T_dof, typename T_scale,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_dof, T_scale>* = nullptr>
return_type_t<T_y, T_dof, T_scale> scaled_inv_chi_square_lpdf(
    const T_y& y, const T_dof& nu, const T_scale& s) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/scaled_inv_chi_square_lpdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_dof, T_scale>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, nu, s)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(nu)
        && ::nico::chunked_functions::rows_are_read_by_chunks(s)) {
      return ::nico::chunked_functions::scaled_inv_chi_square_lpdf_by_chunks<propto>(y, nu, s);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_dof, T_scale> {
  //// (cut SB6 (3): Stan's own whole body never runs above min(50, chunk_size) elements, by any path into it, under
  ////  stock's own include_summand test, so a propto all-data call returns 0)
  if constexpr (include_summand<propto, T_y, T_dof, T_scale>::value) {
    namespace ncf = ::nico::chunked_functions;
    ncf::stop_if_stans_whole_body_would_run("scaled_inv_chi_square_lpdf", std::max(std::max(ncf::elements_of_an_operand(y),
                                                                                             ncf::elements_of_an_operand(nu)),
                                                                                    ncf::elements_of_an_operand(s)));
  }
#endif

  using T_partials_return = partials_return_t<T_y, T_dof, T_scale>;
  using std::log;
  using T_y_ref = ref_type_t<T_y>;
  using T_nu_ref = ref_type_t<T_dof>;
  using T_s_ref = ref_type_t<T_scale>;
  static constexpr const char* function = "scaled_inv_chi_square_lpdf";
  check_consistent_sizes(function, "Random variable", y,
                         "Degrees of freedom parameter", nu, "Scale parameter",
                         s);
  T_y_ref y_ref = y;
  T_nu_ref nu_ref = nu;
  T_s_ref s_ref = s;
  check_not_nan(function, "Random variable", y_ref);
  check_positive_finite(function, "Degrees of freedom parameter", nu_ref);
  check_positive_finite(function, "Scale parameter", s_ref);

  if (size_zero(y, nu, s)) {
    return 0;
  }
  if (!include_summand<propto, T_y, T_dof, T_scale>::value) {
    return 0;
  }

  T_partials_return logp(0);
  auto ops_partials = make_partials_propagator(y_ref, nu_ref, s_ref);

  scalar_seq_view<T_y_ref> y_vec(y_ref);
  scalar_seq_view<T_nu_ref> nu_vec(nu_ref);
  scalar_seq_view<T_s_ref> s_vec(s_ref);
  size_t N = max_size(y, nu, s);

  for (size_t n = 0; n < N; n++) {
    if (y_vec.val(n) <= 0) {
      return LOG_ZERO;
    }
  }

//// (the block of staging before the one density design, kept and not compiled: it made N-sized partials on the
////  arena through make_partials_propagator during sampling)
#if 0
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool nu_is_vec = is_vector<T_dof>::value;
    constexpr bool s_is_vec = is_vector<T_scale>::value;
    constexpr bool nus_scalar = !nu_is_vec && !s_is_vec;
    constexpr bool need_log_y = include_summand<propto, T_dof, T_y>::value
                                || !is_constant_all<T_dof>::value;
    constexpr bool need_log_s = include_summand<propto, T_dof, T_scale>::value
                                || !is_constant_all<T_dof>::value;
    constexpr bool need_log_hnu = include_summand<propto, T_dof>::value
                                  || !is_constant_all<T_dof>::value;
    const T_partials_return N_d = static_cast<T_partials_return>(N);
    const T_partials_return y_s = y_vec.val(0);
    const T_partials_return nu_s = nu_vec.val(0);
    const T_partials_return s_s = s_vec.val(0);
    const T_partials_return s_sq_s = s_s * s_s;
    const T_partials_return inv_s_s
        = (!s_is_vec && !is_constant_all<T_scale>::value) ? inv(s_s)
                                                          : T_partials_return(0.0);
    const T_partials_return half_nu_s = 0.5 * nu_s;
    const T_partials_return log_y_s
        = (!y_is_vec && need_log_y) ? log(y_s) : T_partials_return(0.0);
    const T_partials_return inv_y_s
        = !y_is_vec ? (1.0 / y_s) : T_partials_return(0.0);
    const T_partials_return log_s_s
        = (!s_is_vec && need_log_s) ? log(s_s) : T_partials_return(0.0);
    const T_partials_return log_half_nu_s
        = (!nu_is_vec && need_log_hnu) ? log(half_nu_s) : T_partials_return(0.0);
    const T_partials_return lg_half_nu_s
        = (!nu_is_vec && include_summand<propto, T_dof>::value)
              ? lgamma(half_nu_s)
              : T_partials_return(0.0);
    const T_partials_return dig_half_nu_2_s
        = (!nu_is_vec && !is_constant_all<T_dof>::value)
              ? (digamma(half_nu_s) * 0.5)
              : T_partials_return(0.0);
    if constexpr (include_summand<propto, T_dof>::value && !nu_is_vec) {
      logp += (half_nu_s * log_half_nu_s - lg_half_nu_s) * N_d;
    }
    if constexpr (include_summand<propto, T_dof, T_scale>::value && nus_scalar) {
      logp += nu_s * log_s_s * N_d;
    }
    T_partials_return sum_log_y(0.0);
    T_partials_return sum_log_s(0.0);
    T_partials_return sum_s_sq_inv_y(0.0);
    T_partials_return sum_nu(0.0);
    T_partials_return sum_nu_inv_y(0.0);
    T_partials_return sum_dy(0.0);
    for (size_t n = 0; n < N; n++) {
      const T_partials_return y_dbl = y_is_vec ? y_vec.val(n) : y_s;
      const T_partials_return nu_dbl = nu_is_vec ? nu_vec.val(n) : nu_s;
      const T_partials_return s_dbl = s_is_vec ? s_vec.val(n) : s_s;
      const T_partials_return s_sq_n = s_is_vec ? (s_dbl * s_dbl) : s_sq_s;
      const T_partials_return half_nu_n
          = nu_is_vec ? (0.5 * nu_dbl) : half_nu_s;
      const T_partials_return inv_y_n = y_is_vec ? (1.0 / y_dbl) : inv_y_s;
      T_partials_return log_y_n(0.0);
      if constexpr (need_log_y) {
        log_y_n = y_is_vec ? log(y_dbl) : log_y_s;
        if constexpr (!nu_is_vec) {
          sum_log_y += log_y_n;
        }
      }
      T_partials_return log_s_n(0.0);
      if constexpr (need_log_s) {
        log_s_n = s_is_vec ? log(s_dbl) : log_s_s;
        if constexpr (!nu_is_vec && s_is_vec) {
          sum_log_s += log_s_n;
        }
      }
      T_partials_return log_hnu_n(0.0);
      if constexpr (need_log_hnu) {
        log_hnu_n = nu_is_vec ? log(half_nu_n) : log_half_nu_s;
      }
      if constexpr (include_summand<propto, T_dof>::value && nu_is_vec) {
        logp += half_nu_n * log_hnu_n - lgamma(half_nu_n);
      }
      if constexpr (include_summand<propto, T_dof, T_scale>::value
                    && !nus_scalar) {
        logp += nu_dbl * log_s_n;
      }
      if constexpr (include_summand<propto, T_dof, T_y>::value && nu_is_vec) {
        logp -= (half_nu_n + 1.0) * log_y_n;
      }
      const T_partials_return s_sq_inv_y = s_sq_n * inv_y_n;
      if constexpr (nu_is_vec) {
        if constexpr (include_summand<propto, T_dof, T_y, T_scale>::value) {
          logp -= half_nu_n * s_sq_inv_y;
        }
      } else if constexpr (include_summand<propto, T_dof, T_y, T_scale>::value
                           || !is_constant_all<T_dof>::value) {
        sum_s_sq_inv_y += s_sq_inv_y;
      }
      if constexpr (!is_constant_all<T_y>::value) {
        const T_partials_return dy_n
            = (half_nu_n * s_sq_inv_y - half_nu_n - 1.0) * inv_y_n;
        if constexpr (y_is_vec) {
          partials<0>(ops_partials)[n] += dy_n;
        } else {
          sum_dy += dy_n;
        }
      }
      if constexpr (!is_constant_all<T_dof>::value && nu_is_vec) {
        partials<1>(ops_partials)[n]
            += 0.5 * log_hnu_n + 0.5 - digamma(half_nu_n) * 0.5 + log_s_n
               - 0.5 * log_y_n - 0.5 * s_sq_inv_y;
      }
      if constexpr (!is_constant_all<T_scale>::value) {
        if constexpr (s_is_vec) {
          partials<2>(ops_partials)[n]
              += nu_dbl / s_dbl - nu_dbl * inv_y_n * s_dbl;
        } else {
          if constexpr (nu_is_vec) {
            sum_nu += nu_dbl;
            sum_nu_inv_y += nu_dbl * inv_y_n;
          } else {
            sum_nu_inv_y += inv_y_n;
          }
        }
      }
    }
    if constexpr (!nu_is_vec) {
      if constexpr (include_summand<propto, T_dof, T_y>::value) {
        logp -= (half_nu_s + 1.0) * sum_log_y;
      }
      if constexpr (include_summand<propto, T_dof, T_y, T_scale>::value) {
        logp -= half_nu_s * sum_s_sq_inv_y;
      }
      if constexpr (!is_constant_all<T_dof>::value) {
        const T_partials_return ls_tot = s_is_vec ? sum_log_s : (N_d * log_s_s);
        partials<1>(ops_partials)[0]
            += N_d * (0.5 * log_half_nu_s + 0.5 - dig_half_nu_2_s) + ls_tot
               - 0.5 * sum_log_y - 0.5 * sum_s_sq_inv_y;
      }
    }
    if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
      partials<0>(ops_partials)[0] += sum_dy;
    }
    if constexpr (!is_constant_all<T_scale>::value && !s_is_vec) {
      if constexpr (nu_is_vec) {
        partials<2>(ops_partials)[0] += sum_nu * inv_s_s - sum_nu_inv_y * s_s;
      } else {
        partials<2>(ops_partials)[0]
            += N_d * nu_s * inv_s_s - nu_s * sum_nu_inv_y * s_s;
      }
    }
    return ops_partials.build(logp);
  }
#endif

  VectorBuilder<include_summand<propto, T_dof, T_y, T_scale>::value,
                T_partials_return, T_dof>
      half_nu(math::size(nu));
  for (size_t i = 0; i < stan::math::size(nu); i++) {
    if (include_summand<propto, T_dof, T_y, T_scale>::value) {
      half_nu[i] = 0.5 * nu_vec.val(i);
    }
  }

  VectorBuilder<include_summand<propto, T_dof, T_y>::value, T_partials_return,
                T_y>
      log_y(math::size(y));
  for (size_t i = 0; i < stan::math::size(y); i++) {
    if (include_summand<propto, T_dof, T_y>::value) {
      log_y[i] = log(y_vec.val(i));
    }
  }

  VectorBuilder<include_summand<propto, T_dof, T_y, T_scale>::value,
                T_partials_return, T_y>
      inv_y(math::size(y));
  for (size_t i = 0; i < stan::math::size(y); i++) {
    if (include_summand<propto, T_dof, T_y, T_scale>::value) {
      inv_y[i] = 1.0 / y_vec.val(i);
    }
  }

  VectorBuilder<include_summand<propto, T_dof, T_scale>::value,
                T_partials_return, T_scale>
      log_s(math::size(s));
  for (size_t i = 0; i < stan::math::size(s); i++) {
    if (include_summand<propto, T_dof, T_scale>::value) {
      log_s[i] = log(s_vec.val(i));
    }
  }

  VectorBuilder<include_summand<propto, T_dof>::value, T_partials_return, T_dof>
      log_half_nu(math::size(nu));
  VectorBuilder<include_summand<propto, T_dof>::value, T_partials_return, T_dof>
      lgamma_half_nu(math::size(nu));
  VectorBuilder<!is_constant_all<T_dof>::value, T_partials_return, T_dof>
      digamma_half_nu_over_two(math::size(nu));
  for (size_t i = 0; i < stan::math::size(nu); i++) {
    if (include_summand<propto, T_dof>::value) {
      lgamma_half_nu[i] = lgamma(half_nu[i]);
    }
    if (include_summand<propto, T_dof>::value) {
      log_half_nu[i] = log(half_nu[i]);
    }
    if (!is_constant_all<T_dof>::value) {
      digamma_half_nu_over_two[i] = digamma(half_nu[i]) * 0.5;
    }
  }

  for (size_t n = 0; n < N; n++) {
    const T_partials_return s_dbl = s_vec.val(n);
    const T_partials_return nu_dbl = nu_vec.val(n);
    if (include_summand<propto, T_dof>::value) {
      logp += half_nu[n] * log_half_nu[n] - lgamma_half_nu[n];
    }
    if (include_summand<propto, T_dof, T_scale>::value) {
      logp += nu_dbl * log_s[n];
    }
    if (include_summand<propto, T_dof, T_y>::value) {
      logp -= (half_nu[n] + 1.0) * log_y[n];
    }
    if (include_summand<propto, T_dof, T_y, T_scale>::value) {
      logp -= half_nu[n] * s_dbl * s_dbl * inv_y[n];
    }

    if (!is_constant_all<T_y>::value) {
      partials<0>(ops_partials)[n]
          += -(half_nu[n] + 1.0) * inv_y[n]
             + half_nu[n] * s_dbl * s_dbl * inv_y[n] * inv_y[n];
    }
    if (!is_constant_all<T_dof>::value) {
      partials<1>(ops_partials)[n]
          += 0.5 * log_half_nu[n] + 0.5 - digamma_half_nu_over_two[n] + log_s[n]
             - 0.5 * log_y[n] - 0.5 * s_dbl * s_dbl * inv_y[n];
    }
    if (!is_constant_all<T_scale>::value) {
      partials<2>(ops_partials)[n]
          += nu_dbl / s_dbl - nu_dbl * inv_y[n] * s_dbl;
    }
  }
  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(nu), decltype(s)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_scaled_inv_chi_square_lpdf>(y, nu, s)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_scaled_inv_chi_square_lpdf, propto>(
          [](const auto&... nico_a) { return scaled_inv_chi_square_lpdf<propto>(nico_a...); }, y, nu, s);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(nu), decltype(s)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return scaled_inv_chi_square_lpdf<propto>(nico_a...); }(y, nu, s));
    } else {
      //// (cut SB6 (3): the stop that stood here is now the lambda's first statement)
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_dof, typename T_scale>
inline return_type_t<T_y, T_dof, T_scale> scaled_inv_chi_square_lpdf(
    const T_y& y, const T_dof& nu, const T_scale& s) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (operands its own file takes: straight to scaled_inv_chi_square_lpdf<false>, whose entry runs them chunk by
  ////  chunk)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_dof, T_scale>::value) {
    return scaled_inv_chi_square_lpdf<false>(y, nu, s);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_dof, T_scale> {
#endif

  return scaled_inv_chi_square_lpdf<false>(y, nu, s);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(nu), decltype(s)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_scaled_inv_chi_square_lpdf>(y, nu, s)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_scaled_inv_chi_square_lpdf, false>(
          [](const auto&... nico_a) { return scaled_inv_chi_square_lpdf(nico_a...); }, y, nu, s);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(nu), decltype(s)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return scaled_inv_chi_square_lpdf(nico_a...); }(y, nu, s));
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
