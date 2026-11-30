#ifndef STAN_MATH_PRIM_PROB_BETA_NEG_BINOMIAL_CDF_HPP
#define STAN_MATH_PRIM_PROB_BETA_NEG_BINOMIAL_CDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/hypergeometric_3F2.hpp>
#include <stan/math/prim/fun/grad_F32.hpp>
#include <stan/math/prim/fun/lbeta.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/beta_neg_binomial_cdf_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Returns the CDF of the Beta-Negative Binomial distribution with given
 * number of successes, prior success, and prior failure parameters.
 * Given containers of matching sizes, returns the product of probabilities.
 *
 * @tparam T_n type of failure parameter
 * @tparam T_r type of number of successes parameter
 * @tparam T_alpha type of prior success parameter
 * @tparam T_beta type of prior failure parameter
 *
 * @param n failure parameter
 * @param r Number of successes parameter
 * @param alpha prior success parameter
 * @param beta prior failure parameter
 * @param precision precision for `grad_F32`, default \f$10^{-8}\f$
 * @param max_steps max iteration allowed for `grad_F32`, default \f$10^{8}\f$
 * @return probability or sum of probabilities
 * @throw std::domain_error if r, alpha, or beta fails to be positive
 * @throw std::invalid_argument if container sizes mismatch
 */
template <typename T_n, typename T_r, typename T_alpha, typename T_beta>
inline return_type_t<T_r, T_alpha, T_beta> beta_neg_binomial_cdf(
    const T_n& n, const T_r& r, const T_alpha& alpha, const T_beta& beta,
    const double precision = 1e-8, const int max_steps = 1e8) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/beta_neg_binomial_cdf.hpp: rows more than min(50, chunk_size); the
  ////  integer data n an int or an array of ints, read in place)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_r, T_alpha, T_beta>::value
                && (std::is_same<std::decay_t<T_n>, int>::value
                    || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(n, r, alpha, beta)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(r)
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)
        && ::nico::chunked_functions::rows_are_read_by_chunks(beta)) {
      return ::nico::chunked_functions::beta_neg_binomial_cdf_by_chunks(n, r, alpha, beta, precision, max_steps);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_r, T_alpha, T_beta> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("beta_neg_binomial_cdf", static_cast<long>(max_size(n, r, alpha, beta)));
#endif

  static constexpr const char* function = "beta_neg_binomial_cdf";
  check_consistent_sizes(
      function, "Failures variable", n, "Number of successes parameter", r,
      "Prior success parameter", alpha, "Prior failure parameter", beta);
  if (size_zero(n, r, alpha, beta)) {
    return 1.0;
  }

  using T_r_ref = ref_type_t<T_r>;
  T_r_ref r_ref = r;
  using T_alpha_ref = ref_type_t<T_alpha>;
  T_alpha_ref alpha_ref = alpha;
  using T_beta_ref = ref_type_t<T_beta>;
  T_beta_ref beta_ref = beta;
  check_positive_finite(function, "Number of successes parameter", r_ref);
  check_positive_finite(function, "Prior success parameter", alpha_ref);
  check_positive_finite(function, "Prior failure parameter", beta_ref);

  scalar_seq_view<T_n> n_vec(n);
  scalar_seq_view<T_r_ref> r_vec(r_ref);
  scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
  scalar_seq_view<T_beta_ref> beta_vec(beta_ref);
  int size_n = stan::math::size(n);
  size_t max_size_seq_view = max_size(n, r, alpha, beta);

  // Explicit return for extreme values
  // The gradients are technically ill-defined, but treated as zero
  for (int i = 0; i < size_n; i++) {
    if (n_vec.val(i) < 0) {
      return 0.0;
    }
  }

  using T_partials_return = partials_return_t<T_n, T_r, T_alpha, T_beta>;
  T_partials_return cdf(1.0);
  auto ops_partials = make_partials_propagator(r_ref, alpha_ref, beta_ref);

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    constexpr bool r_scalar = !is_vector<T_r>::value;
    constexpr bool a_scalar = !is_vector<T_alpha>::value;
    constexpr bool b_scalar = !is_vector<T_beta>::value;
    constexpr bool ra_scalar = r_scalar && a_scalar;
    constexpr bool ab_scalar = a_scalar && b_scalar;
    constexpr bool need_r = !is_constant<T_r>::value;
    constexpr bool need_a = !is_constant<T_alpha>::value;
    constexpr bool need_b = !is_constant<T_beta>::value;

    const double r0 = r_vec.val(0);
    const double a0 = alpha_vec.val(0);
    const double b0 = beta_vec.val(0);
    const double lg_r_0 = r_scalar ? lgamma(r0) : 0.0;
    const double lb_ab_0 = ab_scalar ? lbeta(a0, b0) : 0.0;
    const double dig_r_0 = (r_scalar && need_r) ? digamma(r0) : 0.0;
    const double dig_a_0 = (a_scalar && need_a) ? digamma(a0) : 0.0;
    const double dig_b_0 = (b_scalar && need_b) ? digamma(b0) : 0.0;
    const double dig_ra_0
        = (ra_scalar && (need_r || need_a)) ? digamma(r0 + a0) : 0.0;
    const double dig_ab_0
        = (ab_scalar && (need_a || need_b)) ? digamma(a0 + b0) : 0.0;

    double cdf_val = 1.0;
    double sum_dr = 0.0, sum_da = 0.0, sum_db = 0.0;
    for (size_t i = 0; i < max_size_seq_view; i++) {
      if (n_vec.val(i) == std::numeric_limits<int>::max()) {
        return 1.0;
      }
      const double n_dbl = static_cast<double>(n_vec.val(i));
      const double r_dbl = r_scalar ? r0 : r_vec.val(i);
      const double alpha_dbl = a_scalar ? a0 : alpha_vec.val(i);
      const double beta_dbl = b_scalar ? b0 : beta_vec.val(i);
      const double b_plus_n = beta_dbl + n_dbl;
      const double r_plus_n = r_dbl + n_dbl;
      const double a_plus_r = alpha_dbl + r_dbl;
      const double F = hypergeometric_3F2(
          std::initializer_list<double>{1.0, b_plus_n + 1.0, r_plus_n + 1.0},
          std::initializer_list<double>{n_dbl + 2.0,
                                        a_plus_r + b_plus_n + 1.0},
          1.0);
      const double C = lgamma(r_plus_n + 1.0) + lbeta(a_plus_r, b_plus_n + 1.0)
                       - (r_scalar ? lg_r_0 : lgamma(r_dbl))
                       - (ab_scalar ? lb_ab_0 : lbeta(alpha_dbl, beta_dbl))
                       - lgamma(n_dbl + 2.0);
      const double ccdf = std::exp(C + std::log(F));
      cdf_val *= 1.0 - ccdf;

      if constexpr (!is_constant_all<T_r, T_alpha, T_beta>::value) {
        const double inv_F = 1.0 / F;
        const double chain_rule_term = -ccdf / (1.0 - ccdf);
        const double digamma_n_r_alpha_beta
            = digamma(a_plus_r + b_plus_n + 1.0);
        double dF[6];
        grad_F32<false, !is_constant<T_beta>::value, !is_constant<T_r>::value,
                 false, true, false>(
            dF, 1.0, b_plus_n + 1.0, r_plus_n + 1.0, n_dbl + 2.0,
            a_plus_r + b_plus_n + 1.0, 1.0, precision, max_steps);

        if constexpr (need_r || need_a) {
          const double digamma_r_alpha
              = ra_scalar ? dig_ra_0 : digamma(a_plus_r);
          if constexpr (need_r) {
            const double dig_r = r_scalar ? dig_r_0 : digamma(r_dbl);
            const double dr
                = (digamma(r_plus_n + 1.0)
                   + (digamma_r_alpha - digamma_n_r_alpha_beta)
                   + (dF[2] + dF[4]) * inv_F - dig_r)
                  * chain_rule_term;
            if constexpr (!r_scalar) partials<0>(ops_partials)[i] += dr;
            else sum_dr += dr;
          }
          if constexpr (need_a) {
            const double dig_a = a_scalar ? dig_a_0 : digamma(alpha_dbl);
            const double da
                = (digamma_r_alpha - digamma_n_r_alpha_beta + dF[4] * inv_F
                   - dig_a)
                  * chain_rule_term;
            if constexpr (!a_scalar) partials<1>(ops_partials)[i] += da;
            else sum_da += da;
          }
        }

        if constexpr (need_a || need_b) {
          const double digamma_alpha_beta
              = ab_scalar ? dig_ab_0 : digamma(alpha_dbl + beta_dbl);
          if constexpr (need_a) {
            const double da2 = digamma_alpha_beta * chain_rule_term;
            if constexpr (!a_scalar) partials<1>(ops_partials)[i] += da2;
            else sum_da += da2;
          }
          if constexpr (need_b) {
            const double dig_b = b_scalar ? dig_b_0 : digamma(beta_dbl);
            const double db
                = (digamma(b_plus_n + 1.0) - digamma_n_r_alpha_beta
                   + (dF[1] + dF[4]) * inv_F - (dig_b - digamma_alpha_beta))
                  * chain_rule_term;
            if constexpr (!b_scalar) partials<2>(ops_partials)[i] += db;
            else sum_db += db;
          }
        }
      }
    }

    if constexpr (need_r) {
      if constexpr (!r_scalar) {
        for (size_t i = 0; i < stan::math::size(r); i++)
          partials<0>(ops_partials)[i] *= cdf_val;
      } else {
        partials<0>(ops_partials)[0] += sum_dr * cdf_val;
      }
    }
    if constexpr (need_a) {
      if constexpr (!a_scalar) {
        for (size_t i = 0; i < stan::math::size(alpha); i++)
          partials<1>(ops_partials)[i] *= cdf_val;
      } else {
        partials<1>(ops_partials)[0] += sum_da * cdf_val;
      }
    }
    if constexpr (need_b) {
      if constexpr (!b_scalar) {
        for (size_t i = 0; i < stan::math::size(beta); i++)
          partials<2>(ops_partials)[i] *= cdf_val;
      } else {
        partials<2>(ops_partials)[0] += sum_db * cdf_val;
      }
    }
    return ops_partials.build(cdf_val);
  }
#endif
  for (size_t i = 0; i < max_size_seq_view; i++) {
    // Explicit return for extreme values
    // The gradients are technically ill-defined, but treated as zero
    if (n_vec.val(i) == std::numeric_limits<int>::max()) {
      return 1.0;
    }
    auto n_dbl = n_vec.val(i);
    auto r_dbl = r_vec.val(i);
    auto alpha_dbl = alpha_vec.val(i);
    auto beta_dbl = beta_vec.val(i);
    auto b_plus_n = beta_dbl + n_dbl;
    auto r_plus_n = r_dbl + n_dbl;
    auto a_plus_r = alpha_dbl + r_dbl;
    using a_t = return_type_t<decltype(b_plus_n), decltype(r_plus_n)>;
    using b_t = return_type_t<decltype(n_dbl), decltype(a_plus_r),
                              decltype(b_plus_n)>;
    auto F = hypergeometric_3F2(
        std::initializer_list<a_t>{1.0, b_plus_n + 1.0, r_plus_n + 1.0},
        std::initializer_list<b_t>{n_dbl + 2.0, a_plus_r + b_plus_n + 1.0},
        1.0);
    auto C = lgamma(r_plus_n + 1.0) + lbeta(a_plus_r, b_plus_n + 1.0)
             - lgamma(r_dbl) - lbeta(alpha_dbl, beta_dbl) - lgamma(n_dbl + 2.0);
    auto ccdf = stan::math::exp(C + stan::math::log(F));
    cdf *= 1.0 - ccdf;

    if constexpr (!is_constant_all<T_r, T_alpha, T_beta>::value) {
      auto chain_rule_term = -ccdf / (1.0 - ccdf);
      auto digamma_n_r_alpha_beta = digamma(a_plus_r + b_plus_n + 1.0);
      T_partials_return dF[6];
      grad_F32<false, !is_constant<T_beta>::value, !is_constant_all<T_r>::value,
               false, true, false>(dF, 1.0, b_plus_n + 1.0, r_plus_n + 1.0,
                                   n_dbl + 2.0, a_plus_r + b_plus_n + 1.0, 1.0,
                                   precision, max_steps);

      if constexpr (!is_constant<T_r>::value || !is_constant<T_alpha>::value) {
        auto digamma_r_alpha = digamma(a_plus_r);
        if constexpr (!is_constant<T_r>::value) {
          partials<0>(ops_partials)[i]
              += (digamma(r_plus_n + 1)
                  + (digamma_r_alpha - digamma_n_r_alpha_beta)
                  + (dF[2] + dF[4]) / F - digamma(r_dbl))
                 * chain_rule_term;
        }
        if constexpr (!is_constant<T_alpha>::value) {
          partials<1>(ops_partials)[i]
              += (digamma_r_alpha - digamma_n_r_alpha_beta + dF[4] / F
                  - digamma(alpha_dbl))
                 * chain_rule_term;
        }
      }

      if constexpr (!is_constant<T_alpha>::value
                    || !is_constant<T_beta>::value) {
        auto digamma_alpha_beta = digamma(alpha_dbl + beta_dbl);
        if constexpr (!is_constant<T_alpha>::value) {
          partials<1>(ops_partials)[i] += digamma_alpha_beta * chain_rule_term;
        }
        if constexpr (!is_constant<T_beta>::value) {
          partials<2>(ops_partials)[i]
              += (digamma(b_plus_n + 1) - digamma_n_r_alpha_beta
                  + (dF[1] + dF[4]) / F
                  - (digamma(beta_dbl) - digamma_alpha_beta))
                 * chain_rule_term;
        }
      }
    }
  }

  if constexpr (!is_constant<T_r>::value) {
    for (size_t i = 0; i < stan::math::size(r); ++i) {
      partials<0>(ops_partials)[i] *= cdf;
    }
  }
  if constexpr (!is_constant<T_alpha>::value) {
    for (size_t i = 0; i < stan::math::size(alpha); ++i) {
      partials<1>(ops_partials)[i] *= cdf;
    }
  }
  if constexpr (!is_constant<T_beta>::value) {
    for (size_t i = 0; i < stan::math::size(beta); ++i) {
      partials<2>(ops_partials)[i] *= cdf;
    }
  }

  return ops_partials.build(cdf);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(r), decltype(alpha), decltype(beta), decltype(precision), decltype(max_steps)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta_neg_binomial_cdf>(n, r, alpha, beta, precision, max_steps)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta_neg_binomial_cdf, false>(
          [](const auto&... nico_a) { return beta_neg_binomial_cdf(nico_a...); }, n, r, alpha, beta, precision, max_steps);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(r), decltype(alpha), decltype(beta), decltype(precision), decltype(max_steps)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return beta_neg_binomial_cdf(nico_a...); }(n, r, alpha, beta, precision, max_steps));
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
