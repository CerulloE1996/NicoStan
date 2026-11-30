#ifndef STAN_MATH_PRIM_PROB_BETA_BINOMIAL_CDF_HPP
#define STAN_MATH_PRIM_PROB_BETA_BINOMIAL_CDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/beta.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/hypergeometric_3F2.hpp>
#include <stan/math/prim/fun/grad_F32.hpp>
#include <stan/math/prim/fun/lbeta.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/beta_binomial_cdf_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Returns the CDF of the Beta-Binomial distribution with given population
 * size, prior success, and prior failure parameters. Given containers of
 * matching sizes, returns the product of probabilities.
 *
 * @tparam T_n type of success parameter
 * @tparam T_N type of population size parameter
 * @tparam T_size1 type of prior success parameter
 * @tparam T_size2 type of prior failure parameter
 *
 * @param n success parameter
 * @param N population size parameter
 * @param alpha prior success parameter
 * @param beta prior failure parameter
 * @return probability or product of probabilities
 * @throw std::domain_error if N, alpha, or beta fails to be positive
 * @throw std::invalid_argument if container sizes mismatch
 */
template <typename T_n, typename T_N, typename T_size1, typename T_size2>
return_type_t<T_size1, T_size2> beta_binomial_cdf(const T_n& n, const T_N& N,
                                                  const T_size1& alpha,
                                                  const T_size2& beta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/beta_binomial_cdf.hpp: rows more than min(50, chunk_size); the
  ////  integer data n and N each an int or an array of ints, read in place)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_size1, T_size2>::value
                && (std::is_same<std::decay_t<T_n>, int>::value
                    || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)
                && (std::is_same<std::decay_t<T_N>, int>::value
                    || std::is_same<std::decay_t<T_N>, std::vector<int>>::value)) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(n, N, alpha, beta)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)
        && ::nico::chunked_functions::rows_are_read_by_chunks(beta)) {
      return ::nico::chunked_functions::beta_binomial_cdf_by_chunks(n, N, alpha, beta);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_size1, T_size2> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("beta_binomial_cdf", static_cast<long>(max_size(n, N, alpha, beta)));
#endif

  using T_partials_return = partials_return_t<T_n, T_N, T_size1, T_size2>;
  using std::exp;
  using T_N_ref = ref_type_t<T_N>;
  using T_alpha_ref = ref_type_t<T_size1>;
  using T_beta_ref = ref_type_t<T_size2>;
  static constexpr const char* function = "beta_binomial_cdf";
  check_consistent_sizes(function, "Successes variable", n,
                         "Population size parameter", N,
                         "First prior sample size parameter", alpha,
                         "Second prior sample size parameter", beta);
  if (size_zero(n, N, alpha, beta)) {
    return 1.0;
  }

  T_N_ref N_ref = N;
  T_alpha_ref alpha_ref = alpha;
  T_beta_ref beta_ref = beta;
  check_nonnegative(function, "Population size parameter", N_ref);
  check_positive_finite(function, "First prior sample size parameter",
                        alpha_ref);
  check_positive_finite(function, "Second prior sample size parameter",
                        beta_ref);

  T_partials_return P(1.0);
  auto ops_partials = make_partials_propagator(alpha_ref, beta_ref);

  scalar_seq_view<T_n> n_vec(n);
  scalar_seq_view<T_N_ref> N_vec(N_ref);
  scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
  scalar_seq_view<T_beta_ref> beta_vec(beta_ref);
  size_t max_size_seq_view = max_size(n, N, alpha, beta);

  // Explicit return for extreme values
  // The gradients are technically ill-defined, but treated as zero
  for (size_t i = 0; i < stan::math::size(n); i++) {
    if (n_vec.val(i) < 0) {
      return ops_partials.build(0.0);
    }
  }

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    constexpr bool n_scalar = !is_vector<T_n>::value;
    constexpr bool N_scalar = !is_vector<T_N>::value;
    constexpr bool nN_scalar = n_scalar && N_scalar;
    constexpr bool a_scalar = !is_vector<T_size1>::value;
    constexpr bool b_scalar = !is_vector<T_size2>::value;
    constexpr bool ab_scalar = a_scalar && b_scalar;
    constexpr bool need_any = !is_constant_all<T_size1, T_size2>::value;
    constexpr bool need_a = !is_constant_all<T_size1>::value;
    constexpr bool need_b = !is_constant_all<T_size2>::value;

    const double n0 = n_scalar ? static_cast<double>(n_vec.val(0)) : 0.0;
    const double N0 = N_scalar ? static_cast<double>(N_vec.val(0)) : 0.0;
    if constexpr (nN_scalar) {
      if (n0 >= N0) {
        return ops_partials.build(1.0);
      }
    }
    const double inv_Np1_0 = N_scalar ? (1.0 / (N0 + 1.0)) : 0.0;
    const double lb_Nn_0 = nN_scalar ? lbeta(N0 - n0, n0 + 2.0) : 0.0;
    const double a0 = alpha_vec.val(0);
    const double b0 = beta_vec.val(0);
    const double lb_ab_0 = ab_scalar ? lbeta(a0, b0) : 0.0;
    const double dig_ab_0 = (ab_scalar && need_any) ? digamma(a0 + b0) : 0.0;
    const double dig_a_0 = (a_scalar && need_a) ? digamma(a0) : 0.0;
    const double dig_b_0 = (b_scalar && need_b) ? digamma(b0) : 0.0;

    double P_val = 1.0;
    double sum_da = 0.0, sum_db = 0.0;
    for (size_t i = 0; i < max_size_seq_view; i++) {
      const double n_dbl = n_scalar ? n0 : static_cast<double>(n_vec.val(i));
      const double N_dbl = N_scalar ? N0 : static_cast<double>(N_vec.val(i));
      if constexpr (!nN_scalar) {
        if (n_dbl >= N_dbl) {
          continue;
        }
      }
      const double alpha_dbl = a_scalar ? a0 : alpha_vec.val(i);
      const double beta_dbl = b_scalar ? b0 : beta_vec.val(i);
      const double N_minus_n = N_dbl - n_dbl;
      const double mu = alpha_dbl + n_dbl + 1.0;
      const double nu = beta_dbl + N_minus_n - 1.0;
      const double one = 1.0;

      const double F = hypergeometric_3F2({one, mu, 1.0 - N_minus_n},
                                          {n_dbl + 2.0, 1.0 - nu}, one);
      double C = lbeta(nu, mu)
                 - (ab_scalar ? lb_ab_0 : lbeta(alpha_dbl, beta_dbl))
                 - (nN_scalar ? lb_Nn_0 : lbeta(N_minus_n, n_dbl + 2.0));
      C = F * std::exp(C) * (N_scalar ? inv_Np1_0 : (1.0 / (N_dbl + 1.0)));
      const double Pi = 1.0 - C;
      P_val *= Pi;

      if constexpr (need_any) {
        const double inv_F = 1.0 / F;
        const double neg_C_over_Pi = -C / Pi;
        const double digammaDiff
            = (ab_scalar ? dig_ab_0 : digamma(alpha_dbl + beta_dbl))
              - digamma(mu + nu);
        double dF[6];
        grad_F32(dF, one, mu, 1.0 - N_minus_n, n_dbl + 2.0, 1.0 - nu, one);
        if constexpr (need_a) {
          const double da
              = neg_C_over_Pi
                * (digamma(mu) - (a_scalar ? dig_a_0 : digamma(alpha_dbl))
                   + digammaDiff + dF[1] * inv_F);
          if constexpr (!a_scalar) partials<0>(ops_partials)[i] += da;
          else sum_da += da;
        }
        if constexpr (need_b) {
          const double db
              = neg_C_over_Pi
                * (digamma(nu) - (b_scalar ? dig_b_0 : digamma(beta_dbl))
                   + digammaDiff - dF[4] * inv_F);
          if constexpr (!b_scalar) partials<1>(ops_partials)[i] += db;
          else sum_db += db;
        }
      }
    }
    if constexpr (need_a) {
      if constexpr (!a_scalar) {
        for (size_t i = 0; i < stan::math::size(alpha); i++) {
          partials<0>(ops_partials)[i] *= P_val;
        }
      } else {
        partials<0>(ops_partials)[0] += sum_da * P_val;
      }
    }
    if constexpr (need_b) {
      if constexpr (!b_scalar) {
        for (size_t i = 0; i < stan::math::size(beta); i++) {
          partials<1>(ops_partials)[i] *= P_val;
        }
      } else {
        partials<1>(ops_partials)[0] += sum_db * P_val;
      }
    }
    return ops_partials.build(P_val);
  }
#endif

  for (size_t i = 0; i < max_size_seq_view; i++) {
    // Explicit results for extreme values
    // The gradients are technically ill-defined, but treated as zero
    if (n_vec.val(i) >= N_vec.val(i)) {
      continue;
    }

    const T_partials_return n_dbl = n_vec.val(i);
    const T_partials_return N_dbl = N_vec.val(i);
    const T_partials_return alpha_dbl = alpha_vec.val(i);
    const T_partials_return beta_dbl = beta_vec.val(i);
    const T_partials_return N_minus_n = N_dbl - n_dbl;
    const T_partials_return mu = alpha_dbl + n_dbl + 1;
    const T_partials_return nu = beta_dbl + N_minus_n - 1;
    const T_partials_return one = 1;

    const T_partials_return F = hypergeometric_3F2({one, mu, 1 - N_minus_n},
                                                   {n_dbl + 2, 1 - nu}, one);

    T_partials_return C = lbeta(nu, mu) - lbeta(alpha_dbl, beta_dbl)
                          - lbeta(N_minus_n, n_dbl + 2);
    C = F * exp(C) / (N_dbl + 1);

    const T_partials_return Pi = 1 - C;

    P *= Pi;

    T_partials_return digammaDiff
        = is_constant_all<T_size1, T_size2>::value
              ? 0
              : digamma(alpha_dbl + beta_dbl) - digamma(mu + nu);

    T_partials_return dF[6];
    if (!is_constant_all<T_size1, T_size2>::value) {
      grad_F32(dF, one, mu, 1 - N_minus_n, n_dbl + 2, 1 - nu, one);
    }
    if (!is_constant_all<T_size1>::value) {
      const T_partials_return g
          = -C * (digamma(mu) - digamma(alpha_dbl) + digammaDiff + dF[1] / F);
      partials<0>(ops_partials)[i] += g / Pi;
    }
    if (!is_constant_all<T_size2>::value) {
      const T_partials_return g
          = -C * (digamma(nu) - digamma(beta_dbl) + digammaDiff - dF[4] / F);
      partials<1>(ops_partials)[i] += g / Pi;
    }
  }

  if (!is_constant_all<T_size1>::value) {
    for (size_t i = 0; i < stan::math::size(alpha); ++i) {
      partials<0>(ops_partials)[i] *= P;
    }
  }
  if (!is_constant_all<T_size2>::value) {
    for (size_t i = 0; i < stan::math::size(beta); ++i) {
      partials<1>(ops_partials)[i] *= P;
    }
  }

  return ops_partials.build(P);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(N), decltype(alpha), decltype(beta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta_binomial_cdf>(n, N, alpha, beta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta_binomial_cdf, false>(
          [](const auto&... nico_a) { return beta_binomial_cdf(nico_a...); }, n, N, alpha, beta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(N), decltype(alpha), decltype(beta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return beta_binomial_cdf(nico_a...); }(n, N, alpha, beta));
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
