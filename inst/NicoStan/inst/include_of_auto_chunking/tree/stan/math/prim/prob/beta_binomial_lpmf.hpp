#ifndef STAN_MATH_PRIM_PROB_BETA_BINOMIAL_LPMF_HPP
#define STAN_MATH_PRIM_PROB_BETA_BINOMIAL_LPMF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/binomial_coefficient_log.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/grad_F32.hpp>
#include <stan/math/prim/fun/lbeta.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/beta_binomial_lpmf_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Returns the log PMF of the Beta-Binomial distribution with given population
 * size, prior success, and prior failure parameters. Given containers of
 * matching sizes, returns the log sum of probabilities.
 *
 * @tparam T_n type of success parameter
 * @tparam T_N type of population size parameter
 * @tparam T_size1 type of prior success parameter
 * @tparam T_size2 type of prior failure parameter
 * @param n success parameter
 * @param N population size parameter
 * @param alpha prior success parameter
 * @param beta prior failure parameter
 * @return log probability or log sum of probabilities
 * @throw std::domain_error if N, alpha, or beta fails to be positive
 * @throw std::invalid_argument if container sizes mismatch
 */
template <bool propto, typename T_n, typename T_N, typename T_size1,
          typename T_size2,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_n, T_N, T_size1, T_size2>* = nullptr>
return_type_t<T_size1, T_size2> beta_binomial_lpmf(const T_n& n, const T_N& N,
                                                   const T_size1& alpha,
                                                   const T_size2& beta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/beta_binomial_lpmf.hpp: rows more than min(50, chunk_size); the
  ////  integer data n and N each an int or an array of ints, read in place)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_size1, T_size2>::value
                && (std::is_same<std::decay_t<T_n>, int>::value
                    || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)
                && (std::is_same<std::decay_t<T_N>, int>::value
                    || std::is_same<std::decay_t<T_N>, std::vector<int>>::value)) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(n, N, alpha, beta)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)
        && ::nico::chunked_functions::rows_are_read_by_chunks(beta)) {
      return ::nico::chunked_functions::beta_binomial_lpmf_by_chunks<propto>(n, N, alpha, beta);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_size1, T_size2> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  //// (cut SB5: only when stock's body makes something, its own include_summand test; under propto an all-data call
  ////  returns 0 and is never stopped)
  if constexpr (include_summand<propto, T_size1, T_size2>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("beta_binomial_lpmf", static_cast<long>(max_size(n, N, alpha, beta)));
  }
#endif

  using T_partials_return = partials_return_t<T_size1, T_size2>;
  using T_N_ref = ref_type_t<T_N>;
  using T_alpha_ref = ref_type_t<T_size1>;
  using T_beta_ref = ref_type_t<T_size2>;
  static constexpr const char* function = "beta_binomial_lpmf";
  check_consistent_sizes(function, "Successes variable", n,
                         "Population size parameter", N,
                         "First prior sample size parameter", alpha,
                         "Second prior sample size parameter", beta);
  if (size_zero(n, N, alpha, beta)) {
    return 0.0;
  }

  T_N_ref N_ref = N;
  T_alpha_ref alpha_ref = alpha;
  T_beta_ref beta_ref = beta;
  check_nonnegative(function, "Population size parameter", N_ref);
  check_positive_finite(function, "First prior sample size parameter",
                        alpha_ref);
  check_positive_finite(function, "Second prior sample size parameter",
                        beta_ref);

  if (!include_summand<propto, T_size1, T_size2>::value) {
    return 0.0;
  }

  T_partials_return logp(0.0);
  auto ops_partials = make_partials_propagator(alpha_ref, beta_ref);

  scalar_seq_view<T_n> n_vec(n);
  scalar_seq_view<T_N_ref> N_vec(N_ref);
  scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
  scalar_seq_view<T_beta_ref> beta_vec(beta_ref);
  size_t size_alpha = stan::math::size(alpha);
  size_t size_beta = stan::math::size(beta);
  size_t size_n_N = max_size(n, N);
  size_t size_alpha_beta = max_size(alpha, beta);
  size_t max_size_seq_view = max_size(n, N, alpha, beta);

  for (size_t i = 0; i < max_size_seq_view; i++) {
    if (n_vec[i] < 0 || n_vec[i] > N_vec[i]) {
      return ops_partials.build(LOG_ZERO);
    }
  }

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    constexpr bool n_is_vec = is_vector<T_n>::value;
    constexpr bool N_is_vec = is_vector<T_N>::value;
    constexpr bool a_is_vec = is_vector<T_size1>::value;
    constexpr bool b_is_vec = is_vector<T_size2>::value;
    constexpr bool ab_scalar = !a_is_vec && !b_is_vec;
    constexpr bool nN_scalar = !n_is_vec && !N_is_vec;
    constexpr bool na_scalar = !n_is_vec && !a_is_vec;
    constexpr bool nNb_scalar = nN_scalar && !b_is_vec;
    constexpr bool Nab_scalar = !N_is_vec && ab_scalar;
    const auto n_s = !n_is_vec ? n_vec[0] : decltype(n_vec[0])(0);
    const auto N_s = !N_is_vec ? N_vec[0] : decltype(N_vec[0])(0);
    const T_partials_return N_d = static_cast<T_partials_return>(max_size_seq_view);
    const T_partials_return a_s = alpha_vec.val(0);
    const T_partials_return b_s = beta_vec.val(0);
    const T_partials_return norm_s
        = (nN_scalar && include_summand<propto>::value)
              ? binomial_coefficient_log(N_vec[0], n_vec[0])
              : T_partials_return(0.0);
    const T_partials_return lbeta_ab_s
        = ab_scalar ? lbeta(a_s, b_s) : T_partials_return(0.0);
    const T_partials_return dig_ab_s
        = (ab_scalar && !is_constant_all<T_size1, T_size2>::value)
              ? digamma(a_s + b_s)
              : T_partials_return(0.0);
    const T_partials_return dig_a_s
        = (!a_is_vec && !is_constant_all<T_size1>::value)
              ? digamma(a_s)
              : T_partials_return(0.0);
    const T_partials_return dig_b_s
        = (!b_is_vec && !is_constant_all<T_size2>::value)
              ? digamma(b_s)
              : T_partials_return(0.0);
    const T_partials_return dig_na_s
        = (na_scalar && !is_constant_all<T_size1>::value)
              ? digamma(n_s + a_s)
              : T_partials_return(0.0);
    const T_partials_return dig_nNb_s
        = (nNb_scalar && !is_constant_all<T_size2>::value)
              ? digamma(N_s - n_s + b_s)
              : T_partials_return(0.0);
    const T_partials_return dig_Nab_s
        = (Nab_scalar && !is_constant_all<T_size1, T_size2>::value)
              ? digamma(N_s + a_s + b_s)
              : T_partials_return(0.0);
    if constexpr (include_summand<propto>::value && nN_scalar) {
      logp += norm_s * N_d;
    }
    if constexpr (ab_scalar) {
      logp -= lbeta_ab_s * N_d;
    }
    T_partials_return sum_da(0.0);
    T_partials_return sum_db(0.0);
    T_partials_return sum_dig_diff(0.0);
    for (size_t i = 0; i < max_size_seq_view; i++) {
      const auto n_i = n_is_vec ? n_vec[i] : n_s;
      const auto N_i = N_is_vec ? N_vec[i] : N_s;
      const T_partials_return a_i = a_is_vec ? alpha_vec.val(i) : a_s;
      const T_partials_return b_i = b_is_vec ? beta_vec.val(i) : b_s;
      if constexpr (include_summand<propto>::value && !nN_scalar) {
        logp += binomial_coefficient_log(N_i, n_i);
      }
      logp += lbeta(n_i + a_i, N_i - n_i + b_i);
      if constexpr (!ab_scalar) {
        logp -= lbeta(a_i, b_i);
      }
      if constexpr (!is_constant_all<T_size1, T_size2>::value) {
        const T_partials_return dig_ab_i
            = ab_scalar ? dig_ab_s : digamma(a_i + b_i);
        const T_partials_return dig_Nab_i
            = Nab_scalar ? dig_Nab_s : digamma(N_i + a_i + b_i);
        const T_partials_return dig_diff_i = dig_ab_i - dig_Nab_i;
        if constexpr ((!a_is_vec && !is_constant_all<T_size1>::value)
                      || (!b_is_vec && !is_constant_all<T_size2>::value)) {
          sum_dig_diff += dig_diff_i;
        }
        if constexpr (!is_constant_all<T_size1>::value) {
          const T_partials_return dig_na_i
              = na_scalar ? dig_na_s : digamma(n_i + a_i);
          if constexpr (a_is_vec) {
            partials<0>(ops_partials)[i] += dig_na_i + dig_diff_i - digamma(a_i);
          } else {
            sum_da += dig_na_i;
          }
        }
        if constexpr (!is_constant_all<T_size2>::value) {
          const T_partials_return dig_nNb_i
              = nNb_scalar ? dig_nNb_s : digamma(N_i - n_i + b_i);
          if constexpr (b_is_vec) {
            partials<1>(ops_partials)[i] += dig_nNb_i + dig_diff_i - digamma(b_i);
          } else {
            sum_db += dig_nNb_i;
          }
        }
      }
    }
    if constexpr (!is_constant_all<T_size1>::value && !a_is_vec) {
      partials<0>(ops_partials)[0] += sum_da + sum_dig_diff - N_d * dig_a_s;
    }
    if constexpr (!is_constant_all<T_size2>::value && !b_is_vec) {
      partials<1>(ops_partials)[0] += sum_db + sum_dig_diff - N_d * dig_b_s;
    }
    return ops_partials.build(logp);
  }
#endif

  VectorBuilder<include_summand<propto>::value, T_partials_return, T_n, T_N>
      normalizing_constant(size_n_N);
  for (size_t i = 0; i < size_n_N; i++)
    if (include_summand<propto>::value)
      normalizing_constant[i] = binomial_coefficient_log(N_vec[i], n_vec[i]);

  VectorBuilder<true, T_partials_return, T_size1, T_size2> lbeta_denominator(
      size_alpha_beta);
  for (size_t i = 0; i < size_alpha_beta; i++) {
    lbeta_denominator[i] = lbeta(alpha_vec.val(i), beta_vec.val(i));
  }

  VectorBuilder<true, T_partials_return, T_n, T_N, T_size1, T_size2> lbeta_diff(
      max_size_seq_view);
  for (size_t i = 0; i < max_size_seq_view; i++) {
    lbeta_diff[i] = lbeta(n_vec[i] + alpha_vec.val(i),
                          N_vec[i] - n_vec[i] + beta_vec.val(i))
                    - lbeta_denominator[i];
  }

  VectorBuilder<!is_constant_all<T_size1>::value, T_partials_return, T_n,
                T_size1>
      digamma_n_plus_alpha(max_size(n, alpha));
  if (!is_constant_all<T_size1>::value) {
    for (size_t i = 0; i < max_size(n, alpha); i++) {
      digamma_n_plus_alpha[i] = digamma(n_vec.val(i) + alpha_vec.val(i));
    }
  }

  VectorBuilder<!is_constant_all<T_size1, T_size2>::value, T_partials_return,
                T_size1, T_size2>
      digamma_alpha_plus_beta(size_alpha_beta);
  if (!is_constant_all<T_size1, T_size2>::value) {
    for (size_t i = 0; i < size_alpha_beta; i++) {
      digamma_alpha_plus_beta[i] = digamma(alpha_vec.val(i) + beta_vec.val(i));
    }
  }

  VectorBuilder<!is_constant_all<T_size1, T_size2>::value, T_partials_return,
                T_N, T_size1, T_size2>
      digamma_diff(max_size(N, alpha, beta));
  if (!is_constant_all<T_size1, T_size2>::value) {
    for (size_t i = 0; i < max_size(N, alpha, beta); i++) {
      digamma_diff[i]
          = digamma_alpha_plus_beta[i]
            - digamma(N_vec.val(i) + alpha_vec.val(i) + beta_vec.val(i));
    }
  }

  VectorBuilder<!is_constant_all<T_size1>::value, T_partials_return, T_size1>
      digamma_alpha(size_alpha);
  for (size_t i = 0; i < size_alpha; i++)
    if (!is_constant_all<T_size1>::value)
      digamma_alpha[i] = digamma(alpha_vec.val(i));

  VectorBuilder<!is_constant_all<T_size2>::value, T_partials_return, T_size2>
      digamma_beta(size_beta);
  for (size_t i = 0; i < size_beta; i++)
    if (!is_constant_all<T_size2>::value)
      digamma_beta[i] = digamma(beta_vec.val(i));

  for (size_t i = 0; i < max_size_seq_view; i++) {
    if (include_summand<propto>::value)
      logp += normalizing_constant[i];
    logp += lbeta_diff[i];

    if (!is_constant_all<T_size1>::value)
      partials<0>(ops_partials)[i]
          += digamma_n_plus_alpha[i] + digamma_diff[i] - digamma_alpha[i];
    if (!is_constant_all<T_size2>::value)
      partials<1>(ops_partials)[i]
          += digamma(N_vec.val(i) - n_vec.val(i) + beta_vec.val(i))
             + digamma_diff[i] - digamma_beta[i];
  }
  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(N), decltype(alpha), decltype(beta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta_binomial_lpmf>(n, N, alpha, beta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta_binomial_lpmf, propto>(
          [](const auto&... nico_a) { return beta_binomial_lpmf<propto>(nico_a...); }, n, N, alpha, beta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(N), decltype(alpha), decltype(beta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return beta_binomial_lpmf<propto>(nico_a...); }(n, N, alpha, beta));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_n, typename T_N, typename T_size1, typename T_size2>
return_type_t<T_size1, T_size2> beta_binomial_lpmf(const T_n& n, const T_N& N,
                                                   const T_size1& alpha,
                                                   const T_size2& beta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (operands its own file takes: straight to beta_binomial_lpmf<false>, whose entry runs them chunk by chunk)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_size1, T_size2>::value
                && (std::is_same<std::decay_t<T_n>, int>::value
                    || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)
                && (std::is_same<std::decay_t<T_N>, int>::value
                    || std::is_same<std::decay_t<T_N>, std::vector<int>>::value)) {
    return beta_binomial_lpmf<false>(n, N, alpha, beta);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_size1, T_size2> {
#endif

  return beta_binomial_lpmf<false>(n, N, alpha, beta);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(N), decltype(alpha), decltype(beta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta_binomial_lpmf>(n, N, alpha, beta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta_binomial_lpmf, false>(
          [](const auto&... nico_a) { return beta_binomial_lpmf(nico_a...); }, n, N, alpha, beta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(N), decltype(alpha), decltype(beta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return beta_binomial_lpmf(nico_a...); }(n, N, alpha, beta));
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
