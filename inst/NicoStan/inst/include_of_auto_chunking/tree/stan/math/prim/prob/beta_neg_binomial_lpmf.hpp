#ifndef STAN_MATH_PRIM_PROB_BETA_NEG_BINOMIAL_LPMF_HPP
#define STAN_MATH_PRIM_PROB_BETA_NEG_BINOMIAL_LPMF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/lbeta.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/beta_neg_binomial_lpmf_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Returns the log PMF of the Beta Negative Binomial distribution with given
 * number of successes, prior success, and prior failure parameters.
 * Given containers of matching sizes, returns the log sum of probabilities.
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
 * @return log probability or log sum of probabilities
 * @throw std::domain_error if r, alpha, or beta fails to be positive
 * @throw std::invalid_argument if container sizes mismatch
 */
template <bool propto, typename T_n, typename T_r, typename T_alpha,
          typename T_beta,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_n, T_r, T_alpha, T_beta>* = nullptr>
inline return_type_t<T_r, T_alpha, T_beta> beta_neg_binomial_lpmf(
    const T_n& n, const T_r& r, const T_alpha& alpha, const T_beta& beta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/beta_neg_binomial_lpmf.hpp: rows more than min(50, chunk_size); the
  ////  integer data n an int or an array of ints, read in place)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_r, T_alpha, T_beta>::value
                && (std::is_same<std::decay_t<T_n>, int>::value
                    || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(n, r, alpha, beta)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(r)
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)
        && ::nico::chunked_functions::rows_are_read_by_chunks(beta)) {
      return ::nico::chunked_functions::beta_neg_binomial_lpmf_by_chunks<propto>(n, r, alpha, beta);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_r, T_alpha, T_beta> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("beta_neg_binomial_lpmf", static_cast<long>(max_size(n, r, alpha, beta)));
#endif

  using T_partials_return = partials_return_t<T_n, T_r, T_alpha, T_beta>;
  using T_n_ref = ref_type_t<T_n>;
  using T_r_ref = ref_type_t<T_r>;
  using T_alpha_ref = ref_type_t<T_alpha>;
  using T_beta_ref = ref_type_t<T_beta>;
  static constexpr const char* function = "beta_neg_binomial_lpmf";
  check_consistent_sizes(
      function, "Failures variable", n, "Number of successes parameter", r,
      "Prior success parameter", alpha, "Prior failure parameter", beta);
  if (size_zero(n, r, alpha, beta)) {
    return 0.0;
  }

  T_n_ref n_ref = n;
  T_r_ref r_ref = r;
  T_alpha_ref alpha_ref = alpha;
  T_beta_ref beta_ref = beta;
  check_nonnegative(function, "Failures variable", n_ref);
  check_positive_finite(function, "Number of successes parameter", r_ref);
  check_positive_finite(function, "Prior success parameter", alpha_ref);
  check_positive_finite(function, "Prior failure parameter", beta_ref);

  if constexpr (!include_summand<propto, T_r, T_alpha, T_beta>::value) {
    return 0.0;
  }

  auto ops_partials = make_partials_propagator(r_ref, alpha_ref, beta_ref);

  scalar_seq_view<T_n> n_vec(n);
  scalar_seq_view<T_r_ref> r_vec(r_ref);
  scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
  scalar_seq_view<T_beta_ref> beta_vec(beta_ref);
  const size_t max_size_seq_view = max_size(n, r, alpha, beta);

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    constexpr bool n_scalar = !is_vector<T_n>::value;
    constexpr bool r_scalar = !is_vector<T_r>::value;
    constexpr bool a_scalar = !is_vector<T_alpha>::value;
    constexpr bool b_scalar = !is_vector<T_beta>::value;
    constexpr bool ra_scalar = r_scalar && a_scalar;
    constexpr bool ab_scalar = a_scalar && b_scalar;
    constexpr bool nr_scalar = n_scalar && r_scalar;
    constexpr bool nb_scalar = n_scalar && b_scalar;
    constexpr bool need_any = !is_constant_all<T_r, T_alpha, T_beta>::value;
    constexpr bool need_r = !is_constant_all<T_r>::value;
    constexpr bool need_a = !is_constant_all<T_alpha>::value;
    constexpr bool need_b = !is_constant_all<T_beta>::value;

    const double n0 = n_scalar ? static_cast<double>(n_vec[0]) : 0.0;
    const double r0 = r_vec.val(0);
    const double a0 = alpha_vec.val(0);
    const double b0 = beta_vec.val(0);
    const double lg_np1_0
        = (n_scalar && include_summand<propto>::value) ? lgamma(n0 + 1.0) : 0.0;
    const double lb_ra_0 = ra_scalar ? lbeta(r0, a0) : 0.0;
    const double lg_b_0 = b_scalar ? lgamma(b0) : 0.0;
    const double lg_nb_0 = nb_scalar ? lgamma(n0 + b0) : 0.0;
    const double dig_r_0 = (r_scalar && need_r) ? digamma(r0) : 0.0;
    const double dig_a_0 = (a_scalar && need_a) ? digamma(a0) : 0.0;
    const double dig_b_0 = (b_scalar && need_b) ? digamma(b0) : 0.0;
    const double dig_nr_0 = (nr_scalar && need_r) ? digamma(n0 + r0) : 0.0;
    const double dig_nb_0 = (nb_scalar && need_b) ? digamma(n0 + b0) : 0.0;
    const double dig_ra_0
        = (ra_scalar && (need_r || need_a)) ? digamma(r0 + a0) : 0.0;
    const double dig_ab_0
        = (ab_scalar && (need_b || need_a)) ? digamma(a0 + b0) : 0.0;

    double logp_val = 0.0;
    if constexpr (n_scalar && include_summand<propto>::value) {
      logp_val -= lg_np1_0 * static_cast<double>(max_size_seq_view);
    }
    double sum_dr = 0.0, sum_da = 0.0, sum_db = 0.0;
    for (size_t i = 0; i < max_size_seq_view; i++) {
      const double n_i = n_scalar ? n0 : static_cast<double>(n_vec[i]);
      const double r_i = r_scalar ? r0 : r_vec.val(i);
      const double a_i = a_scalar ? a0 : alpha_vec.val(i);
      const double b_i = b_scalar ? b0 : beta_vec.val(i);

      if constexpr (include_summand<propto>::value && !n_scalar) {
        logp_val -= lgamma(n_i + 1.0);
      }
      const double lb_den = ra_scalar ? lb_ra_0 : lbeta(r_i, a_i);
      const double lg_num = nb_scalar ? lg_nb_0 : lgamma(n_i + b_i);
      const double lg_den = b_scalar ? lg_b_0 : lgamma(b_i);
      const double lb_num = lbeta(n_i + r_i, a_i + b_i);
      logp_val += lb_num + lg_num - lb_den - lg_den;

      if constexpr (need_any) {
        const double dig_all = digamma(n_i + r_i + a_i + b_i);
        if constexpr (need_r || need_a) {
          const double dig_ra = ra_scalar ? dig_ra_0 : digamma(r_i + a_i);
          if constexpr (need_r) {
            const double dig_r = r_scalar ? dig_r_0 : digamma(r_i);
            const double dig_nr = nr_scalar ? dig_nr_0 : digamma(n_i + r_i);
            const double dr = dig_nr - dig_all - (dig_r - dig_ra);
            if constexpr (!r_scalar) partials<0>(ops_partials)[i] += dr;
            else sum_dr += dr;
          }
          if constexpr (need_a) {
            const double dig_a = a_scalar ? dig_a_0 : digamma(a_i);
            const double da = -dig_all - (dig_a - dig_ra);
            if constexpr (!a_scalar) partials<1>(ops_partials)[i] += da;
            else sum_da += da;
          }
        }
        if constexpr (need_b || need_a) {
          const double dig_ab = ab_scalar ? dig_ab_0 : digamma(a_i + b_i);
          if constexpr (need_b) {
            const double dig_b = b_scalar ? dig_b_0 : digamma(b_i);
            const double dig_nb = nb_scalar ? dig_nb_0 : digamma(n_i + b_i);
            const double db = dig_ab - dig_all + dig_nb - dig_b;
            if constexpr (!b_scalar) partials<2>(ops_partials)[i] += db;
            else sum_db += db;
          }
          if constexpr (need_a) {
            if constexpr (!a_scalar) partials<1>(ops_partials)[i] += dig_ab;
            else sum_da += dig_ab;
          }
        }
      }
    }
    if constexpr (need_r && r_scalar) partials<0>(ops_partials)[0] += sum_dr;
    if constexpr (need_a && a_scalar) partials<1>(ops_partials)[0] += sum_da;
    if constexpr (need_b && b_scalar) partials<2>(ops_partials)[0] += sum_db;
    return ops_partials.build(logp_val);
  }
#endif
  T_partials_return logp(0.0);
  for (size_t i = 0; i < max_size_seq_view; i++) {
    if constexpr (include_summand<propto>::value) {
      logp -= lgamma(n_vec[i] + 1);
    }
    T_partials_return lbeta_denominator = lbeta(r_vec.val(i), alpha_vec.val(i));
    T_partials_return lgamma_numerator = lgamma(n_vec[i] + beta_vec.val(i));
    T_partials_return lgamma_denominator = lgamma(beta_vec.val(i));
    T_partials_return lbeta_numerator
        = lbeta(n_vec[i] + r_vec.val(i), alpha_vec.val(i) + beta_vec.val(i));
    logp += lbeta_numerator + lgamma_numerator - lbeta_denominator
            - lgamma_denominator;
    if (!is_constant_all<T_r, T_alpha, T_beta>::value) {
      T_partials_return digamma_n_r_alpha_beta = digamma(
          n_vec[i] + r_vec.val(i) + alpha_vec.val(i) + beta_vec.val(i));

      if constexpr (!is_constant<T_r>::value || !is_constant<T_alpha>::value) {
        T_partials_return digamma_r_alpha
            = digamma(r_vec.val(i) + alpha_vec.val(i));
        if constexpr (!is_constant_all<T_r>::value) {
          partials<0>(ops_partials)[i]
              += digamma(n_vec[i] + r_vec.val(i)) - digamma_n_r_alpha_beta
                 - (digamma(r_vec.val(i)) - digamma_r_alpha);
        }
        if constexpr (!is_constant_all<T_alpha>::value) {
          partials<1>(ops_partials)[i]
              += -digamma_n_r_alpha_beta
                 - (digamma(alpha_vec.val(i)) - digamma_r_alpha);
        }
      }
      if constexpr (!is_constant<T_beta>::value
                    || !is_constant<T_alpha>::value) {
        T_partials_return digamma_alpha_beta
            = digamma(alpha_vec.val(i) + beta_vec.val(i));
        if constexpr (!is_constant_all<T_beta>::value) {
          partials<2>(ops_partials)[i] += digamma_alpha_beta
                                          - digamma_n_r_alpha_beta
                                          + digamma(n_vec[i] + beta_vec.val(i))
                                          - digamma(beta_vec.val(i));
        }
        if constexpr (!is_constant_all<T_alpha>::value) {
          partials<1>(ops_partials)[i] += digamma_alpha_beta;
        }
      }
    }
  }
  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(r), decltype(alpha), decltype(beta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta_neg_binomial_lpmf>(n, r, alpha, beta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta_neg_binomial_lpmf, propto>(
          [](const auto&... nico_a) { return beta_neg_binomial_lpmf<propto>(nico_a...); }, n, r, alpha, beta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(r), decltype(alpha), decltype(beta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return beta_neg_binomial_lpmf<propto>(nico_a...); }(n, r, alpha, beta));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_n, typename T_r, typename T_alpha, typename T_beta>
inline return_type_t<T_r, T_alpha, T_beta> beta_neg_binomial_lpmf(
    const T_n& n, const T_r& r, const T_alpha& alpha, const T_beta& beta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (operands its own file takes: straight to beta_neg_binomial_lpmf<false>, whose entry runs them chunk by chunk)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_r, T_alpha, T_beta>::value
                && (std::is_same<std::decay_t<T_n>, int>::value
                    || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)) {
    return beta_neg_binomial_lpmf<false>(n, r, alpha, beta);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_r, T_alpha, T_beta> {
#endif

  return beta_neg_binomial_lpmf<false>(n, r, alpha, beta);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(r), decltype(alpha), decltype(beta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta_neg_binomial_lpmf>(n, r, alpha, beta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta_neg_binomial_lpmf, false>(
          [](const auto&... nico_a) { return beta_neg_binomial_lpmf(nico_a...); }, n, r, alpha, beta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(r), decltype(alpha), decltype(beta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return beta_neg_binomial_lpmf(nico_a...); }(n, r, alpha, beta));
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
