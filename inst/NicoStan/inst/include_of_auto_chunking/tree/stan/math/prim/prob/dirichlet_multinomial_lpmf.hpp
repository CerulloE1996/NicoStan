#ifndef STAN_MATH_PRIM_PROB_DIRICHLET_MULTINOMIAL_LPMF_HPP
#define STAN_MATH_PRIM_PROB_DIRICHLET_MULTINOMIAL_LPMF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/lbeta.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/sum.hpp>
#include <stan/math/prim/fun/as_value_array_or_scalar.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/value_of.hpp>
#endif
#include <stan/math/prim/functor/partials_propagator.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <cmath>
#endif
#include <vector>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/dirichlet_multinomial_lpmf_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup multivar_dists
 * The log of the Dirichlet-Multinomial probability for
 * the given integer vector \f$n\f$ and a vector of prior sample
 * sizes, \f$\alpha\f$.
 * Each element of \f$\alpha\f$ must be greater than 0.
 * Each element of \f$n\f$ must be greater than or equal to 0.
 *
 * Suppose that \f$n = (n_1, \ldots, n_K)\f$ has a Dirichlet-multinomial
 * distribution with prior sample size
 * \f$\alpha = (\alpha_1,\ldots,\alpha_K)\f$ (also called the intensity):
 *
 * \f[
 * (n_1,\ldots,n_K)\sim\mbox{DirMult}(\alpha_1,\ldots,\alpha_K)
 * \f]
 *
 * Write \f$N = n_1 + \cdots + n_K\f$ and
 * \f$\alpha_0 = \alpha_1 + \cdots + \alpha_K\f$,
 * then the log probability mass function is given by
 *
 * \f[
 * \log(p(n_1, \ldots, n_K\,|\,\alpha_1,\ldots,\alpha_K))=\log\left(
 * \frac{\Gamma(\alpha_0)\Gamma(N+1)}{\Gamma(\alpha_0 + N)}
 * \prod_{k=1}^K \frac{\Gamma(n_k + \alpha_k)}{\Gamma(\alpha_k)
 * \Gamma(n_k+1)} \right)\\
 * = \log(N) + \log(B(\alpha_0, N)) -
 * \sum_{k : n_k > 0} \bigl(\log(n_k) + \log(B(\alpha_k, n_k))\bigr)
 * \f]
 *
 * The second identity is only valid for \f$N > 0\f$. For \f$N=0\f$,
 * we have \f$\log(p(n\,|\,\alpha)) = 0\f$.
 *
 * @tparam T_prior_size type of prior sample sizes
 * @param ns A vector of integers.
 * @param alpha Prior sample sizes (or intensity vector).
 * @return The log of the Dirichlet-Multinomial probability.
 * @throw std::domain_error if any element of alpha is less than
 * or equal to 0, or infinite.
 * @throw std::domain_error any element of ns is less than 0.
 */

template <bool propto, typename T_prior_size,
          require_eigen_col_vector_t<T_prior_size>* = nullptr>
return_type_t<T_prior_size> dirichlet_multinomial_lpmf(
    const std::vector<int>& ns, const T_prior_size& alpha) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/dirichlet_multinomial_lpmf.hpp: rows more than min(50, chunk_size); the
  ////  integer data ns read in place)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_prior_size>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(ns.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)) {
      return ::nico::chunked_functions::dirichlet_multinomial_lpmf_by_chunks<propto>(ns, alpha);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_prior_size> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  //// (cut SB5: only when stock's body makes something, its own include_summand test; under propto an all-data call
  ////  returns 0 and is never stopped)
  if constexpr (include_summand<propto, T_prior_size>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("dirichlet_multinomial_lpmf", static_cast<long>(ns.size()));
  }
#endif

  static const char* function = "dirichlet_multinomial_lpmf";
  check_size_match(function, "Size of number of trials variable", ns.size(),
                   "rows of prior size parameter", alpha.rows());
  check_nonnegative(function, "Number of trials variable", ns);
  const auto& alpha_ref = to_ref(alpha);

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    check_positive_finite(function, "Prior size parameter", alpha_ref);

    if constexpr (!include_summand<propto, T_prior_size>::value) {
      return 0.0;
    }

    const Eigen::Index K = static_cast<Eigen::Index>(ns.size());
    const auto& alpha_val = value_of(alpha_ref);
    int n_sum = 0;
    double a_sum = 0.0;
    for (Eigen::Index k = 0; k < K; k++) {
      n_sum += ns[static_cast<size_t>(k)];
      a_sum += alpha_val.coeff(k);
    }
    if (n_sum == 0) {
      return 0.0;
    }

    const double n_sum_d = static_cast<double>(n_sum);
    double lp = lbeta(a_sum, n_sum_d);
    if constexpr (include_summand<propto>::value) {
      lp += std::log(n_sum_d);
    }

    auto ops_partials = make_partials_propagator(alpha_ref);
    constexpr bool need_grad = !is_constant_all<T_prior_size>::value;
    const double dig_diff
        = need_grad ? (digamma(a_sum) - digamma(a_sum + n_sum_d)) : 0.0;

    for (Eigen::Index k = 0; k < K; k++) {
      const int n_k = ns[static_cast<size_t>(k)];
      const double a_k = alpha_val.coeff(k);
      if (n_k > 0) {
        const double n_k_d = static_cast<double>(n_k);
        if constexpr (include_summand<propto>::value) {
          lp -= std::log(n_k_d);
        }
        lp -= lbeta(a_k, n_k_d);
        if constexpr (need_grad) {
          partials<0>(ops_partials)[k]
              = (digamma(a_k + n_k_d) - digamma(a_k)) + dig_diff;
        }
      } else if constexpr (need_grad) {
        partials<0>(ops_partials)[k] = dig_diff;
      }
    }
    return ops_partials.build(lp);
  }
#endif
  const auto& alpha_val = as_value_array_or_scalar(alpha_ref);
  check_positive_finite(function, "Prior size parameter", alpha_ref);

  if (!include_summand<propto, T_prior_size>::value) {
    return 0.0;
  }

  int n_sum = sum(ns);
  if (n_sum == 0) {
    return 0.0;
  }

  // Need to treat as double otherwise Eigen's array log truncates
  auto ns_array = as_array_or_scalar(ns).template cast<double>();
  partials_return_t<T_prior_size> a_sum = sum(alpha_val);
  partials_return_t<T_prior_size> lp(0.0);
  if (include_summand<propto>::value) {
    lp += log(n_sum) - (ns_array > 0).select(log(ns_array), 0.0).sum();
  }

  lp += lbeta(a_sum, n_sum)
        - (ns_array > 0).select(lbeta(alpha_val, ns_array), 0.0).sum();

  auto ops_partials = make_partials_propagator(alpha_ref);
  if (!is_constant_all<T_prior_size>::value) {
    partials<0>(ops_partials)
        = (ns_array > 0)
              .select(digamma(alpha_val + ns_array) - digamma(alpha_val), 0.0)
          + digamma(a_sum) - digamma(a_sum + n_sum);
  }
  return ops_partials.build(lp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(ns), decltype(alpha)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_dirichlet_multinomial_lpmf>(ns, alpha)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_dirichlet_multinomial_lpmf, propto>(
          [](const auto&... nico_a) { return dirichlet_multinomial_lpmf<propto>(nico_a...); }, ns, alpha);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(ns), decltype(alpha)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return dirichlet_multinomial_lpmf<propto>(nico_a...); }(ns, alpha));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_prior_size>
return_type_t<T_prior_size> dirichlet_multinomial_lpmf(
    const std::vector<int>& ns, const T_prior_size& alpha) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (operands its own file takes: straight to dirichlet_multinomial_lpmf<false>, whose entry runs them chunk by chunk)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_prior_size>::value) {
    return dirichlet_multinomial_lpmf<false>(ns, alpha);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_prior_size> {
#endif

  return dirichlet_multinomial_lpmf<false>(ns, alpha);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(ns), decltype(alpha)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_dirichlet_multinomial_lpmf>(ns, alpha)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_dirichlet_multinomial_lpmf, false>(
          [](const auto&... nico_a) { return dirichlet_multinomial_lpmf(nico_a...); }, ns, alpha);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(ns), decltype(alpha)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return dirichlet_multinomial_lpmf(nico_a...); }(ns, alpha));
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
