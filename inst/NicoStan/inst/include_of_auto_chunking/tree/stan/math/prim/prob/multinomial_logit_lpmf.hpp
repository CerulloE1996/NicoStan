#ifndef STAN_MATH_PRIM_PROB_MULTINOMIAL_LOGIT_LPMF_HPP
#define STAN_MATH_PRIM_PROB_MULTINOMIAL_LOGIT_LPMF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log_sum_exp.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/value_of.hpp>
#endif
#include <stan/math/prim/fun/as_array_or_scalar.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>
#endif
#include <vector>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/multinomial_logit_lpmf_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup multivar_dists
 * Multinomial log PMF in log parametrization.
 * Multinomial(ns| softmax(beta))
 *
 * @param ns Array of outcome counts
 * @param beta Vector of unnormalized log probabilities
 * @return log probability
 */
template <bool propto, typename T_beta, typename T_prob = scalar_type_t<T_beta>,
          require_eigen_col_vector_t<T_beta>* = nullptr>
return_type_t<T_prob> multinomial_logit_lpmf(const std::vector<int>& ns,
                                             const T_beta& beta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/multinomial_logit_lpmf.hpp: beta a column of vars of more than
  ////  min(50, chunk_size) rows; the counts ns read in place)
  if constexpr (std::is_same<std::decay_t<T_beta>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(beta.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(beta)) {
      return ::nico::chunked_functions::multinomial_logit_lpmf_by_chunks<propto>(ns, beta);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_prob> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  //// (cut SB5: only when stock's body makes something, include_summand of the call's operands; under propto an
  ////  all-data call returns 0 and is never stopped)
  if constexpr (include_summand<propto, T_beta>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("multinomial_logit_lpmf", ::nico::chunked_functions::elements_of_an_operand(beta));
  }
#endif

  static constexpr const char* function = "multinomial_logit_lpmf";
  check_size_match(function, "Size of number of trials variable", ns.size(),
                   "rows of log-probabilities parameter", beta.rows());
  check_nonnegative(function, "Number of trials variable", ns);
  const auto& beta_ref = to_ref(beta);
  check_finite(function, "log-probabilities parameter", beta_ref);

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    const Eigen::Index K = static_cast<Eigen::Index>(ns.size());
    auto ops_partials = make_partials_propagator(beta_ref);
    double lp = 0.0;

    int n_sum = 0;
    double lgamma_n_sum = 0.0;
    for (Eigen::Index i = 0; i < K; i++) {
      const int n_i = ns[static_cast<size_t>(i)];
      n_sum += n_i;
      if constexpr (include_summand<propto>::value) {
        lgamma_n_sum += lgamma(1.0 + static_cast<double>(n_i));
      }
    }
    if constexpr (include_summand<propto>::value) {
      lp += lgamma(1.0 + static_cast<double>(n_sum)) - lgamma_n_sum;
    }

    if constexpr (include_summand<propto, T_prob>::value) {
    if (K > 0) {
      const auto& beta_val = value_of(beta_ref);
      double max_b = beta_val.coeff(0);
      for (Eigen::Index i = 1; i < K; i++) {
        const double b_i = beta_val.coeff(i);
        if (b_i > max_b) {
          max_b = b_i;
        }
      }
      double sum_exp = 0.0;
      for (Eigen::Index i = 0; i < K; i++) {
        const double e = std::exp(beta_val.coeff(i) - max_b);
        sum_exp += e;
        if constexpr (!is_constant_all<T_beta>::value) {
          partials<0>(ops_partials)[i] = e;
        }
      }
      const double lse = max_b + std::log(sum_exp);
      const double n_sum_d = static_cast<double>(n_sum);
      const double neg_n_inv_s = -n_sum_d / sum_exp;
      lp -= n_sum_d * lse;
      for (Eigen::Index i = 0; i < K; i++) {
        const int n_i = ns[static_cast<size_t>(i)];
        if (n_i != 0) {
          lp += static_cast<double>(n_i) * beta_val.coeff(i);
        }
        if constexpr (!is_constant_all<T_beta>::value) {
          partials<0>(ops_partials)[i]
              = static_cast<double>(n_i)
                + neg_n_inv_s * partials<0>(ops_partials)[i];
        }
      }
    }
    }
    return ops_partials.build(lp);
  }
#endif

  return_type_t<T_prob> lp(0.0);

  decltype(auto) ns_map = as_array_or_scalar(ns);

  if (include_summand<propto>::value) {
    lp += lgamma(1 + ns_map.sum()) - lgamma(1 + ns_map).sum();
  }

  if (include_summand<propto, T_prob>::value) {
    T_prob alpha = log_sum_exp(beta_ref);
    for (unsigned int i = 0; i < ns.size(); ++i) {
      if (ns[i] != 0) {
        lp += ns[i] * (beta_ref.coeff(i) - alpha);
      }
    }
  }

  return lp;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(ns), decltype(beta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multinomial_logit_lpmf>(ns, beta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multinomial_logit_lpmf, propto>(
          [](const auto&... nico_a) { return multinomial_logit_lpmf<propto>(nico_a...); }, ns, beta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(ns), decltype(beta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multinomial_logit_lpmf<propto>(nico_a...); }(ns, beta));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_beta, require_eigen_col_vector_t<T_beta>* = nullptr>
return_type_t<T_beta> multinomial_logit_lpmf(const std::vector<int>& ns,
                                             const T_beta& beta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<T_beta> {
#endif

  return multinomial_logit_lpmf<false>(ns, beta);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(ns), decltype(beta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multinomial_logit_lpmf>(ns, beta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multinomial_logit_lpmf, false>(
          [](const auto&... nico_a) { return multinomial_logit_lpmf(nico_a...); }, ns, beta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(ns), decltype(beta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multinomial_logit_lpmf(nico_a...); }(ns, beta));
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
