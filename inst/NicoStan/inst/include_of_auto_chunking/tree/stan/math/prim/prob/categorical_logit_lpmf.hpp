#ifndef STAN_MATH_PRIM_PROB_CATEGORICAL_LOGIT_LPMF_HPP
#define STAN_MATH_PRIM_PROB_CATEGORICAL_LOGIT_LPMF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/beta.hpp>
#include <stan/math/prim/fun/log_softmax.hpp>
#include <stan/math/prim/fun/log_sum_exp.hpp>
#include <stan/math/prim/fun/sum.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>
#endif
#include <vector>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/categorical_logit_lpmf_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

namespace stan {
namespace math {

// CategoricalLog(n|theta)  [0 < n <= N, theta unconstrained], no checking
template <bool propto, typename T_prob, require_col_vector_t<T_prob>* = nullptr>
return_type_t<T_prob> categorical_logit_lpmf(int n, const T_prob& beta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<T_prob> {
#endif

  static constexpr const char* function = "categorical_logit_lpmf";
  check_bounded(function, "categorical outcome out of support", n, 1,
                beta.size());
  ref_type_t<T_prob> beta_ref = beta;
  check_finite(function, "log odds parameter", beta_ref);

  if (!include_summand<propto, T_prob>::value) {
    return 0.0;
  }

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1 c: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()) {
    const Eigen::Index K = beta_ref.size();
    const auto& beta_val = value_of(beta_ref);
    auto ops_partials = make_partials_propagator(beta_ref);
    double max_b = beta_val.coeff(0);
    for (Eigen::Index k = 1; k < K; k++) {
      const double bk = beta_val.coeff(k);
      if (bk > max_b) {
        max_b = bk;
      }
    }
    double sum_exp = 0.0;
    for (Eigen::Index k = 0; k < K; k++) {
      const double e = std::exp(beta_val.coeff(k) - max_b);
      sum_exp += e;
      if constexpr (!is_constant_all<T_prob>::value) {
        partials<0>(ops_partials)[k] = e;
      }
    }
    const double lse = max_b + std::log(sum_exp);
    const Eigen::Index idx = static_cast<Eigen::Index>(n - 1);
    const double lp = beta_val.coeff(idx) - lse;
    if constexpr (!is_constant_all<T_prob>::value) {
      const double neg_inv_s = -1.0 / sum_exp;
      for (Eigen::Index k = 0; k < K; k++) {
        partials<0>(ops_partials)[k] *= neg_inv_s;
      }
      partials<0>(ops_partials)[idx] += 1.0;
    }
    return ops_partials.build(lp);
  }
#endif

  // FIXME:  wasteful vs. creating term (n-1) if not vectorized
  return beta_ref.coeff(n - 1)
         - log_sum_exp(beta_ref);  // == log_softmax(beta)(n-1);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(beta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_categorical_logit_lpmf>(n, beta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_categorical_logit_lpmf, propto>(
          [](const auto&... nico_a) { return categorical_logit_lpmf<propto>(nico_a...); }, n, beta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(beta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return categorical_logit_lpmf<propto>(nico_a...); }(n, beta));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <bool propto, typename T_prob, require_col_vector_t<T_prob>* = nullptr>
return_type_t<T_prob> categorical_logit_lpmf(const std::vector<int>& ns,
                                             const T_prob& beta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the N outcomes chunk by chunk in its own file, functions/categorical_logit_lpmf.hpp: outcomes more than
  ////  min(49, chunk_size); the K-vector beta's log_softmax done once for the call, as Stan does it, only when K is
  ////  not more than min(49, chunk_size), Rule 0's size test; a bigger K keeps the engine's route)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_prob>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(ns.size()))
        && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(beta.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(beta)) {
      return ::nico::chunked_functions::categorical_logit_lpmf_by_chunks<propto>(ns, beta);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_prob> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(49, chunk_size) elements; placed
  ////  inside nico_body_of_the_call so every_call_is_taken below runs for large K while every path into Stan's whole
  ////  body still hits this stop)
  //// (cut SB5: only when stock's body makes something, its own include_summand test; under propto an all-data call
  ////  returns 0 and is never stopped)
  if constexpr (include_summand<propto, T_prob>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("categorical_logit_lpmf", static_cast<long>(ns.size()));
  }
#endif

  static constexpr const char* function = "categorical_logit_lpmf";

  check_bounded(function, "categorical outcome out of support", ns, 1,
                beta.size());
  ref_type_t<T_prob> beta_ref = beta;
  check_finite(function, "log odds parameter", beta_ref);

  if (!include_summand<propto, T_prob>::value) {
    return 0.0;
  }

  if (ns.empty()) {
    return 0.0;
  }

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    const Eigen::Index K = beta_ref.size();
    const auto& beta_val = value_of(beta_ref);
    auto ops_partials = make_partials_propagator(beta_ref);
    double max_b = beta_val.coeff(0);
    for (Eigen::Index k = 1; k < K; k++) {
      const double bk = beta_val.coeff(k);
      if (bk > max_b) {
        max_b = bk;
      }
    }
    double sum_exp = 0.0;
    for (Eigen::Index k = 0; k < K; k++) {
      const double e = std::exp(beta_val.coeff(k) - max_b);
      sum_exp += e;
      if constexpr (!is_constant_all<T_prob>::value) {
        partials<0>(ops_partials)[k] = e;
      }
    }
    const double lse = max_b + std::log(sum_exp);
    const double n_d = static_cast<double>(ns.size());
    double lp = -n_d * lse;
    if (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(K))) {
      size_t counts[50];
      for (Eigen::Index k = 0; k < K; k++) counts[k] = 0;
      for (size_t i = 0; i < ns.size(); i++) {
        ++counts[ns[i] - 1];
      }
      const double neg_n_inv_s
          = !is_constant_all<T_prob>::value ? (-n_d / sum_exp) : 0.0;
      for (Eigen::Index k = 0; k < K; k++) {
        const double cnt = static_cast<double>(counts[k]);
        if (counts[k] > 0) {
          lp += cnt * beta_val.coeff(k);
        }
        if constexpr (!is_constant_all<T_prob>::value) {
          partials<0>(ops_partials)[k]
              = partials<0>(ops_partials)[k] * neg_n_inv_s + cnt;
        }
      }
    } else {
      if constexpr (!is_constant_all<T_prob>::value) {
        const double neg_n_inv_s = -n_d / sum_exp;
        for (Eigen::Index k = 0; k < K; k++) {
          partials<0>(ops_partials)[k] *= neg_n_inv_s;
        }
      }
      for (size_t i = 0; i < ns.size(); i++) {
        const Eigen::Index idx = static_cast<Eigen::Index>(ns[i] - 1);
        lp += beta_val.coeff(idx);
        if constexpr (!is_constant_all<T_prob>::value) {
          partials<0>(ops_partials)[idx] += 1.0;
        }
      }
    }
    return ops_partials.build(lp);
  }
#endif

  auto log_softmax_beta = to_ref(log_softmax(beta_ref));

  // FIXME:  replace with more efficient sum()
  Eigen::Matrix<return_type_t<T_prob>, -1, 1> results(ns.size());
  for (size_t i = 0; i < ns.size(); ++i) {
    results[i] = log_softmax_beta(ns[i] - 1);
  }
  return sum(results);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(ns), decltype(beta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_categorical_logit_lpmf>(ns, beta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_categorical_logit_lpmf, propto>(
          [](const auto&... nico_a) { return categorical_logit_lpmf<propto>(nico_a...); }, ns, beta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(ns), decltype(beta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return categorical_logit_lpmf<propto>(nico_a...); }(ns, beta));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_n, typename T_prob, require_st_integral<T_n>* = nullptr,
          require_col_vector_t<T_prob>* = nullptr>
inline return_type_t<T_prob> categorical_logit_lpmf(const T_n& ns,
                                                    const T_prob& beta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (N outcomes and operands its own file takes: straight to categorical_logit_lpmf<false>, whose entry runs the
  ////  outcomes chunk by chunk; one int outcome, or a K-vector more than min(49, chunk_size), keeps its route)
  if constexpr (std::is_same<std::decay_t<T_n>, std::vector<int>>::value
                && ::nico::chunked_functions::takes_plain_operands<T_prob>::value) {
    if (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(beta.size()))) {
      return categorical_logit_lpmf<false>(ns, beta);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_prob> {
#endif

  return categorical_logit_lpmf<false>(ns, beta);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(ns), decltype(beta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_categorical_logit_lpmf>(ns, beta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_categorical_logit_lpmf, false>(
          [](const auto&... nico_a) { return categorical_logit_lpmf(nico_a...); }, ns, beta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(ns), decltype(beta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return categorical_logit_lpmf(nico_a...); }(ns, beta));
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
