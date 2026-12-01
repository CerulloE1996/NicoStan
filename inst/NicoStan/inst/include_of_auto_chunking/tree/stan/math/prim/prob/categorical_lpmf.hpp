#ifndef STAN_MATH_PRIM_PROB_CATEGORICAL_LPMF_HPP
#define STAN_MATH_PRIM_PROB_CATEGORICAL_LPMF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/sum.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#endif
#include <cmath>
#include <vector>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/categorical_lpmf_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

namespace stan {
namespace math {

// Categorical(n|theta)  [0 < n <= N;   0 <= theta[n] <= 1;  SUM theta = 1]
template <bool propto, typename T_prob,
          require_eigen_col_vector_t<T_prob>* = nullptr>
return_type_t<T_prob> categorical_lpmf(int n, const T_prob& theta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<T_prob> {
#endif

  static constexpr const char* function = "categorical_lpmf";
  using std::log;

  check_bounded(function, "Number of categories", n, 1, theta.size());
  ref_type_t<T_prob> theta_ref = theta;
  check_simplex(function, "Probabilities parameter", value_of(theta_ref));

  if (include_summand<propto, T_prob>::value) {
    return log(theta_ref.coeff(n - 1));
  }
  return 0.0;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(theta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_categorical_lpmf>(n, theta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_categorical_lpmf, propto>(
          [](const auto&... nico_a) { return categorical_lpmf<propto>(nico_a...); }, n, theta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(theta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return categorical_lpmf<propto>(nico_a...); }(n, theta));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <bool propto, typename T_prob,
          require_eigen_col_vector_t<T_prob>* = nullptr>
return_type_t<T_prob> categorical_lpmf(const std::vector<int>& ns,
                                       const T_prob& theta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the N outcomes chunk by chunk in its own file, functions/categorical_lpmf.hpp: outcomes
  ////  min(49, chunk_size) or more; the K-vector theta's log done once for the call by Stan's own log, whatever K:
  ////  below min(49, chunk_size) as Stan makes it, at that size or more by log's own chunked route)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_prob>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(ns.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(theta)) {
      return ::nico::chunked_functions::categorical_lpmf_by_chunks<propto>(ns, theta);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or more)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("categorical_lpmf", static_cast<long>(ns.size()));
  auto nico_body_of_the_call = [&]() -> return_type_t<T_prob> {
#endif

  static constexpr const char* function = "categorical_lpmf";

  check_bounded(function, "element of outcome array", ns, 1, theta.size());
  ref_type_t<T_prob> theta_ref = theta;
  check_simplex(function, "Probabilities parameter", value_of(theta_ref));

  if (!include_summand<propto, T_prob>::value) {
    return 0.0;
  }

  if (ns.size() == 0) {
    return 0.0;
  }

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1 c: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()) {
    auto ops_partials = make_partials_propagator(theta_ref);
    const auto& theta_val = value_of(theta_ref);
    const Eigen::Index K = theta_ref.size();
    double lp = 0.0;
    if (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(K))) {
      size_t counts[50];
      for (Eigen::Index k = 0; k < K; k++) counts[k] = 0;
      for (size_t i = 0; i < ns.size(); i++) {
        ++counts[ns[i] - 1];
      }
      for (Eigen::Index k = 0; k < K; k++) {
        if (counts[k] > 0) {
          const double cnt = static_cast<double>(counts[k]);
          const double th = theta_val.coeff(k);
          lp += cnt * std::log(th);
          if constexpr (!is_constant_all<T_prob>::value) {
            partials<0>(ops_partials)[k] = cnt / th;
          }
        }
      }
    } else if constexpr (!is_constant_all<T_prob>::value) {
      for (size_t i = 0; i < ns.size(); i++) {
        partials<0>(ops_partials)[ns[i] - 1] += 1.0;
      }
      for (Eigen::Index k = 0; k < K; k++) {
        const double cnt = partials<0>(ops_partials)[k];
        if (cnt > 0.0) {
          const double th = theta_val.coeff(k);
          lp += cnt * std::log(th);
          partials<0>(ops_partials)[k] = cnt / th;
        }
      }
    } else {
      for (size_t i = 0; i < ns.size(); i++) {
        lp += std::log(theta_val.coeff(static_cast<Eigen::Index>(ns[i] - 1)));
      }
    }
    return ops_partials.build(lp);
  }
#endif

  Eigen::Matrix<value_type_t<T_prob>, -1, 1> log_theta
      = log(theta_ref);
  Eigen::Matrix<return_type_t<T_prob>, -1, 1> log_theta_ns(
      ns.size());
  for (size_t i = 0; i < ns.size(); ++i) {
    log_theta_ns(i) = log_theta(ns[i] - 1);
  }

  return sum(log_theta_ns);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(ns), decltype(theta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_categorical_lpmf>(ns, theta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_categorical_lpmf, propto>(
          [](const auto&... nico_a) { return categorical_lpmf<propto>(nico_a...); }, ns, theta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(ns), decltype(theta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return categorical_lpmf<propto>(nico_a...); }(ns, theta));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_n, typename T_prob, require_st_integral<T_n>* = nullptr,
          require_eigen_col_vector_t<T_prob>* = nullptr>
inline return_type_t<T_prob> categorical_lpmf(const T_n& ns,
                                              const T_prob& theta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<T_prob> {
#endif

  return categorical_lpmf<false>(ns, theta);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(ns), decltype(theta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_categorical_lpmf>(ns, theta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_categorical_lpmf, false>(
          [](const auto&... nico_a) { return categorical_lpmf(nico_a...); }, ns, theta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(ns), decltype(theta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return categorical_lpmf(nico_a...); }(ns, theta));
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
