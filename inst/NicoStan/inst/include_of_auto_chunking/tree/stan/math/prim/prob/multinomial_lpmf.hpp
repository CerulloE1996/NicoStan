#ifndef STAN_MATH_PRIM_PROB_MULTINOMIAL_LPMF_HPP
#define STAN_MATH_PRIM_PROB_MULTINOMIAL_LPMF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/multiply_log.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>
#endif
#include <vector>

#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_1_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {
// Multinomial(ns|N, theta)   [0 <= n <= N;  SUM ns = N;
//                            0 <= theta[n] <= 1;  SUM theta = 1]
template <bool propto, typename T_prob,
          require_eigen_col_vector_t<T_prob>* = nullptr>
return_type_t<T_prob> multinomial_lpmf(const std::vector<int>& ns,
                                       const T_prob& theta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/multinomial_lpmf.hpp: K categories more than min(50, chunk_size);
  ////  the counts read in place)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_prob>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(ns.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(theta)) {
      return ::nico::chunked_functions::multinomial_lpmf_by_chunks<propto>(ns, theta);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_prob> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  //// (cut SB5: only when stock's body makes something, include_summand of the call's operands; under propto an
  ////  all-data call returns 0 and is never stopped)
  if constexpr (include_summand<propto, T_prob>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("multinomial_lpmf", static_cast<long>(ns.size()));
  }
#endif

  static constexpr const char* function = "multinomial_lpmf";
  check_size_match(function, "Size of number of trials variable", ns.size(),
                   "rows of probabilities parameter", theta.rows());
  check_nonnegative(function, "Number of trials variable", ns);
  const auto& theta_ref = to_ref(theta);
  check_simplex(function, "Probabilities parameter", theta_ref);

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (the block of before the one density design, left here unused: one loop over every row, its partials in a
  ////  partials_propagator on the arena, N of them each gradient; never defined, so never compiled)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    auto ops_partials = make_partials_propagator(theta_ref);
    constexpr bool need_grad = !is_constant_all<T_prob>::value;
    double lp = 0.0;
    if constexpr (include_summand<propto>::value) {
      double n_sum = 1.0;
      for (size_t i = 0; i < ns.size(); i++) {
        n_sum += static_cast<double>(ns[i]);
        lp -= lgamma(static_cast<double>(ns[i]) + 1.0);
      }
      lp += lgamma(n_sum);
    }
    if constexpr (include_summand<propto, T_prob>::value) {
      const auto& theta_val = value_of(theta_ref);
      for (size_t i = 0; i < ns.size(); i++) {
        const int ni = ns[i];
        const Eigen::Index ki = static_cast<Eigen::Index>(i);
        const double ti = theta_val.coeff(ki);
        if (ni != 0) {
          lp += static_cast<double>(ni) * std::log(ti);
          if constexpr (need_grad) {
            partials<0>(ops_partials)[ki] = static_cast<double>(ni) / ti;
          }
        }
      }
    }
    return ops_partials.build(lp);
  }
#endif

  return_type_t<T_prob> lp(0.0);

  if (include_summand<propto>::value) {
    double sum = 1.0;
    for (int n : ns) {
      sum += n;
      lp -= lgamma(n + 1.0);
    }
    lp += lgamma(sum);
  }
  if (include_summand<propto, T_prob>::value) {
    for (unsigned int i = 0; i < ns.size(); ++i) {
      lp += multiply_log(ns[i], theta_ref.coeff(i));
    }
  }
  return lp;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(ns), decltype(theta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multinomial_lpmf>(ns, theta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multinomial_lpmf, propto>(
          [](const auto&... nico_a) { return multinomial_lpmf<propto>(nico_a...); }, ns, theta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(ns), decltype(theta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multinomial_lpmf<propto>(nico_a...); }(ns, theta));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_prob>
return_type_t<T_prob> multinomial_lpmf(const std::vector<int>& ns,
                                       const T_prob& theta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the call without propto, Stan's propto false: chunk by chunk as above, before the engine's route)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_prob>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(ns.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(theta)) {
      return ::nico::chunked_functions::multinomial_lpmf_by_chunks<false>(ns, theta);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_prob> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("multinomial_lpmf", static_cast<long>(ns.size()));
#endif

  return multinomial_lpmf<false>(ns, theta);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(ns), decltype(theta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multinomial_lpmf>(ns, theta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multinomial_lpmf, false>(
          [](const auto&... nico_a) { return multinomial_lpmf(nico_a...); }, ns, theta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(ns), decltype(theta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multinomial_lpmf(nico_a...); }(ns, theta));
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
