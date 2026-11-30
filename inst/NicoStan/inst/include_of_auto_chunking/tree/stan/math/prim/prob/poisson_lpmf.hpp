#ifndef STAN_MATH_PRIM_PROB_POISSON_LPMF_HPP
#define STAN_MATH_PRIM_PROB_POISSON_LPMF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/as_array_or_scalar.hpp>
#include <stan/math/prim/fun/as_value_column_array_or_scalar.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/is_inf.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/multiply_log.hpp>
#include <stan/math/prim/fun/promote_scalar.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/sum.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_2_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

// Poisson(n|lambda)  [lambda > 0;  n >= 0]
template <bool propto, typename T_n, typename T_rate,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_n, T_rate>* = nullptr>
return_type_t<T_rate> poisson_lpmf(const T_n& n, const T_rate& lambda) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/poisson_lpmf.hpp: rows more than min(50, chunk_size); the counts
  ////  read in place)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_rate>::value
                && ::nico::chunked_functions::counts_read_in_place<T_n>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(n, lambda)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(lambda)) {
      return ::nico::chunked_functions::poisson_lpmf_by_chunks<propto>(n, lambda);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_rate> {
  //// (cut WB2 b: no chunked route took the call, so Stan's own whole body never runs above min(50, chunk_size)
  ////  elements, under stock's own include_summand test, as stock returns 0 without it)
  if constexpr (include_summand<propto, T_rate>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("poisson_lpmf", static_cast<long>(max_size(n, lambda)));
  }
#endif

  using T_partials_return = partials_return_t<T_n, T_rate>;
  using T_n_ref = ref_type_if_not_constant_t<T_n>;
  using T_lambda_ref = ref_type_if_not_constant_t<T_rate>;
  using std::isinf;
  static constexpr const char* function = "poisson_lpmf";
  check_consistent_sizes(function, "Random variable", n, "Rate parameter",
                         lambda);

  T_n_ref n_ref = n;
  T_lambda_ref lambda_ref = lambda;

//// (cut WB2 c: the whole-vector loop of our own writing, not Stan's own body (A1); kept, never compiled)
// #ifdef NICOSTAN_AUTO_CHUNKING
#if 0
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    check_nonnegative(function, "Random variable", n_ref);
    check_nonnegative(function, "Rate parameter", lambda_ref);
    if (size_zero(n, lambda)) {
      return 0.0;
    }
    if constexpr (!include_summand<propto, T_rate>::value) {
      return 0.0;
    }
    const size_t N = max_size(n, lambda);
    scalar_seq_view<std::decay_t<T_n_ref>> n_vec(n_ref);
    scalar_seq_view<std::decay_t<T_lambda_ref>> lambda_vec(lambda_ref);
    auto lambda_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_lambda_ref>::value) {
        return lambda_vec.val(idx);
      } else {
        return value_of(lambda_vec[idx]);
      }
    };
    if constexpr (!is_vector<T_rate>::value) {
      const T_partials_return l0 = lambda_at(0);
      if (isinf(l0)) {
        return LOG_ZERO;
      }
      if (l0 == 0) {
        if constexpr (!is_vector<T_n>::value) {
          if (n_vec[0] != 0) return LOG_ZERO;
        } else {
          for (size_t i = 0; i < N; i++) {
            if (n_vec[i] != 0) return LOG_ZERO;
          }
        }
      }
    } else {
      for (size_t i = 0, nl = stan::math::size(lambda); i < nl; i++) {
        if (isinf(lambda_at(i))) {
          return LOG_ZERO;
        }
      }
      for (size_t i = 0; i < N; i++) {
        if (lambda_at(i) == 0 && n_vec[i] != 0) {
          return LOG_ZERO;
        }
      }
    }
    auto ops_partials = make_partials_propagator(lambda_ref);
    T_partials_return logp(0.0);
    const T_partials_return lg_n_s
        = (!is_vector<T_n>::value && include_summand<propto>::value)
              ? lgamma(static_cast<double>(n_vec[0]) + 1.0)
              : T_partials_return(0.0);
    if constexpr (include_summand<propto>::value && !is_vector<T_n>::value) {
      logp -= lg_n_s * N;
    }
    if constexpr (!is_vector<T_rate>::value) {
      const T_partials_return l_s = lambda_at(0);
      T_partials_return sum_n(0.0);
      for (size_t i = 0; i < N; i++) {
        const T_partials_return n_i = static_cast<double>(n_vec[i]);
        sum_n += n_i;
        if constexpr (include_summand<propto>::value && is_vector<T_n>::value) {
          logp -= lgamma(n_i + 1.0);
        }
      }
      logp += multiply_log(sum_n, l_s);
      if constexpr (include_summand<propto, T_rate>::value) {
        logp -= l_s * static_cast<T_partials_return>(N);
      }
      if constexpr (!is_constant_all<T_rate>::value) {
        partials<0>(ops_partials)[0]
            += sum_n / l_s - static_cast<T_partials_return>(N);
      }
    } else {
      for (size_t i = 0; i < N; i++) {
        const T_partials_return n_i = static_cast<double>(n_vec[i]);
        const T_partials_return l_i = lambda_at(i);
        logp += multiply_log(n_i, l_i);
        if constexpr (include_summand<propto, T_rate>::value) {
          logp -= l_i;
        }
        if constexpr (include_summand<propto>::value && is_vector<T_n>::value) {
          logp -= lgamma(n_i + 1.0);
        }
        if constexpr (!is_constant_all<T_rate>::value) {
          partials<0>(ops_partials)[i] += n_i / l_i - 1.0;
        }
      }
    }
    return ops_partials.build(logp);
  }
#endif

  decltype(auto) n_val = to_ref(as_value_column_array_or_scalar(n_ref));
  decltype(auto) lambda_val
      = to_ref(as_value_column_array_or_scalar(lambda_ref));

  check_nonnegative(function, "Random variable", n_val);
  check_nonnegative(function, "Rate parameter", lambda_val);

  if (size_zero(n, lambda)) {
    return 0.0;
  }
  if (!include_summand<propto, T_rate>::value) {
    return 0.0;
  }

  if (sum(promote_scalar<int>(isinf(lambda_val)))) {
    return LOG_ZERO;
  }

  size_t N = max_size(n, lambda);
  scalar_seq_view<decltype(n_val)> n_vec(n_val);
  scalar_seq_view<decltype(lambda_val)> lambda_vec(lambda_val);
  for (size_t i = 0; i < N; i++) {
    if (lambda_vec[i] == 0 && n_vec[i] != 0) {
      return LOG_ZERO;
    }
  }

  auto ops_partials = make_partials_propagator(lambda_ref);

  T_partials_return logp = stan::math::sum(multiply_log(n_val, lambda_val));
  if (include_summand<propto, T_rate>::value) {
    logp -= sum(lambda_val) * N / math::size(lambda);
  }
  if (include_summand<propto>::value) {
    logp -= sum(lgamma(n_val + 1.0)) * N / math::size(n);
  }

  if (!is_constant_all<T_rate>::value) {
    partials<0>(ops_partials) = n_val / lambda_val - 1.0;
  }

  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(lambda)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_poisson_lpmf>(n, lambda)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_poisson_lpmf, propto>(
          [](const auto&... nico_a) { return poisson_lpmf<propto>(nico_a...); }, n, lambda);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(lambda)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return poisson_lpmf<propto>(nico_a...); }(n, lambda));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_n, typename T_rate>
inline return_type_t<T_rate> poisson_lpmf(const T_n& n, const T_rate& lambda) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the same entry in the overload without propto, before the engine's route can take the call)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_rate>::value
                && ::nico::chunked_functions::counts_read_in_place<T_n>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(n, lambda)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(lambda)) {
      return ::nico::chunked_functions::poisson_lpmf_by_chunks<false>(n, lambda);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_rate> {
#endif

  return poisson_lpmf<false>(n, lambda);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(lambda)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_poisson_lpmf>(n, lambda)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_poisson_lpmf, false>(
          [](const auto&... nico_a) { return poisson_lpmf(nico_a...); }, n, lambda);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(lambda)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return poisson_lpmf(nico_a...); }(n, lambda));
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
