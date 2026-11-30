#ifndef STAN_MATH_PRIM_PROB_POISSON_LOG_LPMF_HPP
#define STAN_MATH_PRIM_PROB_POISSON_LOG_LPMF_HPP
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
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/promote_scalar.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_2_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

// PoissonLog(n|alpha)  [n >= 0]   = Poisson(n|exp(alpha))
template <bool propto, typename T_n, typename T_log_rate,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_n, T_log_rate>* = nullptr>
return_type_t<T_log_rate> poisson_log_lpmf(const T_n& n,
                                           const T_log_rate& alpha) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/poisson_log_lpmf.hpp: rows more than min(50, chunk_size); the counts
  ////  read in place)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_log_rate>::value
                && ::nico::chunked_functions::counts_read_in_place<T_n>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(n, alpha)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)) {
      return ::nico::chunked_functions::poisson_log_lpmf_by_chunks<propto>(n, alpha);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_log_rate> {
  //// (cut WB2 b: no chunked route took the call, so Stan's own whole body never runs above min(50, chunk_size)
  ////  elements, under stock's own include_summand test, as stock returns 0 without it)
  if constexpr (include_summand<propto, T_log_rate>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("poisson_log_lpmf", static_cast<long>(max_size(n, alpha)));
  }
#endif

  using T_partials_return = partials_return_t<T_n, T_log_rate>;
  using T_n_ref = ref_type_if_not_constant_t<T_n>;
  using T_alpha_ref = ref_type_if_not_constant_t<T_log_rate>;
  using std::isinf;
  static constexpr const char* function = "poisson_log_lpmf";
  check_consistent_sizes(function, "Random variable", n, "Log rate parameter",
                         alpha);

  T_n_ref n_ref = n;
  T_alpha_ref alpha_ref = alpha;

//// (cut WB2 c: the whole-vector loop of our own writing, not Stan's own body (A1); kept, never compiled)
// #ifdef NICOSTAN_AUTO_CHUNKING
#if 0
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    using std::exp;
    check_nonnegative(function, "Random variable", n_ref);
    check_not_nan(function, "Log rate parameter", alpha_ref);
    if (size_zero(n, alpha)) {
      return 0.0;
    }
    if constexpr (!include_summand<propto, T_log_rate>::value) {
      return 0.0;
    }
    const size_t N = max_size(n, alpha);
    scalar_seq_view<std::decay_t<T_n_ref>> n_vec(n_ref);
    scalar_seq_view<std::decay_t<T_alpha_ref>> alpha_vec(alpha_ref);
    auto alpha_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_alpha_ref>::value) {
        return alpha_vec.val(idx);
      } else {
        return value_of(alpha_vec[idx]);
      }
    };
    constexpr bool n_is_vec = is_vector<T_n>::value;
    constexpr bool a_is_vec = is_vector<T_log_rate>::value;
    if constexpr (!a_is_vec) {
      const T_partials_return a0 = alpha_at(0);
      if (INFTY == a0) {
        return LOG_ZERO;
      }
      if (NEGATIVE_INFTY == a0) {
        if constexpr (!n_is_vec) {
          if (n_vec[0] != 0) return LOG_ZERO;
        } else {
          for (size_t i = 0; i < N; i++) {
            if (n_vec[i] != 0) return LOG_ZERO;
          }
        }
      }
    } else {
      for (size_t i = 0, na = stan::math::size(alpha); i < na; i++) {
        if (INFTY == alpha_at(i)) {
          return LOG_ZERO;
        }
      }
      for (size_t i = 0; i < N; i++) {
        if (NEGATIVE_INFTY == alpha_at(i) && n_vec[i] != 0) {
          return LOG_ZERO;
        }
      }
    }
    auto ops_partials = make_partials_propagator(alpha_ref);
    T_partials_return logp(0.0);
    const T_partials_return a_s = alpha_at(0);
    const T_partials_return exp_a_s
        = !a_is_vec ? exp(a_s) : T_partials_return(0.0);
    const T_partials_return lg_n_s
        = (!n_is_vec && include_summand<propto>::value)
              ? lgamma(static_cast<double>(n_vec[0]) + 1.0)
              : T_partials_return(0.0);
    if constexpr (include_summand<propto>::value && !n_is_vec) {
      logp -= lg_n_s * N;
    }
    const T_partials_return n_s
        = !n_is_vec ? static_cast<double>(n_vec[0]) : T_partials_return(0.0);
    if constexpr (!a_is_vec) {
      T_partials_return sum_n(0.0);
      if constexpr (!n_is_vec) {
        sum_n = n_s * static_cast<T_partials_return>(N);
      } else {
        for (size_t i = 0; i < N; i++) {
          const T_partials_return n_i = static_cast<double>(n_vec[i]);
          sum_n += n_i;
          if constexpr (include_summand<propto>::value) {
            logp -= lgamma(n_i + 1.0);
          }
        }
      }
      logp += sum_n * a_s;
      if constexpr (include_summand<propto, T_log_rate>::value) {
        logp -= exp_a_s * N;
      }
      if constexpr (!is_constant_all<T_log_rate>::value) {
        partials<0>(ops_partials)[0] += sum_n - exp_a_s * N;
      }
    } else {
      for (size_t i = 0; i < N; i++) {
        const T_partials_return n_i
            = n_is_vec ? static_cast<double>(n_vec[i]) : n_s;
        const T_partials_return a_i = alpha_at(i);
        const T_partials_return exp_a_i = exp(a_i);
        logp += n_i * a_i;
        if constexpr (include_summand<propto, T_log_rate>::value) {
          logp -= exp_a_i;
        }
        if constexpr (include_summand<propto>::value && n_is_vec) {
          logp -= lgamma(n_i + 1.0);
        }
        if constexpr (!is_constant_all<T_log_rate>::value) {
          partials<0>(ops_partials)[i] += n_i - exp_a_i;
        }
      }
    }
    return ops_partials.build(logp);
  }
#endif

  decltype(auto) n_val = to_ref(as_value_column_array_or_scalar(n_ref));
  decltype(auto) alpha_val = to_ref(as_value_column_array_or_scalar(alpha_ref));

  check_nonnegative(function, "Random variable", n_val);
  check_not_nan(function, "Log rate parameter", alpha_val);

  if (size_zero(n, alpha)) {
    return 0.0;
  }
  if (!include_summand<propto, T_log_rate>::value) {
    return 0.0;
  }

  if (sum(promote_scalar<int>(INFTY == alpha_val))) {
    return LOG_ZERO;
  }

  size_t N = max_size(n, alpha);
  scalar_seq_view<decltype(n_val)> n_vec(n_val);
  scalar_seq_view<decltype(alpha_val)> alpha_vec(alpha_val);
  for (size_t i = 0; i < N; i++) {
    if (NEGATIVE_INFTY == alpha_vec[i] && n_vec[i] != 0) {
      return LOG_ZERO;
    }
  }

  auto ops_partials = make_partials_propagator(alpha_ref);

  const auto& exp_alpha
      = to_ref_if<!is_constant_all<T_log_rate>::value>(exp(alpha_val));

  T_partials_return logp = sum(n_val * alpha_val);
  if (include_summand<propto, T_log_rate>::value) {
    logp -= sum(exp_alpha) * N / math::size(alpha);
  }
  if (include_summand<propto>::value) {
    logp -= sum(lgamma(n_val + 1.0)) * N / math::size(n);
  }

  if (!is_constant_all<T_log_rate>::value) {
    partials<0>(ops_partials) = n_val - exp_alpha;
  }

  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(alpha)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_poisson_log_lpmf>(n, alpha)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_poisson_log_lpmf, propto>(
          [](const auto&... nico_a) { return poisson_log_lpmf<propto>(nico_a...); }, n, alpha);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(alpha)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return poisson_log_lpmf<propto>(nico_a...); }(n, alpha));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_n, typename T_log_rate>
inline return_type_t<T_log_rate> poisson_log_lpmf(const T_n& n,
                                                  const T_log_rate& alpha) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the same entry in the overload without propto, before the engine's route can take the call)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_log_rate>::value
                && ::nico::chunked_functions::counts_read_in_place<T_n>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(n, alpha)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)) {
      return ::nico::chunked_functions::poisson_log_lpmf_by_chunks<false>(n, alpha);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_log_rate> {
#endif

  return poisson_log_lpmf<false>(n, alpha);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(alpha)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_poisson_log_lpmf>(n, alpha)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_poisson_log_lpmf, false>(
          [](const auto&... nico_a) { return poisson_log_lpmf(nico_a...); }, n, alpha);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(alpha)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return poisson_log_lpmf(nico_a...); }(n, alpha));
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
