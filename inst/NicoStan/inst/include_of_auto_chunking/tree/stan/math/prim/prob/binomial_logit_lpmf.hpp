#ifndef STAN_MATH_PRIM_PROB_BINOMIAL_LOGIT_LPMF_HPP
#define STAN_MATH_PRIM_PROB_BINOMIAL_LOGIT_LPMF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_value_column_array_or_scalar.hpp>
#include <stan/math/prim/fun/binomial_coefficient_log.hpp>
#include <stan/math/prim/fun/log_inv_logit.hpp>
#include <stan/math/prim/fun/log1m_inv_logit.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <cmath>
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/binomial_logit_lpmf_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Binomial log PMF in logit parametrization. Binomial(n|n, inv_logit(alpha))
 *
 * If given vectors of matching lengths, returns
 * the log sum of probabilities.
 *
 * @param n successes variable
 * @param N population size parameter
 * @param alpha logit transformed probability parameter
 * @return log probability or log sum of probabilities
 * @throw std::domain_error if N is negative or probability parameter is invalid
 * @throw std::invalid_argument if vector sizes do not match
 */
template <bool propto, typename T_n, typename T_N, typename T_prob,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_n, T_N, T_prob>* = nullptr>
return_type_t<T_prob> binomial_logit_lpmf(const T_n& n, const T_N& N,
                                          const T_prob& alpha) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/binomial_logit_lpmf.hpp: rows more than min(50, chunk_size); the
  ////  integer data n and N each an int or an array of ints, read in place)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_prob>::value
                && (std::is_same<std::decay_t<T_n>, int>::value
                    || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)
                && (std::is_same<std::decay_t<T_N>, int>::value
                    || std::is_same<std::decay_t<T_N>, std::vector<int>>::value)) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(n, N, alpha)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)) {
      return ::nico::chunked_functions::binomial_logit_lpmf_by_chunks<propto>(n, N, alpha);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  //// (cut SB5: only when stock's body makes something, its own include_summand test; under propto an all-data call
  ////  returns 0 and is never stopped)
  if constexpr (include_summand<propto, T_prob>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("binomial_logit_lpmf", static_cast<long>(max_size(n, N, alpha)));
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_prob> {
#endif

  using T_partials_return = partials_return_t<T_n, T_N, T_prob>;
  using T_n_ref = ref_type_if_not_constant_t<T_n>;
  using T_N_ref = ref_type_if_not_constant_t<T_N>;
  using T_alpha_ref = ref_type_if_not_constant_t<T_prob>;
  static constexpr const char* function = "binomial_logit_lpmf";
  check_consistent_sizes(function, "Successes variable", n,
                         "Population size parameter", N,
                         "Probability parameter", alpha);

  T_n_ref n_ref = n;
  T_N_ref N_ref = N;
  T_alpha_ref alpha_ref = alpha;

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    using std::exp;
    check_bounded(function, "Successes variable", n_ref, 0, N_ref);
    check_nonnegative(function, "Population size parameter", N_ref);
    check_finite(function, "Probability parameter", alpha_ref);
    if (size_zero(n, N, alpha)) {
      return 0.0;
    }
    if constexpr (!include_summand<propto, T_prob>::value) {
      return 0.0;
    }
    const size_t maximum_size = max_size(n, N, alpha);
    scalar_seq_view<std::decay_t<T_n_ref>> n_seq(n_ref);
    scalar_seq_view<std::decay_t<T_N_ref>> N_seq(N_ref);
    scalar_seq_view<std::decay_t<T_alpha_ref>> alpha_seq(alpha_ref);
    auto alpha_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_alpha_ref>::value) {
        return alpha_seq.val(idx);
      } else {
        return value_of(alpha_seq[idx]);
      }
    };
    constexpr bool a_is_vec = is_vector<T_prob>::value;
    auto ops_partials = make_partials_propagator(alpha_ref);
    const T_partials_return a_s = alpha_at(0);
    const T_partials_return e_abs_s
        = !a_is_vec ? exp(-fabs(a_s)) : T_partials_return(0.0);
    const T_partials_return l1pe_s
        = !a_is_vec ? log1p(e_abs_s) : T_partials_return(0.0);
    const T_partials_return inv_logit_s
        = (!a_is_vec && !is_constant_all<T_prob>::value)
              ? ((a_s >= 0.0 ? T_partials_return(1.0) : e_abs_s)
                 / (T_partials_return(1.0) + e_abs_s))
              : T_partials_return(0.0);
    constexpr bool bcl_scalar = (!is_vector<T_n>::value && !is_vector<T_N>::value);
    T_partials_return logp(0.0);
    if constexpr (include_summand<propto, T_n, T_N>::value && bcl_scalar) {
      logp += binomial_coefficient_log(N_seq[0], n_seq[0]) * maximum_size;
    }
    if constexpr (!a_is_vec) {
      T_partials_return sum_n(0.0);
      T_partials_return sum_N(0.0);
      for (size_t i = 0; i < maximum_size; i++) {
        const auto n_i = n_seq[i];
        const auto N_i = N_seq[i];
        sum_n += n_i;
        sum_N += N_i;
        if constexpr (include_summand<propto, T_n, T_N>::value && !bcl_scalar) {
          logp += binomial_coefficient_log(N_i, n_i);
        }
      }
      logp += (a_s >= 0.0 ? -(sum_N - sum_n) * a_s : sum_n * a_s)
              - sum_N * l1pe_s;
      if constexpr (!is_constant_all<T_prob>::value) {
        partials<0>(ops_partials)[0] += sum_n - sum_N * inv_logit_s;
      }
    } else {
      for (size_t i = 0; i < maximum_size; i++) {
        const auto n_i = n_seq[i];
        const auto N_i = N_seq[i];
        const T_partials_return a_i = alpha_at(i);
        const T_partials_return e_abs_i = exp(-fabs(a_i));
        const T_partials_return l1pe_i = log1p(e_abs_i);
        logp += (a_i >= 0.0 ? -(N_i - n_i) * a_i : n_i * a_i) - N_i * l1pe_i;
        if constexpr (include_summand<propto, T_n, T_N>::value && !bcl_scalar) {
          logp += binomial_coefficient_log(N_i, n_i);
        }
        if constexpr (!is_constant_all<T_prob>::value) {
          const T_partials_return il_i
              = (a_i >= 0.0 ? T_partials_return(1.0) : e_abs_i)
                / (T_partials_return(1.0) + e_abs_i);
          partials<0>(ops_partials)[i] += n_i - N_i * il_i;
        }
      }
    }
    return ops_partials.build(logp);
  }
#endif

  decltype(auto) n_val = to_ref(as_value_column_array_or_scalar(n_ref));
  decltype(auto) N_val = to_ref(as_value_column_array_or_scalar(N_ref));
  decltype(auto) alpha_val = to_ref(as_value_column_array_or_scalar(alpha_ref));

  check_bounded(function, "Successes variable", value_of(n_val), 0, N_val);
  check_nonnegative(function, "Population size parameter", N_val);
  check_finite(function, "Probability parameter", alpha_val);

  if (size_zero(n, N, alpha)) {
    return 0.0;
  }
  if (!include_summand<propto, T_prob>::value) {
    return 0.0;
  }

  const auto& log_inv_logit_alpha
      = to_ref_if<!is_constant_all<T_prob>::value>(log_inv_logit(alpha_val));
  const auto& log1m_inv_logit_alpha
      = to_ref_if<!is_constant_all<T_prob>::value>(log1m_inv_logit(alpha_val));

  size_t maximum_size = max_size(n, N, alpha);
  T_partials_return logp = sum(n_val * log_inv_logit_alpha
                               + (N_val - n_val) * log1m_inv_logit_alpha);
  if (include_summand<propto, T_n, T_N>::value) {
    logp += sum(binomial_coefficient_log(N_val, n_val)) * maximum_size
            / max_size(n, N);
  }

  auto ops_partials = make_partials_propagator(alpha_ref);
  if (!is_constant_all<T_prob>::value) {
    edge<0>(ops_partials).partials_ = n_val - N_val * exp(log_inv_logit_alpha);
  }

  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(N), decltype(alpha)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_binomial_logit_lpmf>(n, N, alpha)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_binomial_logit_lpmf, propto>(
          [](const auto&... nico_a) { return binomial_logit_lpmf<propto>(nico_a...); }, n, N, alpha);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(N), decltype(alpha)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return binomial_logit_lpmf<propto>(nico_a...); }(n, N, alpha));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_n, typename T_N, typename T_prob>
inline return_type_t<T_prob> binomial_logit_lpmf(const T_n& n, const T_N& N,
                                                 const T_prob& alpha) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (operands its own file takes: straight to binomial_logit_lpmf<false>, whose entry runs them chunk by chunk)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_prob>::value
                && (std::is_same<std::decay_t<T_n>, int>::value
                    || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)
                && (std::is_same<std::decay_t<T_N>, int>::value
                    || std::is_same<std::decay_t<T_N>, std::vector<int>>::value)) {
    return binomial_logit_lpmf<false>(n, N, alpha);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_prob> {
#endif

  return binomial_logit_lpmf<false>(n, N, alpha);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(N), decltype(alpha)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_binomial_logit_lpmf>(n, N, alpha)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_binomial_logit_lpmf, false>(
          [](const auto&... nico_a) { return binomial_logit_lpmf(nico_a...); }, n, N, alpha);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(N), decltype(alpha)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return binomial_logit_lpmf(nico_a...); }(n, N, alpha));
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
