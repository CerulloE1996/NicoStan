#ifndef STAN_MATH_PRIM_PROB_HYPERGEOMETRIC_LPMF_HPP
#define STAN_MATH_PRIM_PROB_HYPERGEOMETRIC_LPMF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/hypergeometric_lpmf_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/binomial_coefficient_log.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>

namespace stan {
namespace math {

// Hypergeometric(n|N, a, b)  [0 <= n <= a;  0 <= N-n <= b;  0 <= N <= a+b]
// n: #white balls drawn;  N: #balls drawn;
// a: #white balls;  b: #black balls
template <bool propto, typename T_n, typename T_N, typename T_a, typename T_b>
double hypergeometric_lpmf(const T_n& n, const T_N& N, const T_a& a,
                           const T_b& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/hypergeometric_lpmf.hpp: integer rows, an int or a std::vector<int>
  ////  each, more than min(50, chunk_size) rows)
  if constexpr (::nico::chunked_functions::is_an_int_or_ints_of_hypergeometric_lpmf<T_n>::value
                && ::nico::chunked_functions::is_an_int_or_ints_of_hypergeometric_lpmf<T_N>::value
                && ::nico::chunked_functions::is_an_int_or_ints_of_hypergeometric_lpmf<T_a>::value
                && ::nico::chunked_functions::is_an_int_or_ints_of_hypergeometric_lpmf<T_b>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(n, N, a, b)))) {
      return ::nico::chunked_functions::hypergeometric_lpmf_by_chunks<propto>(n, N, a, b);
    }
  }
  auto nico_body_of_the_call = [&]() -> double {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  //// (cut SB5: only when stock's body makes something, its own include_summand test; under propto an all-data call
  ////  returns 0 and is never stopped)
  if constexpr (include_summand<propto>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("hypergeometric_lpmf", static_cast<long>(max_size(n, N, a, b)));
  }
#endif

  static constexpr const char* function = "hypergeometric_lpmf";
  check_bounded(function, "Successes variable", value_of(n), 0, a);
  check_consistent_sizes(function, "Successes variable", n, "Draws parameter",
                         N, "Successes in population parameter", a,
                         "Failures in population parameter", b);
  check_greater_or_equal(function, "Draws parameter", N, n);

  if (size_zero(n, N, a, b)) {
    return 0.0;
  }

  double logp(0.0);

  scalar_seq_view<T_n> n_vec(n);
  scalar_seq_view<T_N> N_vec(N);
  scalar_seq_view<T_a> a_vec(a);
  scalar_seq_view<T_b> b_vec(b);
  size_t max_size_seq_view = max_size(n, N, a, b);

  for (size_t i = 0; i < max_size_seq_view; i++) {
    check_bounded(function, "Draws parameter minus successes variable",
                  N_vec[i] - n_vec[i], 0, b_vec[i]);
    check_bounded(function, "Draws parameter", N_vec[i], 0,
                  a_vec[i] + b_vec[i]);
  }

  if (!include_summand<propto>::value) {
    return 0.0;
  }

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    constexpr bool t1_const = !is_vector<T_a>::value && !is_vector<T_n>::value;
    constexpr bool t2_const = !is_vector<T_b>::value && !is_vector<T_N>::value
                              && !is_vector<T_n>::value;
    constexpr bool t3_const = !is_vector<T_a>::value && !is_vector<T_b>::value
                              && !is_vector<T_N>::value;
    if constexpr (t1_const) {
      logp += static_cast<double>(max_size_seq_view)
              * math::binomial_coefficient_log(a_vec[0], n_vec[0]);
    }
    if constexpr (t2_const) {
      logp += static_cast<double>(max_size_seq_view)
              * math::binomial_coefficient_log(b_vec[0], N_vec[0] - n_vec[0]);
    }
    if constexpr (t3_const) {
      logp -= static_cast<double>(max_size_seq_view)
              * math::binomial_coefficient_log(a_vec[0] + b_vec[0], N_vec[0]);
    }
    if constexpr (!t1_const || !t2_const || !t3_const) {
      for (size_t i = 0; i < max_size_seq_view; i++) {
        if constexpr (!t1_const) {
          logp += math::binomial_coefficient_log(a_vec[i], n_vec[i]);
        }
        if constexpr (!t2_const) {
          logp += math::binomial_coefficient_log(b_vec[i],
                                                 N_vec[i] - n_vec[i]);
        }
        if constexpr (!t3_const) {
          logp -= math::binomial_coefficient_log(a_vec[i] + b_vec[i], N_vec[i]);
        }
      }
    }
    return logp;
  }
#endif

  for (size_t i = 0; i < max_size_seq_view; i++) {
    logp += math::binomial_coefficient_log(a_vec[i], n_vec[i])
            + math::binomial_coefficient_log(b_vec[i], N_vec[i] - n_vec[i])
            - math::binomial_coefficient_log(a_vec[i] + b_vec[i], N_vec[i]);
  }
  return logp;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(N), decltype(a), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_hypergeometric_lpmf>(n, N, a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_hypergeometric_lpmf, propto>(
          [](const auto&... nico_a) { return hypergeometric_lpmf<propto>(nico_a...); }, n, N, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(N), decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return hypergeometric_lpmf<propto>(nico_a...); }(n, N, a, b));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_n, typename T_N, typename T_a, typename T_b>
inline double hypergeometric_lpmf(const T_n& n, const T_N& N, const T_a& a,
                                  const T_b& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> double {
#endif

  return hypergeometric_lpmf<false>(n, N, a, b);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(N), decltype(a), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_hypergeometric_lpmf>(n, N, a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_hypergeometric_lpmf, false>(
          [](const auto&... nico_a) { return hypergeometric_lpmf(nico_a...); }, n, N, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(N), decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return hypergeometric_lpmf(nico_a...); }(n, N, a, b));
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
