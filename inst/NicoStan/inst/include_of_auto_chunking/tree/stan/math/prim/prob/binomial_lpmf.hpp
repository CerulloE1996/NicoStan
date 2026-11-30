#ifndef STAN_MATH_PRIM_PROB_BINOMIAL_LPMF_HPP
#define STAN_MATH_PRIM_PROB_BINOMIAL_LPMF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/binomial_coefficient_log.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/multiply_log.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <cmath>
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/binomial_lpmf_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Returns the log PMF for the binomial distribution evaluated at the
 * specified success, population size, and chance of success. If given
 * containers of matching lengths, returns the log sum of probabilities.
 *
 * @tparam T_n type of successes parameter
 * @tparam T_N type of population size parameter
 * @tparam T_prob type of chance of success parameter
 * @param n successes parameter
 * @param N population size parameter
 * @param theta chance of success parameter
 * @return log probability or log sum of probabilities
 * @throw std::domain_error if n is negative or greater than N
 * @throw std::domain_error if N is negative
 * @throw std::domain_error if theta is not a valid probability
 * @throw std::invalid_argument if container sizes mismatch
 */
template <bool propto, typename T_n, typename T_N, typename T_prob,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_n, T_N, T_prob>* = nullptr>
return_type_t<T_prob> binomial_lpmf(const T_n& n, const T_N& N,
                                    const T_prob& theta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/binomial_lpmf.hpp: rows more than min(50, chunk_size); the integer
  ////  data n and N each an int or an array of ints, read in place)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_prob>::value
                && (std::is_same<std::decay_t<T_n>, int>::value
                    || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)
                && (std::is_same<std::decay_t<T_N>, int>::value
                    || std::is_same<std::decay_t<T_N>, std::vector<int>>::value)) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(n, N, theta)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(theta)) {
      return ::nico::chunked_functions::binomial_lpmf_by_chunks<propto>(n, N, theta);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  //// (cut SB5: only when stock's body makes something, its own include_summand test; under propto an all-data call
  ////  returns 0 and is never stopped)
  if constexpr (include_summand<propto, T_prob>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("binomial_lpmf", static_cast<long>(max_size(n, N, theta)));
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_prob> {
#endif

  using T_partials_return = partials_return_t<T_n, T_N, T_prob>;
  using T_n_ref = ref_type_t<T_n>;
  using T_N_ref = ref_type_t<T_N>;
  using T_theta_ref = ref_type_t<T_prob>;
  static constexpr const char* function = "binomial_lpmf";
  check_consistent_sizes(function, "Successes variable", n,
                         "Population size parameter", N,
                         "Probability parameter", theta);

  T_n_ref n_ref = n;
  T_N_ref N_ref = N;
  T_theta_ref theta_ref = theta;

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    using std::log;
    check_bounded(function, "Successes variable", n_ref, 0, N_ref);
    check_nonnegative(function, "Population size parameter", N_ref);
    check_bounded(function, "Probability parameter", theta_ref, 0.0, 1.0);
    if (size_zero(n, N, theta)) {
      return 0.0;
    }
    if constexpr (!include_summand<propto, T_prob>::value) {
      return 0.0;
    }
    T_partials_return logp = 0;
    auto ops_partials = make_partials_propagator(theta_ref);
    scalar_seq_view<T_n_ref> n_vec(n_ref);
    scalar_seq_view<T_N_ref> N_vec(N_ref);
    scalar_seq_view<T_theta_ref> theta_vec(theta_ref);
    constexpr bool n_is_vec = is_vector<T_n>::value;
    constexpr bool N_is_vec = is_vector<T_N>::value;
    constexpr bool nN_scalar = !n_is_vec && !N_is_vec;
    const size_t size_theta = stan::math::size(theta);
    const size_t max_size_seq_view = max_size(n, N, theta);
    const auto n_s = !n_is_vec ? n_vec[0] : decltype(n_vec[0])(0);
    const auto N_s = !N_is_vec ? N_vec[0] : decltype(N_vec[0])(0);
    if constexpr (include_summand<propto>::value && nN_scalar) {
      logp += binomial_coefficient_log(N_s, n_s)
              * static_cast<T_partials_return>(max_size_seq_view);
    }
    if (size_theta == 1) {
      const T_partials_return th_s = theta_vec.val(0);
      T_partials_return sum_n(0.0);
      T_partials_return sum_N(0.0);
      if constexpr (nN_scalar) {
        sum_n = static_cast<T_partials_return>(n_s)
                * static_cast<T_partials_return>(max_size_seq_view);
        sum_N = static_cast<T_partials_return>(N_s)
                * static_cast<T_partials_return>(max_size_seq_view);
      } else {
        for (size_t i = 0; i < max_size_seq_view; i++) {
          const auto n_i = n_is_vec ? n_vec[i] : n_s;
          const auto N_i = N_is_vec ? N_vec[i] : N_s;
          if constexpr (include_summand<propto>::value) {
            logp += binomial_coefficient_log(N_i, n_i);
          }
          sum_n += n_i;
          sum_N += N_i;
        }
      }
      if (sum_N != 0) {
        if (sum_n == 0) {
          logp += sum_N * log1m(th_s);
        } else if (sum_n == sum_N) {
          logp += sum_n * log(th_s);
        } else {
          logp += sum_n * log(th_s) + (sum_N - sum_n) * log1m(th_s);
        }
        if constexpr (!is_constant_all<T_prob>::value) {
          if (sum_n == 0) {
            partials<0>(ops_partials)[0] -= sum_N / (1.0 - th_s);
          } else if (sum_n == sum_N) {
            partials<0>(ops_partials)[0] += sum_n / th_s;
          } else {
            partials<0>(ops_partials)[0]
                += (sum_n - sum_N * th_s) / (th_s * (1.0 - th_s));
          }
        }
      }
    } else {
      for (size_t i = 0; i < max_size_seq_view; i++) {
        const auto n_i = n_is_vec ? n_vec[i] : n_s;
        const auto N_i = N_is_vec ? N_vec[i] : N_s;
        if constexpr (include_summand<propto>::value && !nN_scalar) {
          logp += binomial_coefficient_log(N_i, n_i);
        }
        if (N_i != 0) {
          const T_partials_return th_i = theta_vec.val(i);
          if (n_i == 0) {
            logp += N_i * log1m(th_i);
          } else if (n_i == N_i) {
            logp += n_i * log(th_i);
          } else {
            logp += n_i * log(th_i) + (N_i - n_i) * log1m(th_i);
          }
          if constexpr (!is_constant_all<T_prob>::value) {
            if (n_i == 0) {
              partials<0>(ops_partials)[i] -= N_i / (1.0 - th_i);
            } else if (n_i == N_i) {
              partials<0>(ops_partials)[i] += n_i / th_i;
            } else {
              partials<0>(ops_partials)[i]
                  += (n_i - N_i * th_i) / (th_i * (1.0 - th_i));
            }
          }
        }
      }
    }
    return ops_partials.build(logp);
  }
#endif

  check_bounded(function, "Successes variable", value_of(n_ref), 0, N_ref);
  check_nonnegative(function, "Population size parameter", N_ref);
  check_bounded(function, "Probability parameter", value_of(theta_ref), 0.0,
                1.0);

  if (size_zero(n, N, theta)) {
    return 0.0;
  }
  if (!include_summand<propto, T_prob>::value) {
    return 0.0;
  }

  T_partials_return logp = 0;
  auto ops_partials = make_partials_propagator(theta_ref);

  scalar_seq_view<T_n_ref> n_vec(n_ref);
  scalar_seq_view<T_N_ref> N_vec(N_ref);
  scalar_seq_view<T_theta_ref> theta_vec(theta_ref);
  size_t size_theta = stan::math::size(theta);
  size_t max_size_seq_view = max_size(n, N, theta);

  VectorBuilder<true, T_partials_return, T_prob> log1m_theta(size_theta);
  for (size_t i = 0; i < size_theta; ++i) {
    log1m_theta[i] = log1m(theta_vec.val(i));
  }

  if (include_summand<propto>::value) {
    for (size_t i = 0; i < max_size_seq_view; ++i) {
      logp += binomial_coefficient_log(N_vec[i], n_vec[i]);
    }
  }

  for (size_t i = 0; i < max_size_seq_view; ++i) {
    if (N_vec[i] != 0) {
      if (n_vec[i] == 0) {
        logp += N_vec[i] * log1m_theta[i];
      } else if (n_vec[i] == N_vec[i]) {
        logp += n_vec[i] * log(theta_vec.val(i));
      } else {
        logp += n_vec[i] * log(theta_vec.val(i))
                + (N_vec[i] - n_vec[i]) * log1m_theta[i];
      }
    }
  }

  if (!is_constant_all<T_prob>::value) {
    if (size_theta == 1) {
      T_partials_return sum_n = 0;
      T_partials_return sum_N = 0;
      for (size_t i = 0; i < max_size_seq_view; ++i) {
        sum_n += n_vec[i];
        sum_N += N_vec[i];
      }
      const T_partials_return theta_dbl = theta_vec.val(0);
      if (sum_N != 0) {
        if (sum_n == 0) {
          partials<0>(ops_partials)[0] -= sum_N / (1.0 - theta_dbl);
        } else if (sum_n == sum_N) {
          partials<0>(ops_partials)[0] += sum_n / theta_dbl;
        } else {
          partials<0>(ops_partials)[0]
              += sum_n / theta_dbl - (sum_N - sum_n) / (1.0 - theta_dbl);
        }
      }
    } else {
      for (size_t i = 0; i < max_size_seq_view; ++i) {
        const T_partials_return theta_dbl = theta_vec.val(i);
        if (N_vec[i] != 0) {
          if (n_vec[i] == 0) {
            partials<0>(ops_partials)[i] -= N_vec[i] / (1.0 - theta_dbl);
          } else if (n_vec[i] == N_vec[i]) {
            partials<0>(ops_partials)[i] += n_vec[i] / theta_dbl;
          } else {
            partials<0>(ops_partials)[i]
                += n_vec[i] / theta_dbl
                   - (N_vec[i] - n_vec[i]) / (1.0 - theta_dbl);
          }
        }
      }
    }
  }

  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(N), decltype(theta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_binomial_lpmf>(n, N, theta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_binomial_lpmf, propto>(
          [](const auto&... nico_a) { return binomial_lpmf<propto>(nico_a...); }, n, N, theta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(N), decltype(theta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return binomial_lpmf<propto>(nico_a...); }(n, N, theta));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_n, typename T_N, typename T_prob>
inline return_type_t<T_prob> binomial_lpmf(const T_n& n, const T_N& N,
                                           const T_prob& theta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (operands its own file takes: straight to binomial_lpmf<false>, whose entry runs them chunk by chunk)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_prob>::value
                && (std::is_same<std::decay_t<T_n>, int>::value
                    || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)
                && (std::is_same<std::decay_t<T_N>, int>::value
                    || std::is_same<std::decay_t<T_N>, std::vector<int>>::value)) {
    return binomial_lpmf<false>(n, N, theta);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_prob> {
#endif

  return binomial_lpmf<false>(n, N, theta);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(N), decltype(theta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_binomial_lpmf>(n, N, theta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_binomial_lpmf, false>(
          [](const auto&... nico_a) { return binomial_lpmf(nico_a...); }, n, N, theta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(N), decltype(theta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return binomial_lpmf(nico_a...); }(n, N, theta));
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
