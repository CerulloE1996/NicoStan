#ifndef STAN_MATH_PRIM_PROB_BERNOULLI_LPMF_HPP
#define STAN_MATH_PRIM_PROB_BERNOULLI_LPMF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/bernoulli_lpmf_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Returns the log PMF of the Bernoulli distribution. If containers are
 * supplied, returns the log sum of the probabilities.
 *
 * @tparam T_n type of integer parameters
 * @tparam T_prob type of chance of success parameters
 * @param n integer parameter
 * @param theta chance of success parameter
 * @return log probability or log sum of probabilities
 * @throw std::domain_error if theta is not a valid probability
 * @throw std::invalid_argument if container sizes mismatch.
 */
template <bool propto, typename T_n, typename T_prob,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_n, T_prob>* = nullptr>
return_type_t<T_prob> bernoulli_lpmf(const T_n& n, const T_prob& theta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/bernoulli_lpmf.hpp: rows more than min(50, chunk_size); the integer
  ////  data n an int or an array of ints, read in place)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_prob>::value
                && (std::is_same<std::decay_t<T_n>, int>::value
                    || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(n, theta)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(theta)) {
      return ::nico::chunked_functions::bernoulli_lpmf_by_chunks<propto>(n, theta);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_prob> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("bernoulli_lpmf", static_cast<long>(max_size(n, theta)));
#endif

  using T_partials_return = partials_return_t<T_n, T_prob>;
  using T_theta_ref = ref_type_t<T_prob>;
  using T_n_ref = ref_type_t<T_n>;
  using std::log;
  static constexpr const char* function = "bernoulli_lpmf";
  check_consistent_sizes(function, "Random variable", n,
                         "Probability parameter", theta);
  const T_n_ref n_ref = to_ref(n);
  const T_theta_ref theta_ref = to_ref(theta);
  check_bounded(function, "n", n_ref, 0, 1);
  check_bounded(function, "Probability parameter", value_of(theta_ref), 0.0,
                1.0);

  if (size_zero(n, theta)) {
    return 0.0;
  }
  if (!include_summand<propto, T_prob>::value) {
    return 0.0;
  }

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    T_partials_return logp(0.0);
    auto ops_partials = make_partials_propagator(theta_ref);
    scalar_seq_view<T_n_ref> n_vec(n_ref);
    scalar_seq_view<T_theta_ref> theta_vec(theta_ref);
    const size_t N = max_size(n, theta);
    constexpr bool theta_is_vec = is_vector<T_prob>::value;

    auto eval_scalar_theta = [&]() {
      size_t sum = 0;
      for (size_t i = 0; i < N; i++) {
        sum += n_vec.val(i);
      }
      const T_partials_return theta_dbl = theta_vec.val(0);
      if (sum == N) {
        logp += N * log(theta_dbl);
        if constexpr (!is_constant_all<T_prob>::value) {
          partials<0>(ops_partials)[0] += N / theta_dbl;
        }
      } else if (sum == 0) {
        logp += N * log1m(theta_dbl);
        if constexpr (!is_constant_all<T_prob>::value) {
          partials<0>(ops_partials)[0] += N / (theta_dbl - 1.0);
        }
      } else {
        logp += sum * log(theta_dbl) + (N - sum) * log1m(theta_dbl);
        if constexpr (!is_constant_all<T_prob>::value) {
          partials<0>(ops_partials)[0]
              += sum * inv(theta_dbl) + (N - sum) * inv(theta_dbl - 1.0);
        }
      }
    };

    if constexpr (!theta_is_vec) {
      eval_scalar_theta();
    } else if (stan::math::size(theta) == 1) {
      eval_scalar_theta();
    } else {
      for (size_t i = 0; i < N; i++) {
        const int n_int = n_vec.val(i);
        const T_partials_return theta_dbl = theta_vec.val(i);
        if (n_int == 1) {
          logp += log(theta_dbl);
          if constexpr (!is_constant_all<T_prob>::value) {
            partials<0>(ops_partials)[i] += inv(theta_dbl);
          }
        } else {
          logp += log1m(theta_dbl);
          if constexpr (!is_constant_all<T_prob>::value) {
            partials<0>(ops_partials)[i] += inv(theta_dbl - 1.0);
          }
        }
      }
    }
    return ops_partials.build(logp);
  }
#endif

  T_partials_return logp(0.0);
  auto ops_partials = make_partials_propagator(theta_ref);

  scalar_seq_view<T_n_ref> n_vec(n_ref);
  scalar_seq_view<T_theta_ref> theta_vec(theta_ref);
  size_t N = max_size(n, theta);

  if (math::size(theta) == 1) {
    size_t sum = 0;
    for (size_t n = 0; n < N; n++) {
      sum += n_vec.val(n);
    }
    const T_partials_return theta_dbl = theta_vec.val(0);
    // avoid nans when sum == N or sum == 0
    if (sum == N) {
      logp += N * log(theta_dbl);
      if (!is_constant_all<T_prob>::value) {
        partials<0>(ops_partials)[0] += N / theta_dbl;
      }
    } else if (sum == 0) {
      logp += N * log1m(theta_dbl);
      if (!is_constant_all<T_prob>::value) {
        partials<0>(ops_partials)[0] += N / (theta_dbl - 1);
      }
    } else {
      const T_partials_return log_theta = log(theta_dbl);
      const T_partials_return log1m_theta = log1m(theta_dbl);

      logp += sum * log_theta;
      logp += (N - sum) * log1m_theta;

      if (!is_constant_all<T_prob>::value) {
        partials<0>(ops_partials)[0] += sum * inv(theta_dbl);
        partials<0>(ops_partials)[0] += (N - sum) * inv(theta_dbl - 1);
      }
    }
  } else {
    for (size_t n = 0; n < N; n++) {
      const int n_int = n_vec.val(n);
      const T_partials_return theta_dbl = theta_vec.val(n);

      if (n_int == 1) {
        logp += log(theta_dbl);
      } else {
        logp += log1m(theta_dbl);
      }

      if (!is_constant_all<T_prob>::value) {
        if (n_int == 1) {
          partials<0>(ops_partials)[n] += inv(theta_dbl);
        } else {
          partials<0>(ops_partials)[n] += inv(theta_dbl - 1);
        }
      }
    }
  }
  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(theta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_bernoulli_lpmf>(n, theta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_bernoulli_lpmf, propto>(
          [](const auto&... nico_a) { return bernoulli_lpmf<propto>(nico_a...); }, n, theta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(theta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return bernoulli_lpmf<propto>(nico_a...); }(n, theta));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_prob>
inline return_type_t<T_prob> bernoulli_lpmf(const T_y& n, const T_prob& theta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (operands its own file takes: straight to bernoulli_lpmf<false>, whose entry runs them chunk by chunk)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_prob>::value
                && (std::is_same<std::decay_t<T_y>, int>::value
                    || std::is_same<std::decay_t<T_y>, std::vector<int>>::value)) {
    return bernoulli_lpmf<false>(n, theta);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_prob> {
#endif

  return bernoulli_lpmf<false>(n, theta);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(theta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_bernoulli_lpmf>(n, theta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_bernoulli_lpmf, false>(
          [](const auto&... nico_a) { return bernoulli_lpmf(nico_a...); }, n, theta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(theta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return bernoulli_lpmf(nico_a...); }(n, theta));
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
