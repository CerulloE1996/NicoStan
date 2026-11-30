#ifndef STAN_MATH_PRIM_PROB_BINOMIAL_LCCDF_HPP
#define STAN_MATH_PRIM_PROB_BINOMIAL_LCCDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/beta.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/inc_beta.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/lbeta.hpp>
#endif
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>

#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/binomial_lccdf_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Returns the log CCDF for the binomial distribution evaluated at the
 * specified success, population size, and chance of success. If given
 * containers of matching lengths, returns the log sum of probabilities.
 *
 * @tparam T_n type of successes parameter
 * @tparam T_N type of population size parameter
 * @tparam theta type of chance of success parameter
 * @param n successes parameter
 * @param N population size parameter
 * @param theta chance of success parameter
 * @return log probability or log sum of probabilities
 * @throw std::domain_error if N is negative
 * @throw std::domain_error if theta is not a valid probability
 * @throw std::invalid_argument if container sizes mismatch
 */
template <typename T_n, typename T_N, typename T_prob>
return_type_t<T_prob> binomial_lccdf(const T_n& n, const T_N& N,
                                     const T_prob& theta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/binomial_lccdf.hpp: rows more than min(50, chunk_size); the integer
  ////  data n and N each an int or an array of ints, read in place)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_prob>::value
                && (std::is_same<std::decay_t<T_n>, int>::value
                    || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)
                && (std::is_same<std::decay_t<T_N>, int>::value
                    || std::is_same<std::decay_t<T_N>, std::vector<int>>::value)) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(n, N, theta)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(theta)) {
      return ::nico::chunked_functions::binomial_lccdf_by_chunks(n, N, theta);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_prob> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("binomial_lccdf", static_cast<long>(max_size(n, N, theta)));
#endif

  using T_partials_return = partials_return_t<T_n, T_N, T_prob>;
  using T_n_ref = ref_type_t<T_n>;
  using T_N_ref = ref_type_t<T_N>;
  using T_theta_ref = ref_type_t<T_prob>;
  using std::exp;
  using std::log;
  using std::pow;
  static constexpr const char* function = "binomial_lccdf";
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
    check_nonnegative(function, "Population size parameter", N_ref);
    check_bounded(function, "Probability parameter", theta_ref, 0.0, 1.0);
    if (size_zero(n, N, theta)) {
      return 0;
    }
    T_partials_return P(0.0);
    auto ops_partials = make_partials_propagator(theta_ref);
    scalar_seq_view<T_n_ref> n_vec(n_ref);
    scalar_seq_view<T_N_ref> N_vec(N_ref);
    scalar_seq_view<T_theta_ref> theta_vec(theta_ref);
    const size_t max_size_seq_view = max_size(n, N, theta);
    constexpr bool n_is_vec = is_vector<T_n>::value;
    constexpr bool N_is_vec = is_vector<T_N>::value;
    constexpr bool nN_scalar = !n_is_vec && !N_is_vec;
    const T_partials_return n_s = !n_is_vec ? n_vec.val(0) : T_partials_return(0.0);
    const T_partials_return N_s = !N_is_vec ? N_vec.val(0) : T_partials_return(0.0);
    if constexpr (!n_is_vec) {
      if (n_s < 0) {
        return ops_partials.build(0.0);
      }
    } else {
      for (size_t i = 0; i < stan::math::size(n); i++) {
        if (n_vec.val(i) < 0) {
          return ops_partials.build(0.0);
        }
      }
    }
    if constexpr (nN_scalar) {
      if (n_s >= N_s) {
        return ops_partials.build(NEGATIVE_INFTY);
      }
    }
    const T_partials_return a_param_s = nN_scalar ? (N_s - n_s) : T_partials_return(0.0);
    const T_partials_return b_param_s = !n_is_vec ? (n_s + T_partials_return(1.0)) : T_partials_return(0.0);
    const T_partials_return lbeta_s
        = (nN_scalar && !is_constant_all<T_prob>::value)
              ? lbeta(a_param_s, b_param_s)
              : T_partials_return(0.0);
    constexpr bool theta_scalar = !is_vector<T_prob>::value;
    const T_partials_return theta_s
        = theta_scalar ? theta_vec.val(0) : T_partials_return(0.0);
    const T_partials_return one_m_theta_s
        = theta_scalar ? (T_partials_return(1.0) - theta_s)
                       : T_partials_return(0.0);
    const bool theta_s_interior
        = theta_scalar && (theta_s > T_partials_return(0.0))
          && (theta_s < T_partials_return(1.0));
    const T_partials_return log_theta_s
        = theta_s_interior ? std::log(theta_s) : T_partials_return(0.0);
    const T_partials_return log_one_m_theta_s
        = theta_s_interior ? std::log(one_m_theta_s) : T_partials_return(0.0);

    T_partials_return sum_dt(0.0);
    for (size_t i = 0; i < max_size_seq_view; i++) {
      const T_partials_return n_dbl = n_is_vec ? n_vec.val(i) : n_s;
      const T_partials_return N_dbl = N_is_vec ? N_vec.val(i) : N_s;
      if constexpr (!nN_scalar) {
        if (n_dbl >= N_dbl) {
          if constexpr (!is_constant_all<T_prob>::value && theta_scalar) {
            partials<0>(ops_partials)[0] += sum_dt;
          }
          return ops_partials.build(NEGATIVE_INFTY);
        }
      }

      const T_partials_return theta_dbl
          = theta_scalar ? theta_s : theta_vec.val(i);
      const T_partials_return one_m_theta
          = theta_scalar ? one_m_theta_s : (T_partials_return(1.0) - theta_dbl);
      const T_partials_return a_param = nN_scalar ? a_param_s : (N_dbl - n_dbl);
      const T_partials_return b_param = !n_is_vec ? b_param_s : (n_dbl + T_partials_return(1.0));
      const T_partials_return Pi
          = T_partials_return(1.0) - inc_beta(a_param, b_param, one_m_theta);

      P += std::log(Pi);

      if constexpr (!is_constant_all<T_prob>::value) {
        const bool interior
            = theta_scalar
                  ? theta_s_interior
                  : ((theta_dbl > T_partials_return(0.0))
                     && (theta_dbl < T_partials_return(1.0)));
        T_partials_return dt;
        if (interior) {
          const T_partials_return lt
              = theta_scalar ? log_theta_s : std::log(theta_dbl);
          const T_partials_return l1mt
              = theta_scalar ? log_one_m_theta_s : std::log(one_m_theta);
          const T_partials_return lb_val
              = nN_scalar ? lbeta_s : lbeta(a_param, b_param);
          dt = std::exp(n_dbl * lt + (a_param - T_partials_return(1.0)) * l1mt
                        - lb_val)
               / Pi;
        } else {
          const T_partials_return denom = beta(a_param, b_param) * Pi;
          dt = std::pow(theta_dbl, n_dbl)
               * std::pow(one_m_theta, a_param - T_partials_return(1.0))
               / denom;
        }
        if constexpr (!theta_scalar) partials<0>(ops_partials)[i] += dt;
        else sum_dt += dt;
      }
    }
    if constexpr (!is_constant_all<T_prob>::value && theta_scalar) {
      partials<0>(ops_partials)[0] += sum_dt;
    }
    return ops_partials.build(P);
  }
#endif

  check_nonnegative(function, "Population size parameter", N_ref);
  check_bounded(function, "Probability parameter", value_of(theta_ref), 0.0,
                1.0);

  if (size_zero(n, N, theta)) {
    return 0;
  }

  T_partials_return P(0.0);
  auto ops_partials = make_partials_propagator(theta_ref);

  scalar_seq_view<T_n_ref> n_vec(n_ref);
  scalar_seq_view<T_N_ref> N_vec(N_ref);
  scalar_seq_view<T_theta_ref> theta_vec(theta_ref);
  size_t max_size_seq_view = max_size(n, N, theta);

  // Explicit return for extreme values
  // The gradients are technically ill-defined,
  // but treated as negative infinity
  for (size_t i = 0; i < stan::math::size(n); i++) {
    if (n_vec.val(i) < 0) {
      return ops_partials.build(0.0);
    }
  }

  for (size_t i = 0; i < max_size_seq_view; i++) {
    const T_partials_return n_dbl = n_vec.val(i);
    const T_partials_return N_dbl = N_vec.val(i);

    // Explicit results for extreme values
    // The gradients are technically ill-defined, but treated as zero
    if (n_dbl >= N_dbl) {
      return ops_partials.build(NEGATIVE_INFTY);
    }

    const T_partials_return theta_dbl = theta_vec.val(i);
    const T_partials_return Pi
        = 1.0 - inc_beta(N_dbl - n_dbl, n_dbl + 1, 1 - theta_dbl);

    P += log(Pi);

    if (!is_constant_all<T_prob>::value) {
      const T_partials_return denom = beta(N_dbl - n_dbl, n_dbl + 1) * Pi;
      partials<0>(ops_partials)[i] += pow(theta_dbl, n_dbl)
                                      * pow(1 - theta_dbl, N_dbl - n_dbl - 1)
                                      / denom;
    }
  }

  return ops_partials.build(P);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(N), decltype(theta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_binomial_lccdf>(n, N, theta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_binomial_lccdf, false>(
          [](const auto&... nico_a) { return binomial_lccdf(nico_a...); }, n, N, theta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(N), decltype(theta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return binomial_lccdf(nico_a...); }(n, N, theta));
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
