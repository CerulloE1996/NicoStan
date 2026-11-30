#ifndef STAN_MATH_PRIM_PROB_BERNOULLI_CDF_HPP
#define STAN_MATH_PRIM_PROB_BERNOULLI_CDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/any.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#endif
#include <stan/math/prim/fun/select.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/value_of.hpp>
#endif
#include <stan/math/prim/functor/partials_propagator.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <cmath>
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/bernoulli_cdf_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Returns the CDF of the Bernoulli distribution. If containers are
 * supplied, returns the product of the probabilities.
 *
 * @tparam T_n type of integer parameter
 * @tparam T_prob type of chance of success parameter
 * @param n integer parameter
 * @param theta chance of success parameter
 * @return probability or product of probabilities
 * @throw std::domain_error if theta is not a valid probability
 * @throw std::invalid_argument if container sizes mismatch.
 */
template <typename T_n, typename T_prob,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_n, T_prob>* = nullptr>
return_type_t<T_prob> bernoulli_cdf(const T_n& n, const T_prob& theta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/bernoulli_cdf.hpp: rows more than min(50, chunk_size); the integer
  ////  data n an int or an array of ints, read in place)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_prob>::value
                && (std::is_same<std::decay_t<T_n>, int>::value
                    || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(n, theta)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(theta)) {
      return ::nico::chunked_functions::bernoulli_cdf_by_chunks(n, theta);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_prob> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("bernoulli_cdf", static_cast<long>(max_size(n, theta)));
#endif

  using T_partials_return = partials_return_t<T_n, T_prob>;
  using T_theta_ref = ref_type_t<T_prob>;
  static constexpr const char* function = "bernoulli_cdf";
  check_consistent_sizes(function, "Random variable", n,
                         "Probability parameter", theta);
  T_theta_ref theta_ref = theta;

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    check_bounded(function, "Probability parameter", theta_ref, 0.0, 1.0);
    if (size_zero(n, theta)) {
      return 1.0;
    }

    auto ops_partials = make_partials_propagator(theta_ref);
    scalar_seq_view<T_n> n_vec(n);
    scalar_seq_view<T_theta_ref> theta_vec(theta_ref);
    const size_t N = max_size(n, theta);

    constexpr bool n_is_vec = is_vector<T_n>::value;
    constexpr bool theta_is_vec = is_vector<T_prob>::value;
    if constexpr (!theta_is_vec) {
      size_t k_zero = 0;
      if constexpr (!n_is_vec) {
        const auto n0 = n_vec[0];
        if (n0 < 0) return ops_partials.build(0.0);
        if (n0 == 0) k_zero = N;
      } else {
        for (size_t i = 0; i < N; i++) {
          const auto ni = n_vec[i];
          if (ni < 0) return ops_partials.build(0.0);
          if (ni == 0) ++k_zero;
        }
      }
      if (k_zero == 0) {
        return ops_partials.build(1.0);
      }
      const double t = theta_vec.val(0);
      const double p1 = (t == 1.0) ? 0.0 : log1m(t);
      const double P = static_cast<double>(k_zero) * p1;
      if constexpr (!is_constant_all<T_prob>::value) {
        partials<0>(ops_partials)[0]
            += -static_cast<double>(k_zero) * std::exp(P - p1);
      }
      return ops_partials.build(std::exp(P));
    } else {
      if constexpr (!n_is_vec) {
        const auto n0 = n_vec[0];
        if (n0 < 0) return ops_partials.build(0.0);
        if (n0 > 0) return ops_partials.build(1.0);
        double P = 0.0;
        for (size_t i = 0; i < N; i++) {
          const double t = theta_vec.val(i);
          P += (t == 1.0) ? 0.0 : log1m(t);
        }
        if constexpr (!is_constant_all<T_prob>::value) {
          for (size_t i = 0; i < N; i++) {
            const double t = theta_vec.val(i);
            const double p1 = (t == 1.0) ? 0.0 : log1m(t);
            partials<0>(ops_partials)[i] = -std::exp(P - p1);
          }
        }
        return ops_partials.build(std::exp(P));
      } else {
        for (size_t i = 0; i < N; i++) {
          if (n_vec[i] < 0) return ops_partials.build(0.0);
        }
        double P = 0.0;
        for (size_t i = 0; i < N; i++) {
          if (n_vec[i] == 0) {
            const double t = theta_vec.val(i);
            P += (t == 1.0) ? 0.0 : log1m(t);
          }
        }
        if constexpr (!is_constant_all<T_prob>::value) {
          for (size_t i = 0; i < N; i++) {
            if (n_vec[i] == 0) {
              const double t = theta_vec.val(i);
              const double p1 = (t == 1.0) ? 0.0 : log1m(t);
              partials<0>(ops_partials)[i] = -std::exp(P - p1);
            }
          }
        }
        return ops_partials.build(std::exp(P));
      }
    }
  }
#endif
  const auto& n_arr = as_value_column_array_or_scalar(n);
  const auto& theta_arr = as_value_column_array_or_scalar(theta_ref);
  check_bounded(function, "Probability parameter", theta_arr, 0.0, 1.0);

  if (size_zero(n, theta)) {
    return 1.0;
  }

  auto ops_partials = make_partials_propagator(theta_ref);

  // Explicit return for extreme values
  // The gradients are technically ill-defined, but treated as zero
  if (any(n_arr < 0)) {
    return ops_partials.build(0.0);
  }
  const auto& log1m_theta = select(theta_arr == 1, 0.0, log1m(theta_arr));
  const auto& P1 = select(n_arr == 0, log1m_theta, 0.0);

  T_partials_return P = sum(P1);

  if (!is_constant_all<T_prob>::value) {
    partials<0>(ops_partials) = select(n_arr == 0, -exp(P - P1), 0.0);
  }
  return ops_partials.build(exp(P));

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(theta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_bernoulli_cdf>(n, theta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_bernoulli_cdf, false>(
          [](const auto&... nico_a) { return bernoulli_cdf(nico_a...); }, n, theta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(theta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return bernoulli_cdf(nico_a...); }(n, theta));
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
