#ifndef STAN_MATH_PRIM_PROB_STD_NORMAL_LPDF_HPP
#define STAN_MATH_PRIM_PROB_STD_NORMAL_LPDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>

#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_3_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * The log of the normal density for the specified scalar(s) given
 * a location of 0 and a scale of 1. y can be either
 * a scalar or a vector.
 *
 * <p>The result log probability is defined to be the sum of the
 * log probabilities for each observation.
 *
 * @tparam T_y type of scalar
 * @param y (Sequence of) scalar(s).
 * @return The log of the product of the densities.
 * @throw std::domain_error if any scalar is nan.
 */
template <
    bool propto, typename T_y,
    require_all_not_nonscalar_prim_or_rev_kernel_expression_t<T_y>* = nullptr>
return_type_t<T_y> std_normal_lpdf(const T_y& y) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/std_normal_lpdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(stan::math::size(y)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)) {
      return ::nico::chunked_functions::std_normal_lpdf_by_chunks<propto>(y);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y> {
  //// (cut SB6 (3): Stan's own whole body never runs above min(50, chunk_size) elements, by any path into it, under
  ////  stock's own include_summand test, so a propto all-data call returns 0)
  if constexpr (include_summand<propto, T_y>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("std_normal_lpdf",
                                                                  ::nico::chunked_functions::elements_of_an_operand(y));
  }
#endif

  using T_partials_return = partials_return_t<T_y>;
  using T_y_ref = ref_type_t<T_y>;
  static constexpr const char* function = "std_normal_lpdf";
  T_y_ref y_ref = y;
  check_not_nan(function, "Random variable", y_ref);

  if (size_zero(y)) {
    return 0.0;
  }
  if (!include_summand<propto, T_y>::value) {
    return 0.0;
  }

#if 0
  //// (the earlier whole-vector block, switched off and kept: its partials, N of them, were made through
  ////  make_partials_propagator during sampling)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    auto ops_partials = make_partials_propagator(y_ref);
    scalar_seq_view<T_y_ref> y_vec(y_ref);
    const size_t N = stan::math::size(y);
    constexpr bool y_is_vec = is_vector<T_y>::value;
    T_partials_return sum_sq(0.0);
    if constexpr (y_is_vec) {
      for (size_t n = 0; n < N; n++) {
        const T_partials_return y_val = y_vec.val(n);
        sum_sq += y_val * y_val;
        if constexpr (!is_constant_all<T_y>::value) {
          partials<0>(ops_partials)[n] -= y_val;
        }
      }
    } else {
      const T_partials_return y_val = y_vec.val(0);
      sum_sq = y_val * y_val;
      if constexpr (!is_constant_all<T_y>::value) {
        partials<0>(ops_partials)[0] -= y_val;
      }
    }
    T_partials_return logp = -0.5 * sum_sq;
    if constexpr (include_summand<propto>::value) {
      logp += NEG_LOG_SQRT_TWO_PI * static_cast<T_partials_return>(N);
    }
    return ops_partials.build(logp);
  }
#endif

  T_partials_return logp(0.0);
  auto ops_partials = make_partials_propagator(y_ref);

  scalar_seq_view<T_y_ref> y_vec(y_ref);
  size_t N = stan::math::size(y);

  for (size_t n = 0; n < N; n++) {
    const T_partials_return y_val = y_vec.val(n);
    logp += y_val * y_val;
    if (!is_constant_all<T_y>::value) {
      partials<0>(ops_partials)[n] -= y_val;
    }
  }
  logp *= -0.5;
  if (include_summand<propto>::value) {
    logp += NEG_LOG_SQRT_TWO_PI * N;
  }

  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_std_normal_lpdf>(y)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_std_normal_lpdf, propto>(
          [](const auto&... nico_a) { return std_normal_lpdf<propto>(nico_a...); }, y);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return std_normal_lpdf<propto>(nico_a...); }(y));
    } else {
      //// (cut SB6 (3): the stop that stood here is now the lambda's first statement)
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y>
inline return_type_t<T_y> std_normal_lpdf(const T_y& y) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y> {
#endif

  return std_normal_lpdf<false>(y);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_std_normal_lpdf>(y)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_std_normal_lpdf, false>(
          [](const auto&... nico_a) { return std_normal_lpdf(nico_a...); }, y);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return std_normal_lpdf(nico_a...); }(y));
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
