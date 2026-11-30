#ifndef STAN_MATH_PRIM_PROB_STD_NORMAL_LCCDF_HPP
#define STAN_MATH_PRIM_PROB_STD_NORMAL_LCCDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/erf.hpp>
#include <stan/math/prim/fun/erfc.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_3_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

template <
    typename T_y,
    require_all_not_nonscalar_prim_or_rev_kernel_expression_t<T_y>* = nullptr>
inline return_type_t<T_y> std_normal_lccdf(const T_y& y) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/std_normal_lccdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(stan::math::size(y)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)) {
      return ::nico::chunked_functions::std_normal_lccdf_by_chunks(y);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y> {
#endif

  using T_partials_return = partials_return_t<T_y>;
  using std::exp;
  using std::log;
  using T_y_ref = ref_type_t<T_y>;
  static constexpr const char* function = "std_normal_lccdf";
  T_y_ref y_ref = y;
  check_not_nan(function, "Random variable", y_ref);

  if (size_zero(y)) {
    return 0;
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
    T_partials_return lccdf = LOG_HALF * static_cast<T_partials_return>(N);
    T_partials_return sum_dy(0.0);
    for (size_t n = 0; n < N; n++) {
      const T_partials_return y_dbl = y_vec.val(n);
      const T_partials_return scaled_y = y_dbl * INV_SQRT_TWO;
      T_partials_return one_m_erf;
      if (y_dbl < -37.5) {
        one_m_erf = 2.0;
      } else if (y_dbl < -5.0) {
        one_m_erf = 2.0 - erfc(-scaled_y);
      } else if (y_dbl > 8.25) {
        one_m_erf = 0.0;
      } else {
        one_m_erf = 1.0 - erf(scaled_y);
      }
      lccdf += log(one_m_erf);
      if constexpr (!is_constant_all<T_y>::value) {
        const T_partials_return rep_deriv
            = y_dbl > 8.25
                  ? INFTY
                  : SQRT_TWO_OVER_SQRT_PI * exp(-scaled_y * scaled_y)
                        / one_m_erf;
        if constexpr (y_is_vec) partials<0>(ops_partials)[n] -= rep_deriv;
        else sum_dy -= rep_deriv;
      }
    }
    if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
      partials<0>(ops_partials)[0] += sum_dy;
    }
    return ops_partials.build(lccdf);
  }
#endif

  T_partials_return lccdf(0.0);
  auto ops_partials = make_partials_propagator(y_ref);

  scalar_seq_view<T_y_ref> y_vec(y_ref);
  size_t N = stan::math::size(y);

  for (size_t n = 0; n < N; n++) {
    const T_partials_return y_dbl = y_vec.val(n);
    const T_partials_return scaled_y = y_dbl * INV_SQRT_TWO;

    T_partials_return one_m_erf;
    if (y_dbl < -37.5) {
      one_m_erf = 2.0;
    } else if (y_dbl < -5.0) {
      one_m_erf = 2.0 - erfc(-scaled_y);
    } else if (y_dbl > 8.25) {
      one_m_erf = 0.0;
    } else {
      one_m_erf = 1.0 - erf(scaled_y);
    }

    lccdf += LOG_HALF + log(one_m_erf);

    if (!is_constant_all<T_y>::value) {
      const T_partials_return rep_deriv
          = y_dbl > 8.25
                ? INFTY
                : SQRT_TWO_OVER_SQRT_PI * exp(-scaled_y * scaled_y) / one_m_erf;
      partials<0>(ops_partials)[n] -= rep_deriv;
    }
  }

  return ops_partials.build(lccdf);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_std_normal_lccdf>(y)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_std_normal_lccdf, false>(
          [](const auto&... nico_a) { return std_normal_lccdf(nico_a...); }, y);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return std_normal_lccdf(nico_a...); }(y));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(y)>>::value) {
        namespace ncf = ::nico::chunked_functions;
        ncf::stop_if_stans_whole_body_would_run("std_normal_lccdf", ncf::elements_of_an_operand(y));
      }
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
