#ifndef STAN_MATH_PRIM_PROB_PARETO_CDF_HPP
#define STAN_MATH_PRIM_PROB_PARETO_CDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_1_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

template <typename T_y, typename T_scale, typename T_shape,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_scale, T_shape>* = nullptr>
return_type_t<T_y, T_scale, T_shape> pareto_cdf(const T_y& y,
                                                const T_scale& y_min,
                                                const T_shape& alpha) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/pareto_cdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_scale, T_shape>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, y_min, alpha)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(y_min)
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)) {
      return ::nico::chunked_functions::pareto_cdf_by_chunks(y, y_min, alpha);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_scale, T_shape> {
#endif

  using T_partials_return = partials_return_t<T_y, T_scale, T_shape>;
  using T_y_ref = ref_type_t<T_y>;
  using T_y_min_ref = ref_type_t<T_scale>;
  using T_alpha_ref = ref_type_t<T_shape>;
  using std::exp;
  using std::log;
  static constexpr const char* function = "pareto_cdf";
  check_consistent_sizes(function, "Random variable", y, "Scale parameter",
                         y_min, "Shape parameter", alpha);
  if (size_zero(y, y_min, alpha)) {
    return 1.0;
  }

  T_y_ref y_ref = y;
  T_y_min_ref y_min_ref = y_min;
  T_alpha_ref alpha_ref = alpha;

  check_nonnegative(function, "Random variable", y_ref);
  check_positive_finite(function, "Scale parameter", y_min_ref);
  check_positive_finite(function, "Shape parameter", alpha_ref);


  T_partials_return P(1.0);
  auto ops_partials = make_partials_propagator(y_ref, y_min_ref, alpha_ref);

  scalar_seq_view<T_y_ref> y_vec(y_ref);
  scalar_seq_view<T_y_min_ref> y_min_vec(y_min_ref);
  scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
  size_t N = max_size(y, y_min, alpha);

  // Explicit return for extreme values
  // The gradients are technically ill-defined, but treated as zero
  for (size_t i = 0; i < stan::math::size(y); i++) {
    if (y_vec.val(i) < y_min_vec.val(i)) {
      return ops_partials.build(0.0);
    }
  }

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (the block of before the one density design, left here unused: one loop over every row, its partials in a
  ////  partials_propagator on the arena, N of them each gradient; never defined, so never compiled)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool ym_scalar = !is_vector<T_scale>::value;
    constexpr bool a_scalar = !is_vector<T_shape>::value;
    constexpr bool need_y = !is_constant_all<T_y>::value;
    constexpr bool need_ym = !is_constant_all<T_scale>::value;
    constexpr bool need_a = !is_constant_all<T_shape>::value;
    const double y0 = !y_is_vec ? y_vec.val(0) : 0.0;
    if constexpr (!y_is_vec) {
      if (y0 == INFTY) {
        return ops_partials.build(1.0);
      }
    }
    const double ym0 = ym_scalar ? y_min_vec.val(0) : 0.0;
    const double ym_inv_0 = ym_scalar ? (1.0 / ym0) : 0.0;
    const double a0 = a_scalar ? alpha_vec.val(0) : 0.0;

    double P_val = 1.0;
    double sum_dy = 0.0;
    double sum_dym = 0.0;
    double sum_da = 0.0;
    for (size_t n = 0; n < N; n++) {
      const double y_dbl = y_is_vec ? y_vec.val(n) : y0;
      if (y_dbl == INFTY) {
        continue;
      }
      const double ym_dbl = ym_scalar ? ym0 : y_min_vec.val(n);
      const double ym_inv = ym_scalar ? ym_inv_0 : (1.0 / ym_dbl);
      const double alpha_dbl = a_scalar ? a0 : alpha_vec.val(n);
      const double ratio = ym_dbl / y_dbl;
      const double log_dbl = std::log(ratio);
      const double exp_a_log = std::exp(alpha_dbl * log_dbl);
      const double Pn = 1.0 - exp_a_log;
      P_val *= Pn;

      if constexpr (need_y || need_ym || need_a) {
        const double exp_over_Pn = exp_a_log / Pn;
        if constexpr (need_y || need_ym) {
          const double a_ym_exp = alpha_dbl * ym_inv * exp_over_Pn;
          if constexpr (need_y) {
            const double dy = a_ym_exp * ratio;
            if constexpr (y_is_vec) partials<0>(ops_partials)[n] += dy;
            else sum_dy += dy;
          }
          if constexpr (need_ym) {
            if constexpr (!ym_scalar) partials<1>(ops_partials)[n] -= a_ym_exp;
            else sum_dym -= a_ym_exp;
          }
        }
        if constexpr (need_a) {
          const double da = -exp_over_Pn * log_dbl;
          if constexpr (!a_scalar) partials<2>(ops_partials)[n] += da;
          else sum_da += da;
        }
      }
    }
    if constexpr (need_y) {
      if constexpr (y_is_vec) {
        for (size_t n = 0; n < stan::math::size(y); n++) {
          partials<0>(ops_partials)[n] *= P_val;
        }
      } else {
        partials<0>(ops_partials)[0] += sum_dy * P_val;
      }
    }
    if constexpr (need_ym) {
      if constexpr (!ym_scalar) {
        for (size_t n = 0; n < stan::math::size(y_min); n++) {
          partials<1>(ops_partials)[n] *= P_val;
        }
      } else {
        partials<1>(ops_partials)[0] += sum_dym * P_val;
      }
    }
    if constexpr (need_a) {
      if constexpr (!a_scalar) {
        for (size_t n = 0; n < stan::math::size(alpha); n++) {
          partials<2>(ops_partials)[n] *= P_val;
        }
      } else {
        partials<2>(ops_partials)[0] += sum_da * P_val;
      }
    }
    return ops_partials.build(P_val);
  }
#endif

  for (size_t n = 0; n < N; n++) {
    // Explicit results for extreme values
    // The gradients are technically ill-defined, but treated as zero
    if (y_vec.val(n) == INFTY) {
      continue;
    }

    const T_partials_return log_dbl = log(y_min_vec.val(n) / y_vec.val(n));
    const T_partials_return y_min_inv_dbl = 1.0 / y_min_vec.val(n);
    const T_partials_return alpha_dbl = alpha_vec.val(n);

    const T_partials_return Pn = 1.0 - exp(alpha_dbl * log_dbl);

    P *= Pn;

    if (!is_constant_all<T_y>::value) {
      partials<0>(ops_partials)[n]
          += alpha_dbl * y_min_inv_dbl * exp((alpha_dbl + 1) * log_dbl) / Pn;
    }
    if (!is_constant_all<T_scale>::value) {
      partials<1>(ops_partials)[n]
          += -alpha_dbl * y_min_inv_dbl * exp(alpha_dbl * log_dbl) / Pn;
    }
    if (!is_constant_all<T_shape>::value) {
      partials<2>(ops_partials)[n] += -exp(alpha_dbl * log_dbl) * log_dbl / Pn;
    }
  }

  if (!is_constant_all<T_y>::value) {
    for (size_t n = 0; n < stan::math::size(y); ++n) {
      partials<0>(ops_partials)[n] *= P;
    }
  }
  if (!is_constant_all<T_scale>::value) {
    for (size_t n = 0; n < stan::math::size(y_min); ++n) {
      partials<1>(ops_partials)[n] *= P;
    }
  }
  if (!is_constant_all<T_shape>::value) {
    for (size_t n = 0; n < stan::math::size(alpha); ++n) {
      partials<2>(ops_partials)[n] *= P;
    }
  }
  return ops_partials.build(P);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(y_min), decltype(alpha)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_pareto_cdf>(y, y_min, alpha)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_pareto_cdf, false>(
          [](const auto&... nico_a) { return pareto_cdf(nico_a...); }, y, y_min, alpha);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(y_min), decltype(alpha)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return pareto_cdf(nico_a...); }(y, y_min, alpha));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<T_y, T_scale, T_shape>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("pareto_cdf", std::max(std::max(::nico::chunked_functions::elements_of_an_operand(y), ::nico::chunked_functions::elements_of_an_operand(y_min)), ::nico::chunked_functions::elements_of_an_operand(alpha)));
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
