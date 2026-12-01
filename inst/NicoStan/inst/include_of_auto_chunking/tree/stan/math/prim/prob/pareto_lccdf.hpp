#ifndef STAN_MATH_PRIM_PROB_PARETO_LCCDF_HPP
#define STAN_MATH_PRIM_PROB_PARETO_LCCDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/as_array_or_scalar.hpp>
#include <stan/math/prim/fun/as_value_column_array_or_scalar.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/promote_scalar.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#endif
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_1_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

template <typename T_y, typename T_scale, typename T_shape,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_scale, T_shape>* = nullptr>
return_type_t<T_y, T_scale, T_shape> pareto_lccdf(const T_y& y,
                                                  const T_scale& y_min,
                                                  const T_shape& alpha) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/pareto_lccdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_scale, T_shape>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, y_min, alpha)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(y_min)
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)) {
      return ::nico::chunked_functions::pareto_lccdf_by_chunks(y, y_min, alpha);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_scale, T_shape> {
  if constexpr (!stan::is_constant_all<T_y, T_scale, T_shape>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("pareto_lccdf", static_cast<long>(max_size(y, y_min, alpha)));
  }
#endif

  using T_partials_return = partials_return_t<T_y, T_scale, T_shape>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_y_min_ref = ref_type_if_not_constant_t<T_scale>;
  using T_alpha_ref = ref_type_if_not_constant_t<T_shape>;
  using std::isinf;
  static constexpr const char* function = "pareto_lccdf";
  check_consistent_sizes(function, "Random variable", y, "Scale parameter",
                         y_min, "Shape parameter", alpha);
  if (size_zero(y, y_min, alpha)) {
    return 0;
  }

  T_y_ref y_ref = y;
  T_y_min_ref y_min_ref = y_min;
  T_alpha_ref alpha_ref = alpha;

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (the block of before the one density design, left here unused: one loop over every row, its partials in a
  ////  partials_propagator on the arena, N of them each gradient; never defined, so never compiled)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    check_nonnegative(function, "Random variable", y_ref);
    check_positive_finite(function, "Scale parameter", y_min_ref);
    check_positive_finite(function, "Shape parameter", alpha_ref);
    auto ops_partials = make_partials_propagator(y_ref, y_min_ref, alpha_ref);
    scalar_seq_view<T_y_ref> y_vec(y_ref);
    scalar_seq_view<T_y_min_ref> y_min_vec(y_min_ref);
    scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
    const size_t N = max_size(y, y_min, alpha);
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool ym_is_vec = is_vector<T_scale>::value;
    constexpr bool a_is_vec = is_vector<T_shape>::value;
    const T_partials_return y_s
        = !y_is_vec ? value_of(y_vec[0]) : T_partials_return(0.0);
    const T_partials_return ym_s
        = !ym_is_vec ? value_of(y_min_vec[0]) : T_partials_return(0.0);
    const T_partials_return inv_ym_s
        = !ym_is_vec ? inv(ym_s) : T_partials_return(0.0);
    const T_partials_return a_s
        = !a_is_vec ? value_of(alpha_vec[0]) : T_partials_return(0.0);
    if constexpr (!y_is_vec && !ym_is_vec) {
      if (y_s < ym_s) {
        return ops_partials.build(0.0);
      }
      if (isinf(y_s)) {
        return ops_partials.build(negative_infinity());
      }
    } else {
      bool has_inf = false;
      for (size_t i = 0; i < N; i++) {
        const T_partials_return y_i = y_is_vec ? value_of(y_vec[i]) : y_s;
        const T_partials_return ym_i = ym_is_vec ? value_of(y_min_vec[i]) : ym_s;
        if (y_i < ym_i) {
          return ops_partials.build(0.0);
        }
        if (isinf(y_i)) {
          has_inf = true;
        }
      }
      if (has_inf) {
        return ops_partials.build(negative_infinity());
      }
    }
    T_partials_return P(0.0);
    T_partials_return sum_dy(0.0);
    T_partials_return sum_dym(0.0);
    T_partials_return sum_da(0.0);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return y_i = y_is_vec ? value_of(y_vec[i]) : y_s;
      const T_partials_return y_min_i
          = ym_is_vec ? value_of(y_min_vec[i]) : ym_s;
      const T_partials_return inv_y_min
          = ym_is_vec ? inv(y_min_i) : inv_ym_s;
      const T_partials_return alpha_i = a_is_vec ? value_of(alpha_vec[i]) : a_s;
      const T_partials_return ratio = y_min_i / y_i;
      const T_partials_return log_quot = log(ratio);
      P += alpha_i * log_quot;
      if constexpr (!is_constant_all<T_y, T_scale>::value) {
        const T_partials_return alpha_div_y_min = alpha_i * inv_y_min;
        if constexpr (!is_constant_all<T_y>::value) {
          const T_partials_return dy = -alpha_div_y_min * ratio;
          if constexpr (y_is_vec) partials<0>(ops_partials)[i] += dy;
          else sum_dy += dy;
        }
        if constexpr (!is_constant_all<T_scale>::value) {
          if constexpr (ym_is_vec) partials<1>(ops_partials)[i] += alpha_div_y_min;
          else if constexpr (a_is_vec) sum_dym += alpha_div_y_min;
        }
      }
      if constexpr (!is_constant_all<T_shape>::value) {
        if constexpr (a_is_vec) partials<2>(ops_partials)[i] += log_quot;
        else sum_da += log_quot;
      }
    }
    if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
      partials<0>(ops_partials)[0] += sum_dy;
    }
    if constexpr (!is_constant_all<T_scale>::value && !ym_is_vec) {
      if constexpr (!a_is_vec) {
        partials<1>(ops_partials)[0] += static_cast<T_partials_return>(N) * a_s * inv_ym_s;
      } else {
        partials<1>(ops_partials)[0] += sum_dym;
      }
    }
    if constexpr (!is_constant_all<T_shape>::value && !a_is_vec) {
      partials<2>(ops_partials)[0] += sum_da;
    }
    return ops_partials.build(P);
  }
#endif

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) y_min_val = to_ref(as_value_column_array_or_scalar(y_min_ref));
  decltype(auto) alpha_val = to_ref(as_value_column_array_or_scalar(alpha_ref));

  check_nonnegative(function, "Random variable", y_val);
  check_positive_finite(function, "Scale parameter", y_min_val);
  check_positive_finite(function, "Shape parameter", alpha_val);

  auto ops_partials = make_partials_propagator(y_ref, y_min_ref, alpha_ref);

  if (sum(promote_scalar<int>(y_val < y_min_val))) {
    return ops_partials.build(0.0);
  }
  if (sum(promote_scalar<int>(isinf(y_val)))) {
    return ops_partials.build(negative_infinity());
  }

  auto log_quot = to_ref_if<(!is_constant_all<T_y>::value
                             || !is_constant_all<T_shape>::value)>(
      log(y_min_val / y_val));

  T_partials_return P = sum(alpha_val * log_quot);

  size_t N = max_size(y, y_min, alpha);
  if (!is_constant_all<T_y, T_scale>::value) {
    const auto& alpha_div_y_min = to_ref_if<(
        !is_constant_all<T_y>::value && !is_constant_all<T_scale>::value)>(
        alpha_val / y_min_val);
    if (!is_constant_all<T_y>::value) {
      partials<0>(ops_partials) = -alpha_div_y_min * exp(log_quot);
    }
    if (!is_constant_all<T_scale>::value) {
      edge<1>(ops_partials).partials_
          = alpha_div_y_min * N / max_size(y_min, alpha);
    }
  }
  if (!is_constant_all<T_shape>::value) {
    if (is_vector<T_shape>::value) {
      using Log_quot_scalar = partials_return_t<T_y, T_scale>;
      using Log_quot_array = Eigen::Array<Log_quot_scalar, -1, 1>;
      if (is_vector<T_y>::value || is_vector<T_scale>::value) {
        edge<2>(ops_partials).partials_
            = forward_as<Log_quot_array>(std::move(log_quot));
      } else {
        partials<2>(ops_partials) = Log_quot_array::Constant(
            N, 1, forward_as<Log_quot_scalar>(log_quot));
      }
    } else {
      forward_as<internal::broadcast_array<T_partials_return>>(
          partials<2>(ops_partials))
          = log_quot * N / max_size(y, y_min);
    }
  }
  return ops_partials.build(P);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(y_min), decltype(alpha)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_pareto_lccdf>(y, y_min, alpha)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_pareto_lccdf, false>(
          [](const auto&... nico_a) { return pareto_lccdf(nico_a...); }, y, y_min, alpha);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(y_min), decltype(alpha)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return pareto_lccdf(nico_a...); }(y, y_min, alpha));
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
