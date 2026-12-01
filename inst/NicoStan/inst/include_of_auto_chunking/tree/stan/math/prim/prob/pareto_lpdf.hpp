#ifndef STAN_MATH_PRIM_PROB_PARETO_LPDF_HPP
#define STAN_MATH_PRIM_PROB_PARETO_LPDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/as_array_or_scalar.hpp>
#include <stan/math/prim/fun/as_value_column_array_or_scalar.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/promote_scalar.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_2_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

// Pareto(y|y_m, alpha)  [y > y_m;  y_m > 0;  alpha > 0]
template <bool propto, typename T_y, typename T_scale, typename T_shape,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_scale, T_shape>* = nullptr>
return_type_t<T_y, T_scale, T_shape> pareto_lpdf(const T_y& y,
                                                 const T_scale& y_min,
                                                 const T_shape& alpha) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/pareto_lpdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_scale, T_shape>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, y_min, alpha)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(y_min)
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)) {
      return ::nico::chunked_functions::pareto_lpdf_by_chunks<propto>(y, y_min, alpha);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_scale, T_shape> {
  if constexpr (include_summand<propto, T_y, T_scale, T_shape>::value
                && !stan::is_constant_all<T_y, T_scale, T_shape>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("pareto_lpdf", static_cast<long>(max_size(y, y_min, alpha)));
  }
#endif

  using T_partials_return = partials_return_t<T_y, T_scale, T_shape>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_y_min_ref = ref_type_if_not_constant_t<T_scale>;
  using T_alpha_ref = ref_type_if_not_constant_t<T_shape>;
  static constexpr const char* function = "pareto_lpdf";
  check_consistent_sizes(function, "Random variable", y, "Scale parameter",
                         y_min, "Shape parameter", alpha);
  if (size_zero(y, y_min, alpha)) {
    return 0;
  }

  T_y_ref y_ref = y;
  T_y_min_ref y_min_ref = y_min;
  T_alpha_ref alpha_ref = alpha;

//// (the block of staging before the one density design, kept and not compiled: it made N-sized partials on the
////  arena through make_partials_propagator during sampling)
#if 0
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    using std::log;
    check_not_nan(function, "Random variable", y_ref);
    check_positive_finite(function, "Scale parameter", y_min_ref);
    check_positive_finite(function, "Shape parameter", alpha_ref);
    if constexpr (!include_summand<propto, T_y, T_scale, T_shape>::value) {
      return 0;
    }
    const size_t N = max_size(y, y_min, alpha);
    scalar_seq_view<std::decay_t<T_y_ref>> y_seq(y_ref);
    scalar_seq_view<std::decay_t<T_y_min_ref>> y_min_seq(y_min_ref);
    scalar_seq_view<std::decay_t<T_alpha_ref>> alpha_seq(alpha_ref);
    auto y_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_y_ref>::value) return y_seq.val(idx);
      else return value_of(y_seq[idx]);
    };
    auto y_min_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_y_min_ref>::value) return y_min_seq.val(idx);
      else return value_of(y_min_seq[idx]);
    };
    auto alpha_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_alpha_ref>::value) return alpha_seq.val(idx);
      else return value_of(alpha_seq[idx]);
    };
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool ym_is_vec = is_vector<T_scale>::value;
    constexpr bool a_is_vec = is_vector<T_shape>::value;
    constexpr bool aym_scalar = !a_is_vec && !ym_is_vec;
    const T_partials_return y_s = y_at(0);
    const T_partials_return ym_s = y_min_at(0);
    if constexpr (!y_is_vec && !ym_is_vec) {
      if (y_s < ym_s) {
        return LOG_ZERO;
      }
    } else {
      for (size_t i = 0; i < N; i++) {
        const T_partials_return yi = y_is_vec ? y_at(i) : y_s;
        const T_partials_return ymi = ym_is_vec ? y_min_at(i) : ym_s;
        if (yi < ymi) {
          return LOG_ZERO;
        }
      }
    }
    auto ops_partials = make_partials_propagator(y_ref, y_min_ref, alpha_ref);
    constexpr bool need_log_y
        = include_summand<propto, T_y, T_shape>::value
          || (include_summand<propto, T_scale, T_shape>::value
              && !is_constant_all<T_shape>::value);
    const T_partials_return a_s = alpha_at(0);
    const T_partials_return inv_y_s
        = (!y_is_vec && !is_constant_all<T_y>::value) ? inv(y_s)
                                                      : T_partials_return(0.0);
    const T_partials_return inv_ym_s
        = (!ym_is_vec && !is_constant_all<T_scale>::value)
              ? inv(ym_s)
              : T_partials_return(0.0);
    const T_partials_return log_y_s
        = (!y_is_vec && need_log_y) ? log(y_s) : T_partials_return(0.0);
    const T_partials_return log_ym_s
        = (!ym_is_vec && include_summand<propto, T_scale, T_shape>::value)
              ? log(ym_s)
              : T_partials_return(0.0);
    const T_partials_return log_a_s
        = (!a_is_vec && include_summand<propto, T_shape>::value)
              ? log(a_s)
              : T_partials_return(0.0);
    const T_partials_return inv_a_s
        = (!a_is_vec && !is_constant_all<T_shape>::value)
              ? inv(a_s)
              : T_partials_return(0.0);
    T_partials_return logp(0.0);
    if constexpr (include_summand<propto, T_shape>::value && !a_is_vec) {
      logp += log_a_s * N;
    }
    if constexpr (include_summand<propto, T_scale, T_shape>::value
                  && aym_scalar) {
      logp += a_s * log_ym_s * N;
    }
    T_partials_return sum_log_y(0.0);
    T_partials_return sum_log_ym(0.0);
    T_partials_return sum_a(0.0);
    T_partials_return sum_dy(0.0);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return y_i = y_is_vec ? y_at(i) : y_s;
      const T_partials_return ym_i = ym_is_vec ? y_min_at(i) : ym_s;
      const T_partials_return a_i = a_is_vec ? alpha_at(i) : a_s;
      T_partials_return log_y_i(0.0);
      if constexpr (need_log_y) {
        log_y_i = y_is_vec ? log(y_i) : log_y_s;
        if constexpr (!a_is_vec) {
          sum_log_y += log_y_i;
        }
      }
      if constexpr (include_summand<propto, T_shape>::value && a_is_vec) {
        logp += log(a_i);
      }
      if constexpr (include_summand<propto, T_y, T_shape>::value && a_is_vec) {
        logp -= (a_i + 1.0) * log_y_i;
      }
      if constexpr (!is_constant_all<T_y>::value) {
        if constexpr (y_is_vec) {
          partials<0>(ops_partials)[i] += -(a_i + 1.0) / y_i;
        } else {
          sum_dy += -(a_i + 1.0) * inv_y_s;
        }
      }
      if constexpr (!is_constant_all<T_scale>::value) {
        if constexpr (ym_is_vec) {
          partials<1>(ops_partials)[i] += a_i / ym_i;
        } else if constexpr (a_is_vec) {
          sum_a += a_i;
        }
      }
      if constexpr (include_summand<propto, T_scale, T_shape>::value) {
        const T_partials_return log_ym_i = ym_is_vec ? log(ym_i) : log_ym_s;
        if constexpr (!aym_scalar) {
          logp += a_i * log_ym_i;
        }
        if constexpr (!is_constant_all<T_shape>::value) {
          if constexpr (a_is_vec) {
            partials<2>(ops_partials)[i] += inv(a_i) + log_ym_i - log_y_i;
          } else if constexpr (ym_is_vec) {
            sum_log_ym += log_ym_i;
          }
        }
      }
    }
    if constexpr (!a_is_vec) {
      if constexpr (include_summand<propto, T_y, T_shape>::value) {
        logp -= (a_s + 1.0) * sum_log_y;
      }
      if constexpr (include_summand<propto, T_scale, T_shape>::value
                    && !is_constant_all<T_shape>::value) {
        if constexpr (ym_is_vec) {
          partials<2>(ops_partials)[0] += N * inv_a_s + sum_log_ym - sum_log_y;
        } else {
          partials<2>(ops_partials)[0]
              += N * (inv_a_s + log_ym_s) - sum_log_y;
        }
      }
    }
    if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
      partials<0>(ops_partials)[0] += sum_dy;
    }
    if constexpr (!is_constant_all<T_scale>::value && !ym_is_vec) {
      if constexpr (a_is_vec) {
        partials<1>(ops_partials)[0] += sum_a * inv_ym_s;
      } else {
        partials<1>(ops_partials)[0] += N * a_s * inv_ym_s;
      }
    }
    return ops_partials.build(logp);
  }
#endif

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) y_min_val = to_ref(as_value_column_array_or_scalar(y_min_ref));
  decltype(auto) alpha_val = to_ref(as_value_column_array_or_scalar(alpha_ref));

  check_not_nan(function, "Random variable", y_val);
  check_positive_finite(function, "Scale parameter", y_min_val);
  check_positive_finite(function, "Shape parameter", alpha_val);

  if (!include_summand<propto, T_y, T_scale, T_shape>::value) {
    return 0;
  }

  if (sum(promote_scalar<int>(y_val < y_min_val))) {
    return LOG_ZERO;
  }

  const auto& log_y = to_ref_if<!is_constant_all<T_shape>::value>(log(y_val));

  size_t N = max_size(y, y_min, alpha);
  T_partials_return logp(0);
  if (include_summand<propto, T_shape>::value) {
    logp = sum(log(alpha_val)) * N / math::size(alpha);
  }
  if (include_summand<propto, T_y, T_shape>::value) {
    logp -= sum(alpha_val * log_y + log_y) * N / max_size(alpha, y);
  }

  auto ops_partials = make_partials_propagator(y_ref, y_min_ref, alpha_ref);
  if (!is_constant_all<T_y>::value) {
    const auto& inv_y = inv(y_val);
    edge<0>(ops_partials).partials_
        = -(alpha_val * inv_y + inv_y) * N / max_size(alpha, y);
  }
  if (!is_constant_all<T_scale>::value) {
    edge<1>(ops_partials).partials_
        = alpha_val / y_min_val * N / max_size(alpha, y_min);
  }
  if (include_summand<propto, T_scale, T_shape>::value) {
    const auto& log_y_min
        = to_ref_if<!is_constant_all<T_shape>::value>(log(y_min_val));
    logp += sum(alpha_val * log_y_min) * N / max_size(alpha, y_min);
    if (!is_constant_all<T_shape>::value) {
      partials<2>(ops_partials) = inv(alpha_val) + log_y_min - log_y;
    }
  }

  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(y_min), decltype(alpha)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_pareto_lpdf>(y, y_min, alpha)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_pareto_lpdf, propto>(
          [](const auto&... nico_a) { return pareto_lpdf<propto>(nico_a...); }, y, y_min, alpha);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(y_min), decltype(alpha)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return pareto_lpdf<propto>(nico_a...); }(y, y_min, alpha));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_scale, typename T_shape>
inline return_type_t<T_y, T_scale, T_shape> pareto_lpdf(const T_y& y,
                                                        const T_scale& y_min,
                                                        const T_shape& alpha) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (operands its own file takes: straight to pareto_lpdf<false>, whose entry runs them chunk by chunk)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_scale, T_shape>::value) {
    return pareto_lpdf<false>(y, y_min, alpha);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_scale, T_shape> {
  if constexpr (!stan::is_constant_all<T_y, T_scale, T_shape>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("pareto_lpdf", static_cast<long>(max_size(y, y_min, alpha)));
  }
#endif

  return pareto_lpdf<false>(y, y_min, alpha);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(y_min), decltype(alpha)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_pareto_lpdf>(y, y_min, alpha)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_pareto_lpdf, false>(
          [](const auto&... nico_a) { return pareto_lpdf(nico_a...); }, y, y_min, alpha);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(y_min), decltype(alpha)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return pareto_lpdf(nico_a...); }(y, y_min, alpha));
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
