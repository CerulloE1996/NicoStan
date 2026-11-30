#ifndef STAN_MATH_PRIM_PROB_FRECHET_LPDF_HPP
#define STAN_MATH_PRIM_PROB_FRECHET_LPDF_HPP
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
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/multiply_log.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <boost/random/weibull_distribution.hpp>
#include <boost/random/variate_generator.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/frechet_lpdf_declared.hpp>
#endif

namespace stan {
namespace math {

// Frechet(y|alpha, sigma)     [y > 0;  alpha > 0;  sigma > 0]
// FIXME: document
template <bool propto, typename T_y, typename T_shape, typename T_scale,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_shape, T_scale>* = nullptr>
return_type_t<T_y, T_shape, T_scale> frechet_lpdf(const T_y& y,
                                                  const T_shape& alpha,
                                                  const T_scale& sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/frechet_lpdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_shape, T_scale>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, alpha, sigma)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)
        && ::nico::chunked_functions::rows_are_read_by_chunks(sigma)) {
      return ::nico::chunked_functions::frechet_lpdf_by_chunks<propto>(y, alpha, sigma);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_shape, T_scale> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  //// (cut SB5: only when stock's body makes something, its own include_summand test; under propto an all-data call
  ////  returns 0 and is never stopped)
  if constexpr (include_summand<propto, T_y, T_shape, T_scale>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("frechet_lpdf", static_cast<long>(max_size(y, alpha, sigma)));
  }
#endif

  using T_partials_return = partials_return_t<T_y, T_shape, T_scale>;
  using T_y_ref = ref_type_t<T_y>;
  using T_alpha_ref = ref_type_t<T_shape>;
  using T_sigma_ref = ref_type_t<T_scale>;
  static constexpr const char* function = "frechet_lpdf";
  check_consistent_sizes(function, "Random variable", y, "Shape parameter",
                         alpha, "Scale parameter", sigma);
  T_y_ref y_ref = y;
  T_alpha_ref alpha_ref = alpha;
  T_sigma_ref sigma_ref = sigma;
  using std::pow;

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    using std::log;
    check_positive(function, "Random variable", y_ref);
    check_positive_finite(function, "Shape parameter", alpha_ref);
    check_positive_finite(function, "Scale parameter", sigma_ref);
    if (size_zero(y, alpha, sigma)) {
      return 0;
    }
    if constexpr (!include_summand<propto, T_y, T_shape, T_scale>::value) {
      return 0;
    }
    auto ops_partials = make_partials_propagator(y_ref, alpha_ref, sigma_ref);
    const size_t N = max_size(y, alpha, sigma);
    scalar_seq_view<std::decay_t<T_y_ref>> y_seq(y_ref);
    scalar_seq_view<std::decay_t<T_alpha_ref>> alpha_seq(alpha_ref);
    scalar_seq_view<std::decay_t<T_sigma_ref>> sigma_seq(sigma_ref);
    auto y_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_y_ref>::value) return y_seq.val(idx);
      else return value_of(y_seq[idx]);
    };
    auto alpha_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_alpha_ref>::value) return alpha_seq.val(idx);
      else return value_of(alpha_seq[idx]);
    };
    auto sigma_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_sigma_ref>::value) return sigma_seq.val(idx);
      else return value_of(sigma_seq[idx]);
    };
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool a_is_vec = is_vector<T_shape>::value;
    constexpr bool s_is_vec = is_vector<T_scale>::value;
    constexpr bool as_scalar = !a_is_vec && !s_is_vec;
    constexpr bool need_log_y = include_summand<propto, T_y, T_shape>::value
                                || !is_constant_all<T_shape>::value;
    constexpr bool need_log_s = include_summand<propto, T_shape, T_scale>::value;
    const T_partials_return y_s = y_at(0);
    const T_partials_return inv_y_s
        = (!y_is_vec && !is_constant_all<T_y>::value) ? inv(y_s)
                                                      : T_partials_return(0.0);
    const T_partials_return a_s = alpha_at(0);
    const T_partials_return s_s = sigma_at(0);
    const T_partials_return log_y_s
        = (!y_is_vec && need_log_y) ? log(y_s) : T_partials_return(0.0);
    const T_partials_return log_a_s
        = (!a_is_vec && include_summand<propto, T_shape>::value)
              ? log(a_s)
              : T_partials_return(0.0);
    const T_partials_return inv_a_s
        = (!a_is_vec && !is_constant_all<T_shape>::value)
              ? inv(a_s)
              : T_partials_return(0.0);
    const T_partials_return log_s_s
        = (!s_is_vec && need_log_s) ? log(s_s) : T_partials_return(0.0);
    const T_partials_return inv_s_s
        = (!s_is_vec && !is_constant_all<T_scale>::value)
              ? inv(s_s)
              : T_partials_return(0.0);
    T_partials_return logp(0.0);
    if constexpr (include_summand<propto, T_shape>::value && !a_is_vec) {
      logp += log_a_s * N;
    }
    if constexpr (include_summand<propto, T_shape, T_scale>::value
                  && as_scalar) {
      logp += a_s * log_s_s * N;
    }
    T_partials_return sum_p(0.0);
    T_partials_return sum_log_y(0.0);
    T_partials_return sum_dy(0.0);
    T_partials_return sum_da(0.0);
    T_partials_return sum_ds(0.0);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return y_i = y_is_vec ? y_at(i) : y_s;
      const T_partials_return a_i = a_is_vec ? alpha_at(i) : a_s;
      const T_partials_return s_i = s_is_vec ? sigma_at(i) : s_s;
      T_partials_return log_y_i(0.0);
      if constexpr (need_log_y) {
        log_y_i = y_is_vec ? log(y_i) : log_y_s;
        if constexpr (!a_is_vec && include_summand<propto, T_y, T_shape>::value) {
          sum_log_y += log_y_i;
        }
      }
      T_partials_return log_s_i(0.0);
      if constexpr (need_log_s) {
        log_s_i = s_is_vec ? log(s_i) : log_s_s;
      }
      T_partials_return p_i;
      if constexpr (need_log_y && need_log_s) {
        p_i = exp(a_i * (log_s_i - log_y_i));
      } else {
        p_i = pow(s_i / y_i, a_i);
      }
      sum_p += p_i;
      if constexpr (include_summand<propto, T_shape>::value && a_is_vec) {
        logp += log(a_i);
      }
      if constexpr (include_summand<propto, T_y, T_shape>::value && a_is_vec) {
        logp -= (a_i + 1.0) * log_y_i;
      }
      if constexpr (include_summand<propto, T_shape, T_scale>::value) {
        if constexpr (!as_scalar) {
          logp += a_i * log_s_i;
        }
        if constexpr (!is_constant_all<T_shape>::value) {
          if constexpr (a_is_vec) {
            partials<1>(ops_partials)[i]
                += inv(a_i) + (1.0 - p_i) * (log_s_i - log_y_i);
          } else {
            sum_da += (1.0 - p_i) * (log_s_i - log_y_i);
          }
        }
      }
      if constexpr (!is_constant_all<T_y>::value) {
        if constexpr (y_is_vec) {
          partials<0>(ops_partials)[i] += (a_i * p_i - (a_i + 1.0)) / y_i;
        } else {
          sum_dy += (a_i * p_i - (a_i + 1.0)) * inv_y_s;
        }
      }
      if constexpr (!is_constant_all<T_scale>::value) {
        if constexpr (s_is_vec) {
          partials<2>(ops_partials)[i] += a_i * inv(s_i) * (1.0 - p_i);
        } else if constexpr (a_is_vec) {
          sum_ds += a_i * (1.0 - p_i);
        }
      }
    }
    logp -= sum_p;
    if constexpr (!a_is_vec && include_summand<propto, T_y, T_shape>::value) {
      logp -= (a_s + 1.0) * sum_log_y;
    }
    if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
      partials<0>(ops_partials)[0] += sum_dy;
    }
    if constexpr (include_summand<propto, T_shape, T_scale>::value
                  && !is_constant_all<T_shape>::value && !a_is_vec) {
      partials<1>(ops_partials)[0] += N * inv_a_s + sum_da;
    }
    if constexpr (!is_constant_all<T_scale>::value && !s_is_vec) {
      if constexpr (a_is_vec) {
        partials<2>(ops_partials)[0] += sum_ds * inv_s_s;
      } else {
        partials<2>(ops_partials)[0] += a_s * inv_s_s * (N - sum_p);
      }
    }
    return ops_partials.build(logp);
  }
#endif

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) alpha_val = to_ref(as_value_column_array_or_scalar(alpha_ref));
  decltype(auto) sigma_val = to_ref(as_value_column_array_or_scalar(sigma_ref));

  check_positive(function, "Random variable", y_val);
  check_positive_finite(function, "Shape parameter", alpha_val);
  check_positive_finite(function, "Scale parameter", sigma_val);

  if (size_zero(y, alpha, sigma)) {
    return 0;
  }
  if (!include_summand<propto, T_y, T_shape, T_scale>::value) {
    return 0;
  }

  auto ops_partials = make_partials_propagator(y_ref, alpha_ref, sigma_ref);

  const auto& log_y
      = to_ref_if<(include_summand<propto, T_y, T_shape>::value
                   && include_summand<propto, T_shape, T_scale>::value)>(
          log(y_val));
  const auto& sigma_div_y_pow_alpha
      = to_ref_if<!is_constant_all<T_y, T_shape, T_scale>::value>(
          pow(sigma_val / y_val, alpha_val));

  size_t N = max_size(y, alpha, sigma);
  T_partials_return logp = -sum(sigma_div_y_pow_alpha);
  if (include_summand<propto, T_shape>::value) {
    logp += sum(log(alpha_val)) * N / math::size(alpha);
  }
  if (include_summand<propto, T_y, T_shape>::value) {
    logp -= sum((alpha_val + 1.0) * log_y) * N / max_size(y, alpha);
  }
  if (include_summand<propto, T_shape, T_scale>::value) {
    const auto& log_sigma
        = to_ref_if<!is_constant_all<T_shape>::value>(log(sigma_val));
    logp += sum(alpha_val * log_sigma) * N / max_size(alpha, sigma);
    if (!is_constant_all<T_shape>::value) {
      edge<1>(ops_partials).partials_
          = inv(alpha_val) + (1 - sigma_div_y_pow_alpha) * (log_sigma - log_y);
    }
  }
  if (!is_constant_all<T_y>::value) {
    edge<0>(ops_partials).partials_
        = (alpha_val * sigma_div_y_pow_alpha - (alpha_val + 1)) / y_val;
  }
  if (!is_constant_all<T_scale>::value) {
    edge<2>(ops_partials).partials_
        = alpha_val / sigma_val * (1 - sigma_div_y_pow_alpha);
  }
  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(alpha), decltype(sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_frechet_lpdf>(y, alpha, sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_frechet_lpdf, propto>(
          [](const auto&... nico_a) { return frechet_lpdf<propto>(nico_a...); }, y, alpha, sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(alpha), decltype(sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return frechet_lpdf<propto>(nico_a...); }(y, alpha, sigma));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_shape, typename T_scale>
inline return_type_t<T_y, T_shape, T_scale> frechet_lpdf(const T_y& y,
                                                         const T_shape& alpha,
                                                         const T_scale& sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (operands its own file takes: straight to frechet_lpdf<false>, whose entry runs them chunk by chunk)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_shape, T_scale>::value) {
    return frechet_lpdf<false>(y, alpha, sigma);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_shape, T_scale> {
#endif

  return frechet_lpdf<false>(y, alpha, sigma);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(alpha), decltype(sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_frechet_lpdf>(y, alpha, sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_frechet_lpdf, false>(
          [](const auto&... nico_a) { return frechet_lpdf(nico_a...); }, y, alpha, sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(alpha), decltype(sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return frechet_lpdf(nico_a...); }(y, alpha, sigma));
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
