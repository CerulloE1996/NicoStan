#ifndef STAN_MATH_PRIM_PROB_WEIBULL_LPDF_HPP
#define STAN_MATH_PRIM_PROB_WEIBULL_LPDF_HPP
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
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_3_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Returns the Weibull log probability density for the given
 * location and scale. Given containers of matching sizes, returns the
 * log sum of probability densities.
 *
 * @tparam T_y type of real parameter
 * @tparam T_shape type of shape parameter
 * @tparam T_scale type of scale parameter
 * @param y real parameter
 * @param alpha shape parameter
 * @param sigma scale parameter
 * @return log probability density or log sum of probability densities
 * @throw std::domain_error if y is negative, alpha or sigma are nonpositive
 */
template <bool propto, typename T_y, typename T_shape, typename T_scale,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_shape, T_scale>* = nullptr>
return_type_t<T_y, T_shape, T_scale> weibull_lpdf(const T_y& y,
                                                  const T_shape& alpha,
                                                  const T_scale& sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/weibull_lpdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_shape, T_scale>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, alpha, sigma)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)
        && ::nico::chunked_functions::rows_are_read_by_chunks(sigma)) {
      return ::nico::chunked_functions::weibull_lpdf_by_chunks<propto>(y, alpha, sigma);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_shape, T_scale> {
  //// (cut SB6 (3): Stan's own whole body never runs above min(50, chunk_size) elements, by any path into it, under
  ////  stock's own include_summand test, so a propto all-data call returns 0)
  if constexpr (include_summand<propto, T_y, T_shape, T_scale>::value) {
    namespace ncf = ::nico::chunked_functions;
    ncf::stop_if_stans_whole_body_would_run("weibull_lpdf", std::max(ncf::elements_of_an_operand(y),
                                                                     std::max(ncf::elements_of_an_operand(alpha),
                                                                              ncf::elements_of_an_operand(sigma))));
  }
#endif

  using T_partials_return = partials_return_t<T_y, T_shape, T_scale>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_alpha_ref = ref_type_if_not_constant_t<T_shape>;
  using T_sigma_ref = ref_type_if_not_constant_t<T_scale>;
  using std::pow;
  static constexpr const char* function = "weibull_lpdf";
  check_consistent_sizes(function, "Random variable", y, "Shape parameter",
                         alpha, "Scale parameter", sigma);

  T_y_ref y_ref = y;
  T_alpha_ref alpha_ref = alpha;
  T_sigma_ref sigma_ref = sigma;

#if 0
  //// (the earlier whole-vector block, switched off and kept: its partials, N of them, were made through
  ////  make_partials_propagator during sampling)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    using std::log;
    check_finite(function, "Random variable", y_ref);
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
    if constexpr (!y_is_vec) {
      if (y_at(0) < 0) {
        return LOG_ZERO;
      }
    } else {
      for (size_t i = 0, ny = stan::math::size(y); i < ny; i++) {
        if (y_at(i) < 0) {
          return LOG_ZERO;
        }
      }
    }
    constexpr bool a_is_vec = is_vector<T_shape>::value;
    constexpr bool s_is_vec = is_vector<T_scale>::value;
    constexpr bool as_scalar = !a_is_vec && !s_is_vec;
    constexpr bool need_log_y = include_summand<propto, T_y, T_shape>::value
                                || !is_constant_all<T_shape>::value;
    constexpr bool need_log_s = include_summand<propto, T_shape, T_scale>::value
                                || !is_constant_all<T_shape>::value;
    const T_partials_return a_s = alpha_at(0);
    const T_partials_return s_s = sigma_at(0);
    const T_partials_return y_s = y_at(0);
    const T_partials_return inv_y_s
        = (!y_is_vec && !is_constant_all<T_y>::value) ? inv(y_s)
                                                      : T_partials_return(0.0);
    const T_partials_return inv_s_s = inv(s_s);
    const T_partials_return log_s_s
        = (!s_is_vec && need_log_s) ? log(s_s) : T_partials_return(0.0);
    const T_partials_return log_a_s
        = (!a_is_vec && include_summand<propto, T_shape>::value)
              ? log(a_s)
              : T_partials_return(0.0);
    const T_partials_return inv_a_s
        = (!a_is_vec && !is_constant_all<T_shape>::value)
              ? inv(a_s)
              : T_partials_return(0.0);
    const T_partials_return log_y_s
        = (!y_is_vec && need_log_y) ? log(y_s) : T_partials_return(0.0);
    T_partials_return logp(0.0);
    if constexpr (include_summand<propto, T_shape>::value && !a_is_vec) {
      logp += log_a_s * N;
    }
    if constexpr (include_summand<propto, T_shape, T_scale>::value
                  && as_scalar) {
      logp -= a_s * log_s_s * N;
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
      const T_partials_return inv_s_i = s_is_vec ? inv(s_i) : inv_s_s;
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
        p_i = (y_i > 0.0) ? exp(a_i * (log_y_i - log_s_i))
                          : T_partials_return(0.0);
      } else {
        p_i = pow(y_i * inv_s_i, a_i);
      }
      sum_p += p_i;
      if constexpr (include_summand<propto, T_shape>::value && a_is_vec) {
        logp += log(a_i);
      }
      if constexpr (include_summand<propto, T_y, T_shape>::value && a_is_vec) {
        logp += (a_i - 1.0) * log_y_i;
      }
      if constexpr (include_summand<propto, T_shape, T_scale>::value
                    && !as_scalar) {
        logp -= a_i * log_s_i;
      }
      if constexpr (!is_constant_all<T_y>::value) {
        if constexpr (y_is_vec) {
          partials<0>(ops_partials)[i] += (a_i * (1.0 - p_i) - 1.0) / y_i;
        } else {
          sum_dy += (a_i * (1.0 - p_i) - 1.0) * inv_y_s;
        }
      }
      if constexpr (!is_constant_all<T_shape>::value) {
        if constexpr (a_is_vec) {
          partials<1>(ops_partials)[i]
              += inv(a_i) + (1.0 - p_i) * (log_y_i - log_s_i);
        } else {
          sum_da += (1.0 - p_i) * (log_y_i - log_s_i);
        }
      }
      if constexpr (!is_constant_all<T_scale>::value) {
        if constexpr (s_is_vec) {
          partials<2>(ops_partials)[i] += a_i * inv_s_i * (p_i - 1.0);
        } else if constexpr (a_is_vec) {
          sum_ds += a_i * (p_i - 1.0);
        }
      }
    }
    logp -= sum_p;
    if constexpr (!a_is_vec && include_summand<propto, T_y, T_shape>::value) {
      logp += (a_s - 1.0) * sum_log_y;
    }
    if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
      partials<0>(ops_partials)[0] += sum_dy;
    }
    if constexpr (!is_constant_all<T_shape>::value && !a_is_vec) {
      partials<1>(ops_partials)[0] += N * inv_a_s + sum_da;
    }
    if constexpr (!is_constant_all<T_scale>::value && !s_is_vec) {
      if constexpr (a_is_vec) {
        partials<2>(ops_partials)[0] += sum_ds * inv_s_s;
      } else {
        partials<2>(ops_partials)[0] += a_s * inv_s_s * (sum_p - N);
      }
    }
    return ops_partials.build(logp);
  }
#endif

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) alpha_val = to_ref(as_value_column_array_or_scalar(alpha_ref));
  decltype(auto) sigma_val = to_ref(as_value_column_array_or_scalar(sigma_ref));

  check_finite(function, "Random variable", y_val);
  check_positive_finite(function, "Shape parameter", alpha_val);
  check_positive_finite(function, "Scale parameter", sigma_val);

  if (size_zero(y, alpha, sigma)) {
    return 0;
  }
  if (!include_summand<propto, T_y, T_shape, T_scale>::value) {
    return 0;
  }

  auto ops_partials = make_partials_propagator(y_ref, alpha_ref, sigma_ref);

  if (sum(promote_scalar<int>(y_val < 0))) {
    return LOG_ZERO;
  }

  const auto& log_y
      = to_ref_if<include_summand<propto, T_y, T_shape>::value>(log(y_val));
  const auto& log_sigma
      = to_ref_if<include_summand<propto, T_shape, T_scale>::value>(
          log(sigma_val));
  const auto& inv_sigma
      = to_ref_if<!is_constant_all<T_scale>::value>(inv(sigma_val));
  const auto& y_div_sigma_pow_alpha
      = to_ref_if<!is_constant_all<T_y, T_shape, T_scale>::value>(
          pow(y_val * inv_sigma, alpha_val));

  size_t N = max_size(y, alpha, sigma);
  T_partials_return logp = -sum(y_div_sigma_pow_alpha);
  if (include_summand<propto, T_shape>::value) {
    logp += sum(log(alpha_val)) * N / math::size(alpha);
  }
  if (include_summand<propto, T_y, T_shape>::value) {
    logp += sum((alpha_val - 1.0) * log_y) * N / max_size(alpha, y);
  }
  if (include_summand<propto, T_shape, T_scale>::value) {
    logp -= sum(alpha_val * log_sigma) * N / max_size(alpha, sigma);
  }

  if (!is_constant_all<T_y>::value) {
    edge<0>(ops_partials).partials_
        = (alpha_val * (1 - y_div_sigma_pow_alpha) - 1.0) / y_val;
  }
  if (!is_constant_all<T_shape>::value) {
    edge<1>(ops_partials).partials_
        = inv(alpha_val) + (1.0 - y_div_sigma_pow_alpha) * (log_y - log_sigma);
  }
  if (!is_constant_all<T_scale>::value) {
    edge<2>(ops_partials).partials_
        = alpha_val * inv_sigma * (y_div_sigma_pow_alpha - 1.0);
  }
  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(alpha), decltype(sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_weibull_lpdf>(y, alpha, sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_weibull_lpdf, propto>(
          [](const auto&... nico_a) { return weibull_lpdf<propto>(nico_a...); }, y, alpha, sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(alpha), decltype(sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return weibull_lpdf<propto>(nico_a...); }(y, alpha, sigma));
    } else {
      //// (cut SB6 (3): the stop that stood here is now the lambda's first statement)
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_shape, typename T_scale>
inline return_type_t<T_y, T_shape, T_scale> weibull_lpdf(const T_y& y,
                                                         const T_shape& alpha,
                                                         const T_scale& sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_shape, T_scale> {
#endif

  return weibull_lpdf<false>(y, alpha, sigma);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(alpha), decltype(sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_weibull_lpdf>(y, alpha, sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_weibull_lpdf, false>(
          [](const auto&... nico_a) { return weibull_lpdf(nico_a...); }, y, alpha, sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(alpha), decltype(sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return weibull_lpdf(nico_a...); }(y, alpha, sigma));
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
