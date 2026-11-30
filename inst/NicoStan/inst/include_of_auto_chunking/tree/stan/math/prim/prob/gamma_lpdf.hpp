#ifndef STAN_MATH_PRIM_PROB_GAMMA_LPDF_HPP
#define STAN_MATH_PRIM_PROB_GAMMA_LPDF_HPP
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
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/grad_reg_inc_gamma.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/gamma_lpdf_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * The log of a gamma density for y with the specified
 * shape and inverse scale parameters.
 * Shape and inverse scale parameters must be greater than 0.
 * y must be greater than or equal to 0.
 *
 \f{eqnarray*}{
 y &\sim& \mbox{\sf{Gamma}}(\alpha, \beta) \\
 \log (p (y \, |\, \alpha, \beta) ) &=& \log \left(
 \frac{\beta^\alpha}{\Gamma(\alpha)} y^{\alpha - 1} \exp^{- \beta y} \right) \\
 &=& \alpha \log(\beta) - \log(\Gamma(\alpha)) + (\alpha - 1) \log(y) - \beta
 y\\ & & \mathrm{where} \; y > 0 \f}
 *
 * @tparam T_y type of scalar
 * @tparam T_shape type of shape
 * @tparam T_inv_scale type of inverse scale
 * @param y A scalar variable.
 * @param alpha Shape parameter.
 * @param beta Inverse scale parameter.
 * @throw std::domain_error if alpha is not greater than 0.
 * @throw std::domain_error if beta is not greater than 0.
 * @throw std::domain_error if y is not greater than or equal to 0.
 */
template <bool propto, typename T_y, typename T_shape, typename T_inv_scale,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_shape, T_inv_scale>* = nullptr>
return_type_t<T_y, T_shape, T_inv_scale> gamma_lpdf(const T_y& y,
                                                    const T_shape& alpha,
                                                    const T_inv_scale& beta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/gamma_lpdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_shape, T_inv_scale>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, alpha, beta)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)
        && ::nico::chunked_functions::rows_are_read_by_chunks(beta)) {
      return ::nico::chunked_functions::gamma_lpdf_by_chunks<propto>(y, alpha, beta);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_shape, T_inv_scale> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  //// (cut SB5: only when stock's body makes something, its own include_summand test; under propto an all-data call
  ////  returns 0 and is never stopped)
  if constexpr (include_summand<propto, T_y, T_shape, T_inv_scale>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("gamma_lpdf", static_cast<long>(max_size(y, alpha, beta)));
  }
#endif

  using T_partials_return = partials_return_t<T_y, T_shape, T_inv_scale>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_alpha_ref = ref_type_if_not_constant_t<T_shape>;
  using T_beta_ref = ref_type_if_not_constant_t<T_inv_scale>;
  static constexpr const char* function = "gamma_lpdf";
  check_consistent_sizes(function, "Random variable", y, "Shape parameter",
                         alpha, "Inverse scale parameter", beta);
  T_y_ref y_ref = y;
  T_alpha_ref alpha_ref = alpha;
  T_beta_ref beta_ref = beta;

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    using std::log;
    check_positive_finite(function, "Random variable", y_ref);
    check_positive_finite(function, "Shape parameter", alpha_ref);
    check_positive_finite(function, "Inverse scale parameter", beta_ref);
    if (size_zero(y, alpha, beta)) {
      return 0.0;
    }
    if constexpr (!include_summand<propto, T_y, T_shape, T_inv_scale>::value) {
      return 0.0;
    }
    auto ops_partials = make_partials_propagator(y_ref, alpha_ref, beta_ref);
    const size_t N = max_size(y, alpha, beta);
    scalar_seq_view<std::decay_t<T_y_ref>> y_seq(y_ref);
    scalar_seq_view<std::decay_t<T_alpha_ref>> alpha_seq(alpha_ref);
    scalar_seq_view<std::decay_t<T_beta_ref>> beta_seq(beta_ref);
    auto y_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_y_ref>::value) return y_seq.val(idx);
      else return value_of(y_seq[idx]);
    };
    auto alpha_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_alpha_ref>::value) return alpha_seq.val(idx);
      else return value_of(alpha_seq[idx]);
    };
    auto beta_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_beta_ref>::value) return beta_seq.val(idx);
      else return value_of(beta_seq[idx]);
    };
    for (size_t n = 0; n < stan::math::size(y); n++) {
      if (y_at(n) < 0) {
        return LOG_ZERO;
      }
    }
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool a_is_vec = is_vector<T_shape>::value;
    constexpr bool b_is_vec = is_vector<T_inv_scale>::value;
    const T_partials_return a_s = alpha_at(0);
    const T_partials_return b_s = beta_at(0);
    const T_partials_return y_s = y_at(0);
    const T_partials_return inv_y_s
        = (!y_is_vec && !is_constant_all<T_y>::value) ? inv(y_s)
                                                      : T_partials_return(0.0);
    const T_partials_return inv_b_s
        = (!b_is_vec && !is_constant_all<T_inv_scale>::value)
              ? T_partials_return(1.0) / b_s
              : T_partials_return(0.0);
    const T_partials_return lg_a_s
        = (!a_is_vec && include_summand<propto, T_shape>::value)
              ? lgamma(a_s)
              : T_partials_return(0.0);
    const T_partials_return dig_a_s
        = (!a_is_vec && !is_constant_all<T_shape>::value)
              ? digamma(a_s)
              : T_partials_return(0.0);
    const T_partials_return log_b_s
        = (!b_is_vec && include_summand<propto, T_shape, T_inv_scale>::value)
              ? log(b_s)
              : T_partials_return(0.0);
    constexpr bool need_log_y
        = include_summand<propto, T_y, T_shape>::value
          || !is_constant_all<T_shape>::value;
    const T_partials_return log_y_s
        = (!y_is_vec && need_log_y) ? log(y_s) : T_partials_return(0.0);
    constexpr bool ab_both_scalar = !a_is_vec && !b_is_vec;
    T_partials_return logp(0.0);
    if constexpr (include_summand<propto, T_shape>::value && !a_is_vec) {
      logp -= lg_a_s * N;
    }
    if constexpr (include_summand<propto, T_shape, T_inv_scale>::value
                  && ab_both_scalar) {
      logp += a_s * log_b_s * N;
    }
    T_partials_return sum_log_y(0.0);
    T_partials_return sum_log_b(0.0);
    T_partials_return sum_y(0.0);
    T_partials_return sum_a(0.0);
    T_partials_return sum_dy(0.0);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return y_i = y_is_vec ? y_at(i) : y_s;
      const T_partials_return a_i = a_is_vec ? alpha_at(i) : a_s;
      const T_partials_return b_i = b_is_vec ? beta_at(i) : b_s;
      T_partials_return log_y_i(0.0);
      if constexpr (need_log_y) {
        log_y_i = y_is_vec ? log(y_i) : log_y_s;
        if constexpr (!a_is_vec) {
          sum_log_y += log_y_i;
        }
      }
      if constexpr (include_summand<propto, T_shape>::value && a_is_vec) {
        logp -= lgamma(a_i);
      }
      if constexpr (include_summand<propto, T_shape, T_inv_scale>::value) {
        const T_partials_return log_b_i = b_is_vec ? log(b_i) : log_b_s;
        if constexpr (!ab_both_scalar) {
          logp += a_i * log_b_i;
        }
        if constexpr (!is_constant_all<T_shape>::value) {
          if constexpr (a_is_vec) {
            partials<1>(ops_partials)[i] += log_b_i + log_y_i - digamma(a_i);
          } else if constexpr (b_is_vec) {
            sum_log_b += log_b_i;
          }
        }
      }
      if constexpr (include_summand<propto, T_y, T_shape>::value && a_is_vec) {
        logp += (a_i - 1.0) * log_y_i;
      }
      if constexpr (b_is_vec) {
        if constexpr (include_summand<propto, T_y, T_inv_scale>::value) {
          logp -= b_i * y_i;
        }
      } else if constexpr (include_summand<propto, T_y, T_inv_scale>::value
                           || !is_constant_all<T_inv_scale>::value) {
        sum_y += y_i;
      }
      if constexpr (!is_constant_all<T_y>::value) {
        if constexpr (y_is_vec) {
          partials<0>(ops_partials)[i] += (a_i - 1.0) / y_i - b_i;
        } else {
          sum_dy += (a_i - 1.0) * inv_y_s - b_i;
        }
      }
      if constexpr (!is_constant_all<T_inv_scale>::value) {
        if constexpr (b_is_vec) {
          partials<2>(ops_partials)[i] += a_i / b_i - y_i;
        } else if constexpr (a_is_vec) {
          sum_a += a_i;
        }
      }
    }
    if constexpr (!a_is_vec) {
      if constexpr (include_summand<propto, T_y, T_shape>::value) {
        logp += (a_s - 1.0) * sum_log_y;
      }
      if constexpr (include_summand<propto, T_shape, T_inv_scale>::value
                    && !is_constant_all<T_shape>::value) {
        if constexpr (b_is_vec) {
          partials<1>(ops_partials)[0] += sum_log_b + sum_log_y - N * dig_a_s;
        } else {
          partials<1>(ops_partials)[0] += N * (log_b_s - dig_a_s) + sum_log_y;
        }
      }
    }
    if constexpr (!b_is_vec) {
      if constexpr (include_summand<propto, T_y, T_inv_scale>::value) {
        logp -= b_s * sum_y;
      }
      if constexpr (!is_constant_all<T_inv_scale>::value) {
        if constexpr (a_is_vec) {
          partials<2>(ops_partials)[0] += sum_a * inv_b_s - sum_y;
        } else {
          partials<2>(ops_partials)[0] += N * a_s * inv_b_s - sum_y;
        }
      }
    }
    if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
      partials<0>(ops_partials)[0] += sum_dy;
    }
    return ops_partials.build(logp);
  }
#endif

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) alpha_val = to_ref(as_value_column_array_or_scalar(alpha_ref));
  decltype(auto) beta_val = to_ref(as_value_column_array_or_scalar(beta_ref));

  check_positive_finite(function, "Random variable", y_val);
  check_positive_finite(function, "Shape parameter", alpha_val);
  check_positive_finite(function, "Inverse scale parameter", beta_val);

  if (size_zero(y, alpha, beta)) {
    return 0.0;
  }
  if (!include_summand<propto, T_y, T_shape, T_inv_scale>::value) {
    return 0.0;
  }

  auto ops_partials = make_partials_propagator(y_ref, alpha_ref, beta_ref);

  scalar_seq_view<decltype(y_val)> y_vec(y_val);
  for (size_t n = 0; n < stan::math::size(y); n++) {
    if (y_vec[n] < 0) {
      return LOG_ZERO;
    }
  }

  size_t N = max_size(y, alpha, beta);
  T_partials_return logp(0.0);
  if (include_summand<propto, T_shape>::value) {
    logp = -sum(lgamma(alpha_val)) * N / math::size(alpha);
  }
  const auto& log_y = to_ref_if<is_constant_all<T_shape>::value>(log(y_val));
  if (include_summand<propto, T_shape, T_inv_scale>::value) {
    const auto& log_beta
        = to_ref_if<!is_constant_all<T_shape>::value>(log(beta_val));
    logp += sum(alpha_val * log_beta) * N / max_size(alpha, beta);
    if (!is_constant_all<T_shape>::value) {
      partials<1>(ops_partials) = log_beta + log_y - digamma(alpha_val);
    }
  }
  if (include_summand<propto, T_y, T_shape>::value) {
    logp += sum((alpha_val - 1.0) * log_y) * N / max_size(alpha, y);
  }
  if (include_summand<propto, T_y, T_inv_scale>::value) {
    logp -= sum(beta_val * y_val) * N / max_size(beta, y);
  }

  if (!is_constant_all<T_y>::value) {
    partials<0>(ops_partials) = (alpha_val - 1) / y_val - beta_val;
  }
  if (!is_constant_all<T_inv_scale>::value) {
    partials<2>(ops_partials) = alpha_val / beta_val - y_val;
  }
  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(alpha), decltype(beta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gamma_lpdf>(y, alpha, beta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gamma_lpdf, propto>(
          [](const auto&... nico_a) { return gamma_lpdf<propto>(nico_a...); }, y, alpha, beta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(alpha), decltype(beta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return gamma_lpdf<propto>(nico_a...); }(y, alpha, beta));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_shape, typename T_inv_scale>
inline return_type_t<T_y, T_shape, T_inv_scale> gamma_lpdf(
    const T_y& y, const T_shape& alpha, const T_inv_scale& beta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (operands its own file takes: straight to gamma_lpdf<false>, whose entry runs them chunk by chunk)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_shape, T_inv_scale>::value) {
    return gamma_lpdf<false>(y, alpha, beta);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_shape, T_inv_scale> {
#endif

  return gamma_lpdf<false>(y, alpha, beta);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(alpha), decltype(beta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gamma_lpdf>(y, alpha, beta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gamma_lpdf, false>(
          [](const auto&... nico_a) { return gamma_lpdf(nico_a...); }, y, alpha, beta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(alpha), decltype(beta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return gamma_lpdf(nico_a...); }(y, alpha, beta));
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
