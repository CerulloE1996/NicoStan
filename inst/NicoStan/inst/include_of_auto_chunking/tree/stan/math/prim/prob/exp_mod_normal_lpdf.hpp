#ifndef STAN_MATH_PRIM_PROB_EXP_MOD_NORMAL_LPDF_HPP
#define STAN_MATH_PRIM_PROB_EXP_MOD_NORMAL_LPDF_HPP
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
#include <stan/math/prim/fun/erfc.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/exp_mod_normal_lpdf_declared.hpp>
#endif

namespace stan {
namespace math {

template <bool propto, typename T_y, typename T_loc, typename T_scale,
          typename T_inv_scale,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_loc, T_scale, T_inv_scale>* = nullptr>
return_type_t<T_y, T_loc, T_scale, T_inv_scale> exp_mod_normal_lpdf(
    const T_y& y, const T_loc& mu, const T_scale& sigma,
    const T_inv_scale& lambda) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/exp_mod_normal_lpdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_loc, T_scale, T_inv_scale>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, mu, sigma, lambda)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(mu)
        && ::nico::chunked_functions::rows_are_read_by_chunks(sigma)
        && ::nico::chunked_functions::rows_are_read_by_chunks(lambda)) {
      return ::nico::chunked_functions::exp_mod_normal_lpdf_by_chunks<propto>(y, mu, sigma, lambda);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_scale, T_inv_scale> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("exp_mod_normal_lpdf", static_cast<long>(max_size(y, mu, sigma, lambda)));
#endif

  using T_partials_return = partials_return_t<T_y, T_loc, T_scale, T_inv_scale>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_mu_ref = ref_type_if_not_constant_t<T_loc>;
  using T_sigma_ref = ref_type_if_not_constant_t<T_scale>;
  using T_lambda_ref = ref_type_if_not_constant_t<T_inv_scale>;
  static constexpr const char* function = "exp_mod_normal_lpdf";
  check_consistent_sizes(function, "Random variable", y, "Location parameter",
                         mu, "Scale parameter", sigma, "Inv_scale paramter",
                         lambda);
  T_y_ref y_ref = y;
  T_mu_ref mu_ref = mu;
  T_sigma_ref sigma_ref = sigma;
  T_lambda_ref lambda_ref = lambda;

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    using std::exp;
    using std::log;
    check_not_nan(function, "Random variable", y_ref);
    check_finite(function, "Location parameter", mu_ref);
    check_positive_finite(function, "Scale parameter", sigma_ref);
    check_positive_finite(function, "Inv_scale parameter", lambda_ref);
    if (size_zero(y, mu, sigma, lambda)) {
      return 0.0;
    }
    if constexpr (!include_summand<propto, T_y, T_loc, T_scale, T_inv_scale>::value) {
      return 0.0;
    }
    const size_t N = max_size(y, mu, sigma, lambda);
    scalar_seq_view<std::decay_t<T_y_ref>> y_seq(y_ref);
    scalar_seq_view<std::decay_t<T_mu_ref>> mu_seq(mu_ref);
    scalar_seq_view<std::decay_t<T_sigma_ref>> sigma_seq(sigma_ref);
    scalar_seq_view<std::decay_t<T_lambda_ref>> lambda_seq(lambda_ref);
    auto y_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_y_ref>::value) return y_seq.val(idx);
      else return value_of(y_seq[idx]);
    };
    auto mu_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_mu_ref>::value) return mu_seq.val(idx);
      else return value_of(mu_seq[idx]);
    };
    auto sigma_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_sigma_ref>::value) return sigma_seq.val(idx);
      else return value_of(sigma_seq[idx]);
    };
    auto lambda_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_lambda_ref>::value) return lambda_seq.val(idx);
      else return value_of(lambda_seq[idx]);
    };
    auto ops_partials
        = make_partials_propagator(y_ref, mu_ref, sigma_ref, lambda_ref);
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool mu_is_vec = is_vector<T_loc>::value;
    constexpr bool s_is_vec = is_vector<T_scale>::value;
    constexpr bool l_is_vec = is_vector<T_inv_scale>::value;
    const T_partials_return y_s = !y_is_vec ? y_at(0) : T_partials_return(0.0);
    const T_partials_return mu_s = !mu_is_vec ? mu_at(0) : T_partials_return(0.0);
    const T_partials_return s_s = sigma_at(0);
    const T_partials_return inv_s_s = inv(s_s);
    const T_partials_return inv_s_sqrt2_s = INV_SQRT_TWO * inv_s_s;
    const T_partials_return s_sq_s = s_s * s_s;
    const T_partials_return l_s = lambda_at(0);
    const T_partials_return l_s_sq_s = (!l_is_vec && !s_is_vec) ? (l_s * s_sq_s) : T_partials_return(0.0);
    const T_partials_return log_l_s
        = (!l_is_vec && include_summand<propto, T_inv_scale>::value)
              ? log(l_s)
              : T_partials_return(0.0);
    const T_partials_return inv_l_s
        = (!l_is_vec && !is_constant_all<T_inv_scale>::value)
              ? inv(l_s)
              : T_partials_return(0.0);
    T_partials_return logp(0.0);
    if constexpr (include_summand<propto>::value) {
      logp -= LOG_TWO * N;
    }
    if constexpr (include_summand<propto, T_inv_scale>::value && !l_is_vec) {
      logp += log_l_s * N;
    }
    T_partials_return sum_dyl(0.0);
    T_partials_return sum_ds(0.0);
    T_partials_return sum_dl(0.0);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return s_i = s_is_vec ? sigma_at(i) : s_s;
      const T_partials_return inv_s_i = s_is_vec ? inv(s_i) : inv_s_s;
      const T_partials_return s_sq_i = s_is_vec ? (s_i * s_i) : s_sq_s;
      const T_partials_return l_i = l_is_vec ? lambda_at(i) : l_s;
      const T_partials_return l_s_sq
          = (!l_is_vec && !s_is_vec) ? l_s_sq_s : (l_i * s_sq_i);
      const T_partials_return y_i = y_is_vec ? y_at(i) : y_s;
      const T_partials_return mu_i = mu_is_vec ? mu_at(i) : mu_s;
      const T_partials_return mu_m_y = mu_i - y_i;
      const T_partials_return inner
          = (mu_m_y + l_s_sq) * (s_is_vec ? (INV_SQRT_TWO * inv_s_i) : inv_s_sqrt2_s);
      const T_partials_return erfc_i = erfc(inner);
      if constexpr (include_summand<propto, T_inv_scale>::value && l_is_vec) {
        logp += log(l_i);
      }
      logp += l_i * (mu_m_y + 0.5 * l_s_sq) + log(erfc_i);
      if constexpr (!is_constant_all<T_y, T_loc, T_scale, T_inv_scale>::value) {
        const T_partials_return d_logerfc
            = -SQRT_TWO_OVER_SQRT_PI * exp(-inner * inner) / erfc_i;
        if constexpr (!is_constant_all<T_y, T_loc>::value) {
          const T_partials_return d_yl = l_i + d_logerfc * inv_s_i;
          if constexpr (!is_constant_all<T_y>::value) {
            if constexpr (y_is_vec) {
              partials<0>(ops_partials)[i] += -d_yl;
            } else {
              sum_dyl += d_yl;
            }
          }
          if constexpr (!is_constant_all<T_loc>::value) {
            if constexpr (mu_is_vec) {
              partials<1>(ops_partials)[i] += d_yl;
            } else if constexpr (is_constant_all<T_y>::value || y_is_vec) {
              sum_dyl += d_yl;
            }
          }
        }
        if constexpr (!is_constant_all<T_scale>::value) {
          const T_partials_return ds_i
              = s_i * l_i * l_i
                + d_logerfc * (l_i - mu_m_y * inv_s_i * inv_s_i);
          if constexpr (s_is_vec) {
            partials<2>(ops_partials)[i] += ds_i;
          } else {
            sum_ds += ds_i;
          }
        }
        if constexpr (!is_constant_all<T_inv_scale>::value) {
          if constexpr (l_is_vec) {
            partials<3>(ops_partials)[i]
                += inv(l_i) + l_s_sq + mu_m_y + d_logerfc * s_i;
          } else {
            sum_dl += l_s_sq + mu_m_y + d_logerfc * s_i;
          }
        }
      }
    }
    if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
      partials<0>(ops_partials)[0] += -sum_dyl;
    }
    if constexpr (!is_constant_all<T_loc>::value && !mu_is_vec) {
      partials<1>(ops_partials)[0] += sum_dyl;
    }
    if constexpr (!is_constant_all<T_scale>::value && !s_is_vec) {
      partials<2>(ops_partials)[0] += sum_ds;
    }
    if constexpr (!is_constant_all<T_inv_scale>::value && !l_is_vec) {
      partials<3>(ops_partials)[0] += N * inv_l_s + sum_dl;
    }
    return ops_partials.build(logp);
  }
#endif

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) mu_val = to_ref(as_value_column_array_or_scalar(mu_ref));
  decltype(auto) sigma_val = to_ref(as_value_column_array_or_scalar(sigma_ref));
  decltype(auto) lambda_val
      = to_ref(as_value_column_array_or_scalar(lambda_ref));

  check_not_nan(function, "Random variable", y_val);
  check_finite(function, "Location parameter", mu_val);
  check_positive_finite(function, "Scale parameter", sigma_val);
  check_positive_finite(function, "Inv_scale parameter", lambda_val);

  if (size_zero(y, mu, sigma, lambda)) {
    return 0.0;
  }
  if (!include_summand<propto, T_y, T_loc, T_scale, T_inv_scale>::value) {
    return 0.0;
  }

  const auto& inv_sigma
      = to_ref_if<!is_constant_all<T_y, T_loc>::value>(inv(sigma_val));
  const auto& sigma_sq
      = to_ref_if<!is_constant_all<T_scale>::value>(square(sigma_val));
  const auto& lambda_sigma_sq = to_ref(lambda_val * sigma_sq);
  const auto& mu_minus_y = to_ref(mu_val - y_val);
  const auto& inner_term
      = to_ref_if<!is_constant_all<T_y, T_loc, T_scale, T_inv_scale>::value>(
          (mu_minus_y + lambda_sigma_sq) * INV_SQRT_TWO * inv_sigma);
  const auto& erfc_calc = to_ref(erfc(inner_term));

  size_t N = max_size(y, mu, sigma, lambda);
  T_partials_return logp(0.0);
  if (include_summand<propto>::value) {
    logp -= LOG_TWO * N;
  }
  if (include_summand<propto, T_inv_scale>::value) {
    logp += sum(log(lambda_val)) * N / math::size(lambda);
  }
  const auto& log_erfc_calc = log(erfc_calc);
  logp
      += sum(lambda_val * (mu_minus_y + 0.5 * lambda_sigma_sq) + log_erfc_calc);

  auto ops_partials
      = make_partials_propagator(y_ref, mu_ref, sigma_ref, lambda_ref);

  if (!is_constant_all<T_y, T_loc, T_scale, T_inv_scale>::value) {
    const auto& exp_m_sq_inner_term = exp(-square(inner_term));
    const auto& deriv_logerfc = to_ref_if<
        !is_constant_all<T_y, T_loc>::value + !is_constant_all<T_scale>::value
            + !is_constant_all<T_inv_scale>::value
        >= 2>(-SQRT_TWO_OVER_SQRT_PI * exp_m_sq_inner_term / erfc_calc);
    if (!is_constant_all<T_y, T_loc>::value) {
      const auto& deriv = to_ref_if < !is_constant_all<T_y>::value
                          && !is_constant_all<T_loc>::value
                                 > (lambda_val + deriv_logerfc * inv_sigma);
      if (!is_constant_all<T_y>::value) {
        partials<0>(ops_partials) = -deriv;
      }
      if (!is_constant_all<T_loc>::value) {
        partials<1>(ops_partials) = deriv;
      }
    }
    if (!is_constant_all<T_scale>::value) {
      edge<2>(ops_partials).partials_
          = sigma_val * square(lambda_val)
            + deriv_logerfc * (lambda_val - mu_minus_y / sigma_sq);
    }
    if (!is_constant_all<T_inv_scale>::value) {
      partials<3>(ops_partials) = inv(lambda_val) + lambda_sigma_sq + mu_minus_y
                                  + deriv_logerfc * sigma_val;
    }
  }

  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(sigma), decltype(lambda)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_exp_mod_normal_lpdf>(y, mu, sigma, lambda)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_exp_mod_normal_lpdf, propto>(
          [](const auto&... nico_a) { return exp_mod_normal_lpdf<propto>(nico_a...); }, y, mu, sigma, lambda);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(sigma), decltype(lambda)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return exp_mod_normal_lpdf<propto>(nico_a...); }(y, mu, sigma, lambda));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_loc, typename T_scale, typename T_inv_scale>
inline return_type_t<T_y, T_loc, T_scale, T_inv_scale> exp_mod_normal_lpdf(
    const T_y& y, const T_loc& mu, const T_scale& sigma,
    const T_inv_scale& lambda) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (operands its own file takes: straight to exp_mod_normal_lpdf<false>, whose entry runs them chunk by chunk)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_loc, T_scale, T_inv_scale>::value) {
    return exp_mod_normal_lpdf<false>(y, mu, sigma, lambda);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_scale, T_inv_scale> {
#endif

  return exp_mod_normal_lpdf<false>(y, mu, sigma, lambda);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(sigma), decltype(lambda)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_exp_mod_normal_lpdf>(y, mu, sigma, lambda)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_exp_mod_normal_lpdf, false>(
          [](const auto&... nico_a) { return exp_mod_normal_lpdf(nico_a...); }, y, mu, sigma, lambda);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(sigma), decltype(lambda)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return exp_mod_normal_lpdf(nico_a...); }(y, mu, sigma, lambda));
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
