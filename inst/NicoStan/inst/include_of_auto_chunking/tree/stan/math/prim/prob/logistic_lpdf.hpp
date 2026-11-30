#ifndef STAN_MATH_PRIM_PROB_LOGISTIC_LPDF_HPP
#define STAN_MATH_PRIM_PROB_LOGISTIC_LPDF_HPP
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
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log1p.hpp>
#include <stan/math/prim/fun/log1p_exp.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/logistic_lpdf_declared.hpp>
#endif

namespace stan {
namespace math {

// Logistic(y|mu, sigma)    [sigma > 0]
template <bool propto, typename T_y, typename T_loc, typename T_scale,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_loc, T_scale>* = nullptr>
return_type_t<T_y, T_loc, T_scale> logistic_lpdf(const T_y& y, const T_loc& mu,
                                                 const T_scale& sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/logistic_lpdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_loc, T_scale>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, mu, sigma)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(mu)
        && ::nico::chunked_functions::rows_are_read_by_chunks(sigma)) {
      return ::nico::chunked_functions::logistic_lpdf_by_chunks<propto>(y, mu, sigma);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_scale> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  //// (cut SB5: only when stock's body makes something, its own include_summand test; under propto an all-data call
  ////  returns 0 and is never stopped)
  if constexpr (include_summand<propto, T_y, T_loc, T_scale>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("logistic_lpdf", static_cast<long>(max_size(y, mu, sigma)));
  }
#endif

  using T_partials_return = partials_return_t<T_y, T_loc, T_scale>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_mu_ref = ref_type_if_not_constant_t<T_loc>;
  using T_sigma_ref = ref_type_if_not_constant_t<T_scale>;
  static constexpr const char* function = "logistic_lpdf";
  check_consistent_sizes(function, "Random variable", y, "Location parameter",
                         mu, "Scale parameter", sigma);

  T_y_ref y_ref = y;
  T_mu_ref mu_ref = mu;
  T_sigma_ref sigma_ref = sigma;

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    using std::exp;
    using std::log;
    check_finite(function, "Random variable", y_ref);
    check_finite(function, "Location parameter", mu_ref);
    check_positive_finite(function, "Scale parameter", sigma_ref);
    if (size_zero(y, mu, sigma)) {
      return 0.0;
    }
    if constexpr (!include_summand<propto, T_y, T_loc, T_scale>::value) {
      return 0.0;
    }
    auto ops_partials = make_partials_propagator(y_ref, mu_ref, sigma_ref);
    const size_t N = max_size(y, mu, sigma);
    scalar_seq_view<std::decay_t<T_y_ref>> y_seq(y_ref);
    scalar_seq_view<std::decay_t<T_mu_ref>> mu_seq(mu_ref);
    scalar_seq_view<std::decay_t<T_sigma_ref>> sigma_seq(sigma_ref);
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
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool mu_is_vec = is_vector<T_loc>::value;
    constexpr bool s_is_vec = is_vector<T_scale>::value;
    const T_partials_return y_s = !y_is_vec ? y_at(0) : T_partials_return(0.0);
    const T_partials_return mu_s = !mu_is_vec ? mu_at(0) : T_partials_return(0.0);
    const T_partials_return s_s = sigma_at(0);
    const T_partials_return inv_s_s = inv(s_s);
    const T_partials_return log_s_s
        = (!s_is_vec && include_summand<propto, T_scale>::value)
              ? log(s_s)
              : T_partials_return(0.0);
    T_partials_return logp(0.0);
    if constexpr (include_summand<propto, T_scale>::value && !s_is_vec) {
      logp -= log_s_s * N;
    }
    T_partials_return sum_yd(0.0);
    T_partials_return sum_ds(0.0);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return y_i = y_is_vec ? y_at(i) : y_s;
      const T_partials_return mu_i = mu_is_vec ? mu_at(i) : mu_s;
      const T_partials_return s_i = s_is_vec ? sigma_at(i) : s_s;
      const T_partials_return inv_s_i = s_is_vec ? inv(s_i) : inv_s_s;
      const T_partials_return diff = y_i - mu_i;
      const T_partials_return z = diff * inv_s_i;
      const T_partials_return abs_z = fabs(z);
      const T_partials_return e_neg = exp(-abs_z);
      logp -= abs_z + 2.0 * log1p(e_neg);
      if constexpr (include_summand<propto, T_scale>::value && s_is_vec) {
        logp -= log(s_i);
      }
      if constexpr (!is_constant_all<T_y, T_loc, T_scale>::value) {
        const T_partials_return tanh_neg_half_z
            = ((z >= 0.0) ? (e_neg - 1.0) : (1.0 - e_neg)) / (1.0 + e_neg);
        const T_partials_return yd = tanh_neg_half_z * inv_s_i;
        if constexpr (!is_constant_all<T_y>::value) {
          if constexpr (y_is_vec) {
            partials<0>(ops_partials)[i] += yd;
          } else {
            sum_yd += yd;
          }
        }
        if constexpr (!is_constant_all<T_loc>::value) {
          if constexpr (mu_is_vec) {
            partials<1>(ops_partials)[i] += -yd;
          } else if constexpr (is_constant_all<T_y>::value || y_is_vec) {
            sum_yd += yd;
          }
        }
        if constexpr (!is_constant_all<T_scale>::value) {
          if constexpr (s_is_vec) {
            partials<2>(ops_partials)[i] += (-yd * diff - 1.0) * inv_s_i;
          } else {
            sum_ds += -tanh_neg_half_z * z;
          }
        }
      }
    }
    if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
      partials<0>(ops_partials)[0] += sum_yd;
    }
    if constexpr (!is_constant_all<T_loc>::value && !mu_is_vec) {
      partials<1>(ops_partials)[0] += -sum_yd;
    }
    if constexpr (!is_constant_all<T_scale>::value && !s_is_vec) {
      partials<2>(ops_partials)[0] += (sum_ds - N) * inv_s_s;
    }
    return ops_partials.build(logp);
  }
#endif

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) mu_val = to_ref(as_value_column_array_or_scalar(mu_ref));
  decltype(auto) sigma_val = to_ref(as_value_column_array_or_scalar(sigma_ref));

  check_finite(function, "Random variable", y_val);
  check_finite(function, "Location parameter", mu_val);
  check_positive_finite(function, "Scale parameter", sigma_val);

  if (size_zero(y, mu, sigma)) {
    return 0.0;
  }
  if (!include_summand<propto, T_y, T_loc, T_scale>::value) {
    return 0.0;
  }

  auto ops_partials = make_partials_propagator(y_ref, mu_ref, sigma_ref);

  const auto& inv_sigma
      = to_ref_if<!is_constant_all<T_y, T_loc, T_scale>::value>(inv(sigma_val));
  const auto& y_minus_mu
      = to_ref_if<!is_constant_all<T_scale>::value>(y_val - mu_val);
  const auto& y_minus_mu_div_sigma = to_ref(y_minus_mu * inv_sigma);

  size_t N = max_size(y, mu, sigma);
  T_partials_return logp = -sum(y_minus_mu_div_sigma)
                           - 2.0 * sum(log1p_exp(-y_minus_mu_div_sigma));
  if (include_summand<propto, T_scale>::value) {
    logp -= sum(log(sigma_val)) * N / math::size(sigma);
  }

  if (!is_constant_all<T_y, T_scale>::value) {
    const auto& exp_y_minus_mu_div_sigma = exp(y_minus_mu_div_sigma);
    const auto& y_deriv = to_ref_if<(!is_constant_all<T_scale>::value
                                     && !is_constant_all<T_y>::value)>(
        (2 / (1 + exp_y_minus_mu_div_sigma) - 1) * inv_sigma);
    if (!is_constant_all<T_y>::value) {
      partials<0>(ops_partials) = y_deriv;
    }
    if (!is_constant_all<T_scale>::value) {
      partials<2>(ops_partials) = (-y_deriv * y_minus_mu - 1) * inv_sigma;
    }
  }
  if (!is_constant_all<T_loc>::value) {
    const auto& exp_mu_div_sigma = to_ref(exp(mu_val * inv_sigma));
    edge<1>(ops_partials).partials_
        = (1
           - 2 * exp_mu_div_sigma / (exp_mu_div_sigma + exp(y_val * inv_sigma)))
          * inv_sigma;
  }
  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_logistic_lpdf>(y, mu, sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_logistic_lpdf, propto>(
          [](const auto&... nico_a) { return logistic_lpdf<propto>(nico_a...); }, y, mu, sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return logistic_lpdf<propto>(nico_a...); }(y, mu, sigma));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_loc, typename T_scale>
inline return_type_t<T_y, T_loc, T_scale> logistic_lpdf(const T_y& y,
                                                        const T_loc& mu,
                                                        const T_scale& sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (operands its own file takes: straight to logistic_lpdf<false>, whose entry runs them chunk by chunk)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_loc, T_scale>::value) {
    return logistic_lpdf<false>(y, mu, sigma);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_scale> {
#endif

  return logistic_lpdf<false>(y, mu, sigma);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_logistic_lpdf>(y, mu, sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_logistic_lpdf, false>(
          [](const auto&... nico_a) { return logistic_lpdf(nico_a...); }, y, mu, sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return logistic_lpdf(nico_a...); }(y, mu, sigma));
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
