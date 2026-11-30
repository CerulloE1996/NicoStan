#ifndef STAN_MATH_PRIM_PROB_LOGNORMAL_LPDF_HPP
#define STAN_MATH_PRIM_PROB_LOGNORMAL_LPDF_HPP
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
#include <stan/math/prim/fun/inv.hpp>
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
#include <NicoStan/auto_chunking_in_var/functions/lognormal_lpdf_declared.hpp>
#endif

namespace stan {
namespace math {

// LogNormal(y|mu, sigma)  [y >= 0;  sigma > 0]
template <bool propto, typename T_y, typename T_loc, typename T_scale,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_loc, T_scale>* = nullptr>
return_type_t<T_y, T_loc, T_scale> lognormal_lpdf(const T_y& y, const T_loc& mu,
                                                  const T_scale& sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/lognormal_lpdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_loc, T_scale>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, mu, sigma)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(mu)
        && ::nico::chunked_functions::rows_are_read_by_chunks(sigma)) {
      return ::nico::chunked_functions::lognormal_lpdf_by_chunks<propto>(y, mu, sigma);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_scale> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  //// (cut SB5: only when stock's body makes something, its own include_summand test; under propto an all-data call
  ////  returns 0 and is never stopped)
  if constexpr (include_summand<propto, T_y, T_loc, T_scale>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("lognormal_lpdf", static_cast<long>(max_size(y, mu, sigma)));
  }
#endif

  using T_partials_return = partials_return_t<T_y, T_loc, T_scale>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_mu_ref = ref_type_if_not_constant_t<T_loc>;
  using T_sigma_ref = ref_type_if_not_constant_t<T_scale>;
  static constexpr const char* function = "lognormal_lpdf";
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
    using std::log;
    check_nonnegative(function, "Random variable", y_ref);
    check_finite(function, "Location parameter", mu_ref);
    check_positive_finite(function, "Scale parameter", sigma_ref);
    if (size_zero(y, mu, sigma)) {
      return 0;
    }
    if constexpr (!include_summand<propto, T_y, T_loc, T_scale>::value) {
      return 0;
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
    constexpr bool sig_is_vec = is_vector<T_scale>::value;
    const T_partials_return y_s = y_at(0);
    if constexpr (!y_is_vec) {
      if (y_s == 0) {
        return ops_partials.build(LOG_ZERO);
      }
    } else {
      for (size_t i = 0, ny = stan::math::size(y); i < ny; i++) {
        if (y_at(i) == 0) {
          return ops_partials.build(LOG_ZERO);
        }
      }
    }
    const T_partials_return mu_s = !mu_is_vec ? mu_at(0) : T_partials_return(0.0);
    const T_partials_return inv_y_s
        = (!y_is_vec && !is_constant_all<T_y>::value) ? inv(y_s)
                                                      : T_partials_return(0.0);
    const T_partials_return sig_s = sigma_at(0);
    const T_partials_return inv_sig_s = inv(sig_s);
    const T_partials_return inv_sig_sq_s = inv_sig_s * inv_sig_s;
    const T_partials_return log_sig_s
        = (!sig_is_vec && include_summand<propto, T_scale>::value)
              ? log(sig_s)
              : T_partials_return(0.0);
    const T_partials_return log_y_s
        = !y_is_vec ? log(y_s) : T_partials_return(0.0);
    T_partials_return logp = N * NEG_LOG_SQRT_TWO_PI;
    if constexpr (include_summand<propto, T_scale>::value && !sig_is_vec) {
      logp -= log_sig_s * N;
    }
    if constexpr (include_summand<propto, T_y>::value && !y_is_vec) {
      logp -= log_y_s * N;
    }
    T_partials_return sum_lm_sq(0.0);
    T_partials_return sum_d_y(0.0);
    T_partials_return sum_d_mu(0.0);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return y_i = y_is_vec ? y_at(i) : y_s;
      const T_partials_return mu_i = mu_is_vec ? mu_at(i) : mu_s;
      const T_partials_return sig_i = sig_is_vec ? sigma_at(i) : sig_s;
      const T_partials_return inv_sig_i = sig_is_vec ? inv(sig_i) : inv_sig_s;
      const T_partials_return inv_sig_sq_i
          = sig_is_vec ? (inv_sig_i * inv_sig_i) : inv_sig_sq_s;
      const T_partials_return log_y_i = y_is_vec ? log(y_i) : log_y_s;
      const T_partials_return logy_m_mu = log_y_i - mu_i;
      const T_partials_return lm_sq = logy_m_mu * logy_m_mu;
      if constexpr (sig_is_vec) {
        logp -= 0.5 * lm_sq * inv_sig_sq_i;
        if constexpr (include_summand<propto, T_scale>::value) {
          logp -= log(sig_i);
        }
      } else {
        sum_lm_sq += lm_sq;
      }
      if constexpr (include_summand<propto, T_y>::value && y_is_vec) {
        logp -= log_y_i;
      }
      if constexpr (!is_constant_all<T_y, T_loc, T_scale>::value) {
        if constexpr (!sig_is_vec && is_constant_all<T_y>::value
                      && !is_constant_all<T_loc>::value && !mu_is_vec) {
          sum_d_mu += logy_m_mu;
        } else {
          const T_partials_return d_i = logy_m_mu * inv_sig_sq_i;
          if constexpr (!is_constant_all<T_y>::value) {
            if constexpr (y_is_vec) {
              partials<0>(ops_partials)[i] += -(1.0 + d_i) / y_i;
            } else {
              sum_d_y += -(1.0 + d_i);
            }
          }
          if constexpr (!is_constant_all<T_loc>::value) {
            if constexpr (mu_is_vec) {
              partials<1>(ops_partials)[i] += d_i;
            } else {
              sum_d_mu += d_i;
            }
          }
          if constexpr (!is_constant_all<T_scale>::value && sig_is_vec) {
            partials<2>(ops_partials)[i]
                += (d_i * logy_m_mu - 1.0) * inv_sig_i;
          }
        }
      }
    }
    if constexpr (!sig_is_vec) {
      logp -= 0.5 * inv_sig_sq_s * sum_lm_sq;
      if constexpr (!is_constant_all<T_scale>::value) {
        partials<2>(ops_partials)[0]
            += (inv_sig_sq_s * sum_lm_sq - N) * inv_sig_s;
      }
    }
    if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
      partials<0>(ops_partials)[0] += sum_d_y * inv_y_s;
    }
    if constexpr (!is_constant_all<T_loc>::value && !mu_is_vec) {
      if constexpr (!sig_is_vec && is_constant_all<T_y>::value) {
        partials<1>(ops_partials)[0] += inv_sig_sq_s * sum_d_mu;
      } else {
        partials<1>(ops_partials)[0] += sum_d_mu;
      }
    }
    return ops_partials.build(logp);
  }
#endif

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) mu_val = to_ref(as_value_column_array_or_scalar(mu_ref));
  decltype(auto) sigma_val = to_ref(as_value_column_array_or_scalar(sigma_ref));

  check_nonnegative(function, "Random variable", y_val);
  check_finite(function, "Location parameter", mu_val);
  check_positive_finite(function, "Scale parameter", sigma_val);

  if (size_zero(y, mu, sigma)) {
    return 0;
  }
  if (!include_summand<propto, T_y, T_loc, T_scale>::value) {
    return 0;
  }

  auto ops_partials = make_partials_propagator(y_ref, mu_ref, sigma_ref);

  if (sum(promote_scalar<int>(y_val == 0))) {
    return ops_partials.build(LOG_ZERO);
  }

  const auto& inv_sigma
      = to_ref_if<!is_constant_all<T_scale>::value>(inv(sigma_val));
  const auto& inv_sigma_sq
      = to_ref_if<!is_constant_all<T_y, T_loc, T_scale>::value>(
          square(inv_sigma));
  const auto& log_y
      = to_ref_if<include_summand<propto, T_y>::value>(log(y_val));
  const auto& logy_m_mu = to_ref(log_y - mu_val);

  size_t N = max_size(y, mu, sigma);
  T_partials_return logp
      = N * NEG_LOG_SQRT_TWO_PI - 0.5 * sum(square(logy_m_mu) * inv_sigma_sq);
  if (include_summand<propto, T_scale>::value) {
    logp -= sum(log(sigma_val)) * N / math::size(sigma);
  }
  if (include_summand<propto, T_y>::value) {
    logp -= sum(log_y) * N / math::size(y);
  }

  if (!is_constant_all<T_y, T_loc, T_scale>::value) {
    const auto& logy_m_mu_div_sigma
        = to_ref_if<!is_constant_all<T_y>::value
                        + !is_constant_all<T_loc>::value
                        + !is_constant_all<T_scale>::value
                    >= 2>(logy_m_mu * inv_sigma_sq);
    if (!is_constant_all<T_y>::value) {
      partials<0>(ops_partials) = -(1 + logy_m_mu_div_sigma) / y_val;
    }
    if (!is_constant_all<T_loc>::value) {
      partials<1>(ops_partials) = logy_m_mu_div_sigma;
    }
    if (!is_constant_all<T_scale>::value) {
      edge<2>(ops_partials).partials_
          = (logy_m_mu_div_sigma * logy_m_mu - 1) * inv_sigma;
    }
  }
  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lognormal_lpdf>(y, mu, sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lognormal_lpdf, propto>(
          [](const auto&... nico_a) { return lognormal_lpdf<propto>(nico_a...); }, y, mu, sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return lognormal_lpdf<propto>(nico_a...); }(y, mu, sigma));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_loc, typename T_scale>
inline return_type_t<T_y, T_loc, T_scale> lognormal_lpdf(const T_y& y,
                                                         const T_loc& mu,
                                                         const T_scale& sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (operands its own file takes: straight to lognormal_lpdf<false>, whose entry runs them chunk by chunk)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_loc, T_scale>::value) {
    return lognormal_lpdf<false>(y, mu, sigma);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_scale> {
#endif

  return lognormal_lpdf<false>(y, mu, sigma);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lognormal_lpdf>(y, mu, sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lognormal_lpdf, false>(
          [](const auto&... nico_a) { return lognormal_lpdf(nico_a...); }, y, mu, sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return lognormal_lpdf(nico_a...); }(y, mu, sigma));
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
