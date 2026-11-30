#ifndef STAN_MATH_PRIM_PROB_BETA_PROPORTION_LPDF_HPP
#define STAN_MATH_PRIM_PROB_BETA_PROPORTION_LPDF_HPP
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
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/promote_scalar.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/beta_proportion_lpdf_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * The log of the beta density for specified y, location, and
 * precision: beta_proportion_lpdf(y | mu, kappa) = beta_lpdf(y | mu *
 * kappa, (1 - mu) * kappa).  Any arguments other than scalars must be
 * containers of the same size.  With non-scalar arguments, the return
 * is the sum of the log pdfs with scalars broadcast as necessary.
 *
 * <p> The result log probability is defined to be the sum of
 * the log probabilities for each observation/mu/kappa triple.
 *
 * Prior location, mu, must be contained in (0, 1).  Prior precision
 * must be positive.
 *
 * @tparam T_y type of scalar outcome
 * @tparam T_loc type of prior location
 * @tparam T_prec type of prior precision
 *
 * @param y (Sequence of) scalar(s) between zero and one
 * @param mu (Sequence of) location parameter(s)
 * @param kappa (Sequence of) precision parameter(s)
 * @return The log of the product of densities.
 */
template <bool propto, typename T_y, typename T_loc, typename T_prec,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_loc, T_prec>* = nullptr>
return_type_t<T_y, T_loc, T_prec> beta_proportion_lpdf(const T_y& y,
                                                       const T_loc& mu,
                                                       const T_prec& kappa) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/beta_proportion_lpdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_loc, T_prec>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, mu, kappa)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(mu)
        && ::nico::chunked_functions::rows_are_read_by_chunks(kappa)) {
      return ::nico::chunked_functions::beta_proportion_lpdf_by_chunks<propto>(y, mu, kappa);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_prec> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  //// (cut SB5: only when stock's body makes something, its own include_summand test; under propto an all-data call
  ////  returns 0 and is never stopped)
  if constexpr (include_summand<propto, T_y, T_loc, T_prec>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("beta_proportion_lpdf", static_cast<long>(max_size(y, mu, kappa)));
  }
#endif

  using T_partials_return = partials_return_t<T_y, T_loc, T_prec>;
  using std::log;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_mu_ref = ref_type_if_not_constant_t<T_loc>;
  using T_kappa_ref = ref_type_if_not_constant_t<T_prec>;
  static constexpr const char* function = "beta_proportion_lpdf";
  check_consistent_sizes(function, "Random variable", y, "Location parameter",
                         mu, "Precision parameter", kappa);
  if (size_zero(y, mu, kappa)) {
    return 0;
  }

  T_y_ref y_ref = y;
  T_mu_ref mu_ref = mu;
  T_kappa_ref kappa_ref = kappa;

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    check_positive(function, "Location parameter", mu_ref);
    check_less(function, "Location parameter", mu_ref, 1.0);
    check_positive_finite(function, "Precision parameter", kappa_ref);
    check_bounded(function, "Random variable", y_ref, 0, 1);
    if constexpr (!include_summand<propto, T_y, T_loc, T_prec>::value) {
      return 0;
    }
    const size_t N = max_size(y, mu, kappa);
    scalar_seq_view<std::decay_t<T_y_ref>> y_seq(y_ref);
    scalar_seq_view<std::decay_t<T_mu_ref>> mu_seq(mu_ref);
    scalar_seq_view<std::decay_t<T_kappa_ref>> kappa_seq(kappa_ref);
    auto y_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_y_ref>::value) return y_seq.val(idx);
      else return value_of(y_seq[idx]);
    };
    auto mu_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_mu_ref>::value) return mu_seq.val(idx);
      else return value_of(mu_seq[idx]);
    };
    auto kappa_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_kappa_ref>::value) return kappa_seq.val(idx);
      else return value_of(kappa_seq[idx]);
    };
    auto ops_partials = make_partials_propagator(y_ref, mu_ref, kappa_ref);
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool m_is_vec = is_vector<T_loc>::value;
    constexpr bool k_is_vec = is_vector<T_prec>::value;
    constexpr bool mk_scalar = !m_is_vec && !k_is_vec;
    const T_partials_return y_s = y_at(0);
    const T_partials_return inv_y_s
        = (!y_is_vec && !is_constant_all<T_y>::value) ? inv(y_s)
                                                      : T_partials_return(0.0);
    const T_partials_return inv_ym1_s
        = (!y_is_vec && !is_constant_all<T_y>::value) ? inv(y_s - 1.0)
                                                      : T_partials_return(0.0);
    const T_partials_return m_s = mu_at(0);
    const T_partials_return k_s = kappa_at(0);
    const T_partials_return log_y_s
        = !y_is_vec ? log(y_s) : T_partials_return(0.0);
    const T_partials_return log1m_y_s
        = !y_is_vec ? log1m(y_s) : T_partials_return(0.0);
    const T_partials_return lg_k_s
        = (!k_is_vec && include_summand<propto, T_prec>::value)
              ? lgamma(k_s)
              : T_partials_return(0.0);
    const T_partials_return dig_k_s
        = (!k_is_vec && !is_constant_all<T_prec>::value)
              ? digamma(k_s)
              : T_partials_return(0.0);
    const T_partials_return mk_s = m_s * k_s;
    const T_partials_return lg_mk_sum_s
        = (mk_scalar && include_summand<propto, T_loc, T_prec>::value)
              ? (lgamma(mk_s) + lgamma(k_s - mk_s))
              : T_partials_return(0.0);
    const T_partials_return dig_mk_s
        = (mk_scalar && !is_constant_all<T_loc, T_prec>::value)
              ? digamma(mk_s)
              : T_partials_return(0.0);
    const T_partials_return dig_kmk_s
        = (mk_scalar && !is_constant_all<T_loc, T_prec>::value)
              ? digamma(k_s - mk_s)
              : T_partials_return(0.0);
    T_partials_return logp(0.0);
    if constexpr (include_summand<propto, T_prec>::value && !k_is_vec) {
      logp += lg_k_s * N;
    }
    if constexpr (include_summand<propto, T_loc, T_prec>::value && mk_scalar) {
      logp -= lg_mk_sum_s * N;
    }
    T_partials_return sum_log_y(0.0);
    T_partials_return sum_log1m_y(0.0);
    T_partials_return sum_dy(0.0);
    T_partials_return sum_dm(0.0);
    T_partials_return sum_dk(0.0);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return y_i = y_is_vec ? y_at(i) : y_s;
      const T_partials_return m_i = m_is_vec ? mu_at(i) : m_s;
      const T_partials_return k_i = k_is_vec ? kappa_at(i) : k_s;
      const T_partials_return mk_i = mk_scalar ? mk_s : (m_i * k_i);
      const T_partials_return log_y_i = y_is_vec ? log(y_i) : log_y_s;
      const T_partials_return log1m_y_i = y_is_vec ? log1m(y_i) : log1m_y_s;
      if constexpr (include_summand<propto, T_prec>::value && k_is_vec) {
        logp += lgamma(k_i);
      }
      if constexpr (include_summand<propto, T_loc, T_prec>::value
                    && !mk_scalar) {
        logp -= lgamma(mk_i) + lgamma(k_i - mk_i);
      }
      if constexpr (mk_scalar) {
        sum_log_y += log_y_i;
        sum_log1m_y += log1m_y_i;
      } else {
        logp += (mk_i - 1.0) * log_y_i + (k_i - mk_i - 1.0) * log1m_y_i;
      }
      if constexpr (!is_constant_all<T_y>::value) {
        if constexpr (y_is_vec) {
          const T_partials_return ym1 = y_i - 1.0;
          partials<0>(ops_partials)[i]
              += ((mk_i - 1.0) * ym1 + (k_i - mk_i - 1.0) * y_i) / (y_i * ym1);
        } else {
          sum_dy += (mk_i - 1.0) * inv_y_s + (k_i - mk_i - 1.0) * inv_ym1_s;
        }
      }
      if constexpr (!is_constant_all<T_loc, T_prec>::value && !mk_scalar) {
        const T_partials_return d_mk = digamma(mk_i);
        const T_partials_return d_kmk = digamma(k_i - mk_i);
        if constexpr (!is_constant_all<T_loc>::value) {
          const T_partials_return dm_i
              = k_i * (d_kmk - d_mk + log_y_i - log1m_y_i);
          if constexpr (m_is_vec) {
            partials<1>(ops_partials)[i] += dm_i;
          } else {
            sum_dm += dm_i;
          }
        }
        if constexpr (!is_constant_all<T_prec>::value) {
          const T_partials_return d_k = k_is_vec ? digamma(k_i) : dig_k_s;
          const T_partials_return dk_i
              = d_k + m_i * (log_y_i - d_mk)
                + (1.0 - m_i) * (log1m_y_i - d_kmk);
          if constexpr (k_is_vec) {
            partials<2>(ops_partials)[i] += dk_i;
          } else {
            sum_dk += dk_i;
          }
        }
      }
    }
    if constexpr (mk_scalar) {
      logp += (mk_s - 1.0) * sum_log_y + (k_s - mk_s - 1.0) * sum_log1m_y;
      if constexpr (!is_constant_all<T_loc>::value) {
        partials<1>(ops_partials)[0]
            += k_s * (N * (dig_kmk_s - dig_mk_s) + sum_log_y - sum_log1m_y);
      }
      if constexpr (!is_constant_all<T_prec>::value) {
        partials<2>(ops_partials)[0]
            += N * (dig_k_s - m_s * dig_mk_s - (1.0 - m_s) * dig_kmk_s)
               + m_s * sum_log_y + (1.0 - m_s) * sum_log1m_y;
      }
    } else {
      if constexpr (!is_constant_all<T_loc>::value && !m_is_vec) {
        partials<1>(ops_partials)[0] += sum_dm;
      }
      if constexpr (!is_constant_all<T_prec>::value && !k_is_vec) {
        partials<2>(ops_partials)[0] += sum_dk;
      }
    }
    if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
      partials<0>(ops_partials)[0] += sum_dy;
    }
    return ops_partials.build(logp);
  }
#endif

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) mu_val = to_ref(as_value_column_array_or_scalar(mu_ref));
  decltype(auto) kappa_val = to_ref(as_value_column_array_or_scalar(kappa_ref));

  check_positive(function, "Location parameter", mu_val);
  check_less(function, "Location parameter", mu_val, 1.0);
  check_positive_finite(function, "Precision parameter", kappa_val);
  check_bounded(function, "Random variable", value_of(y_val), 0, 1);

  if (!include_summand<propto, T_y, T_loc, T_prec>::value) {
    return 0;
  }

  const auto& log_y
      = to_ref_if<!is_constant_all<T_loc, T_prec>::value>(log(y_val));
  const auto& log1m_y
      = to_ref_if<!is_constant_all<T_loc, T_prec>::value>(log1m(y_val));
  const auto& mukappa = to_ref(mu_val * kappa_val);

  size_t N = max_size(y, mu, kappa);
  T_partials_return logp(0);
  if (include_summand<propto, T_prec>::value) {
    logp += sum(lgamma(kappa_val)) * N / math::size(kappa);
  }
  if (include_summand<propto, T_loc, T_prec>::value) {
    logp -= sum(lgamma(mukappa) + lgamma(kappa_val - mukappa)) * N
            / max_size(mu, kappa_val);
  }
  logp += sum((mukappa - 1) * log_y + (kappa_val - mukappa - 1) * log1m_y);

  auto ops_partials = make_partials_propagator(y_ref, mu_ref, kappa_ref);
  if (!is_constant_all<T_y>::value) {
    edge<0>(ops_partials).partials_
        = (mukappa - 1) / y_val + (kappa_val - mukappa - 1) / (y_val - 1);
  }
  if (!is_constant_all<T_loc, T_prec>::value) {
    auto digamma_mukappa
        = to_ref_if<(!is_constant_all<T_loc>::value
                     && !is_constant_all<T_prec>::value)>(digamma(mukappa));
    auto digamma_kappa_mukappa = to_ref_if<(
        !is_constant_all<T_loc>::value && !is_constant_all<T_prec>::value)>(
        digamma(kappa_val - mukappa));
    if (!is_constant_all<T_loc>::value) {
      edge<1>(ops_partials).partials_
          = kappa_val
            * (digamma_kappa_mukappa - digamma_mukappa + log_y - log1m_y);
    }
    if (!is_constant_all<T_prec>::value) {
      edge<2>(ops_partials).partials_
          = digamma(kappa_val) + mu_val * (log_y - digamma_mukappa)
            + (1 - mu_val) * (log1m_y - digamma_kappa_mukappa);
    }
  }
  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(kappa)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta_proportion_lpdf>(y, mu, kappa)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta_proportion_lpdf, propto>(
          [](const auto&... nico_a) { return beta_proportion_lpdf<propto>(nico_a...); }, y, mu, kappa);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(kappa)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return beta_proportion_lpdf<propto>(nico_a...); }(y, mu, kappa));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_loc, typename T_prec>
inline return_type_t<T_y, T_loc, T_prec> beta_proportion_lpdf(
    const T_y& y, const T_loc& mu, const T_prec& kappa) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (operands its own file takes: straight to beta_proportion_lpdf<false>, whose entry runs them chunk by chunk)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_loc, T_prec>::value) {
    return beta_proportion_lpdf<false>(y, mu, kappa);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_prec> {
#endif

  return beta_proportion_lpdf<false>(y, mu, kappa);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(kappa)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta_proportion_lpdf>(y, mu, kappa)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta_proportion_lpdf, false>(
          [](const auto&... nico_a) { return beta_proportion_lpdf(nico_a...); }, y, mu, kappa);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(kappa)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return beta_proportion_lpdf(nico_a...); }(y, mu, kappa));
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
