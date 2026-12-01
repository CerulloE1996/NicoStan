#ifndef STAN_MATH_PRIM_PROB_NEG_BINOMIAL_2_LOG_LPMF_HPP
#define STAN_MATH_PRIM_PROB_NEG_BINOMIAL_2_LOG_LPMF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/binomial_coefficient_log.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log1p_exp.hpp>
#include <stan/math/prim/fun/log_sum_exp.hpp>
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

// NegBinomial(n|eta, phi)  [phi > 0;  n >= 0]
template <bool propto, typename T_n, typename T_log_location,
          typename T_precision,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_n, T_log_location, T_precision>* = nullptr>
return_type_t<T_log_location, T_precision> neg_binomial_2_log_lpmf(
    const T_n& n, const T_log_location& eta, const T_precision& phi) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/neg_binomial_2_log_lpmf.hpp: rows more than min(50, chunk_size); the
  ////  counts read in place)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_log_location, T_precision>::value
                && ::nico::chunked_functions::is_plain_integers_read_in_place<T_n>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(n, eta, phi)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(eta)
        && ::nico::chunked_functions::rows_are_read_by_chunks(phi)) {
      return ::nico::chunked_functions::neg_binomial_2_log_lpmf_by_chunks<propto>(n, eta, phi);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_log_location, T_precision> {
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("neg_binomial_2_log_lpmf",
                                                                static_cast<long>(max_size(n, eta, phi)));
#endif

  using T_partials_return = partials_return_t<T_n, T_log_location, T_precision>;
  using std::exp;
  using std::log;
  using T_n_ref = ref_type_t<T_n>;
  using T_eta_ref = ref_type_t<T_log_location>;
  using T_phi_ref = ref_type_t<T_precision>;
  static constexpr const char* function = "neg_binomial_2_log_lpmf";
  check_consistent_sizes(function, "Failures variable", n,
                         "Log location parameter", eta, "Precision parameter",
                         phi);

  T_n_ref n_ref = n;
  T_eta_ref eta_ref = eta;
  T_phi_ref phi_ref = phi;

  check_nonnegative(function, "Failures variable", n_ref);
  check_finite(function, "Log location parameter", eta_ref);
  check_positive_finite(function, "Precision parameter", phi_ref);

  if (size_zero(n, eta, phi)) {
    return 0.0;
  }
  if (!include_summand<propto, T_log_location, T_precision>::value) {
    return 0.0;
  }

  T_partials_return logp(0.0);
  auto ops_partials = make_partials_propagator(eta_ref, phi_ref);

  scalar_seq_view<T_n> n_vec(n_ref);
  scalar_seq_view<T_eta_ref> eta_vec(eta_ref);
  scalar_seq_view<T_phi_ref> phi_vec(phi_ref);
  size_t size_eta = stan::math::size(eta);
  size_t size_phi = stan::math::size(phi);
  size_t size_eta_phi = max_size(eta, phi);
  size_t size_n_phi = max_size(n, phi);
  size_t size_all = max_size(n, eta, phi);

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (the block of before the one density design, left here unused: one loop over every row, its partials in a
  ////  partials_propagator on the arena, N of them each gradient; never defined, so never compiled)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    constexpr bool n_is_vec = is_vector<T_n>::value;
    constexpr bool eta_is_vec = is_vector<T_log_location>::value;
    constexpr bool phi_is_vec = is_vector<T_precision>::value;
    constexpr bool ep_scalar = !eta_is_vec && !phi_is_vec;
    constexpr bool np_scalar = !n_is_vec && !phi_is_vec;
    const auto n_s = !n_is_vec ? n_vec[0] : decltype(n_vec[0])(0);
    const T_partials_return N_d = static_cast<T_partials_return>(size_all);
    const T_partials_return eta_s = eta_vec.val(0);
    const T_partials_return phi_s = phi_vec.val(0);
    const T_partials_return inv_phi_s
        = !phi_is_vec ? (T_partials_return(1.0) / phi_s)
                      : T_partials_return(0.0);
    const T_partials_return log_phi_s
        = !phi_is_vec ? log(phi_s) : T_partials_return(0.0);
    const T_partials_return dig_phi_s
        = (!phi_is_vec && !is_constant_all<T_precision>::value)
              ? digamma(phi_s)
              : T_partials_return(0.0);
    const T_partials_return diff_s = eta_s - log_phi_s;
    const T_partials_return e_abs_s
        = ep_scalar ? exp(-fabs(diff_s)) : T_partials_return(0.0);
    const T_partials_return l1pe_s
        = ep_scalar ? ((diff_s > 0.0 ? diff_s : T_partials_return(0.0))
                       + log1p(e_abs_s))
                    : T_partials_return(0.0);
    const T_partials_return inv_1p_s
        = (ep_scalar && !is_constant_all<T_log_location, T_precision>::value)
              ? T_partials_return(1.0) / (T_partials_return(1.0) + e_abs_s)
              : T_partials_return(0.0);
    const T_partials_return ratio_s
        = (ep_scalar && !is_constant_all<T_log_location, T_precision>::value)
              ? ((diff_s > 0.0 ? T_partials_return(1.0) : e_abs_s) * inv_1p_s)
              : T_partials_return(0.0);
    const T_partials_return one_m_ratio_s
        = (ep_scalar && !is_constant_all<T_precision>::value)
              ? ((diff_s > 0.0 ? e_abs_s : T_partials_return(1.0)) * inv_1p_s)
              : T_partials_return(0.0);
    const T_partials_return bcl_s
        = (np_scalar && include_summand<propto, T_precision>::value)
              ? binomial_coefficient_log(n_s + phi_s - 1, n_s)
              : T_partials_return(0.0);
    const T_partials_return dig_np_s
        = (np_scalar && !is_constant_all<T_precision>::value)
              ? digamma(n_s + phi_s)
              : T_partials_return(0.0);
    if constexpr (np_scalar && include_summand<propto, T_precision>::value) {
      logp += bcl_s * N_d;
    }
    if constexpr (ep_scalar) {
      logp -= phi_s * l1pe_s * N_d;
    }
    T_partials_return sum_n(0.0);
    T_partials_return sum_deta(0.0);
    T_partials_return sum_dphi(0.0);
    for (size_t i = 0; i < size_all; i++) {
      const auto n_i = n_is_vec ? n_vec[i] : n_s;
      const T_partials_return eta_i = eta_is_vec ? eta_vec.val(i) : eta_s;
      const T_partials_return phi_i = phi_is_vec ? phi_vec.val(i) : phi_s;
      const T_partials_return log_phi_i = phi_is_vec ? log(phi_i) : log_phi_s;
      const T_partials_return n_plus_phi_i = n_i + phi_i;
      const T_partials_return diff_i = eta_i - log_phi_i;
      const T_partials_return e_abs_i
          = ep_scalar ? e_abs_s : exp(-fabs(diff_i));
      const T_partials_return l1pe_i
          = ep_scalar ? l1pe_s
                      : ((diff_i > 0.0 ? diff_i : T_partials_return(0.0))
                         + log1p(e_abs_i));
      if constexpr (include_summand<propto, T_precision>::value && !np_scalar) {
        logp += binomial_coefficient_log(n_plus_phi_i - 1, n_i);
      }
      if constexpr (ep_scalar) {
        sum_n += n_i;
      } else {
        if constexpr (include_summand<propto, T_log_location>::value) {
          logp += n_i * eta_i;
        }
        logp += -phi_i * l1pe_i - n_i * (log_phi_i + l1pe_i);
      }
      if constexpr (!is_constant_all<T_log_location, T_precision>::value) {
        const T_partials_return inv_1p_i
            = ep_scalar ? inv_1p_s
                        : (T_partials_return(1.0)
                           / (T_partials_return(1.0) + e_abs_i));
        const T_partials_return ratio_i
            = ep_scalar ? ratio_s
                        : ((diff_i > 0.0 ? T_partials_return(1.0) : e_abs_i)
                           * inv_1p_i);
        if constexpr (!is_constant_all<T_log_location>::value) {
          if constexpr (eta_is_vec) {
            partials<0>(ops_partials)[i] += n_i - n_plus_phi_i * ratio_i;
          } else if constexpr (!ep_scalar) {
            sum_deta += n_i - n_plus_phi_i * ratio_i;
          }
        }
        if constexpr (!is_constant_all<T_precision>::value) {
          const T_partials_return inv_phi_i
              = phi_is_vec ? (T_partials_return(1.0) / phi_i) : inv_phi_s;
          const T_partials_return one_m_ratio_i
              = ep_scalar ? one_m_ratio_s
                          : ((diff_i > 0.0 ? e_abs_i : T_partials_return(1.0))
                             * inv_1p_i);
          const T_partials_return dig_np_i
              = np_scalar ? dig_np_s : digamma(n_plus_phi_i);
          if constexpr (phi_is_vec) {
            partials<1>(ops_partials)[i]
                += ratio_i - n_i * one_m_ratio_i * inv_phi_i - l1pe_i
                   - (digamma(phi_i) - dig_np_i);
          } else if constexpr (ep_scalar) {
            sum_dphi += dig_np_i;
          } else {
            sum_dphi += ratio_i - n_i * one_m_ratio_i * inv_phi_s - l1pe_i
                        + dig_np_i;
          }
        }
      }
    }
    if constexpr (ep_scalar) {
      if constexpr (include_summand<propto, T_log_location>::value) {
        logp += sum_n * eta_s;
      }
      logp -= sum_n * (log_phi_s + l1pe_s);
      if constexpr (!is_constant_all<T_log_location>::value) {
        partials<0>(ops_partials)[0] += sum_n - (sum_n + N_d * phi_s) * ratio_s;
      }
      if constexpr (!is_constant_all<T_precision>::value) {
        partials<1>(ops_partials)[0]
            += N_d * (ratio_s - l1pe_s - dig_phi_s)
               - sum_n * one_m_ratio_s * inv_phi_s + sum_dphi;
      }
    } else {
      if constexpr (!is_constant_all<T_log_location>::value && !eta_is_vec) {
        partials<0>(ops_partials)[0] += sum_deta;
      }
      if constexpr (!is_constant_all<T_precision>::value && !phi_is_vec) {
        partials<1>(ops_partials)[0] += sum_dphi - N_d * dig_phi_s;
      }
    }
    return ops_partials.build(logp);
  }
#endif

  VectorBuilder<true, T_partials_return, T_log_location> eta_val(size_eta);
  for (size_t i = 0; i < size_eta; ++i) {
    eta_val[i] = eta_vec.val(i);
  }

  VectorBuilder<true, T_partials_return, T_precision> phi_val(size_phi);
  VectorBuilder<true, T_partials_return, T_precision> log_phi(size_phi);
  for (size_t i = 0; i < size_phi; ++i) {
    phi_val[i] = phi_vec.val(i);
    log_phi[i] = log(phi_val[i]);
  }

  VectorBuilder<!is_constant_all<T_log_location, T_precision>::value,
                T_partials_return, T_log_location>
      exp_eta(size_eta);
  if (!is_constant_all<T_log_location, T_precision>::value) {
    for (size_t i = 0; i < size_eta; ++i) {
      exp_eta[i] = exp(eta_val[i]);
    }
  }

  VectorBuilder<!is_constant_all<T_log_location, T_precision>::value,
                T_partials_return, T_log_location, T_precision>
      exp_eta_over_exp_eta_phi(size_eta_phi);
  if (!is_constant_all<T_log_location, T_precision>::value) {
    for (size_t i = 0; i < size_eta_phi; ++i) {
      exp_eta_over_exp_eta_phi[i] = inv(phi_val[i] / exp_eta[i] + 1);
    }
  }

  VectorBuilder<true, T_partials_return, T_log_location, T_precision>
      log1p_exp_eta_m_logphi(size_eta_phi);
  for (size_t i = 0; i < size_eta_phi; ++i) {
    log1p_exp_eta_m_logphi[i] = log1p_exp(eta_val[i] - log_phi[i]);
  }

  VectorBuilder<true, T_partials_return, T_n, T_precision> n_plus_phi(
      size_n_phi);
  for (size_t i = 0; i < size_n_phi; ++i) {
    n_plus_phi[i] = n_vec[i] + phi_val[i];
  }

  for (size_t i = 0; i < size_all; i++) {
    if (include_summand<propto, T_precision>::value) {
      logp += binomial_coefficient_log(n_plus_phi[i] - 1, n_vec[i]);
    }
    if (include_summand<propto, T_log_location>::value) {
      logp += n_vec[i] * eta_val[i];
    }
    logp += -phi_val[i] * log1p_exp_eta_m_logphi[i]
            - n_vec[i] * (log_phi[i] + log1p_exp_eta_m_logphi[i]);

    if (!is_constant_all<T_log_location>::value) {
      partials<0>(ops_partials)[i]
          += n_vec[i] - n_plus_phi[i] * exp_eta_over_exp_eta_phi[i];
    }
    if (!is_constant_all<T_precision>::value) {
      partials<1>(ops_partials)[i]
          += exp_eta_over_exp_eta_phi[i] - n_vec[i] / (exp_eta[i] + phi_val[i])
             - log1p_exp_eta_m_logphi[i]
             - (digamma(phi_val[i]) - digamma(n_plus_phi[i]));
    }
  }
  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(eta), decltype(phi)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_neg_binomial_2_log_lpmf>(n, eta, phi)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_neg_binomial_2_log_lpmf, propto>(
          [](const auto&... nico_a) { return neg_binomial_2_log_lpmf<propto>(nico_a...); }, n, eta, phi);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(eta), decltype(phi)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return neg_binomial_2_log_lpmf<propto>(nico_a...); }(n, eta, phi));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_n, typename T_log_location, typename T_precision>
inline return_type_t<T_log_location, T_precision> neg_binomial_2_log_lpmf(
    const T_n& n, const T_log_location& eta, const T_precision& phi) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the call without propto, Stan's propto false: chunk by chunk as above, before the engine's route)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_log_location, T_precision>::value
                && ::nico::chunked_functions::is_plain_integers_read_in_place<T_n>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(n, eta, phi)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(eta)
        && ::nico::chunked_functions::rows_are_read_by_chunks(phi)) {
      return ::nico::chunked_functions::neg_binomial_2_log_lpmf_by_chunks<false>(n, eta, phi);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_log_location, T_precision> {
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("neg_binomial_2_log_lpmf",
                                                                static_cast<long>(max_size(n, eta, phi)));
#endif

  return neg_binomial_2_log_lpmf<false>(n, eta, phi);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(eta), decltype(phi)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_neg_binomial_2_log_lpmf>(n, eta, phi)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_neg_binomial_2_log_lpmf, false>(
          [](const auto&... nico_a) { return neg_binomial_2_log_lpmf(nico_a...); }, n, eta, phi);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(eta), decltype(phi)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return neg_binomial_2_log_lpmf(nico_a...); }(n, eta, phi));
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
