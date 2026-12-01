#ifndef STAN_MATH_PRIM_PROB_LKJ_CORR_CHOLESKY_LPDF_HPP
#define STAN_MATH_PRIM_PROB_LKJ_CORR_CHOLESKY_LPDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/lkj_corr_cholesky_lpdf_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/digamma.hpp>
#endif
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/make_nu.hpp>
#include <stan/math/prim/fun/multiply.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#endif
#include <stan/math/prim/prob/lkj_corr_lpdf.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <cmath>
#endif

namespace stan {
namespace math {

// LKJ_Corr(L|eta) [ L Cholesky factor of correlation matrix
//                  eta > 0; eta == 1 <-> uniform]
template <bool propto, typename T_covar, typename T_shape>
return_type_t<T_covar, T_shape> lkj_corr_cholesky_lpdf(const T_covar& L,
                                                       const T_shape& eta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/lkj_corr_cholesky_lpdf.hpp: a K x K matrix of vars, of more than
  ////  min(50, chunk_size) elements, and a scalar eta of a number or a var)
  if constexpr (std::is_same<std::decay_t<T_covar>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                && is_stan_scalar<std::decay_t<T_shape>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(L.size()))
        && ::nico::chunked_functions::a_matrix_is_a_plain_buffer(L)) {
      return ::nico::chunked_functions::lkj_corr_cholesky_lpdf_by_chunks<propto>(L, eta);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements; the stop
  ////  sits before the lambda, so it fires before the every_call path too (agent 022, 25 Nov; it was inside the lambda))
  //// (cut SB5: only when stock's body makes something, include_summand of the call's operands; under propto an
  ////  all-data call returns 0 and is never stopped)
  if constexpr (include_summand<propto, T_covar, T_shape>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("lkj_corr_cholesky_lpdf", static_cast<long>(L.size()));
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_covar, T_shape> {
#endif

  using lp_ret = return_type_t<T_covar, T_shape>;
  static constexpr const char* function = "lkj_corr_cholesky_lpdf";
  check_positive(function, "Shape parameter", eta);

  const auto& L_ref = to_ref(L);
  check_cholesky_factor(function, "Random variable", L_ref);

  const unsigned int K = L.rows();
  if (K == 0) {
    return 0.0;
  }

//// (agent 097, 25 Nov: the block below wrote partials of its own (d_eta's digammas, w_k / l_kk) where stock has none;
////  by #2's A1 ruling of 21:44 it is commented out, never removed: Stan's own body below runs, its gradient Stan's
////  autodiff through its calls, and above min(50, chunk_size) the chunked route or the named stop takes the call)
#if 0  // NICOSTAN_AUTO_CHUNKING hand-partial block, commented out by agent 097
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    auto ops_partials = make_partials_propagator(L_ref, eta);
    constexpr bool need_L = !is_constant_all<T_covar>::value;
    constexpr bool need_eta = !is_constant_all<T_shape>::value;
    const double eta_val = value_of(eta);
    const int Km1 = static_cast<int>(K) - 1;

    double lp_val = 0.0;
    double d_eta = 0.0;

    if constexpr (include_summand<propto, T_shape>::value) {
      lp_val += do_lkj_constant(eta_val, K);
      if constexpr (need_eta) {
        if (eta_val != 1.0) {
          d_eta += static_cast<double>(Km1) * digamma(eta_val + 0.5 * Km1);
          for (int k = 1; k <= Km1; k++) {
            d_eta -= digamma(eta_val + 0.5 * (Km1 - k));
          }
        }
      }
    }

    if constexpr (include_summand<propto, T_covar, T_shape>::value) {
      const bool eta_const_one
          = (eta_val == 1.0) && is_constant_all<scalar_type<T_shape>>::value;
      const double two_eta_m2 = eta_const_one ? 0.0 : (2.0 * eta_val - 2.0);
      if constexpr (!is_constant_all<T_covar>::value) {
        edge<0>(ops_partials).partials_.setZero();
      }
      const auto& L_val = value_of(L_ref);
      double sum_log_diag = 0.0;
      for (int k = 0; k < Km1; k++) {
        const Eigen::Index idx = static_cast<Eigen::Index>(k + 1);
        const double l_kk = L_val.coeff(idx, idx);
        const double log_l = std::log(l_kk);
        const double w_k = static_cast<double>(Km1 - k - 1) + two_eta_m2;
        lp_val += w_k * log_l;
        sum_log_diag += log_l;
        if constexpr (!is_constant_all<T_covar>::value) {
          edge<0>(ops_partials).partials_.coeffRef(idx, idx) = w_k / l_kk;
        }
      }
      if constexpr (need_eta) {
        if (!eta_const_one) {
          d_eta += 2.0 * sum_log_diag;
        }
      }
    }

    if constexpr (need_eta) {
      edge<1>(ops_partials).partials_[0] = d_eta;
    }
    return ops_partials.build(lp_val);
  }
#endif

  lp_ret lp(0.0);

  if (include_summand<propto, T_shape>::value) {
    lp += do_lkj_constant(eta, K);
  }
  if (include_summand<propto, T_covar, T_shape>::value) {
    const int Km1 = K - 1;
    Eigen::Matrix<value_type_t<T_covar>, -1, 1> log_diagonals
        = log(L_ref.diagonal().tail(Km1).array());
    Eigen::Matrix<lp_ret, -1, 1> values(Km1);
    for (int k = 0; k < Km1; k++) {
      values(k) = (Km1 - k - 1) * log_diagonals(k);
    }
    if (eta == 1.0 && is_constant_all<scalar_type<T_shape>>::value) {
      lp += sum(values);
      return (lp);
    }
    values += multiply(2.0 * eta - 2.0, log_diagonals);
    lp += sum(values);
  }

  return lp;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(L), decltype(eta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lkj_corr_cholesky_lpdf>(L, eta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lkj_corr_cholesky_lpdf, propto>(
          [](const auto&... nico_a) { return lkj_corr_cholesky_lpdf<propto>(nico_a...); }, L, eta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(L), decltype(eta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return lkj_corr_cholesky_lpdf<propto>(nico_a...); }(L, eta));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_covar, typename T_shape>
inline return_type_t<T_covar, T_shape> lkj_corr_cholesky_lpdf(
    const T_covar& L, const T_shape& eta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<T_covar, T_shape> {
#endif

  return lkj_corr_cholesky_lpdf<false>(L, eta);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(L), decltype(eta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lkj_corr_cholesky_lpdf>(L, eta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lkj_corr_cholesky_lpdf, false>(
          [](const auto&... nico_a) { return lkj_corr_cholesky_lpdf(nico_a...); }, L, eta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(L), decltype(eta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return lkj_corr_cholesky_lpdf(nico_a...); }(L, eta));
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
