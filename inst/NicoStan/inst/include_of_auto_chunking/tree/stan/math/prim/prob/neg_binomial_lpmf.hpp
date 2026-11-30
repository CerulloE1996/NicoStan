#ifndef STAN_MATH_PRIM_PROB_NEG_BINOMIAL_LPMF_HPP
#define STAN_MATH_PRIM_PROB_NEG_BINOMIAL_LPMF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/binomial_coefficient_log.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/multiply_log.hpp>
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

namespace internal {
// Exposing to let me use in tests
// The current tests fail for 1e8 and pass for 1e9, so setting to 1e10
constexpr double neg_binomial_alpha_cutoff = 1e10;
}  // namespace internal

// NegBinomial(n|alpha, beta)  [alpha > 0;  beta > 0;  n >= 0]
template <bool propto, typename T_n, typename T_shape, typename T_inv_scale,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_n, T_shape, T_inv_scale>* = nullptr>
return_type_t<T_shape, T_inv_scale> neg_binomial_lpmf(const T_n& n,
                                                      const T_shape& alpha,
                                                      const T_inv_scale& beta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/neg_binomial_lpmf.hpp: rows more than min(50, chunk_size); the
  ////  counts read in place)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_shape, T_inv_scale>::value
                && ::nico::chunked_functions::is_plain_integers_read_in_place<T_n>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(n, alpha, beta)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)
        && ::nico::chunked_functions::rows_are_read_by_chunks(beta)) {
      return ::nico::chunked_functions::neg_binomial_lpmf_by_chunks<propto>(n, alpha, beta);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_shape, T_inv_scale> {
  //// (cut SB6 (3): Stan's own whole body never runs above min(50, chunk_size) elements, by any path into it, under
  ////  stock's own include_summand test, so a propto all-data call returns 0)
  if constexpr (include_summand<propto, T_shape, T_inv_scale>::value) {
    namespace ncf = ::nico::chunked_functions;
    ncf::stop_if_stans_whole_body_would_run("neg_binomial_lpmf", std::max(std::max(ncf::elements_of_an_operand(n),
                                                                                    ncf::elements_of_an_operand(alpha)),
                                                                           ncf::elements_of_an_operand(beta)));
  }
#endif

  using T_partials_return = partials_return_t<T_n, T_shape, T_inv_scale>;
  using std::log;
  using T_n_ref = ref_type_t<T_n>;
  using T_alpha_ref = ref_type_t<T_shape>;
  using T_beta_ref = ref_type_t<T_inv_scale>;
  static constexpr const char* function = "neg_binomial_lpmf";
  check_consistent_sizes(function, "Failures variable", n, "Shape parameter",
                         alpha, "Inverse scale parameter", beta);
  T_n_ref n_ref = n;
  T_alpha_ref alpha_ref = alpha;
  T_beta_ref beta_ref = beta;
  check_nonnegative(function, "Failures variable", n_ref);
  check_positive_finite(function, "Shape parameter", alpha_ref);
  check_positive_finite(function, "Inverse scale parameter", beta_ref);

  if (size_zero(n, alpha, beta)) {
    return 0.0;
  }
  if (!include_summand<propto, T_shape, T_inv_scale>::value) {
    return 0.0;
  }

  T_partials_return logp(0.0);
  auto ops_partials = make_partials_propagator(alpha_ref, beta_ref);

  scalar_seq_view<T_n_ref> n_vec(n_ref);
  scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
  scalar_seq_view<T_beta_ref> beta_vec(beta_ref);
  size_t size_alpha = stan::math::size(alpha);
  size_t size_beta = stan::math::size(beta);
  size_t size_alpha_beta = max_size(alpha, beta);
  size_t max_size_seq_view = max_size(n, alpha, beta);

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (the block of before the one density design, left here unused: one loop over every row, its partials in a
  ////  partials_propagator on the arena, N of them each gradient; never defined, so never compiled)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    constexpr bool a_is_vec = is_vector<T_shape>::value;
    constexpr bool b_is_vec = is_vector<T_inv_scale>::value;
    constexpr bool ab_scalar = !a_is_vec && !b_is_vec;
    const T_partials_return N_d = static_cast<T_partials_return>(max_size_seq_view);
    const T_partials_return a_s = alpha_vec.val(0);
    const T_partials_return b_s = beta_vec.val(0);
    const T_partials_return dig_a_s
        = (!a_is_vec && !is_constant_all<T_shape>::value)
              ? digamma(a_s)
              : T_partials_return(0.0);
    const T_partials_return l1p_inv_b_s
        = !b_is_vec ? log1p(inv(b_s)) : T_partials_return(0.0);
    const T_partials_return l1p_b_s
        = !b_is_vec ? log1p(b_s) : T_partials_return(0.0);
    constexpr bool n_is_vec = is_vector<T_n>::value;
    const auto n_s = !n_is_vec ? n_vec[0] : decltype(n_vec[0])(0);
    const T_partials_return inv_b_1pb_s
        = (!b_is_vec && !is_constant_all<T_inv_scale>::value)
              ? inv(b_s * (1.0 + b_s))
              : T_partials_return(0.0);
    const T_partials_return inv_b_s = (1.0 + b_s) * inv_b_1pb_s;
    const T_partials_return inv_1p_b_s = b_s * inv_b_1pb_s;
    const T_partials_return lam_s
        = (ab_scalar && !is_constant_all<T_inv_scale>::value)
              ? (a_s * inv_b_1pb_s)
              : T_partials_return(0.0);
    if constexpr (ab_scalar) {
      logp -= a_s * l1p_inv_b_s * N_d;
    }
    T_partials_return sum_n(0.0);
    T_partials_return sum_a(0.0);
    T_partials_return sum_da(0.0);
    for (size_t i = 0; i < max_size_seq_view; i++) {
      const auto n_i = n_is_vec ? n_vec[i] : n_s;
      const T_partials_return a_i = a_is_vec ? alpha_vec.val(i) : a_s;
      const T_partials_return b_i = b_is_vec ? beta_vec.val(i) : b_s;
      T_partials_return inv_b_1pb_i(0.0);
      T_partials_return inv_b_i(0.0);
      if constexpr (b_is_vec) {
        if constexpr (!is_constant_all<T_inv_scale>::value) {
          inv_b_1pb_i = inv(b_i * (1.0 + b_i));
          inv_b_i = (1.0 + b_i) * inv_b_1pb_i;
        } else {
          inv_b_i = inv(b_i);
        }
      }
      const T_partials_return l1p_inv_b_i
          = b_is_vec ? log1p(inv_b_i) : l1p_inv_b_s;
      const T_partials_return l1p_b_i = b_is_vec ? log1p(b_i) : l1p_b_s;
      if constexpr (include_summand<propto, T_shape>::value) {
        if (n_i != 0) {
          logp += binomial_coefficient_log(n_i + a_i - 1.0, a_i - 1.0);
        }
      }
      if constexpr (b_is_vec) {
        logp -= a_i * l1p_inv_b_i + n_i * l1p_b_i;
      } else {
        sum_n += n_i;
        if constexpr (a_is_vec) {
          sum_a += a_i;
        }
      }
      if constexpr (!is_constant_all<T_shape>::value) {
        if constexpr (a_is_vec) {
          partials<0>(ops_partials)[i]
              += digamma(a_i + n_i) - digamma(a_i) - l1p_inv_b_i;
        } else {
          sum_da += digamma(a_i + n_i) - (b_is_vec ? l1p_inv_b_i : T_partials_return(0.0));
        }
      }
      if constexpr (!is_constant_all<T_inv_scale>::value && b_is_vec) {
        partials<1>(ops_partials)[i] += (a_i - n_i * b_i) * inv_b_1pb_i;
      }
    }
    if constexpr (!b_is_vec) {
      logp -= sum_n * l1p_b_s;
      if constexpr (a_is_vec) {
        logp -= sum_a * l1p_inv_b_s;
      }
      if constexpr (!is_constant_all<T_inv_scale>::value) {
        if constexpr (ab_scalar) {
          partials<1>(ops_partials)[0] += N_d * lam_s - sum_n * inv_1p_b_s;
        } else {
          partials<1>(ops_partials)[0]
              += sum_a * (inv_b_s - inv_1p_b_s) - sum_n * inv_1p_b_s;
        }
      }
    }
    if constexpr (!is_constant_all<T_shape>::value && !a_is_vec) {
      if constexpr (b_is_vec) {
        partials<0>(ops_partials)[0] += sum_da - N_d * dig_a_s;
      } else {
        partials<0>(ops_partials)[0] += sum_da - N_d * (dig_a_s + l1p_inv_b_s);
      }
    }
    return ops_partials.build(logp);
  }
#endif

  VectorBuilder<!is_constant_all<T_shape>::value, T_partials_return, T_shape>
      digamma_alpha(size_alpha);
  if (!is_constant_all<T_shape>::value) {
    for (size_t i = 0; i < size_alpha; ++i) {
      digamma_alpha[i] = digamma(alpha_vec.val(i));
    }
  }

  VectorBuilder<true, T_partials_return, T_inv_scale> log1p_inv_beta(size_beta);
  VectorBuilder<true, T_partials_return, T_inv_scale> log1p_beta(size_beta);
  for (size_t i = 0; i < size_beta; ++i) {
    const T_partials_return beta_dbl = beta_vec.val(i);
    log1p_inv_beta[i] = log1p(inv(beta_dbl));
    log1p_beta[i] = log1p(beta_dbl);
  }

  VectorBuilder<!is_constant_all<T_inv_scale>::value, T_partials_return,
                T_shape, T_inv_scale>
      lambda_m_alpha_over_1p_beta(size_alpha_beta);
  if (!is_constant_all<T_inv_scale>::value) {
    for (size_t i = 0; i < size_alpha_beta; ++i) {
      const T_partials_return alpha_dbl = alpha_vec.val(i);
      const T_partials_return beta_dbl = beta_vec.val(i);
      lambda_m_alpha_over_1p_beta[i]
          = alpha_dbl / beta_dbl - alpha_dbl / (1 + beta_dbl);
    }
  }

  for (size_t i = 0; i < max_size_seq_view; i++) {
    const T_partials_return alpha_dbl = alpha_vec.val(i);
    const T_partials_return beta_dbl = beta_vec.val(i);

    if (include_summand<propto, T_shape>::value) {
      if (n_vec[i] != 0) {
        logp += binomial_coefficient_log(n_vec[i] + alpha_dbl - 1.0,
                                         alpha_dbl - 1.0);
      }
    }
    logp -= alpha_dbl * log1p_inv_beta[i] + n_vec[i] * log1p_beta[i];

    if (!is_constant_all<T_shape>::value) {
      partials<0>(ops_partials)[i] += digamma(alpha_dbl + n_vec[i])
                                      - digamma_alpha[i] - log1p_inv_beta[i];
    }
    if (!is_constant_all<T_inv_scale>::value) {
      partials<1>(ops_partials)[i]
          += lambda_m_alpha_over_1p_beta[i] - n_vec[i] / (beta_dbl + 1.0);
    }
  }

  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(alpha), decltype(beta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_neg_binomial_lpmf>(n, alpha, beta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_neg_binomial_lpmf, propto>(
          [](const auto&... nico_a) { return neg_binomial_lpmf<propto>(nico_a...); }, n, alpha, beta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(alpha), decltype(beta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return neg_binomial_lpmf<propto>(nico_a...); }(n, alpha, beta));
    } else {
      //// (cut SB6 (3): the stop that stood here is now the lambda's first statement)
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_n, typename T_shape, typename T_inv_scale>
inline return_type_t<T_shape, T_inv_scale> neg_binomial_lpmf(
    const T_n& n, const T_shape& alpha, const T_inv_scale& beta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the call without propto, Stan's propto false: chunk by chunk as above, before the engine's route)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_shape, T_inv_scale>::value
                && ::nico::chunked_functions::is_plain_integers_read_in_place<T_n>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(n, alpha, beta)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)
        && ::nico::chunked_functions::rows_are_read_by_chunks(beta)) {
      return ::nico::chunked_functions::neg_binomial_lpmf_by_chunks<false>(n, alpha, beta);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_shape, T_inv_scale> {
#endif

  return neg_binomial_lpmf<false>(n, alpha, beta);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(alpha), decltype(beta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_neg_binomial_lpmf>(n, alpha, beta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_neg_binomial_lpmf, false>(
          [](const auto&... nico_a) { return neg_binomial_lpmf(nico_a...); }, n, alpha, beta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(alpha), decltype(beta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return neg_binomial_lpmf(nico_a...); }(n, alpha, beta));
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
