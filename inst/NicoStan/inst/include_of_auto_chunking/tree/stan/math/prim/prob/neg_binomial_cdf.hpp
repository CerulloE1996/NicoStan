#ifndef STAN_MATH_PRIM_PROB_NEG_BINOMIAL_CDF_HPP
#define STAN_MATH_PRIM_PROB_NEG_BINOMIAL_CDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/inc_beta.hpp>
#include <stan/math/prim/fun/inc_beta_dda.hpp>
#include <stan/math/prim/fun/inc_beta_ddz.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>
#include <limits>

#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_1_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

template <typename T_n, typename T_shape, typename T_inv_scale>
return_type_t<T_shape, T_inv_scale> neg_binomial_cdf(const T_n& n,
                                                     const T_shape& alpha,
                                                     const T_inv_scale& beta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/neg_binomial_cdf.hpp: rows more than min(50, chunk_size); the counts
  ////  read in place)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_shape, T_inv_scale>::value
                && ::nico::chunked_functions::is_plain_integers_read_in_place<T_n>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(n, alpha, beta)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)
        && ::nico::chunked_functions::rows_are_read_by_chunks(beta)) {
      return ::nico::chunked_functions::neg_binomial_cdf_by_chunks(n, alpha, beta);
    }
  }
  //// (cut SB6 (2), cdb946f3's 01:0x: the stop inside the body, as gumbel_lpdf's, so a call the every_call route
  ////  below takes is never stopped; it stood before the lambda)
  auto nico_body_of_the_call = [&]() -> return_type_t<T_shape, T_inv_scale> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("neg_binomial_cdf",
                                                                static_cast<long>(max_size(n, alpha, beta)));
#endif

  using T_partials_return = partials_return_t<T_n, T_shape, T_inv_scale>;
  using T_n_ref = ref_type_t<T_n>;
  using T_alpha_ref = ref_type_t<T_shape>;
  using T_beta_ref = ref_type_t<T_inv_scale>;
  static constexpr const char* function = "neg_binomial_cdf";
  check_consistent_sizes(function, "Failures variable", n, "Shape parameter",
                         alpha, "Inverse scale parameter", beta);
  T_n_ref n_ref = n;
  T_alpha_ref alpha_ref = alpha;
  T_beta_ref beta_ref = beta;
  check_positive_finite(function, "Shape parameter", alpha_ref);
  check_positive_finite(function, "Inverse scale parameter", beta_ref);

  if (size_zero(n, alpha, beta)) {
    return 1.0;
  }

  T_partials_return P(1.0);
  auto ops_partials = make_partials_propagator(alpha_ref, beta_ref);

  scalar_seq_view<T_n_ref> n_vec(n_ref);
  scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
  scalar_seq_view<T_beta_ref> beta_vec(beta_ref);
  size_t size_alpha = stan::math::size(alpha);
  size_t size_n_alpha = max_size(n, alpha);
  size_t max_size_seq_view = max_size(n, alpha, beta);

  // Explicit return for extreme values
  // The gradients are technically ill-defined, but treated as zero
  for (size_t i = 0; i < stan::math::size(n); i++) {
    if (n_vec.val(i) < 0) {
      return ops_partials.build(0.0);
    }
  }

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (the block of before the one density design, left here unused: one loop over every row, its partials in a
  ////  partials_propagator on the arena, N of them each gradient; never defined, so never compiled)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    constexpr bool n_is_vec = is_vector<T_n>::value;
    constexpr bool a_is_vec = is_vector<T_shape>::value;
    constexpr bool b_is_vec = is_vector<T_inv_scale>::value;
    constexpr bool na_scalar = !n_is_vec && !a_is_vec;
    const T_partials_return a_s = !a_is_vec ? alpha_vec.val(0) : 0.0;
    const T_partials_return b_s = !b_is_vec ? beta_vec.val(0) : 0.0;
    const T_partials_return inv_bp1_s = !b_is_vec ? inv(b_s + 1.0) : 0.0;
    const T_partials_return p_s = !b_is_vec ? (b_s * inv_bp1_s) : 0.0;
    const T_partials_return d_s = !b_is_vec ? square(inv_bp1_s) : 0.0;
    const T_partials_return digamma_alpha_s
        = (!is_constant_all<T_shape>::value && !a_is_vec) ? digamma(a_s) : 0.0;
    const T_partials_return digamma_sum_s
        = (!is_constant_all<T_shape>::value && na_scalar)
              ? digamma(n_vec.val(0) + a_s + 1)
              : 0.0;
    T_partials_return sum_da(0.0), sum_db(0.0);
    for (size_t i = 0; i < max_size_seq_view; i++) {
      if (n_vec.val(i) == std::numeric_limits<int>::max()) {
        if constexpr (!is_constant_all<T_shape>::value && !a_is_vec) {
          partials<0>(ops_partials)[0] += sum_da;
        }
        if constexpr (!is_constant_all<T_inv_scale>::value && !b_is_vec) {
          partials<1>(ops_partials)[0] += sum_db;
        }
        return ops_partials.build(1.0);
      }
      const T_partials_return n_dbl = n_vec.val(i);
      const T_partials_return alpha_dbl = a_is_vec ? alpha_vec.val(i) : a_s;
      const T_partials_return beta_dbl = b_is_vec ? beta_vec.val(i) : b_s;
      const T_partials_return inv_beta_p1
          = b_is_vec ? inv(beta_dbl + 1) : inv_bp1_s;
      const T_partials_return p_dbl = b_is_vec ? (beta_dbl * inv_beta_p1) : p_s;
      const T_partials_return d_dbl = b_is_vec ? square(inv_beta_p1) : d_s;
      const T_partials_return P_i = inc_beta(alpha_dbl, n_dbl + 1.0, p_dbl);
      P *= P_i;
      if constexpr (!is_constant_all<T_shape, T_inv_scale>::value) {
        const T_partials_return inv_Pi = inv(P_i);
        if constexpr (!is_constant_all<T_shape>::value) {
          const T_partials_return digamma_alpha_i
              = a_is_vec ? digamma(alpha_dbl) : digamma_alpha_s;
          const T_partials_return digamma_sum_i
              = !na_scalar ? digamma(n_dbl + alpha_dbl + 1) : digamma_sum_s;
          const T_partials_return da
              = inc_beta_dda(alpha_dbl, n_dbl + 1, p_dbl, digamma_alpha_i,
                             digamma_sum_i)
                * inv_Pi;
          if constexpr (a_is_vec) partials<0>(ops_partials)[i] += da;
          else sum_da += da;
        }
        if constexpr (!is_constant_all<T_inv_scale>::value) {
          const T_partials_return db
              = inc_beta_ddz(alpha_dbl, n_dbl + 1.0, p_dbl) * d_dbl * inv_Pi;
          if constexpr (b_is_vec) partials<1>(ops_partials)[i] += db;
          else sum_db += db;
        }
      }
    }
    if constexpr (!is_constant_all<T_shape>::value) {
      if constexpr (a_is_vec) {
        for (size_t i = 0; i < size_alpha; i++) partials<0>(ops_partials)[i] *= P;
      } else {
        partials<0>(ops_partials)[0] += sum_da * P;
      }
    }
    if constexpr (!is_constant_all<T_inv_scale>::value) {
      if constexpr (b_is_vec) {
        for (size_t i = 0; i < stan::math::size(beta); i++) partials<1>(ops_partials)[i] *= P;
      } else {
        partials<1>(ops_partials)[0] += sum_db * P;
      }
    }
    return ops_partials.build(P);
  }
#endif

  VectorBuilder<!is_constant_all<T_shape>::value, T_partials_return, T_shape>
      digamma_alpha_vec(size_alpha);
  VectorBuilder<!is_constant_all<T_shape>::value, T_partials_return, T_n,
                T_shape>
      digamma_sum_vec(size_n_alpha);

  if (!is_constant_all<T_shape>::value) {
    for (size_t i = 0; i < size_alpha; i++) {
      digamma_alpha_vec[i] = digamma(alpha_vec.val(i));
    }
    for (size_t i = 0; i < size_n_alpha; i++) {
      const T_partials_return n_dbl = n_vec.val(i);
      const T_partials_return alpha_dbl = alpha_vec.val(i);
      digamma_sum_vec[i] = digamma(n_dbl + alpha_dbl + 1);
    }
  }

  for (size_t i = 0; i < max_size_seq_view; i++) {
    // Explicit results for extreme values
    // The gradients are technically ill-defined, but treated as zero
    if (n_vec.val(i) == std::numeric_limits<int>::max()) {
      return ops_partials.build(1.0);
    }

    const T_partials_return n_dbl = n_vec.val(i);
    const T_partials_return alpha_dbl = alpha_vec.val(i);
    const T_partials_return beta_dbl = beta_vec.val(i);
    const T_partials_return inv_beta_p1 = inv(beta_dbl + 1);
    const T_partials_return p_dbl = beta_dbl * inv_beta_p1;
    const T_partials_return d_dbl = square(inv_beta_p1);

    const T_partials_return P_i = inc_beta(alpha_dbl, n_dbl + 1.0, p_dbl);

    P *= P_i;

    if (!is_constant_all<T_shape>::value) {
      partials<0>(ops_partials)[i]
          += inc_beta_dda(alpha_dbl, n_dbl + 1, p_dbl, digamma_alpha_vec[i],
                          digamma_sum_vec[i])
             / P_i;
    }

    if (!is_constant_all<T_inv_scale>::value) {
      partials<1>(ops_partials)[i]
          += inc_beta_ddz(alpha_dbl, n_dbl + 1.0, p_dbl) * d_dbl / P_i;
    }
  }

  if (!is_constant_all<T_shape>::value) {
    for (size_t i = 0; i < size_alpha; ++i) {
      partials<0>(ops_partials)[i] *= P;
    }
  }

  if (!is_constant_all<T_inv_scale>::value) {
    for (size_t i = 0; i < stan::math::size(beta); ++i) {
      partials<1>(ops_partials)[i] *= P;
    }
  }

  return ops_partials.build(P);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(alpha), decltype(beta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_neg_binomial_cdf>(n, alpha, beta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_neg_binomial_cdf, false>(
          [](const auto&... nico_a) { return neg_binomial_cdf(nico_a...); }, n, alpha, beta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(alpha), decltype(beta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return neg_binomial_cdf(nico_a...); }(n, alpha, beta));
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
