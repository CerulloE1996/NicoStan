#ifndef STAN_MATH_PRIM_PROB_NEG_BINOMIAL_LCDF_HPP
#define STAN_MATH_PRIM_PROB_NEG_BINOMIAL_LCDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/beta.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/grad_reg_inc_beta.hpp>
#include <stan/math/prim/fun/inc_beta.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/log.hpp>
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
return_type_t<T_shape, T_inv_scale> neg_binomial_lcdf(
    const T_n& n, const T_shape& alpha, const T_inv_scale& beta_param) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/neg_binomial_lcdf.hpp: rows more than min(50, chunk_size); the
  ////  counts read in place)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_shape, T_inv_scale>::value
                && ::nico::chunked_functions::is_plain_integers_read_in_place<T_n>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(n, alpha, beta_param)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)
        && ::nico::chunked_functions::rows_are_read_by_chunks(beta_param)) {
      return ::nico::chunked_functions::neg_binomial_lcdf_by_chunks(n, alpha, beta_param);
    }
  }
  //// (cut SB6 (2), cdb946f3's 01:0x: the stop inside the body, as gumbel_lpdf's, so a call the every_call route
  ////  below takes is never stopped; it stood before the lambda)
  auto nico_body_of_the_call = [&]() -> return_type_t<T_shape, T_inv_scale> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("neg_binomial_lcdf",
                                                                static_cast<long>(max_size(n, alpha, beta_param)));
#endif

  using T_partials_return = partials_return_t<T_n, T_shape, T_inv_scale>;
  using std::exp;
  using std::log;
  using std::pow;
  using T_n_ref = ref_type_t<T_n>;
  using T_alpha_ref = ref_type_t<T_shape>;
  using T_beta_ref = ref_type_t<T_inv_scale>;
  static constexpr const char* function = "neg_binomial_lcdf";
  check_consistent_sizes(function, "Failures variable", n, "Shape parameter",
                         alpha, "Inverse scale parameter", beta_param);
  T_n_ref n_ref = n;
  T_alpha_ref alpha_ref = alpha;
  T_beta_ref beta_ref = beta_param;
  check_positive_finite(function, "Shape parameter", alpha_ref);
  check_positive_finite(function, "Inverse scale parameter", beta_ref);

  if (size_zero(n, alpha, beta_param)) {
    return 0;
  }

  T_partials_return P(0.0);
  auto ops_partials = make_partials_propagator(alpha_ref, beta_ref);

  scalar_seq_view<T_n_ref> n_vec(n_ref);
  scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
  scalar_seq_view<T_beta_ref> beta_vec(beta_ref);
  size_t size_n = stan::math::size(n);
  size_t size_alpha = stan::math::size(alpha);
  size_t size_n_alpha = max_size(n, alpha);
  size_t max_size_seq_view = max_size(n, alpha, beta_param);

  // Explicit return for extreme values
  // The gradients are technically ill-defined, but treated as zero
  for (size_t i = 0; i < size_n; i++) {
    if (n_vec.val(i) < 0) {
      return ops_partials.build(negative_infinity());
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
    const T_partials_return beta_func_s
        = (na_scalar && !is_constant_all<T_shape, T_inv_scale>::value)
              ? beta(n_vec.val(0) + 1, a_s)
              : 0.0;
    const T_partials_return inv_beta_func_s
        = (na_scalar && !is_constant_all<T_inv_scale>::value)
              ? inv(beta_func_s)
              : 0.0;
    const T_partials_return digammaN_s
        = (!is_constant_all<T_shape>::value && !n_is_vec)
              ? digamma(n_vec.val(0) + 1)
              : 0.0;
    const T_partials_return digammaAlpha_s
        = (!is_constant_all<T_shape>::value && !a_is_vec) ? digamma(a_s) : 0.0;
    const T_partials_return digammaSum_s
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
        return ops_partials.build(0.0);
      }
      const T_partials_return n_dbl = n_vec.val(i);
      const T_partials_return alpha_dbl = a_is_vec ? alpha_vec.val(i) : a_s;
      const T_partials_return beta_dbl = b_is_vec ? beta_vec.val(i) : b_s;
      const T_partials_return inv_beta_p1
          = b_is_vec ? inv(beta_dbl + 1) : inv_bp1_s;
      const T_partials_return p_dbl = b_is_vec ? (beta_dbl * inv_beta_p1) : p_s;
      const T_partials_return Pi = inc_beta(alpha_dbl, n_dbl + 1.0, p_dbl);
      P += log(Pi);
      if constexpr (!is_constant_all<T_shape, T_inv_scale>::value) {
        const T_partials_return beta_func
            = na_scalar ? beta_func_s : beta(n_dbl + 1, alpha_dbl);
        const T_partials_return inv_Pi = inv(Pi);
        if constexpr (!is_constant_all<T_shape>::value) {
          const T_partials_return digammaN_i
              = n_is_vec ? digamma(n_dbl + 1) : digammaN_s;
          const T_partials_return digammaAlpha_i
              = a_is_vec ? digamma(alpha_dbl) : digammaAlpha_s;
          const T_partials_return digammaSum_i
              = na_scalar ? digammaSum_s : digamma(n_dbl + alpha_dbl + 1);
          T_partials_return g1 = 0;
          T_partials_return g2 = 0;
          grad_reg_inc_beta(g1, g2, alpha_dbl, n_dbl + 1, p_dbl, digammaAlpha_i,
                            digammaN_i, digammaSum_i, beta_func);
          const T_partials_return da = g1 * inv_Pi;
          if constexpr (a_is_vec) partials<0>(ops_partials)[i] += da;
          else sum_da += da;
        }
        if constexpr (!is_constant_all<T_inv_scale>::value) {
          const T_partials_return d_dbl = b_is_vec ? square(inv_beta_p1) : d_s;
          const T_partials_return inv_bf
              = na_scalar ? inv_beta_func_s : inv(beta_func);
          const T_partials_return db = d_dbl * pow(1 - p_dbl, n_dbl)
                                       * pow(p_dbl, alpha_dbl - 1) * inv_Pi
                                       * inv_bf;
          if constexpr (b_is_vec) partials<1>(ops_partials)[i] += db;
          else sum_db += db;
        }
      }
    }
    if constexpr (!is_constant_all<T_shape>::value && !a_is_vec) {
      partials<0>(ops_partials)[0] += sum_da;
    }
    if constexpr (!is_constant_all<T_inv_scale>::value && !b_is_vec) {
      partials<1>(ops_partials)[0] += sum_db;
    }
    return ops_partials.build(P);
  }
#endif

  VectorBuilder<!is_constant_all<T_shape>::value, T_partials_return, T_n>
      digammaN_vec(size_n);
  VectorBuilder<!is_constant_all<T_shape>::value, T_partials_return, T_shape>
      digammaAlpha_vec(size_alpha);
  VectorBuilder<!is_constant_all<T_shape>::value, T_partials_return, T_n,
                T_shape>
      digammaSum_vec(size_n_alpha);

  if (!is_constant_all<T_shape>::value) {
    for (size_t i = 0; i < size_n; i++) {
      digammaN_vec[i] = digamma(n_vec.val(i) + 1);
    }
    for (size_t i = 0; i < size_alpha; i++) {
      digammaAlpha_vec[i] = digamma(alpha_vec.val(i));
    }
    for (size_t i = 0; i < size_n_alpha; i++) {
      const T_partials_return n_dbl = n_vec.val(i);
      const T_partials_return alpha_dbl = alpha_vec.val(i);
      digammaSum_vec[i] = digamma(n_dbl + alpha_dbl + 1);
    }
  }

  for (size_t i = 0; i < max_size_seq_view; i++) {
    // Explicit results for extreme values
    // The gradients are technically ill-defined, but treated as zero
    if (n_vec.val(i) == std::numeric_limits<int>::max()) {
      return ops_partials.build(0.0);
    }

    const T_partials_return n_dbl = n_vec.val(i);
    const T_partials_return alpha_dbl = alpha_vec.val(i);
    const T_partials_return beta_dbl = beta_vec.val(i);
    const T_partials_return inv_beta_p1 = inv(beta_dbl + 1);
    const T_partials_return p_dbl = beta_dbl * inv_beta_p1;
    const T_partials_return d_dbl = square(inv_beta_p1);
    const T_partials_return Pi = inc_beta(alpha_dbl, n_dbl + 1.0, p_dbl);
    const T_partials_return beta_func = beta(n_dbl + 1, alpha_dbl);

    P += log(Pi);

    if (!is_constant_all<T_shape>::value) {
      T_partials_return g1 = 0;
      T_partials_return g2 = 0;

      grad_reg_inc_beta(g1, g2, alpha_dbl, n_dbl + 1, p_dbl,
                        digammaAlpha_vec[i], digammaN_vec[i], digammaSum_vec[i],
                        beta_func);
      partials<0>(ops_partials)[i] += g1 / Pi;
    }
    if (!is_constant_all<T_inv_scale>::value) {
      partials<1>(ops_partials)[i] += d_dbl * pow(1 - p_dbl, n_dbl)
                                      * pow(p_dbl, alpha_dbl - 1)
                                      / (beta_func * Pi);
    }
  }

  return ops_partials.build(P);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(alpha), decltype(beta_param)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_neg_binomial_lcdf>(n, alpha, beta_param)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_neg_binomial_lcdf, false>(
          [](const auto&... nico_a) { return neg_binomial_lcdf(nico_a...); }, n, alpha, beta_param);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(alpha), decltype(beta_param)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return neg_binomial_lcdf(nico_a...); }(n, alpha, beta_param));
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
