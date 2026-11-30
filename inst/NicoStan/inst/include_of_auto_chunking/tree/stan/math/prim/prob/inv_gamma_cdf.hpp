#ifndef STAN_MATH_PRIM_PROB_INV_GAMMA_CDF_HPP
#define STAN_MATH_PRIM_PROB_INV_GAMMA_CDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/gamma_q.hpp>
#include <stan/math/prim/fun/grad_reg_inc_gamma.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/tgamma.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inv_gamma_cdf_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * The CDF of an inverse gamma density for y with the specified
 * shape and scale parameters. y, shape, and scale parameters must
 * be greater than 0.
 *
 * @tparam T_y type of scalar
 * @tparam T_shape type of shape
 * @tparam T_scale type of scale
 * @param y A scalar variable.
 * @param alpha Shape parameter.
 * @param beta Scale parameter.
 * @throw std::domain_error if alpha is not greater than 0.
 * @throw std::domain_error if beta is not greater than 0.
 * @throw std::domain_error if y is not greater than 0.
 */

template <typename T_y, typename T_shape, typename T_scale>
return_type_t<T_y, T_shape, T_scale> inv_gamma_cdf(const T_y& y,
                                                   const T_shape& alpha,
                                                   const T_scale& beta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/inv_gamma_cdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_shape, T_scale>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, alpha, beta)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)
        && ::nico::chunked_functions::rows_are_read_by_chunks(beta)) {
      return ::nico::chunked_functions::inv_gamma_cdf_by_chunks(y, alpha, beta);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("inv_gamma_cdf", static_cast<long>(max_size(y, alpha, beta)));
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_shape, T_scale> {
#endif

  using T_partials_return = partials_return_t<T_y, T_shape, T_scale>;
  using T_y_ref = ref_type_t<T_y>;
  using T_alpha_ref = ref_type_t<T_shape>;
  using T_beta_ref = ref_type_t<T_scale>;
  using std::exp;
  using std::pow;
  static constexpr const char* function = "inv_gamma_cdf";
  check_consistent_sizes(function, "Random variable", y, "Shape parameter",
                         alpha, "Scale Parameter", beta);

  T_y_ref y_ref = y;
  T_alpha_ref alpha_ref = alpha;
  T_beta_ref beta_ref = beta;

  check_positive_finite(function, "Shape parameter", alpha_ref);
  check_positive_finite(function, "Scale parameter", beta_ref);
  check_nonnegative(function, "Random variable", y_ref);

  if (size_zero(y, alpha, beta)) {
    return 1.0;
  }

  T_partials_return P(1.0);
  auto ops_partials = make_partials_propagator(y_ref, alpha_ref, beta_ref);

  scalar_seq_view<T_y_ref> y_vec(y_ref);
  scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
  scalar_seq_view<T_beta_ref> beta_vec(beta_ref);
  size_t N = max_size(y, alpha, beta);

  // Explicit return for extreme values
  // The gradients are technically ill-defined, but treated as zero
  for (size_t i = 0; i < stan::math::size(y); i++) {
    if (y_vec.val(i) == 0) {
      return ops_partials.build(0.0);
    }
  }

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool a_is_vec = is_vector<T_shape>::value;
    constexpr bool b_is_vec = is_vector<T_scale>::value;
    const T_partials_return y_s = !y_is_vec ? y_vec.val(0) : 0.0;
    if constexpr (!y_is_vec) {
      if (y_s == INFTY) {
        return ops_partials.build(1.0);
      }
    }
    const T_partials_return y_inv_s = !y_is_vec ? (1.0 / y_s) : 0.0;
    const T_partials_return alpha_s = !a_is_vec ? alpha_vec.val(0) : 0.0;
    const T_partials_return beta_s = !b_is_vec ? beta_vec.val(0) : 0.0;
    const T_partials_return gamma_s
        = (!is_constant_all<T_y, T_shape, T_scale>::value && !a_is_vec)
              ? tgamma(alpha_s)
              : 0.0;
    const T_partials_return inv_gamma_s
        = (!is_constant_all<T_y, T_scale>::value && !a_is_vec)
              ? (1.0 / gamma_s)
              : 0.0;
    const T_partials_return digamma_s
        = (!is_constant_all<T_shape>::value && !a_is_vec) ? digamma(alpha_s)
                                                          : 0.0;
    T_partials_return sum_dy(0.0);
    T_partials_return sum_da(0.0);
    T_partials_return sum_db(0.0);
    for (size_t n = 0; n < N; n++) {
      const T_partials_return y_dbl = y_is_vec ? y_vec.val(n) : y_s;
      if (y_dbl == INFTY) {
        continue;
      }
      const T_partials_return y_inv_dbl = y_is_vec ? (1.0 / y_dbl) : y_inv_s;
      const T_partials_return alpha_dbl = a_is_vec ? alpha_vec.val(n) : alpha_s;
      const T_partials_return beta_dbl = b_is_vec ? beta_vec.val(n) : beta_s;
      const T_partials_return by_inv = beta_dbl * y_inv_dbl;
      const T_partials_return Pn = gamma_q(alpha_dbl, by_inv);
      P *= Pn;
      if constexpr (!is_constant_all<T_y, T_shape, T_scale>::value) {
        const T_partials_return gamma_n
            = a_is_vec ? tgamma(alpha_dbl) : gamma_s;
        const T_partials_return inv_Pn = 1.0 / Pn;
        if constexpr (!is_constant_all<T_y, T_scale>::value) {
          const T_partials_return inv_gamma_n
              = a_is_vec ? (1.0 / gamma_n) : inv_gamma_s;
          const T_partials_return common = y_inv_dbl * exp(-by_inv)
                                           * pow(by_inv, alpha_dbl - 1)
                                           * inv_gamma_n * inv_Pn;
          if constexpr (!is_constant_all<T_y>::value) {
            const T_partials_return dy = by_inv * common;
            if constexpr (y_is_vec) partials<0>(ops_partials)[n] += dy;
            else sum_dy += dy;
          }
          if constexpr (!is_constant_all<T_scale>::value) {
            if constexpr (b_is_vec) partials<2>(ops_partials)[n] += -common;
            else sum_db += -common;
          }
        }
        if constexpr (!is_constant_all<T_shape>::value) {
          const T_partials_return digamma_n
              = a_is_vec ? digamma(alpha_dbl) : digamma_s;
          const T_partials_return da
              = grad_reg_inc_gamma(alpha_dbl, by_inv, gamma_n, digamma_n)
                * inv_Pn;
          if constexpr (a_is_vec) partials<1>(ops_partials)[n] += da;
          else sum_da += da;
        }
      }
    }
    if constexpr (!is_constant_all<T_y>::value) {
      if constexpr (y_is_vec) {
        for (size_t n = 0; n < stan::math::size(y); n++) {
          partials<0>(ops_partials)[n] *= P;
        }
      } else {
        partials<0>(ops_partials)[0] += sum_dy * P;
      }
    }
    if constexpr (!is_constant_all<T_shape>::value) {
      if constexpr (a_is_vec) {
        for (size_t n = 0; n < stan::math::size(alpha); n++) {
          partials<1>(ops_partials)[n] *= P;
        }
      } else {
        partials<1>(ops_partials)[0] += sum_da * P;
      }
    }
    if constexpr (!is_constant_all<T_scale>::value) {
      if constexpr (b_is_vec) {
        for (size_t n = 0; n < stan::math::size(beta); n++) {
          partials<2>(ops_partials)[n] *= P;
        }
      } else {
        partials<2>(ops_partials)[0] += sum_db * P;
      }
    }
    return ops_partials.build(P);
  }
#endif

  VectorBuilder<!is_constant_all<T_shape>::value, T_partials_return, T_shape>
      gamma_vec(math::size(alpha));
  VectorBuilder<!is_constant_all<T_shape>::value, T_partials_return, T_shape>
      digamma_vec(math::size(alpha));

  if (!is_constant_all<T_shape>::value) {
    for (size_t i = 0; i < stan::math::size(alpha); i++) {
      const T_partials_return alpha_dbl = alpha_vec.val(i);
      gamma_vec[i] = tgamma(alpha_dbl);
      digamma_vec[i] = digamma(alpha_dbl);
    }
  }

  for (size_t n = 0; n < N; n++) {
    // Explicit results for extreme values
    // The gradients are technically ill-defined, but treated as zero
    if (y_vec.val(n) == INFTY) {
      continue;
    }

    const T_partials_return y_dbl = y_vec.val(n);
    const T_partials_return y_inv_dbl = 1.0 / y_dbl;
    const T_partials_return alpha_dbl = alpha_vec.val(n);
    const T_partials_return beta_dbl = beta_vec.val(n);

    const T_partials_return Pn = gamma_q(alpha_dbl, beta_dbl * y_inv_dbl);

    P *= Pn;

    if (!is_constant_all<T_y>::value) {
      partials<0>(ops_partials)[n] += beta_dbl * y_inv_dbl * y_inv_dbl
                                      * exp(-beta_dbl * y_inv_dbl)
                                      * pow(beta_dbl * y_inv_dbl, alpha_dbl - 1)
                                      / tgamma(alpha_dbl) / Pn;
    }
    if (!is_constant_all<T_shape>::value) {
      partials<1>(ops_partials)[n]
          += grad_reg_inc_gamma(alpha_dbl, beta_dbl * y_inv_dbl, gamma_vec[n],
                                digamma_vec[n])
             / Pn;
    }
    if (!is_constant_all<T_scale>::value) {
      partials<2>(ops_partials)[n] += -y_inv_dbl * exp(-beta_dbl * y_inv_dbl)
                                      * pow(beta_dbl * y_inv_dbl, alpha_dbl - 1)
                                      / tgamma(alpha_dbl) / Pn;
    }
  }

  if (!is_constant_all<T_y>::value) {
    for (size_t n = 0; n < stan::math::size(y); ++n) {
      partials<0>(ops_partials)[n] *= P;
    }
  }
  if (!is_constant_all<T_shape>::value) {
    for (size_t n = 0; n < stan::math::size(alpha); ++n) {
      partials<1>(ops_partials)[n] *= P;
    }
  }
  if (!is_constant_all<T_scale>::value) {
    for (size_t n = 0; n < stan::math::size(beta); ++n) {
      partials<2>(ops_partials)[n] *= P;
    }
  }
  return ops_partials.build(P);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(alpha), decltype(beta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_gamma_cdf>(y, alpha, beta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_gamma_cdf, false>(
          [](const auto&... nico_a) { return inv_gamma_cdf(nico_a...); }, y, alpha, beta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(alpha), decltype(beta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return inv_gamma_cdf(nico_a...); }(y, alpha, beta));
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
