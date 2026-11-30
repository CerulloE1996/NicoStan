#ifndef STAN_MATH_PRIM_PROB_BETA_CDF_HPP
#define STAN_MATH_PRIM_PROB_BETA_CDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/inc_beta.hpp>
#include <stan/math/prim/fun/inc_beta_dda.hpp>
#include <stan/math/prim/fun/inc_beta_ddb.hpp>
#include <stan/math/prim/fun/inc_beta_ddz.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/beta_cdf_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Calculates the beta cumulative distribution function for the given
 * variate and scale variables.
 *
 * @param y A scalar variate.
 * @param alpha Prior sample size.
 * @param beta Prior sample size.
 * @return The beta cdf evaluated at the specified arguments.
 * @tparam T_y Type of y.
 * @tparam T_scale_succ Type of alpha.
 * @tparam T_scale_fail Type of beta.
 */
template <typename T_y, typename T_scale_succ, typename T_scale_fail>
return_type_t<T_y, T_scale_succ, T_scale_fail> beta_cdf(
    const T_y& y, const T_scale_succ& alpha, const T_scale_fail& beta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/beta_cdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_scale_succ, T_scale_fail>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, alpha, beta)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)
        && ::nico::chunked_functions::rows_are_read_by_chunks(beta)) {
      return ::nico::chunked_functions::beta_cdf_by_chunks(y, alpha, beta);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_scale_succ, T_scale_fail> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("beta_cdf", static_cast<long>(max_size(y, alpha, beta)));
#endif

  using T_partials_return = partials_return_t<T_y, T_scale_succ, T_scale_fail>;
  using T_y_ref = ref_type_t<T_y>;
  using T_alpha_ref = ref_type_t<T_scale_succ>;
  using T_beta_ref = ref_type_t<T_scale_fail>;
  static constexpr const char* function = "beta_cdf";
  check_consistent_sizes(function, "Random variable", y,
                         "First shape parameter", alpha,
                         "Second shape parameter", beta);
  if (size_zero(y, alpha, beta)) {
    return 1.0;
  }

  T_y_ref y_ref = y;
  T_alpha_ref alpha_ref = alpha;
  T_beta_ref beta_ref = beta;

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    check_positive_finite(function, "First shape parameter", alpha_ref);
    check_positive_finite(function, "Second shape parameter", beta_ref);
    check_bounded(function, "Random variable", y_ref, 0, 1);
    T_partials_return P(1.0);
    auto ops_partials = make_partials_propagator(y_ref, alpha_ref, beta_ref);
    scalar_seq_view<T_y_ref> y_vec(y_ref);
    scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
    scalar_seq_view<T_beta_ref> beta_vec(beta_ref);
    const size_t N = max_size(y, alpha, beta);
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool a_is_vec = is_vector<T_scale_succ>::value;
    constexpr bool b_is_vec = is_vector<T_scale_fail>::value;
    const T_partials_return y_s = !y_is_vec ? y_vec.val(0) : 0.0;
    if constexpr (!y_is_vec) {
      if (y_s <= 0) {
        return ops_partials.build(0.0);
      }
      if (y_s >= 1.0) {
        return ops_partials.build(1.0);
      }
    } else {
      for (size_t i = 0; i < stan::math::size(y); i++) {
        if (y_vec.val(i) <= 0) {
          return ops_partials.build(0.0);
        }
      }
    }
    const T_partials_return alpha_s = !a_is_vec ? alpha_vec.val(0) : 0.0;
    const T_partials_return beta_s = !b_is_vec ? beta_vec.val(0) : 0.0;
    const T_partials_return digamma_alpha_s
        = (!is_constant_all<T_scale_succ>::value && !a_is_vec)
              ? digamma(alpha_s)
              : 0.0;
    const T_partials_return digamma_beta_s
        = (!is_constant_all<T_scale_fail>::value && !b_is_vec)
              ? digamma(beta_s)
              : 0.0;
    const T_partials_return digamma_sum_s
        = (!is_constant_all<T_scale_succ, T_scale_fail>::value && !a_is_vec
           && !b_is_vec)
              ? digamma(alpha_s + beta_s)
              : 0.0;
    T_partials_return sum_dy(0.0), sum_da(0.0), sum_db(0.0);
    for (size_t n = 0; n < N; n++) {
      const T_partials_return y_dbl = y_is_vec ? y_vec.val(n) : y_s;
      if constexpr (y_is_vec) {
        if (y_dbl >= 1.0) {
          continue;
        }
      }
      const T_partials_return alpha_dbl = a_is_vec ? alpha_vec.val(n) : alpha_s;
      const T_partials_return beta_dbl = b_is_vec ? beta_vec.val(n) : beta_s;
      const T_partials_return Pn = inc_beta(alpha_dbl, beta_dbl, y_dbl);
      const T_partials_return inv_Pn
          = is_constant_all<T_y, T_scale_succ, T_scale_fail>::value ? 0.0
                                                                    : inv(Pn);
      P *= Pn;
      if constexpr (!is_constant_all<T_y>::value) {
        const T_partials_return dy_n
            = inc_beta_ddz(alpha_dbl, beta_dbl, y_dbl) * inv_Pn;
        if constexpr (y_is_vec) {
          partials<0>(ops_partials)[n] += dy_n;
        } else {
          sum_dy += dy_n;
        }
      }
      if constexpr (!is_constant_all<T_scale_succ, T_scale_fail>::value) {
        const T_partials_return digamma_sum_n
            = (a_is_vec || b_is_vec) ? digamma(alpha_dbl + beta_dbl)
                                     : digamma_sum_s;
        if constexpr (!is_constant_all<T_scale_succ>::value) {
          const T_partials_return digamma_alpha_n
              = a_is_vec ? digamma(alpha_dbl) : digamma_alpha_s;
          const T_partials_return da_n
              = inc_beta_dda(alpha_dbl, beta_dbl, y_dbl, digamma_alpha_n,
                             digamma_sum_n)
                * inv_Pn;
          if constexpr (a_is_vec) {
            partials<1>(ops_partials)[n] += da_n;
          } else {
            sum_da += da_n;
          }
        }
        if constexpr (!is_constant_all<T_scale_fail>::value) {
          const T_partials_return digamma_beta_n
              = b_is_vec ? digamma(beta_dbl) : digamma_beta_s;
          const T_partials_return db_n
              = inc_beta_ddb(alpha_dbl, beta_dbl, y_dbl, digamma_beta_n,
                             digamma_sum_n)
                * inv_Pn;
          if constexpr (b_is_vec) {
            partials<2>(ops_partials)[n] += db_n;
          } else {
            sum_db += db_n;
          }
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
    if constexpr (!is_constant_all<T_scale_succ>::value) {
      if constexpr (a_is_vec) {
        for (size_t n = 0; n < stan::math::size(alpha); n++) {
          partials<1>(ops_partials)[n] *= P;
        }
      } else {
        partials<1>(ops_partials)[0] += sum_da * P;
      }
    }
    if constexpr (!is_constant_all<T_scale_fail>::value) {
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

  check_positive_finite(function, "First shape parameter", alpha_ref);
  check_positive_finite(function, "Second shape parameter", beta_ref);
  check_bounded(function, "Random variable", value_of(y_ref), 0, 1);

  T_partials_return P(1.0);
  auto ops_partials = make_partials_propagator(y_ref, alpha_ref, beta_ref);
  scalar_seq_view<T_y_ref> y_vec(y_ref);
  scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
  scalar_seq_view<T_beta_ref> beta_vec(beta_ref);
  size_t size_alpha = stan::math::size(alpha);
  size_t size_beta = stan::math::size(beta);
  size_t size_alpha_beta = max_size(alpha, beta);
  size_t N = max_size(y, alpha, beta);

  // Explicit return for extreme values
  // The gradients are technically ill-defined, but treated as zero
  for (size_t i = 0; i < stan::math::size(y); i++) {
    if (y_vec.val(i) <= 0) {
      return ops_partials.build(0.0);
    }
  }

  VectorBuilder<!is_constant_all<T_scale_succ>::value, T_partials_return,
                T_scale_succ>
      digamma_alpha(size_alpha);
  if (!is_constant_all<T_scale_succ>::value) {
    for (size_t n = 0; n < size_alpha; n++) {
      digamma_alpha[n] = digamma(alpha_vec.val(n));
    }
  }

  VectorBuilder<!is_constant_all<T_scale_fail>::value, T_partials_return,
                T_scale_fail>
      digamma_beta(size_beta);
  if (!is_constant_all<T_scale_fail>::value) {
    for (size_t n = 0; n < size_beta; n++) {
      digamma_beta[n] = digamma(beta_vec.val(n));
    }
  }

  VectorBuilder<!is_constant_all<T_scale_succ, T_scale_fail>::value,
                T_partials_return, T_scale_succ, T_scale_fail>
      digamma_sum(size_alpha_beta);
  if (!is_constant_all<T_scale_succ, T_scale_fail>::value) {
    for (size_t n = 0; n < size_alpha_beta; n++) {
      digamma_sum[n] = digamma(alpha_vec.val(n) + beta_vec.val(n));
    }
  }

  for (size_t n = 0; n < N; n++) {
    const T_partials_return y_dbl = y_vec.val(n);

    // Explicit results for extreme values
    // The gradients are technically ill-defined, but treated as zero
    if (y_dbl >= 1.0) {
      continue;
    }

    const T_partials_return alpha_dbl = alpha_vec.val(n);
    const T_partials_return beta_dbl = beta_vec.val(n);
    const T_partials_return Pn = inc_beta(alpha_dbl, beta_dbl, y_dbl);
    const T_partials_return inv_Pn
        = is_constant_all<T_y, T_scale_succ, T_scale_fail>::value ? 0 : inv(Pn);

    P *= Pn;

    if (!is_constant_all<T_y>::value) {
      partials<0>(ops_partials)[n]
          += inc_beta_ddz(alpha_dbl, beta_dbl, y_dbl) * inv_Pn;
    }

    if (!is_constant_all<T_scale_succ>::value) {
      partials<1>(ops_partials)[n]
          += inc_beta_dda(alpha_dbl, beta_dbl, y_dbl, digamma_alpha[n],
                          digamma_sum[n])
             * inv_Pn;
    }
    if (!is_constant_all<T_scale_fail>::value) {
      partials<2>(ops_partials)[n]
          += inc_beta_ddb(alpha_dbl, beta_dbl, y_dbl, digamma_beta[n],
                          digamma_sum[n])
             * inv_Pn;
    }
  }

  if (!is_constant_all<T_y>::value) {
    for (size_t n = 0; n < stan::math::size(y); ++n) {
      partials<0>(ops_partials)[n] *= P;
    }
  }
  if (!is_constant_all<T_scale_succ>::value) {
    for (size_t n = 0; n < stan::math::size(alpha); ++n) {
      partials<1>(ops_partials)[n] *= P;
    }
  }
  if (!is_constant_all<T_scale_fail>::value) {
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
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta_cdf>(y, alpha, beta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta_cdf, false>(
          [](const auto&... nico_a) { return beta_cdf(nico_a...); }, y, alpha, beta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(alpha), decltype(beta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return beta_cdf(nico_a...); }(y, alpha, beta));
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
