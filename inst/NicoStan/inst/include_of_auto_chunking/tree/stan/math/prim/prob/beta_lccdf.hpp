#ifndef STAN_MATH_PRIM_PROB_BETA_LCCDF_HPP
#define STAN_MATH_PRIM_PROB_BETA_LCCDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/beta.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/grad_reg_inc_beta.hpp>
#include <stan/math/prim/fun/inc_beta.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/beta_lccdf_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Returns the beta log complementary cumulative distribution function
 * for the given probability, success, and failure parameters.  Any
 * arguments other than scalars must be containers of the same size.
 * With non-scalar arguments, the return is the sum of the log ccdfs
 * with scalars broadcast as necessary.
 *
 * @tparam T_y type of y
 * @tparam T_scale_succ type of success parameter
 * @tparam T_scale_fail type of failure parameter
 * @param y (Sequence of) scalar(s) between zero and one
 * @param alpha (Sequence of) success parameter(s)
 * @param beta_param (Sequence of) failure parameter(s)
 * @return log probability or sum of log of probabilities
 * @throw std::domain_error if alpha or beta is negative
 * @throw std::domain_error if y is not a valid probability
 * @throw std::invalid_argument if container sizes mismatch
 */
template <typename T_y, typename T_scale_succ, typename T_scale_fail>
return_type_t<T_y, T_scale_succ, T_scale_fail> beta_lccdf(
    const T_y& y, const T_scale_succ& alpha, const T_scale_fail& beta_param) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/beta_lccdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_scale_succ, T_scale_fail>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, alpha, beta_param)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)
        && ::nico::chunked_functions::rows_are_read_by_chunks(beta_param)) {
      return ::nico::chunked_functions::beta_lccdf_by_chunks(y, alpha, beta_param);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_scale_succ, T_scale_fail> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("beta_lccdf", static_cast<long>(max_size(y, alpha, beta_param)));
#endif

  using T_partials_return = partials_return_t<T_y, T_scale_succ, T_scale_fail>;
  using std::exp;
  using std::log;
  using std::pow;
  using T_y_ref = ref_type_t<T_y>;
  using T_alpha_ref = ref_type_t<T_scale_succ>;
  using T_beta_ref = ref_type_t<T_scale_fail>;
  static constexpr const char* function = "beta_lccdf";
  check_consistent_sizes(function, "Random variable", y,
                         "First shape parameter", alpha,
                         "Second shape parameter", beta_param);
  if (size_zero(y, alpha, beta_param)) {
    return 0;
  }

  T_y_ref y_ref = y;
  T_alpha_ref alpha_ref = alpha;
  T_beta_ref beta_ref = beta_param;

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    check_positive_finite(function, "First shape parameter", alpha_ref);
    check_positive_finite(function, "Second shape parameter", beta_ref);
    check_bounded(function, "Random variable", y_ref, 0, 1);
    T_partials_return ccdf_log(0.0);
    auto ops_partials = make_partials_propagator(y_ref, alpha_ref, beta_ref);
    scalar_seq_view<T_y_ref> y_vec(y_ref);
    scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
    scalar_seq_view<T_beta_ref> beta_vec(beta_ref);
    const size_t N = max_size(y, alpha, beta_param);
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool a_is_vec = is_vector<T_scale_succ>::value;
    constexpr bool b_is_vec = is_vector<T_scale_fail>::value;
    constexpr bool ab_scalar = !a_is_vec && !b_is_vec;
    const T_partials_return y_s = !y_is_vec ? y_vec.val(0) : 0.0;
    const T_partials_return alpha_s = !a_is_vec ? alpha_vec.val(0) : 0.0;
    const T_partials_return beta_s = !b_is_vec ? beta_vec.val(0) : 0.0;
    const T_partials_return betafunc_s
        = (ab_scalar && !is_constant_all<T_y, T_scale_succ, T_scale_fail>::value)
              ? beta(alpha_s, beta_s)
              : 0.0;
    const T_partials_return inv_betafunc_s
        = (ab_scalar && !is_constant_all<T_y>::value) ? (1.0 / betafunc_s) : 0.0;
    const T_partials_return digamma_alpha_s
        = (!is_constant_all<T_scale_succ, T_scale_fail>::value && !a_is_vec)
              ? digamma(alpha_s)
              : 0.0;
    const T_partials_return digamma_beta_s
        = (!is_constant_all<T_scale_succ, T_scale_fail>::value && !b_is_vec)
              ? digamma(beta_s)
              : 0.0;
    const T_partials_return digamma_sum_s
        = (!is_constant_all<T_scale_succ, T_scale_fail>::value && ab_scalar)
              ? digamma(alpha_s + beta_s)
              : 0.0;
    T_partials_return sum_dy(0.0), sum_da(0.0), sum_db(0.0);
    for (size_t n = 0; n < N; n++) {
      const T_partials_return y_dbl = y_is_vec ? y_vec.val(n) : y_s;
      const T_partials_return alpha_dbl = a_is_vec ? alpha_vec.val(n) : alpha_s;
      const T_partials_return beta_dbl = b_is_vec ? beta_vec.val(n) : beta_s;
      const T_partials_return Pn = 1.0 - inc_beta(alpha_dbl, beta_dbl, y_dbl);
      ccdf_log += log(Pn);
      if constexpr (!is_constant_all<T_y, T_scale_succ, T_scale_fail>::value) {
        const T_partials_return betafunc_dbl
            = ab_scalar ? betafunc_s : beta(alpha_dbl, beta_dbl);
        const T_partials_return inv_Pn = inv(Pn);
        if constexpr (!is_constant_all<T_y>::value) {
          const T_partials_return inv_bf
              = ab_scalar ? inv_betafunc_s : (1.0 / betafunc_dbl);
          const T_partials_return dy_n = pow(1 - y_dbl, beta_dbl - 1)
                                         * pow(y_dbl, alpha_dbl - 1) * inv_Pn
                                         * inv_bf;
          if constexpr (y_is_vec) {
            partials<0>(ops_partials)[n] -= dy_n;
          } else {
            sum_dy += dy_n;
          }
        }
        if constexpr (!is_constant_all<T_scale_succ, T_scale_fail>::value) {
          const T_partials_return digamma_alpha_n
              = a_is_vec ? digamma(alpha_dbl) : digamma_alpha_s;
          const T_partials_return digamma_beta_n
              = b_is_vec ? digamma(beta_dbl) : digamma_beta_s;
          const T_partials_return digamma_sum_n
              = ab_scalar ? digamma_sum_s : digamma(alpha_dbl + beta_dbl);
          T_partials_return g1 = 0;
          T_partials_return g2 = 0;
          grad_reg_inc_beta(g1, g2, alpha_dbl, beta_dbl, y_dbl, digamma_alpha_n,
                            digamma_beta_n, digamma_sum_n, betafunc_dbl);
          if constexpr (!is_constant_all<T_scale_succ>::value) {
            if constexpr (a_is_vec) {
              partials<1>(ops_partials)[n] -= g1 * inv_Pn;
            } else {
              sum_da += g1 * inv_Pn;
            }
          }
          if constexpr (!is_constant_all<T_scale_fail>::value) {
            if constexpr (b_is_vec) {
              partials<2>(ops_partials)[n] -= g2 * inv_Pn;
            } else {
              sum_db += g2 * inv_Pn;
            }
          }
        }
      }
    }
    if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
      partials<0>(ops_partials)[0] -= sum_dy;
    }
    if constexpr (!is_constant_all<T_scale_succ>::value && !a_is_vec) {
      partials<1>(ops_partials)[0] -= sum_da;
    }
    if constexpr (!is_constant_all<T_scale_fail>::value && !b_is_vec) {
      partials<2>(ops_partials)[0] -= sum_db;
    }
    return ops_partials.build(ccdf_log);
  }
#endif

  check_positive_finite(function, "First shape parameter", alpha_ref);
  check_positive_finite(function, "Second shape parameter", beta_ref);
  check_bounded(function, "Random variable", value_of(y_ref), 0, 1);

  T_partials_return ccdf_log(0.0);
  auto ops_partials = make_partials_propagator(y_ref, alpha_ref, beta_ref);
  scalar_seq_view<T_y_ref> y_vec(y_ref);
  scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
  scalar_seq_view<T_beta_ref> beta_vec(beta_ref);
  size_t size_alpha = stan::math::size(alpha);
  size_t size_beta = stan::math::size(beta_param);
  size_t size_alpha_beta = max_size(alpha, beta_param);
  size_t N = max_size(y, alpha, beta_param);

  VectorBuilder<!is_constant_all<T_scale_succ, T_scale_fail>::value,
                T_partials_return, T_scale_succ>
      digamma_alpha(size_alpha);
  VectorBuilder<!is_constant_all<T_scale_succ, T_scale_fail>::value,
                T_partials_return, T_scale_fail>
      digamma_beta(size_beta);
  VectorBuilder<!is_constant_all<T_scale_succ, T_scale_fail>::value,
                T_partials_return, T_scale_succ, T_scale_fail>
      digamma_sum(size_alpha_beta);

  if (!is_constant_all<T_scale_succ, T_scale_fail>::value) {
    for (size_t i = 0; i < size_alpha; i++) {
      digamma_alpha[i] = digamma(alpha_vec.val(i));
    }
    for (size_t i = 0; i < size_beta; i++) {
      digamma_beta[i] = digamma(beta_vec.val(i));
    }
    for (size_t i = 0; i < size_alpha_beta; i++) {
      digamma_sum[i] = digamma(alpha_vec.val(i) + beta_vec.val(i));
    }
  }

  for (size_t n = 0; n < N; n++) {
    const T_partials_return y_dbl = y_vec.val(n);
    const T_partials_return alpha_dbl = alpha_vec.val(n);
    const T_partials_return beta_dbl = beta_vec.val(n);
    const T_partials_return betafunc_dbl = beta(alpha_dbl, beta_dbl);
    const T_partials_return Pn = 1.0 - inc_beta(alpha_dbl, beta_dbl, y_dbl);
    const T_partials_return inv_Pn
        = is_constant_all<T_y, T_scale_succ, T_scale_fail>::value ? 0 : inv(Pn);

    ccdf_log += log(Pn);

    if (!is_constant_all<T_y>::value) {
      partials<0>(ops_partials)[n] -= pow(1 - y_dbl, beta_dbl - 1)
                                      * pow(y_dbl, alpha_dbl - 1) * inv_Pn
                                      / betafunc_dbl;
    }

    T_partials_return g1 = 0;
    T_partials_return g2 = 0;

    if (!is_constant_all<T_scale_succ, T_scale_fail>::value) {
      grad_reg_inc_beta(g1, g2, alpha_dbl, beta_dbl, y_dbl, digamma_alpha[n],
                        digamma_beta[n], digamma_sum[n], betafunc_dbl);
    }
    if (!is_constant_all<T_scale_succ>::value) {
      partials<1>(ops_partials)[n] -= g1 * inv_Pn;
    }
    if (!is_constant_all<T_scale_fail>::value) {
      partials<2>(ops_partials)[n] -= g2 * inv_Pn;
    }
  }
  return ops_partials.build(ccdf_log);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(alpha), decltype(beta_param)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta_lccdf>(y, alpha, beta_param)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta_lccdf, false>(
          [](const auto&... nico_a) { return beta_lccdf(nico_a...); }, y, alpha, beta_param);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(alpha), decltype(beta_param)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return beta_lccdf(nico_a...); }(y, alpha, beta_param));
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
