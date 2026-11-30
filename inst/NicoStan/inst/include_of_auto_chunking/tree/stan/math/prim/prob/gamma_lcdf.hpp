#ifndef STAN_MATH_PRIM_PROB_GAMMA_LCDF_HPP
#define STAN_MATH_PRIM_PROB_GAMMA_LCDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/gamma_p.hpp>
#include <stan/math/prim/fun/grad_reg_lower_inc_gamma.hpp>
#include <stan/math/prim/fun/log.hpp>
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
#include <NicoStan/auto_chunking_in_var/functions/gamma_lcdf_declared.hpp>
#endif

namespace stan {
namespace math {

template <typename T_y, typename T_shape, typename T_inv_scale>
return_type_t<T_y, T_shape, T_inv_scale> gamma_lcdf(const T_y& y,
                                                    const T_shape& alpha,
                                                    const T_inv_scale& beta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/gamma_lcdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_shape, T_inv_scale>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, alpha, beta)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)
        && ::nico::chunked_functions::rows_are_read_by_chunks(beta)) {
      return ::nico::chunked_functions::gamma_lcdf_by_chunks(y, alpha, beta);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("gamma_lcdf", static_cast<long>(max_size(y, alpha, beta)));
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_shape, T_inv_scale> {
#endif

  using T_partials_return = partials_return_t<T_y, T_shape, T_inv_scale>;
  using std::exp;
  using std::log;
  using std::pow;
  using T_y_ref = ref_type_t<T_y>;
  using T_alpha_ref = ref_type_t<T_shape>;
  using T_beta_ref = ref_type_t<T_inv_scale>;
  static constexpr const char* function = "gamma_lcdf";
  check_consistent_sizes(function, "Random variable", y, "Shape parameter",
                         alpha, "Inverse scale parameter", beta);
  T_y_ref y_ref = y;
  T_alpha_ref alpha_ref = alpha;
  T_beta_ref beta_ref = beta;
  check_positive_finite(function, "Shape parameter", alpha_ref);
  check_positive_finite(function, "Inverse scale parameter", beta_ref);
  check_nonnegative(function, "Random variable", y_ref);

  if (size_zero(y, alpha, beta)) {
    return 0;
  }

  T_partials_return P(0.0);
  auto ops_partials = make_partials_propagator(y_ref, alpha_ref, beta_ref);

  scalar_seq_view<T_y_ref> y_vec(y_ref);
  scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
  scalar_seq_view<T_beta_ref> beta_vec(beta_ref);
  size_t N = max_size(y, alpha, beta);

  // Explicit return for extreme values
  // The gradients are technically ill-defined, but treated as zero
  for (size_t i = 0; i < stan::math::size(y); i++) {
    if (y_vec.val(i) == 0) {
      return ops_partials.build(negative_infinity());
    }
  }

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool a_scalar = !is_vector<T_shape>::value;
    constexpr bool b_scalar = !is_vector<T_inv_scale>::value;
    constexpr bool need_yb = !is_constant_all<T_y, T_inv_scale>::value;
    constexpr bool need_y = !is_constant_all<T_y>::value;
    constexpr bool need_a = !is_constant_all<T_shape>::value;
    constexpr bool need_b = !is_constant_all<T_inv_scale>::value;

    const double a0 = alpha_vec.val(0);
    const double b0 = beta_vec.val(0);
    const double lg_a_0 = (a_scalar && need_yb) ? lgamma(a0) : 0.0;
    const double log_b_0 = (b_scalar && need_yb) ? std::log(b0) : 0.0;

    double P_val = 0.0;
    double sum_dy = 0.0, sum_da = 0.0, sum_db = 0.0;
    for (size_t n = 0; n < N; n++) {
      const double y_dbl = y_vec.val(n);
      if (y_dbl == INFTY) {
        if constexpr (need_y && !y_is_vec) partials<0>(ops_partials)[0] += sum_dy;
        if constexpr (need_a && a_scalar) partials<1>(ops_partials)[0] += sum_da;
        if constexpr (need_b && b_scalar) partials<2>(ops_partials)[0] += sum_db;
        return ops_partials.build(0.0);
      }
      const double alpha_dbl = a_scalar ? a0 : alpha_vec.val(n);
      const double beta_dbl = b_scalar ? b0 : beta_vec.val(n);
      const double beta_y_dbl = beta_dbl * y_dbl;

      const double Pn = gamma_p(alpha_dbl, beta_y_dbl);
      const double log_Pn = std::log(Pn);
      P_val += log_Pn;

      if constexpr (need_yb) {
        const double log_y_dbl = std::log(y_dbl);
        const double log_beta_dbl = b_scalar ? log_b_0 : std::log(beta_dbl);
        const double d_num
            = (-beta_y_dbl) + (alpha_dbl - 1.0) * (log_beta_dbl + log_y_dbl);
        const double d_den = (a_scalar ? lg_a_0 : lgamma(alpha_dbl)) + log_Pn;
        const double d = std::exp(d_num - d_den);
        if constexpr (need_y) {
          if constexpr (y_is_vec) {
            partials<0>(ops_partials)[n] += beta_dbl * d;
          } else {
            sum_dy += beta_dbl * d;
          }
        }
        if constexpr (need_b) {
          if constexpr (!b_scalar) {
            partials<2>(ops_partials)[n] += y_dbl * d;
          } else {
            sum_db += y_dbl * d;
          }
        }
      }
      if constexpr (need_a) {
        const double da = grad_reg_lower_inc_gamma(alpha_dbl, beta_y_dbl) / Pn;
        if constexpr (!a_scalar) {
          partials<1>(ops_partials)[n] += da;
        } else {
          sum_da += da;
        }
      }
    }
    if constexpr (need_y && !y_is_vec) {
      partials<0>(ops_partials)[0] += sum_dy;
    }
    if constexpr (need_a && a_scalar) {
      partials<1>(ops_partials)[0] += sum_da;
    }
    if constexpr (need_b && b_scalar) {
      partials<2>(ops_partials)[0] += sum_db;
    }
    return ops_partials.build(P_val);
  }
#endif

  for (size_t n = 0; n < N; n++) {
    // Explicit results for extreme values
    // The gradients are technically ill-defined, but treated as zero
    if (y_vec.val(n) == INFTY) {
      return ops_partials.build(0.0);
    }

    const T_partials_return y_dbl = y_vec.val(n);
    const T_partials_return log_y_dbl = log(y_dbl);
    const T_partials_return alpha_dbl = alpha_vec.val(n);
    const T_partials_return beta_dbl = beta_vec.val(n);
    const T_partials_return log_beta_dbl = log(beta_dbl);
    const T_partials_return beta_y_dbl = beta_dbl * y_dbl;

    const T_partials_return Pn = gamma_p(alpha_dbl, beta_y_dbl);
    const T_partials_return log_Pn = log(Pn);

    P += log_Pn;

    if (!is_constant_all<T_y, T_inv_scale>::value) {
      const T_partials_return d_num
          = (-beta_y_dbl) + (alpha_dbl - 1) * (log_beta_dbl + log_y_dbl);
      const T_partials_return d_den = lgamma(alpha_dbl) + log_Pn;
      const T_partials_return d = exp(d_num - d_den);

      if (!is_constant_all<T_y>::value) {
        partials<0>(ops_partials)[n] += beta_dbl * d;
      }
      if (!is_constant_all<T_inv_scale>::value) {
        partials<2>(ops_partials)[n] += y_dbl * d;
      }
    }
    if (!is_constant_all<T_shape>::value) {
      partials<1>(ops_partials)[n]
          += grad_reg_lower_inc_gamma(alpha_dbl, beta_y_dbl) / Pn;
    }
  }
  return ops_partials.build(P);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(alpha), decltype(beta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gamma_lcdf>(y, alpha, beta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gamma_lcdf, false>(
          [](const auto&... nico_a) { return gamma_lcdf(nico_a...); }, y, alpha, beta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(alpha), decltype(beta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return gamma_lcdf(nico_a...); }(y, alpha, beta));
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
