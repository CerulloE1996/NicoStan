#ifndef STAN_MATH_PRIM_PROB_SCALED_INV_CHI_SQUARE_LCCDF_HPP
#define STAN_MATH_PRIM_PROB_SCALED_INV_CHI_SQUARE_LCCDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/gamma_p.hpp>
#include <stan/math/prim/fun/grad_reg_inc_gamma.hpp>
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
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_2_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

template <typename T_y, typename T_dof, typename T_scale>
return_type_t<T_y, T_dof, T_scale> scaled_inv_chi_square_lccdf(
    const T_y& y, const T_dof& nu, const T_scale& s) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/scaled_inv_chi_square_lccdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_dof, T_scale>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, nu, s)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(nu)
        && ::nico::chunked_functions::rows_are_read_by_chunks(s)) {
      return ::nico::chunked_functions::scaled_inv_chi_square_lccdf_by_chunks(y, nu, s);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_dof, T_scale> {
#endif

  using T_partials_return = partials_return_t<T_y, T_dof, T_scale>;
  using std::exp;
  using std::log;
  using std::pow;
  using T_y_ref = ref_type_t<T_y>;
  using T_nu_ref = ref_type_t<T_dof>;
  using T_s_ref = ref_type_t<T_scale>;
  static constexpr const char* function = "scaled_inv_chi_square_lccdf";
  check_consistent_sizes(function, "Random variable", y,
                         "Degrees of freedom parameter", nu, "Scale parameter",
                         s);
  T_y_ref y_ref = y;
  T_nu_ref nu_ref = nu;
  T_s_ref s_ref = s;
  check_nonnegative(function, "Random variable", y_ref);
  check_positive_finite(function, "Degrees of freedom parameter", nu_ref);
  check_positive_finite(function, "Scale parameter", s_ref);

  if (size_zero(y, nu, s)) {
    return 0;
  }

  T_partials_return P(0.0);
  auto ops_partials = make_partials_propagator(y_ref, nu_ref, s_ref);

  scalar_seq_view<T_y_ref> y_vec(y_ref);
  scalar_seq_view<T_nu_ref> nu_vec(nu_ref);
  scalar_seq_view<T_s_ref> s_vec(s_ref);
  size_t N = max_size(y, nu, s);

  // Explicit return for extreme values
  // The gradients are technically ill-defined, but treated as zero
  for (size_t i = 0; i < stan::math::size(y); i++) {
    if (y_vec.val(i) == 0) {
      return ops_partials.build(0.0);
    }
  }

//// (the block of staging before the one density design, kept and not compiled: it made N-sized partials on the
////  arena through make_partials_propagator during sampling)
#if 0
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool nu_is_vec = is_vector<T_dof>::value;
    constexpr bool s_is_vec = is_vector<T_scale>::value;
    const T_partials_return y_s = !y_is_vec ? y_vec.val(0) : 0.0;
    if constexpr (!y_is_vec) {
      if (y_s == INFTY) {
        return ops_partials.build(negative_infinity());
      }
    }
    const T_partials_return y_inv_s = !y_is_vec ? (1.0 / y_s) : 0.0;
    const T_partials_return half_nu_s
        = !nu_is_vec ? (0.5 * nu_vec.val(0)) : 0.0;
    const T_partials_return s_s = !s_is_vec ? s_vec.val(0) : 0.0;
    const T_partials_return half_s2_s = !s_is_vec ? (0.5 * s_s * s_s) : 0.0;
    const T_partials_return gamma_s
        = (!is_constant_all<T_y, T_dof, T_scale>::value && !nu_is_vec)
              ? tgamma(half_nu_s)
              : 0.0;
    const T_partials_return inv_gamma_s
        = (!is_constant_all<T_y, T_dof, T_scale>::value && !nu_is_vec)
              ? (1.0 / gamma_s)
              : 0.0;
    const T_partials_return digamma_s
        = (!is_constant_all<T_dof>::value && !nu_is_vec) ? digamma(half_nu_s)
                                                         : 0.0;
    T_partials_return sum_dy(0.0);
    T_partials_return sum_dnu(0.0);
    T_partials_return sum_ds(0.0);
    for (size_t n = 0; n < N; n++) {
      const T_partials_return y_dbl = y_is_vec ? y_vec.val(n) : y_s;
      if (y_dbl == INFTY) {
        if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
          partials<0>(ops_partials)[0] += sum_dy;
        }
        if constexpr (!is_constant_all<T_dof>::value && !nu_is_vec) {
          partials<1>(ops_partials)[0] += sum_dnu;
        }
        if constexpr (!is_constant_all<T_scale>::value && !s_is_vec) {
          partials<2>(ops_partials)[0] += sum_ds;
        }
        return ops_partials.build(negative_infinity());
      }
      const T_partials_return y_inv_dbl = y_is_vec ? (1.0 / y_dbl) : y_inv_s;
      const T_partials_return half_nu_dbl
          = nu_is_vec ? (0.5 * nu_vec.val(n)) : half_nu_s;
      const T_partials_return s_dbl = s_is_vec ? s_vec.val(n) : s_s;
      const T_partials_return half_s2_overx_dbl
          = (s_is_vec ? (0.5 * s_dbl * s_dbl) : half_s2_s) * y_inv_dbl;
      const T_partials_return half_nu_s2_overx_dbl
          = 2.0 * half_nu_dbl * half_s2_overx_dbl;
      const T_partials_return Pn = gamma_p(half_nu_dbl, half_nu_s2_overx_dbl);
      P += log(Pn);
      if constexpr (!is_constant_all<T_y, T_dof, T_scale>::value) {
        const T_partials_return inv_Pn = 1.0 / Pn;
        const T_partials_return gamma_n
            = nu_is_vec ? tgamma(half_nu_dbl) : gamma_s;
        const T_partials_return inv_gamma_n
            = nu_is_vec ? (1.0 / gamma_n) : inv_gamma_s;
        const T_partials_return gamma_p_deriv_over_Pn
            = exp(-half_nu_s2_overx_dbl)
              * pow(half_nu_s2_overx_dbl, half_nu_dbl - 1) * inv_gamma_n
              * inv_Pn;
        if constexpr (!is_constant_all<T_y>::value) {
          const T_partials_return dy
              = -half_nu_s2_overx_dbl * y_inv_dbl * gamma_p_deriv_over_Pn;
          if constexpr (y_is_vec) partials<0>(ops_partials)[n] += dy;
          else sum_dy += dy;
        }
        if constexpr (!is_constant_all<T_dof>::value) {
          const T_partials_return digamma_n
              = nu_is_vec ? digamma(half_nu_dbl) : digamma_s;
          const T_partials_return dnu
              = -0.5
                    * grad_reg_inc_gamma(half_nu_dbl, half_nu_s2_overx_dbl,
                                         gamma_n, digamma_n)
                    * inv_Pn
                + half_s2_overx_dbl * gamma_p_deriv_over_Pn;
          if constexpr (nu_is_vec) partials<1>(ops_partials)[n] += dnu;
          else sum_dnu += dnu;
        }
        if constexpr (!is_constant_all<T_scale>::value) {
          const T_partials_return ds
              = 2.0 * half_nu_dbl * s_dbl * y_inv_dbl * gamma_p_deriv_over_Pn;
          if constexpr (s_is_vec) partials<2>(ops_partials)[n] += ds;
          else sum_ds += ds;
        }
      }
    }
    if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
      partials<0>(ops_partials)[0] += sum_dy;
    }
    if constexpr (!is_constant_all<T_dof>::value && !nu_is_vec) {
      partials<1>(ops_partials)[0] += sum_dnu;
    }
    if constexpr (!is_constant_all<T_scale>::value && !s_is_vec) {
      partials<2>(ops_partials)[0] += sum_ds;
    }
    return ops_partials.build(P);
  }
#endif

  VectorBuilder<!is_constant_all<T_dof>::value, T_partials_return, T_dof>
      gamma_vec(math::size(nu));
  VectorBuilder<!is_constant_all<T_dof>::value, T_partials_return, T_dof>
      digamma_vec(math::size(nu));

  if (!is_constant_all<T_dof>::value) {
    for (size_t i = 0; i < stan::math::size(nu); i++) {
      const T_partials_return half_nu_dbl = 0.5 * nu_vec.val(i);
      gamma_vec[i] = tgamma(half_nu_dbl);
      digamma_vec[i] = digamma(half_nu_dbl);
    }
  }

  for (size_t n = 0; n < N; n++) {
    // Explicit results for extreme values
    // The gradients are technically ill-defined, but treated as zero
    if (y_vec.val(n) == INFTY) {
      return ops_partials.build(negative_infinity());
    }

    const T_partials_return y_dbl = y_vec.val(n);
    const T_partials_return y_inv_dbl = 1.0 / y_dbl;
    const T_partials_return half_nu_dbl = 0.5 * nu_vec.val(n);
    const T_partials_return s_dbl = s_vec.val(n);
    const T_partials_return half_s2_overx_dbl = 0.5 * s_dbl * s_dbl * y_inv_dbl;
    const T_partials_return half_nu_s2_overx_dbl
        = 2.0 * half_nu_dbl * half_s2_overx_dbl;

    const T_partials_return Pn = gamma_p(half_nu_dbl, half_nu_s2_overx_dbl);
    const T_partials_return gamma_p_deriv
        = exp(-half_nu_s2_overx_dbl)
          * pow(half_nu_s2_overx_dbl, half_nu_dbl - 1) / tgamma(half_nu_dbl);

    P += log(Pn);

    if (!is_constant_all<T_y>::value) {
      partials<0>(ops_partials)[n]
          -= half_nu_s2_overx_dbl * y_inv_dbl * gamma_p_deriv / Pn;
    }
    if (!is_constant_all<T_dof>::value) {
      partials<1>(ops_partials)[n]
          -= (0.5
                  * grad_reg_inc_gamma(half_nu_dbl, half_nu_s2_overx_dbl,
                                       gamma_vec[n], digamma_vec[n])
              - half_s2_overx_dbl * gamma_p_deriv)
             / Pn;
    }
    if (!is_constant_all<T_scale>::value) {
      partials<2>(ops_partials)[n]
          += 2.0 * half_nu_dbl * s_dbl * y_inv_dbl * gamma_p_deriv / Pn;
    }
  }
  return ops_partials.build(P);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(nu), decltype(s)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_scaled_inv_chi_square_lccdf>(y, nu, s)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_scaled_inv_chi_square_lccdf, false>(
          [](const auto&... nico_a) { return scaled_inv_chi_square_lccdf(nico_a...); }, y, nu, s);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(nu), decltype(s)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return scaled_inv_chi_square_lccdf(nico_a...); }(y, nu, s));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<T_y, T_dof, T_scale>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("scaled_inv_chi_square_lccdf", std::max(std::max(::nico::chunked_functions::elements_of_an_operand(y), ::nico::chunked_functions::elements_of_an_operand(nu)), ::nico::chunked_functions::elements_of_an_operand(s)));
      }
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
