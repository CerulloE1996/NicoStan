#ifndef STAN_MATH_PRIM_PROB_STUDENT_T_CDF_HPP
#define STAN_MATH_PRIM_PROB_STUDENT_T_CDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/beta.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/grad_reg_inc_beta.hpp>
#include <stan/math/prim/fun/inc_beta.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_3_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

template <typename T_y, typename T_dof, typename T_loc, typename T_scale>
return_type_t<T_y, T_dof, T_loc, T_scale> student_t_cdf(const T_y& y,
                                                        const T_dof& nu,
                                                        const T_loc& mu,
                                                        const T_scale& sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/student_t_cdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_dof, T_loc, T_scale>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, nu, mu, sigma)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(nu)
        && ::nico::chunked_functions::rows_are_read_by_chunks(mu)
        && ::nico::chunked_functions::rows_are_read_by_chunks(sigma)) {
      return ::nico::chunked_functions::student_t_cdf_by_chunks(y, nu, mu, sigma);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_dof, T_loc, T_scale> {
#endif

  using T_partials_return = partials_return_t<T_y, T_dof, T_loc, T_scale>;
  using T_y_ref = ref_type_t<T_y>;
  using T_nu_ref = ref_type_t<T_dof>;
  using T_mu_ref = ref_type_t<T_loc>;
  using T_sigma_ref = ref_type_t<T_scale>;
  using std::exp;
  using std::pow;
  static constexpr const char* function = "student_t_cdf";
  T_y_ref y_ref = y;
  T_nu_ref nu_ref = nu;
  T_mu_ref mu_ref = mu;
  T_sigma_ref sigma_ref = sigma;
  check_not_nan(function, "Random variable", y_ref);
  check_positive_finite(function, "Degrees of freedom parameter", nu_ref);
  check_finite(function, "Location parameter", mu_ref);
  check_positive_finite(function, "Scale parameter", sigma_ref);

  if (size_zero(y, nu, mu, sigma)) {
    return 1.0;
  }

  T_partials_return P(1.0);
  auto ops_partials
      = make_partials_propagator(y_ref, nu_ref, mu_ref, sigma_ref);
  scalar_seq_view<T_y> y_vec(y_ref);
  scalar_seq_view<T_nu_ref> nu_vec(nu_ref);
  scalar_seq_view<T_mu_ref> mu_vec(mu_ref);
  scalar_seq_view<T_sigma_ref> sigma_vec(sigma_ref);
  size_t N = max_size(y, nu, mu, sigma);

  // Explicit return for extreme values
  // The gradients are technically ill-defined, but treated as zero
  for (size_t i = 0; i < stan::math::size(y); i++) {
    if (y_vec.val(i) == NEGATIVE_INFTY) {
      return ops_partials.build(0.0);
    }
  }

  T_partials_return digammaHalf = 0;

#if 0
  //// (the earlier whole-vector block, switched off and kept: it ran after the N partials of
  ////  make_partials_propagator were made during sampling)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool nu_is_vec = is_vector<T_dof>::value;
    constexpr bool mu_is_vec = is_vector<T_loc>::value;
    constexpr bool sig_is_vec = is_vector<T_scale>::value;
    if constexpr (!is_constant_all<T_dof>::value) {
      digammaHalf = digamma(0.5);
    }
    const T_partials_return y_s = !y_is_vec ? y_vec.val(0) : 0.0;
    if constexpr (!y_is_vec) {
      if (y_s == INFTY) {
        return ops_partials.build(1.0);
      }
    }
    const T_partials_return nu_s = !nu_is_vec ? nu_vec.val(0) : 0.0;
    const T_partials_return mu_s = !mu_is_vec ? mu_vec.val(0) : 0.0;
    const T_partials_return digammaNu_s
        = (!is_constant_all<T_dof>::value && !nu_is_vec)
              ? digamma(0.5 * nu_s)
              : 0.0;
    const T_partials_return digammaNuPlusHalf_s
        = (!is_constant_all<T_dof>::value && !nu_is_vec)
              ? digamma(0.5 + 0.5 * nu_s)
              : 0.0;
    const T_partials_return sigma_inv_s
        = !sig_is_vec ? (1.0 / sigma_vec.val(0)) : 0.0;
    const T_partials_return betaNuHalf_s
        = (!nu_is_vec && !is_constant_all<T_y, T_dof, T_loc, T_scale>::value)
              ? beta(0.5, 0.5 * nu_s)
              : 0.0;
    const T_partials_return inv_betaNuHalf_s
        = (!nu_is_vec && !is_constant_all<T_y, T_dof, T_loc, T_scale>::value)
              ? (1.0 / betaNuHalf_s)
              : 0.0;
    T_partials_return sum_dy(0.0);
    T_partials_return sum_dnu(0.0);
    T_partials_return sum_dmu(0.0);
    T_partials_return sum_dsig(0.0);
    for (size_t n = 0; n < N; n++) {
      const T_partials_return y_dbl = y_is_vec ? y_vec.val(n) : y_s;
      if constexpr (y_is_vec) {
        if (y_dbl == INFTY) {
          continue;
        }
      }
      const T_partials_return sigma_inv
          = sig_is_vec ? (1.0 / sigma_vec.val(n)) : sigma_inv_s;
      const T_partials_return mu_dbl = mu_is_vec ? mu_vec.val(n) : mu_s;
      const T_partials_return t = (y_dbl - mu_dbl) * sigma_inv;
      const T_partials_return nu_dbl = nu_is_vec ? nu_vec.val(n) : nu_s;
      const T_partials_return t2 = t * t;
      const T_partials_return inv_t2_nu = 1.0 / (t2 + nu_dbl);
      const T_partials_return r = t2 * inv_t2_nu;
      const T_partials_return one_m_r = nu_dbl * inv_t2_nu;
      const T_partials_return J = 2.0 * nu_dbl * t * inv_t2_nu * inv_t2_nu;
      T_partials_return betaNuHalf = betaNuHalf_s;
      T_partials_return inv_betaNuHalf = inv_betaNuHalf_s;
      if constexpr (!is_constant_all<T_y, T_dof, T_loc, T_scale>::value
                    && nu_is_vec) {
        betaNuHalf = beta(0.5, 0.5 * nu_dbl);
        inv_betaNuHalf = 1.0 / betaNuHalf;
      }
      double zJacobian = t > 0 ? -0.5 : 0.5;
      if (nu_dbl < 2.0 * t2) {
        T_partials_return z
            = inc_beta(0.5 * nu_dbl, (T_partials_return)0.5, one_m_r);
        const T_partials_return Pn = t > 0 ? 1.0 - 0.5 * z : 0.5 * z;
        P *= Pn;
        if constexpr (!is_constant_all<T_y, T_dof, T_loc, T_scale>::value) {
          const T_partials_return d_ibeta
              = (1.0 / sqrt(r)) * pow(one_m_r, 0.5 * nu_dbl - 1)
                * inv_betaNuHalf;
          const T_partials_return inv_Pn = 1.0 / Pn;
          if constexpr (!is_constant_all<T_y, T_loc, T_scale>::value) {
            const T_partials_return common
                = zJacobian * d_ibeta * J * sigma_inv * inv_Pn;
            if constexpr (!is_constant_all<T_y>::value) {
              if constexpr (y_is_vec) partials<0>(ops_partials)[n] += -common;
              else sum_dy += -common;
            }
            if constexpr (!is_constant_all<T_loc>::value) {
              if constexpr (mu_is_vec) partials<2>(ops_partials)[n] += common;
              else sum_dmu += common;
            }
            if constexpr (!is_constant_all<T_scale>::value) {
              const T_partials_return ds = common * t;
              if constexpr (sig_is_vec) partials<3>(ops_partials)[n] += ds;
              else sum_dsig += ds;
            }
          }
          if constexpr (!is_constant_all<T_dof>::value) {
            const T_partials_return digammaNu_n
                = nu_is_vec ? digamma(0.5 * nu_dbl) : digammaNu_s;
            const T_partials_return digammaNuPlusHalf_n
                = nu_is_vec ? digamma(0.5 + 0.5 * nu_dbl) : digammaNuPlusHalf_s;
            T_partials_return g1 = 0;
            T_partials_return g2 = 0;
            grad_reg_inc_beta(g1, g2, 0.5 * nu_dbl, (T_partials_return)0.5,
                              one_m_r, digammaNu_n, digammaHalf,
                              digammaNuPlusHalf_n, betaNuHalf);
            const T_partials_return r_over_t_sq = t2 * inv_t2_nu * inv_t2_nu;
            const T_partials_return dnu
                = zJacobian * (d_ibeta * r_over_t_sq + 0.5 * g1)
                  * inv_Pn;
            if constexpr (nu_is_vec) partials<1>(ops_partials)[n] += dnu;
            else sum_dnu += dnu;
          }
        }
      } else {
        T_partials_return z
            = 1.0 - inc_beta((T_partials_return)0.5, 0.5 * nu_dbl, r);
        zJacobian *= -1;
        const T_partials_return Pn = t > 0 ? 1.0 - 0.5 * z : 0.5 * z;
        P *= Pn;
        if constexpr (!is_constant_all<T_y, T_dof, T_loc, T_scale>::value) {
          const T_partials_return d_ibeta
              = pow(one_m_r, 0.5 * nu_dbl - 1) * (1.0 / sqrt(r))
                * inv_betaNuHalf;
          const T_partials_return inv_Pn = 1.0 / Pn;
          if constexpr (!is_constant_all<T_y, T_loc, T_scale>::value) {
            const T_partials_return common
                = zJacobian * d_ibeta * J * sigma_inv * inv_Pn;
            if constexpr (!is_constant_all<T_y>::value) {
              if constexpr (y_is_vec) partials<0>(ops_partials)[n] += common;
              else sum_dy += common;
            }
            if constexpr (!is_constant_all<T_loc>::value) {
              if constexpr (mu_is_vec) partials<2>(ops_partials)[n] += -common;
              else sum_dmu += -common;
            }
            if constexpr (!is_constant_all<T_scale>::value) {
              const T_partials_return ds = -common * t;
              if constexpr (sig_is_vec) partials<3>(ops_partials)[n] += ds;
              else sum_dsig += ds;
            }
          }
          if constexpr (!is_constant_all<T_dof>::value) {
            const T_partials_return digammaNu_n
                = nu_is_vec ? digamma(0.5 * nu_dbl) : digammaNu_s;
            const T_partials_return digammaNuPlusHalf_n
                = nu_is_vec ? digamma(0.5 + 0.5 * nu_dbl) : digammaNuPlusHalf_s;
            T_partials_return g1 = 0;
            T_partials_return g2 = 0;
            grad_reg_inc_beta(g1, g2, (T_partials_return)0.5, 0.5 * nu_dbl, r,
                              digammaHalf, digammaNu_n, digammaNuPlusHalf_n,
                              betaNuHalf);
            const T_partials_return r_over_t_sq = t2 * inv_t2_nu * inv_t2_nu;
            const T_partials_return dnu
                = zJacobian * (-d_ibeta * r_over_t_sq + 0.5 * g2)
                  * inv_Pn;
            if constexpr (nu_is_vec) partials<1>(ops_partials)[n] += dnu;
            else sum_dnu += dnu;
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
    if constexpr (!is_constant_all<T_dof>::value) {
      if constexpr (nu_is_vec) {
        for (size_t n = 0; n < stan::math::size(nu); n++) {
          partials<1>(ops_partials)[n] *= P;
        }
      } else {
        partials<1>(ops_partials)[0] += sum_dnu * P;
      }
    }
    if constexpr (!is_constant_all<T_loc>::value) {
      if constexpr (mu_is_vec) {
        for (size_t n = 0; n < stan::math::size(mu); n++) {
          partials<2>(ops_partials)[n] *= P;
        }
      } else {
        partials<2>(ops_partials)[0] += sum_dmu * P;
      }
    }
    if constexpr (!is_constant_all<T_scale>::value) {
      if constexpr (sig_is_vec) {
        for (size_t n = 0; n < stan::math::size(sigma); n++) {
          partials<3>(ops_partials)[n] *= P;
        }
      } else {
        partials<3>(ops_partials)[0] += sum_dsig * P;
      }
    }
    return ops_partials.build(P);
  }
#endif

  VectorBuilder<!is_constant_all<T_dof>::value, T_partials_return, T_dof>
      digamma_vec(math::size(nu));
  VectorBuilder<!is_constant_all<T_dof>::value, T_partials_return, T_dof>
      digammaNu_vec(math::size(nu));
  VectorBuilder<!is_constant_all<T_dof>::value, T_partials_return, T_dof>
      digammaNuPlusHalf_vec(math::size(nu));

  if (!is_constant_all<T_dof>::value) {
    digammaHalf = digamma(0.5);

    for (size_t i = 0; i < stan::math::size(nu); i++) {
      const T_partials_return nu_dbl = nu_vec.val(i);

      digammaNu_vec[i] = digamma(0.5 * nu_dbl);
      digammaNuPlusHalf_vec[i] = digamma(0.5 + 0.5 * nu_dbl);
    }
  }

  for (size_t n = 0; n < N; n++) {
    // Explicit results for extreme values
    // The gradients are technically ill-defined, but treated as zero
    if (y_vec.val(n) == INFTY) {
      continue;
    }

    const T_partials_return sigma_inv = 1.0 / sigma_vec.val(n);
    const T_partials_return t = (y_vec.val(n) - mu_vec.val(n)) * sigma_inv;
    const T_partials_return nu_dbl = nu_vec.val(n);
    const T_partials_return q = nu_dbl / (t * t);
    const T_partials_return r = 1.0 / (1.0 + q);
    const T_partials_return J = 2 * r * r * q / t;
    const T_partials_return betaNuHalf = beta(0.5, 0.5 * nu_dbl);
    double zJacobian = t > 0 ? -0.5 : 0.5;

    if (q < 2) {
      T_partials_return z
          = inc_beta(0.5 * nu_dbl, (T_partials_return)0.5, 1.0 - r);
      const T_partials_return Pn = t > 0 ? 1.0 - 0.5 * z : 0.5 * z;
      const T_partials_return d_ibeta
          = pow(r, -0.5) * pow(1.0 - r, 0.5 * nu_dbl - 1) / betaNuHalf;

      P *= Pn;

      if (!is_constant_all<T_y>::value) {
        partials<0>(ops_partials)[n]
            += -zJacobian * d_ibeta * J * sigma_inv / Pn;
      }
      if (!is_constant_all<T_dof>::value) {
        T_partials_return g1 = 0;
        T_partials_return g2 = 0;

        grad_reg_inc_beta(g1, g2, 0.5 * nu_dbl, (T_partials_return)0.5, 1.0 - r,
                          digammaNu_vec[n], digammaHalf,
                          digammaNuPlusHalf_vec[n], betaNuHalf);

        partials<1>(ops_partials)[n]
            += zJacobian * (d_ibeta * (r / t) * (r / t) + 0.5 * g1) / Pn;
      }

      if (!is_constant_all<T_loc>::value) {
        partials<2>(ops_partials)[n]
            += zJacobian * d_ibeta * J * sigma_inv / Pn;
      }
      if (!is_constant_all<T_scale>::value) {
        partials<3>(ops_partials)[n]
            += zJacobian * d_ibeta * J * sigma_inv * t / Pn;
      }

    } else {
      T_partials_return z
          = 1.0 - inc_beta((T_partials_return)0.5, 0.5 * nu_dbl, r);

      zJacobian *= -1;

      const T_partials_return Pn = t > 0 ? 1.0 - 0.5 * z : 0.5 * z;

      T_partials_return d_ibeta
          = pow(1.0 - r, 0.5 * nu_dbl - 1) * pow(r, -0.5) / betaNuHalf;

      P *= Pn;

      if (!is_constant_all<T_y>::value) {
        partials<0>(ops_partials)[n]
            += zJacobian * d_ibeta * J * sigma_inv / Pn;
      }
      if (!is_constant_all<T_dof>::value) {
        T_partials_return g1 = 0;
        T_partials_return g2 = 0;

        grad_reg_inc_beta(g1, g2, (T_partials_return)0.5, 0.5 * nu_dbl, r,
                          digammaHalf, digammaNu_vec[n],
                          digammaNuPlusHalf_vec[n], betaNuHalf);

        partials<1>(ops_partials)[n]
            += zJacobian * (-d_ibeta * (r / t) * (r / t) + 0.5 * g2) / Pn;
      }
      if (!is_constant_all<T_loc>::value) {
        partials<2>(ops_partials)[n]
            += -zJacobian * d_ibeta * J * sigma_inv / Pn;
      }
      if (!is_constant_all<T_scale>::value) {
        partials<3>(ops_partials)[n]
            += -zJacobian * d_ibeta * J * sigma_inv * t / Pn;
      }
    }
  }

  if (!is_constant_all<T_y>::value) {
    for (size_t n = 0; n < stan::math::size(y); ++n) {
      partials<0>(ops_partials)[n] *= P;
    }
  }
  if (!is_constant_all<T_dof>::value) {
    for (size_t n = 0; n < stan::math::size(nu); ++n) {
      partials<1>(ops_partials)[n] *= P;
    }
  }
  if (!is_constant_all<T_loc>::value) {
    for (size_t n = 0; n < stan::math::size(mu); ++n) {
      partials<2>(ops_partials)[n] *= P;
    }
  }
  if (!is_constant_all<T_scale>::value) {
    for (size_t n = 0; n < stan::math::size(sigma); ++n) {
      partials<3>(ops_partials)[n] *= P;
    }
  }
  return ops_partials.build(P);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(nu), decltype(mu), decltype(sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_student_t_cdf>(y, nu, mu, sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_student_t_cdf, false>(
          [](const auto&... nico_a) { return student_t_cdf(nico_a...); }, y, nu, mu, sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(nu), decltype(mu), decltype(sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return student_t_cdf(nico_a...); }(y, nu, mu, sigma));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(y)>, std::decay_t<decltype(nu)>, std::decay_t<decltype(mu)>, std::decay_t<decltype(sigma)>>::value) {
        namespace ncf = ::nico::chunked_functions;
        ncf::stop_if_stans_whole_body_would_run("student_t_cdf", std::max(std::max(ncf::elements_of_an_operand(y), ncf::elements_of_an_operand(nu)), std::max(ncf::elements_of_an_operand(mu), ncf::elements_of_an_operand(sigma))));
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
