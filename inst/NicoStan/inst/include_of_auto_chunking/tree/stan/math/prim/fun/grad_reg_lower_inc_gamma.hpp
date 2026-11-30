#ifndef STAN_MATH_PRIM_FUN_LOWER_REG_INC_GAMMA_HPP
#define STAN_MATH_PRIM_FUN_LOWER_REG_INC_GAMMA_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/gamma_p.hpp>
#include <stan/math/prim/fun/grad_reg_inc_gamma.hpp>
#include <stan/math/prim/fun/is_any_nan.hpp>
#include <stan/math/prim/fun/is_inf.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log1p.hpp>
#include <stan/math/prim/fun/sqrt.hpp>
#include <stan/math/prim/fun/tgamma.hpp>
#include <stan/math/prim/fun/value_of_rec.hpp>
#include <limits>
#include <cmath>

namespace stan {
namespace math {

/**
 * Computes the gradient of the lower regularized incomplete
 * gamma function.
 *
 * The lower incomplete gamma function
 * derivative w.r.t its first parameter (a) seems to have no
 * standard source.  It also appears to have no widely known
 * approximate implementation.  Gautschi (1979) has a thorough
 * discussion of the calculation of the lower regularized
 * incomplete gamma function itself and some stability issues.
 *
 * Reference: Gautschi, Walter (1979) ACM Transactions on
 * mathematical software. 5(4):466-481
 *
 * We implemented calculations for d(gamma_p)/da by taking
 * derivatives of formulas suggested by Gauschi and others and
 * testing them against an outside source (Mathematica). We
 * took three implementations which can cover the range {a:[0,20],
 * z:[0,30]} with absolute error < 1e-10 with the exception of
 * values near (0,0) where the error is near 1e-5.  Relative error
 * is also <<1e-6 except for regions where the gradient approaches
 * zero.
 *
 * Gautschi suggests calculating the lower incomplete gamma
 * function for small to moderate values of $z$ using the
 * approximation:
 *
 * \f[
 *  \frac{\gamma(a,z)}{\Gamma(a)}=z^a e^-z
 *    \sum_n=0^\infty \frac{z^n}{\Gamma(a+n+1)}
 * \f]
 *
 * We write the derivative in the form:
 *
 * \f[
 *   \frac{d\gamma(a,z)\Gamma(a)}{da} = \frac{\log z}{e^z}
 *     \sum_n=0^\infty \frac{z^{a+n}}{\Gamma(a+n+1)}
 *   - \frac{1}{e^z}
 *     \sum_n=0^\infty \frac{z^{a+n}}{\Gamma(a+n+1)}\psi^0(a+n+1)
 * \f]
 *
 * This calculation is sufficiently accurate for small $a$ and
 * small $z$.  For larger values and $a$ and $z$ we use it in its
 * log form:
 *
 * \f[
 *   \frac{d \gamma(a,z)\Gamma(a)}{da} = \frac{\log z}{e^z}
 *     \sum_n=0^\infty \exp[(a+n)\log z - \log\Gamma(a+n+1)]
 *   - \sum_n=0^\infty \exp[(a+n)\log z - \log\Gamma(a+n+1) +
 *       \log\psi^0(a+n+1)]
 * \f]
 *
 * For large $z$, Gauschi recommends using the upper incomplete
 * Gamma instead and the negative of its derivative turns out to be
 * more stable and accurate for larger $z$ and for some combinations
 * of $a$ and $z$. This is a log-scale implementation of the
 * derivative of the formulation suggested by Gauschi (1979). For
 * some values it defers to the negative of the gradient
 * for the gamma_q function. This is based on the suggestion by Gauschi
 * (1979) that for large values of $z$ it is better to
 * carry out calculations using the upper incomplete Gamma function.
 *
 * Branching for choice of implementation for the lower incomplete
 * regularized gamma function gradient. The derivative based on
 * Gautschi's formulation appears to be sufficiently accurate
 * everywhere except for large z and small to moderate a. The
 * intersection between the two regions is a radius 12 quarter circle
 * centered at a=0, z=30 although both implementations are
 * satisfactory near the intersection.
 *
 * Some limits that could be treated, e.g., infinite z should
 * return tgamma(a) * digamma(a), throw instead to match the behavior of,
 * e.g., boost::math::gamma_p
 *
 * @tparam T1 type of a
 * @tparam T2 type of z
 * @param[in] a shared with complete Gamma
 * @param[in] z value to integrate up to
 * @param[in] precision series terminates when increment falls below
 * this value.
 * @param[in] max_steps number of terms to sum before throwing
 * @throw std::domain_error if the series does not converge to
 * requested precision before max_steps.
 *
 */
template <typename T1, typename T2>
return_type_t<T1, T2> grad_reg_lower_inc_gamma(const T1& a, const T2& z,
                                               double precision = 1e-10,
                                               int max_steps = 1e5) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<T1, T2> {
#endif
  using std::exp;
  using std::log;
  using std::pow;
  using std::sqrt;

  using TP = return_type_t<T1, T2>;

  if (is_any_nan(a, z)) {
    return std::numeric_limits<TP>::quiet_NaN();
  }

  check_positive_finite("grad_reg_lower_inc_gamma", "a", a);

  if (z == 0.0) {
    return 0.0;
  }
  check_positive_finite("grad_reg_lower_inc_gamma", "z", z);

  if ((a < 0.8 && z > 15.0) || (a < 12.0 && z > 30.0)
      || a < sqrt(-756 - value_of_rec(z) * value_of_rec(z)
                  + 60 * value_of_rec(z))) {
    T1 tg = tgamma(a);
    T1 dig = digamma(a);
    return -grad_reg_inc_gamma(a, z, tg, dig, max_steps, precision);
  }

  T2 log_z = log(z);
  T2 emz = exp(-z);

#ifdef NICOSTAN_AUTO_CHUNKING
  T1 lgamma_a_plus_1 = lgamma(a + 1);
  TP term0 = exp(a * log_z - lgamma_a_plus_1);
  const double t0_val = value_of_rec(term0);
  const bool fast_ok = (t0_val > 1e-250 && t0_val < 1e250);

  int n = 0;
  T1 a_plus_n = a;
  TP sum_a = 0.0;
  T1 lgamma_a_plus_n_plus_1 = lgamma_a_plus_1;
  TP term = term0;
  if (fast_ok) {
    bool use_fast = true;
    while (true) {
      sum_a += term;
      if (term <= precision) {
        break;
      }
      if (n >= max_steps) {
        throw_domain_error("grad_reg_lower_inc_gamma", "n (internal counter)",
                           max_steps, "exceeded ",
                           " iterations, gamma_p(a,z) gradient (a) "
                           "did not converge.");
      }
      ++n;
      ++a_plus_n;
      if (use_fast) {
        term *= z / a_plus_n;
        const double tv = value_of_rec(term);
        if (!(tv > 1e-250 && tv < 1e250)) {
          use_fast = false;
          lgamma_a_plus_n_plus_1 = lgamma(a_plus_n + 1);
          term = exp(a_plus_n * log_z - lgamma_a_plus_n_plus_1);
        }
      } else {
        lgamma_a_plus_n_plus_1 += log(a_plus_n);
        term = exp(a_plus_n * log_z - lgamma_a_plus_n_plus_1);
      }
    }
  } else {
    while (true) {
      term = exp(a_plus_n * log_z - lgamma_a_plus_n_plus_1);
      sum_a += term;
      if (term <= precision) {
        break;
      }
      if (n >= max_steps) {
        throw_domain_error("grad_reg_lower_inc_gamma", "n (internal counter)",
                           max_steps, "exceeded ",
                           " iterations, gamma_p(a,z) gradient (a) "
                           "did not converge.");
      }
      ++n;
      lgamma_a_plus_n_plus_1 += log1p(a_plus_n);
      ++a_plus_n;
    }
  }

  n = 1;
  a_plus_n = a + 1;
  TP digammap1 = digamma(a_plus_n);
  TP sum_b = digammap1 * term0;
  if (fast_ok) {
    TP base_term = term0 * (z / a_plus_n);
    bool use_fast = (value_of_rec(base_term) > 1e-250 && value_of_rec(base_term) < 1e250);
    if (!use_fast) {
      lgamma_a_plus_n_plus_1 = lgamma_a_plus_1 + log(a_plus_n);
      base_term = exp(a_plus_n * log_z - lgamma_a_plus_n_plus_1);
    }
    while (true) {
      digammap1 += 1 / a_plus_n;
      term = base_term * digammap1;
      sum_b += term;
      if (term <= precision) {
        return emz * (log_z * sum_a - sum_b);
      }
      if (n >= max_steps) {
        throw_domain_error("grad_reg_lower_inc_gamma", "n (internal counter)",
                           max_steps, "exceeded ",
                           " iterations, gamma_p(a,z) gradient (a) "
                           "did not converge.");
      }
      ++n;
      ++a_plus_n;
      if (use_fast) {
        base_term *= z / a_plus_n;
        const double bv = value_of_rec(base_term);
        if (!(bv > 1e-250 && bv < 1e250)) {
          use_fast = false;
          lgamma_a_plus_n_plus_1 = lgamma(a_plus_n + 1);
          base_term = exp(a_plus_n * log_z - lgamma_a_plus_n_plus_1);
        }
      } else {
        lgamma_a_plus_n_plus_1 += log(a_plus_n);
        base_term = exp(a_plus_n * log_z - lgamma_a_plus_n_plus_1);
      }
    }
  } else {
    lgamma_a_plus_n_plus_1 = lgamma_a_plus_1 + log(a_plus_n);
    while (true) {
      digammap1 += 1 / a_plus_n;
      term = exp(a_plus_n * log_z - lgamma_a_plus_n_plus_1) * digammap1;
      sum_b += term;
      if (term <= precision) {
        return emz * (log_z * sum_a - sum_b);
      }
      if (n >= max_steps) {
        throw_domain_error("grad_reg_lower_inc_gamma", "n (internal counter)",
                           max_steps, "exceeded ",
                           " iterations, gamma_p(a,z) gradient (a) "
                           "did not converge.");
      }
      ++n;
      lgamma_a_plus_n_plus_1 += log1p(a_plus_n);
      ++a_plus_n;
    }
  }
#else
  int n = 0;
  T1 a_plus_n = a;
  TP sum_a = 0.0;
  T1 lgamma_a_plus_1 = lgamma(a + 1);
  T1 lgamma_a_plus_n_plus_1 = lgamma_a_plus_1;
  TP term;
  while (true) {
    term = exp(a_plus_n * log_z - lgamma_a_plus_n_plus_1);
    sum_a += term;
    if (term <= precision) {
      break;
    }
    if (n >= max_steps) {
      throw_domain_error("grad_reg_lower_inc_gamma", "n (internal counter)",
                         max_steps, "exceeded ",
                         " iterations, gamma_p(a,z) gradient (a) "
                         "did not converge.");
    }
    ++n;
    lgamma_a_plus_n_plus_1 += log1p(a_plus_n);
    ++a_plus_n;
  }

  n = 1;
  a_plus_n = a + 1;
  TP digammap1 = digamma(a_plus_n);
  TP sum_b = digammap1 * exp(a * log_z - lgamma_a_plus_1);
  lgamma_a_plus_n_plus_1 = lgamma_a_plus_1 + log(a_plus_n);
  while (true) {
    digammap1 += 1 / a_plus_n;
    term = exp(a_plus_n * log_z - lgamma_a_plus_n_plus_1) * digammap1;
    sum_b += term;
    if (term <= precision) {
      return emz * (log_z * sum_a - sum_b);
    }
    if (n >= max_steps) {
      throw_domain_error("grad_reg_lower_inc_gamma", "n (internal counter)",
                         max_steps, "exceeded ",
                         " iterations, gamma_p(a,z) gradient (a) "
                         "did not converge.");
    }
    ++n;
    lgamma_a_plus_n_plus_1 += log1p(a_plus_n);
    ++a_plus_n;
  }
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(z), decltype(precision), decltype(max_steps)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_grad_reg_lower_inc_gamma>(a, z, precision, max_steps)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_grad_reg_lower_inc_gamma, false>(
          [](const auto&... nico_a) { return grad_reg_lower_inc_gamma(nico_a...); }, a, z, precision, max_steps);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(z), decltype(precision), decltype(max_steps)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return grad_reg_lower_inc_gamma(nico_a...); }(a, z, precision, max_steps));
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
