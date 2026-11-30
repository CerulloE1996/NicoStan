#ifndef STAN_MATH_PRIM_FUN_GRAD_REG_INC_GAMMA_HPP
#define STAN_MATH_PRIM_FUN_GRAD_REG_INC_GAMMA_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/gamma_p.hpp>
#include <stan/math/prim/fun/gamma_q.hpp>
#include <stan/math/prim/fun/is_any_nan.hpp>
#include <stan/math/prim/fun/is_inf.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/multiply_log.hpp>
#include <cmath>
#include <limits>

namespace stan {
namespace math {

/**
 * Gradient of the regularized incomplete gamma functions igamma(a, z)
 *
 * For small z, the gradient is computed via the series expansion;
 * for large z, the series is numerically inaccurate due to cancellation
 * and the asymptotic expansion is used.
 *
 * @tparam T1 type of the shape parameter
 * @tparam T2 type of the location parameter
 * @param a shape parameter, a > 0
 * @param z location z >= 0
 * @param g stan::math::tgamma(a) (precomputed value)
 * @param dig boost::math::digamma(a) (precomputed value)
 * @param precision required precision; applies to series expansion only
 * @param max_steps number of steps to take.
 * @throw throws std::domain_error if not converged after max_steps
 *   or increment overflows to inf.
 *
 * For the asymptotic expansion, the gradient is given by:
   \f[
   \begin{array}{rcl}
   \Gamma(a, z) & = & z^{a-1}e^{-z} \sum_{k=0}^N \frac{(a-1)_k}{z^k} \qquad , z
 \gg a\\
   Q(a, z) & = & \frac{z^{a-1}e^{-z}}{\Gamma(a)} \sum_{k=0}^N
 \frac{(a-1)_k}{z^k}\\
   (a)_k & = & (a)_{k-1}(a-k)\\
   \frac{d}{da} (a)_k & = & (a)_{k-1} + (a-k)\frac{d}{da} (a)_{k-1}\\
   \frac{d}{da}Q(a, z) & = & (log(z) - \psi(a)) Q(a, z)\\
   && + \frac{z^{a-1}e^{-z}}{\Gamma(a)} \sum_{k=0}^N \left(\frac{d}{da}
 (a-1)_k\right) \frac{1}{z^k} \end{array} \f]
 */
template <typename T1, typename T2>
return_type_t<T1, T2> grad_reg_inc_gamma(T1 a, T2 z, T1 g, T1 dig,
                                         double precision = 1e-6,
                                         int max_steps = 1e5) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<T1, T2> {
#endif
  using std::exp;
  using std::fabs;
  using std::log;
  using TP = return_type_t<T1, T2>;

  if (is_any_nan(a, z, g, dig)) {
    return std::numeric_limits<TP>::quiet_NaN();
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  const T2 l = log(z);
  if (z >= a && z >= 8) {
    TP S = 0;
    T1 a_minus_one_minus_k = a - 1;
    T1 fac = a_minus_one_minus_k;
    T1 dfac = 1;
    const T2 inv_z = T2(1.0) / z;
    T2 inv_zpow = inv_z;
    TP delta = dfac * inv_zpow;

    for (int k = 1; k < 10; k++) {
      a_minus_one_minus_k -= 1;

      S += delta;

      inv_zpow *= inv_z;
      dfac = a_minus_one_minus_k * dfac + fac;
      fac *= a_minus_one_minus_k;
      delta = dfac * inv_zpow;

      if (is_inf(delta)) {
        throw_domain_error("grad_reg_inc_gamma", "is not converging", "", "");
      }
    }

    return gamma_q(a, z) * (l - dig) + exp(-z + (a - 1) * l) * S / g;
  } else {
    TP S = 0;
    TP log_s = 0.0;
    double s_sign = 1.0;
    const TP log_prec = log(precision);
    TP log_delta = log_s - multiply_log(2, a);
    for (int k = 1; k <= max_steps; k++) {
      const TP term = exp(log_delta);
      S += s_sign >= 0.0 ? term : -term;
      log_s += l - log(static_cast<double>(k));
      s_sign = -s_sign;
      log_delta = log_s - multiply_log(2, k + a);
      if (is_inf(log_delta)) {
        throw_domain_error("grad_reg_inc_gamma", "is not converging", "", "");
      }
      if (log_delta <= log_prec) {
        return gamma_p(a, z) * (dig - l) + exp(a * l) * S / g;
      }
    }
    throw_domain_error(
        "grad_reg_inc_gamma", "k (internal counter)", max_steps, "exceeded ",
        " iterations, gamma function gradient did not converge.");
    return INFTY;
  }
#else
  T2 l = log(z);
  if (z >= a && z >= 8) {
    // asymptotic expansion http://dlmf.nist.gov/8.11#E2
    TP S = 0;
    T1 a_minus_one_minus_k = a - 1;
    T1 fac = a_minus_one_minus_k;  // falling_factorial(a-1, k)
    T1 dfac = 1;                   // d/da[falling_factorial(a-1, k)]
    T2 zpow = z;                   // z ** k
    TP delta = dfac / zpow;

    for (int k = 1; k < 10; ++k) {
      a_minus_one_minus_k -= 1;

      S += delta;

      zpow *= z;
      dfac = a_minus_one_minus_k * dfac + fac;
      fac *= a_minus_one_minus_k;
      delta = dfac / zpow;

      if (is_inf(delta)) {
        throw_domain_error("grad_reg_inc_gamma", "is not converging", "", "");
      }
    }

    return gamma_q(a, z) * (l - dig) + exp(-z + (a - 1) * l) * S / g;
  } else {
    // gradient of series expansion http://dlmf.nist.gov/8.7#E3
    TP S = 0;
    TP log_s = 0.0;
    double s_sign = 1.0;
    T2 log_z = log(z);
    TP log_delta = log_s - multiply_log(2, a);
    for (int k = 1; k <= max_steps; ++k) {
      S += s_sign >= 0.0 ? exp(log_delta) : -exp(log_delta);
      log_s += log_z - log(k);
      s_sign = -s_sign;
      log_delta = log_s - multiply_log(2, k + a);
      if (is_inf(log_delta)) {
        throw_domain_error("grad_reg_inc_gamma", "is not converging", "", "");
      }
      if (log_delta <= log(precision)) {
        return gamma_p(a, z) * (dig - l) + exp(a * l) * S / g;
      }
    }
    throw_domain_error(
        "grad_reg_inc_gamma", "k (internal counter)", max_steps, "exceeded ",
        " iterations, gamma function gradient did not converge.");
    return INFTY;
  }
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(z), decltype(g), decltype(dig), decltype(precision), decltype(max_steps)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_grad_reg_inc_gamma>(a, z, g, dig, precision, max_steps)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_grad_reg_inc_gamma, false>(
          [](const auto&... nico_a) { return grad_reg_inc_gamma(nico_a...); }, a, z, g, dig, precision, max_steps);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(z), decltype(g), decltype(dig), decltype(precision), decltype(max_steps)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return grad_reg_inc_gamma(nico_a...); }(a, z, g, dig, precision, max_steps));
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
