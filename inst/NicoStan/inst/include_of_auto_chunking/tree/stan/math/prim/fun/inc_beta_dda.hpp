#ifndef STAN_MATH_PRIM_FUN_INC_BETA_DDA_HPP
#define STAN_MATH_PRIM_FUN_INC_BETA_DDA_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/fabs.hpp>
#include <stan/math/prim/fun/inc_beta.hpp>
#include <stan/math/prim/fun/inc_beta_ddb.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <cmath>

namespace stan {
namespace math {

/**
 * Returns the partial derivative of the regularized
 * incomplete beta function, I_{z}(a, b) with respect to a.
 * The power series used to compute the derivative tends to
 * converge slowly when a and b are large, especially if z
 * approaches 1.  The implementation will throw an exception
 * if the series have not converged within 100,000 iterations.
 * The current implementation has been tested for values
 * of a and b up to 12500 and z = 0.999.
 *
 * @tparam T scalar types of arguments
 * @param a first argument
 * @param b second argument
 * @param z upper bound of the integral
 * @param digamma_a value of digamma(a)
 * @param digamma_ab value of digamma(b)
 * @return partial derivative of the incomplete beta with respect to a
 *
 * @pre a >= 0
 * @pre b >= 0
 * @pre 0 <= z <= 1
 */
template <typename T>
T inc_beta_dda(T a, T b, T z, T digamma_a, T digamma_ab) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> T {
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
      //// -------------------------------------------------------------------------------------
      //// Use algebraic prefactor and dependent ADL math calls for scalar and var instantiation
      const auto adl_fabs = [](const auto& val_in) {
          if constexpr (std::is_arithmetic<
                            typename std::decay<decltype(val_in)>::type>::value) {
              return std::fabs(val_in);
          } else {
              return fabs(val_in);
          }
      };
      const auto adl_log = [](const auto& val_in) {
          if constexpr (std::is_arithmetic<
                            typename std::decay<decltype(val_in)>::type>::value) {
              return std::log(val_in);
          } else {
              return log(val_in);
          }
      };
      if (b > a) {
          if ((0.1 < z && z <= 0.75 && b > 500)
              || (0.01 < z && z <= 0.1 && b > 2500)
              || (0.001 < z && z <= 0.01 && b > 1e5)) {
              return -stan::math::inc_beta_ddb(
                  b,
                  a,
                  1 - z,
                  digamma_a,
                  digamma_ab);
          }
      }
      if (z > 0.75 && a < 500) {
          return -stan::math::inc_beta_ddb(
              b,
              a,
              1 - z,
              digamma_a,
              digamma_ab);
      }
      if (z > 0.9 && a < 2500) {
          return -stan::math::inc_beta_ddb(
              b,
              a,
              1 - z,
              digamma_a,
              digamma_ab);
      }
      if (z > 0.99 && a < 1e5) {
          return -stan::math::inc_beta_ddb(
              b,
              a,
              1 - z,
              digamma_a,
              digamma_ab);
      }
      if (z > 0.999) {
          return -stan::math::inc_beta_ddb(
              b,
              a,
              1 - z,
              digamma_a,
              digamma_ab);
      }
      const double threshold = 1e-10;
      const T a_plus_b = a + b;
      const T a_plus_1 = a + 1;
      digamma_a += stan::math::inv(a);
      const T r_ab = a_plus_1 / a_plus_b;
      const T r_ab_sq = r_ab * r_ab;
      const T prefactor = r_ab_sq * r_ab;
      T sum_numer = (digamma_ab - digamma_a) * prefactor;
      T sum_denom = prefactor;
      T summand = r_ab_sq * z;
      T k = 1;
      digamma_ab += stan::math::inv(a_plus_b);
      digamma_a += stan::math::inv(a_plus_1);
      while (adl_fabs(summand) > threshold) {
          sum_numer += (digamma_ab - digamma_a) * summand;
          sum_denom += summand;
          const T apb_k = a_plus_b + k;
          const T inv_ap1_k = stan::math::inv(a_plus_1 + k);
          summand *= apb_k * inv_ap1_k * z;
          digamma_ab += stan::math::inv(apb_k);
          digamma_a += inv_ap1_k;
          k++;
          if (k > 1e5) {
              stan::math::throw_domain_error(
                  "inc_beta_dda",
                  "did not converge within 10000 iterations",
                  "",
                  "");
          }
      }
      const auto adl_inc_beta = [](
          const auto& first_val,
          const auto& second_val,
          const auto& third_val) {
          return inc_beta(
              first_val,
              second_val,
              third_val);
      };
      return adl_inc_beta(
                 a,
                 b,
                 z)
             * (adl_log(z) + sum_numer / sum_denom);
#else
  using std::fabs;
  using std::log;
  using std::pow;

  if (b > a) {
    if ((0.1 < z && z <= 0.75 && b > 500) || (0.01 < z && z <= 0.1 && b > 2500)
        || (0.001 < z && z <= 0.01 && b > 1e5)) {
      return -inc_beta_ddb(b, a, 1 - z, digamma_a, digamma_ab);
    }
  }

  if (z > 0.75 && a < 500) {
    return -inc_beta_ddb(b, a, 1 - z, digamma_a, digamma_ab);
  }
  if (z > 0.9 && a < 2500) {
    return -inc_beta_ddb(b, a, 1 - z, digamma_a, digamma_ab);
  }
  if (z > 0.99 && a < 1e5) {
    return -inc_beta_ddb(b, a, 1 - z, digamma_a, digamma_ab);
  }
  if (z > 0.999) {
    return -inc_beta_ddb(b, a, 1 - z, digamma_a, digamma_ab);
  }

  double threshold = 1e-10;

  const T a_plus_b = a + b;
  const T a_plus_1 = a + 1;

  digamma_a += inv(a);  // Need digamma(a + 1), not digamma(a);

  // Common prefactor to regularize numerator and denominator
  T prefactor = pow(a_plus_1 / a_plus_b, 3);

  T sum_numer = (digamma_ab - digamma_a) * prefactor;
  T sum_denom = prefactor;

  T summand = prefactor * z * a_plus_b / a_plus_1;

  T k = 1;
  digamma_ab += inv(a_plus_b);
  digamma_a += inv(a_plus_1);

  while (fabs(summand) > threshold) {
    sum_numer += (digamma_ab - digamma_a) * summand;
    sum_denom += summand;

    summand *= (1 + (a_plus_b) / k) * (1 + k) / (1 + a_plus_1 / k);
    digamma_ab += inv(a_plus_b + k);
    digamma_a += inv(a_plus_1 + k);
    ++k;
    summand *= z / k;

    if (k > 1e5) {
      throw_domain_error("inc_beta_dda",
                         "did not converge within 10000 iterations", "", "");
    }
  }
  return inc_beta(a, b, z) * (log(z) + sum_numer / sum_denom);
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b), decltype(z), decltype(digamma_a), decltype(digamma_ab)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inc_beta_dda>(a, b, z, digamma_a, digamma_ab)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inc_beta_dda, false>(
          [](const auto&... nico_a) { return inc_beta_dda(nico_a...); }, a, b, z, digamma_a, digamma_ab);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b), decltype(z), decltype(digamma_a), decltype(digamma_ab)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return inc_beta_dda(nico_a...); }(a, b, z, digamma_a, digamma_ab));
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
