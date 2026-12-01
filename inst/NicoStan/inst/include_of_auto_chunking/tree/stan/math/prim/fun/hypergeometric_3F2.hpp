#ifndef STAN_MATH_PRIM_FUN_HYPERGEOMETRIC_3F2_HPP
#define STAN_MATH_PRIM_FUN_HYPERGEOMETRIC_3F2_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/as_array_or_scalar.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/fabs.hpp>
#include <stan/math/prim/fun/hypergeometric_pFq.hpp>
#include <stan/math/prim/fun/sum.hpp>
#include <stan/math/prim/fun/sign.hpp>
#include <stan/math/prim/fun/value_of_rec.hpp>

namespace stan {
namespace math {
namespace internal {
template <typename Ta, typename Tb, typename Tz,
          require_all_vector_t<Ta, Tb>* = nullptr,
          require_stan_scalar_t<Tz>* = nullptr>
inline return_type_t<Ta, Tb, Tz> hypergeometric_3F2_infsum(
    const Ta& a, const Tb& b, const Tz& z, double precision = 1e-6,
    int max_steps = 1e5) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<Ta, Tb, Tz> {
#endif
  using T_return = return_type_t<Ta, Tb, Tz>;
  Eigen::Array<scalar_type_t<Ta>, 3, 1> a_array = as_array_or_scalar(a);
  Eigen::Array<scalar_type_t<Tb>, 3, 1> b_array
      = append_row(as_array_or_scalar(b), 1.0);
  check_3F2_converges("hypergeometric_3F2", a_array[0], a_array[1], a_array[2],
                      b_array[0], b_array[1], z);

  T_return t_acc = 1.0;
  T_return log_t = 0.0;
  auto log_z = log(fabs(z));
  Eigen::Array<int, 3, 1> a_signs = sign(value_of_rec(a_array));
  Eigen::Array<int, 3, 1> b_signs = sign(value_of_rec(b_array));
  int z_sign = sign(value_of_rec(z));
  int t_sign = z_sign * a_signs.prod() * b_signs.prod();

  int k = 0;
  const double log_precision = log(precision);
  while (k <= max_steps && log_t >= log_precision) {
    // Replace zero values with 1 prior to taking the log so that we accumulate
    // 0.0 rather than -inf
    const auto& abs_apk = math::fabs((a_array == 0).select(1.0, a_array));
    const auto& abs_bpk = math::fabs((b_array == 0).select(1.0, b_array));
    auto p = sum(log(abs_apk)) - sum(log(abs_bpk));
    if (p == NEGATIVE_INFTY) {
      return t_acc;
    }

    log_t += p + log_z;
    t_acc += t_sign * exp(log_t);

    if (is_inf(t_acc)) {
      throw_domain_error("hypergeometric_3F2", "sum (output)", t_acc,
                         "overflow hypergeometric function did not converge.");
    }
    k++;
    a_array += 1.0;
    b_array += 1.0;
    a_signs = sign(value_of_rec(a_array));
    b_signs = sign(value_of_rec(b_array));
    t_sign = a_signs.prod() * b_signs.prod() * t_sign;
  }
  if (k == max_steps) {
    throw_domain_error("hypergeometric_3F2", "k (internal counter)", max_steps,
                       "exceeded  iterations, hypergeometric function did not ",
                       "converge.");
  }
  return t_acc;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b), decltype(z), decltype(precision), decltype(max_steps)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_hypergeometric_3F2_infsum>(a, b, z, precision, max_steps)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_hypergeometric_3F2_infsum, false>(
          [](const auto&... nico_a) { return hypergeometric_3F2_infsum(nico_a...); }, a, b, z, precision, max_steps);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b), decltype(z), decltype(precision), decltype(max_steps)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return hypergeometric_3F2_infsum(nico_a...); }(a, b, z, precision, max_steps));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<Ta, Tb, Tz>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("hypergeometric_3F2", std::max(::nico::chunked_functions::elements_of_an_operand(a), ::nico::chunked_functions::elements_of_an_operand(b)));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}
}  // namespace internal

/**
 * Hypergeometric function (3F2).
 *
 * Function reference: http://dlmf.nist.gov/16.2
 *
 * \f[
 *   _3F_2 \left(
 *     \begin{matrix}a_1 a_2 a[2] \\ b_1 b_2\end{matrix}; z
 *     \right) = \sum_k=0^\infty
 * \frac{(a_1)_k(a_2)_k(a_3)_k}{(b_1)_k(b_2)_k}\frac{z^k}{k!} \f]
 *
 * Where $(a_1)_k$ is an upper shifted factorial.
 *
 * Calculate the hypergeometric function (3F2) as the power series
 * directly to within <code>precision</code> or until
 * <code>max_steps</code> terms.
 *
 * This function does not have a closed form but will converge if:
 *   - <code>|z|</code> is less than 1
 *   - <code>|z|</code> is equal to one and <code>b[0] + b[1] < a[0] + a[1] +
 * a[2]</code> This function is a rational polynomial if
 *   - <code>a[0]</code>, <code>a[1]</code>, or <code>a[2]</code> is a
 *     non-positive integer
 * This function can be treated as a rational polynomial if
 *   - <code>b[0]</code> or <code>b[1]</code> is a non-positive integer
 *     and the series is terminated prior to the final term.
 *
 * @tparam Ta type of Eigen/Std vector 'a' arguments
 * @tparam Tb type of Eigen/Std vector 'b' arguments
 * @tparam Tz type of z argument
 * @param[in] a Always called with a[1] > 1, a[2] <= 0
 * @param[in] b Always called with int b[0] < |a[2]|,  <= 1)
 * @param[in] z z (is always called with 1 from beta binomial cdfs)
 * @param[in] precision precision of the infinite sum. defaults to 1e-6
 * @param[in] max_steps number of steps to take. defaults to 1e5
 * @return The 3F2 generalized hypergeometric function applied to the
 *  arguments {a1, a2, a3}, {b1, b2}
 */
template <typename Ta, typename Tb, typename Tz,
          require_all_vector_t<Ta, Tb>* = nullptr,
          require_stan_scalar_t<Tz>* = nullptr>
inline auto hypergeometric_3F2(const Ta& a, const Tb& b, const Tz& z) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif
  check_3F2_converges("hypergeometric_3F2", a[0], a[1], a[2], b[0], b[1], z);
  // Boost's pFq throws convergence errors in some cases, fallback to naive
  // infinite-sum approach (tests pass for these)
  if (z == 1.0 && (sum(b) - sum(a)) < 0.0) {
    return internal::hypergeometric_3F2_infsum(a, b, z);
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut H3F2: Eigen columns go to pFq as they are, which reads them in place (hypergeometric_pFq.hpp
  ////  numbers_in_place); stock's to_vector below made a heap column of 3 and of 2 each call, the same numbers)
  if constexpr (is_eigen_col_vector<Ta>::value && is_eigen_col_vector<Tb>::value) {
    return hypergeometric_pFq(a, b, z);
  }
#endif
  return hypergeometric_pFq(to_vector(a), to_vector(b), z);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b), decltype(z)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_hypergeometric_3F2>(a, b, z)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_hypergeometric_3F2, false>(
          [](const auto&... nico_a) { return hypergeometric_3F2(nico_a...); }, a, b, z);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b), decltype(z)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return hypergeometric_3F2(nico_a...); }(a, b, z));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<Ta, Tb, Tz>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("hypergeometric_3F2", std::max(::nico::chunked_functions::elements_of_an_operand(a), ::nico::chunked_functions::elements_of_an_operand(b)));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Hypergeometric function (3F2).
 *
 * Overload for initializer_list inputs
 *
 * @tparam Ta type of scalar 'a' arguments
 * @tparam Tb type of scalar 'b' arguments
 * @tparam Tz type of z argument
 * @param[in] a Always called with a[1] > 1, a[2] <= 0
 * @param[in] b Always called with int b[0] < |a[2]|,  <= 1)
 * @param[in] z z (is always called with 1 from beta binomial cdfs)
 * @param[in] precision precision of the infinite sum. defaults to 1e-6
 * @param[in] max_steps number of steps to take. defaults to 1e5
 * @return The 3F2 generalized hypergeometric function applied to the
 *  arguments {a1, a2, a3}, {b1, b2}
 */
template <typename Ta, typename Tb, typename Tz,
          require_all_stan_scalar_t<Ta, Tb, Tz>* = nullptr>
inline auto hypergeometric_3F2(const std::initializer_list<Ta>& a,
                               const std::initializer_list<Tb>& b,
                               const Tz& z) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut H3F2: a 3F2 is always of 3 and 2 numbers: the lists' own contiguous numbers are viewed as Eigen columns
  ////  and given to the vector overload above, nothing made; stock's two std::vector below are made only for any other
  ////  sizes, whose own error it then gives)
  if (a.size() == 3 && b.size() == 2) {
    return hypergeometric_3F2(Eigen::Map<const Eigen::Matrix<Ta, 3, 1>>(a.begin()),
                              Eigen::Map<const Eigen::Matrix<Tb, 2, 1>>(b.begin()), z);
  }
#endif
  return hypergeometric_3F2(std::vector<Ta>(a), std::vector<Tb>(b), z);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b), decltype(z)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_hypergeometric_3F2>(a, b, z)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_hypergeometric_3F2, false>(
          [](const auto&... nico_a) { return hypergeometric_3F2(nico_a...); }, a, b, z);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b), decltype(z)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return hypergeometric_3F2(nico_a...); }(a, b, z));
    } else {
      //// (no stop here: Stan's own body is one call of the vector overload above, which holds its own stop)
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
