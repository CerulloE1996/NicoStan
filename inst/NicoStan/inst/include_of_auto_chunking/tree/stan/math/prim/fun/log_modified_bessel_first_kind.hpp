// Original code derived from Boost and is distributed here
// under the Boost license (licenses/boost-license.txt)
//    Copyright (c) 2006 Xiaogang Zhang
//    Copyright (c) 2007, 2017 John Maddock
// Secondary code copyright by its author and is distributed here
// under the BSD-3 license (LICENSE.md)

#ifndef STAN_MATH_PRIM_FUN_LOG_MODIFIED_BESSEL_FIRST_KIND_HPP
#define STAN_MATH_PRIM_FUN_LOG_MODIFIED_BESSEL_FIRST_KIND_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks_declared.hpp>
namespace nico {
namespace chunked_functions {
struct log_modified_bessel_first_kind_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/is_inf.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log_sum_exp.hpp>
#include <stan/math/prim/fun/log1p.hpp>
#include <stan/math/prim/fun/log1p_exp.hpp>
#include <stan/math/prim/fun/multiply_log.hpp>
#include <stan/math/prim/fun/sqrt.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <stan/math/prim/functor/apply_scalar_binary.hpp>
#include <boost/math/tools/rational.hpp>
#include <cmath>

#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/add.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/segment.hpp>
#include <stan/math/prim/fun/to_array_1d.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#endif
namespace stan {
namespace math {

/* Log of the modified Bessel function of the first kind,
 * which is better known as the Bessel I function. See
 * modified_bessel_first_kind.hpp for the function definition.
 * The derivatives are known to be incorrect for v = 0 because a
 * simple constant 0 is returned.
 *
 * @tparam T1 type of the order (v)
 * @tparam T2 type of argument (z)
 * @param v Order, can be a non-integer but must be at least -1
 * @param z Real non-negative number
 * @throws std::domain_error if either v or z is NaN, z is
 * negative, or v is less than -1
 * @return log of Bessel I function
 */
template <typename T1, typename T2,
          require_all_stan_scalar_t<T1, T2>* = nullptr>
inline return_type_t<T1, T2, double> log_modified_bessel_first_kind(
    const T1 v, const T2 z) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<T1, T2, double> {
#endif
  check_not_nan("log_modified_bessel_first_kind", "first argument (order)", v);
  check_not_nan("log_modified_bessel_first_kind", "second argument (variable)",
                z);
  check_nonnegative("log_modified_bessel_first_kind",
                    "second argument (variable)", z);
  check_greater_or_equal("log_modified_bessel_first_kind",
                         "first argument (order)", v, -1);

  using boost::math::tools::evaluate_polynomial;
  using std::log;
  using std::pow;
  using std::sqrt;

  using T = return_type_t<T1, T2, double>;

  if (z == 0) {
    if (v == 0) {
      return 0.0;
    }
    if (v > 0) {
      return NEGATIVE_INFTY;
    }
    return INFTY;
  }
  if (is_inf(z)) {
    return z;
  }
  if (v == 0) {
    // WARNING: will not autodiff for v = 0 correctly
    // modified from Boost's bessel_i0_imp in the double precision case,
    // which refers to:
    // Modified Bessel function of the first kind of order zero
    // we use the approximating forms derived in:
    // "Rational Approximations for the Modified Bessel Function of the
    // First Kind -- I0(x) for Computations with Double Precision"
    // by Pavel Holoborodko, see
    // http://www.advanpix.com/2015/11/11/rational-approximations-for-the-modified-bessel-function-of-the-first-kind-i0-computations-double-precision
    // The actual coefficients used are [Boost's] own, and extend
    // Pavel's work to precisions other than double.

    if (z < 7.75) {
      // Bessel I0 over[10 ^ -16, 7.75]
      // Max error in interpolated form : 3.042e-18
      // Max Error found at double precision = Poly : 5.106609e-16
      //                                       Cheb : 5.239199e-16
      static constexpr double P[15]
          = {1.00000000000000000e+00, 2.49999999999999909e-01,
             2.77777777777782257e-02, 1.73611111111023792e-03,
             6.94444444453352521e-05, 1.92901234513219920e-06,
             3.93675991102510739e-08, 6.15118672704439289e-10,
             7.59407002058973446e-12, 7.59389793369836367e-14,
             6.27767773636292611e-16, 4.34709704153272287e-18,
             2.63417742690109154e-20, 1.13943037744822825e-22,
             9.07926920085624812e-25};
      return log1p_exp(multiply_log(2, z) - log(4.0)
                       + log(evaluate_polynomial(P, 0.25 * square(z))));
    }
    if (z < 500) {
      // Max error in interpolated form : 1.685e-16
      // Max Error found at double precision = Poly : 2.575063e-16
      //                                       Cheb : 2.247615e+00
      static constexpr double P[22]
          = {3.98942280401425088e-01,  4.98677850604961985e-02,
             2.80506233928312623e-02,  2.92211225166047873e-02,
             4.44207299493659561e-02,  1.30970574605856719e-01,
             -3.35052280231727022e+00, 2.33025711583514727e+02,
             -1.13366350697172355e+04, 4.24057674317867331e+05,
             -1.23157028595698731e+07, 2.80231938155267516e+08,
             -5.01883999713777929e+09, 7.08029243015109113e+10,
             -7.84261082124811106e+11, 6.76825737854096565e+12,
             -4.49034849696138065e+13, 2.24155239966958995e+14,
             -8.13426467865659318e+14, 2.02391097391687777e+15,
             -3.08675715295370878e+15, 2.17587543863819074e+15};
      return z + log(evaluate_polynomial(P, inv(z))) - multiply_log(0.5, z);
    }
    // Max error in interpolated form : 2.437e-18
    // Max Error found at double precision = Poly : 1.216719e-16
    static constexpr double P[5]
        = {3.98942280401432905e-01, 4.98677850491434560e-02,
           2.80506308916506102e-02, 2.92179096853915176e-02,
           4.53371208762579442e-02};
    return z + log(evaluate_polynomial(P, inv(z))) - multiply_log(0.5, z);
  }
  if (v == 1) {  // WARNING: will not autodiff for v = 1 correctly
    // modified from Boost's bessel_i1_imp in the double precision case
    // see credits above in the v == 0 case
    if (z < 7.75) {
      // Bessel I0 over[10 ^ -16, 7.75]
      // Max error in interpolated form: 5.639e-17
      // Max Error found at double precision = Poly: 1.795559e-16

      static constexpr double P[13]
          = {8.333333333333333803e-02, 6.944444444444341983e-03,
             3.472222222225921045e-04, 1.157407407354987232e-05,
             2.755731926254790268e-07, 4.920949692800671435e-09,
             6.834657311305621830e-11, 7.593969849687574339e-13,
             6.904822652741917551e-15, 5.220157095351373194e-17,
             3.410720494727771276e-19, 1.625212890947171108e-21,
             1.332898928162290861e-23};
      T a = square(z) * 0.25;
      T Q[3] = {1, 0.5, evaluate_polynomial(P, a)};
      return log(z) + log(evaluate_polynomial(Q, a)) - LOG_TWO;
    }
    if (z < 500) {
      // Max error in interpolated form: 1.796e-16
      // Max Error found at double precision = Poly: 2.898731e-16

      static constexpr double P[22]
          = {3.989422804014406054e-01,  -1.496033551613111533e-01,
             -4.675104253598537322e-02, -4.090895951581637791e-02,
             -5.719036414430205390e-02, -1.528189554374492735e-01,
             3.458284470977172076e+00,  -2.426181371595021021e+02,
             1.178785865993440669e+04,  -4.404655582443487334e+05,
             1.277677779341446497e+07,  -2.903390398236656519e+08,
             5.192386898222206474e+09,  -7.313784438967834057e+10,
             8.087824484994859552e+11,  -6.967602516005787001e+12,
             4.614040809616582764e+13,  -2.298849639457172489e+14,
             8.325554073334618015e+14,  -2.067285045778906105e+15,
             3.146401654361325073e+15,  -2.213318202179221945e+15};
      return z + log(evaluate_polynomial(P, inv(z))) - multiply_log(0.5, z);
    }
    // Max error in interpolated form: 1.320e-19
    // Max Error found at double precision = Poly: 7.065357e-17
    static constexpr double P[5]
        = {3.989422804014314820e-01, -1.496033551467584157e-01,
           -4.675105322571775911e-02, -4.090421597376992892e-02,
           -5.843630344778927582e-02};
    return z + log(evaluate_polynomial(P, inv(z))) - multiply_log(0.5, z);
  }
  if (z > 100) {
    // Boost does something like this in asymptotic_bessel_i_large_x
    T lim = pow((square(v) + 2.5) / (2 * z), 3) / 24;
    if (lim < (EPSILON * 10)) {
      T s = 1;
      T mu = 4 * square(v);
      T ex = 8 * z;
      T num = mu - 1;
      T denom = ex;
      s -= num / denom;
      num *= mu - 9;
      denom *= ex * 2;
      s += num / denom;
      num *= mu - 25;
      denom *= ex * 3;
      s -= num / denom;
      s = z - log(sqrt(z * TWO_PI)) + log(s);
      return s;
    }
  }

  return_type_t<T2> log_half_z = log(0.5 * z);
  return_type_t<T1> lgam = v > -1 ? lgamma(v + 1.0) : 0;
  T lcons = (2.0 + v) * log_half_z;
  T out;
  if (v > -1) {
    out = log_sum_exp(v * log_half_z - lgam, lcons - lgamma(v + 2));
    lgam += log1p(v);
  } else {
    out = lcons;
  }

  double m = 2;
  double lfac = 0;
  T old_out;
  do {
    lfac += log(m);
    lgam += log(v + m);
    lcons += 2 * log_half_z;
    old_out = out;
    out = log_sum_exp(out, lcons - lfac - lgam);  // underflows eventually
    m++;
  } while (out > old_out || out < old_out);
  return out;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(v), decltype(z)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_modified_bessel_first_kind>(v, z)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_modified_bessel_first_kind, false>(
          [](const auto&... nico_a) { return log_modified_bessel_first_kind(nico_a...); }, v, z);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(v), decltype(z)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return log_modified_bessel_first_kind(nico_a...); }(v, z));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Enables the vectorized application of the log_modified_bessel_first_kind
 * function, when the first and/or second arguments are containers.
 *
 * @tparam T1 type of first input
 * @tparam T2 type of second input
 * @param a First input
 * @param b Second input
 * @return log_modified_bessel_first_kind function applied to the two inputs.
 */
template <typename T1, typename T2, require_any_container_t<T1, T2>* = nullptr>
inline auto log_modified_bessel_first_kind(const T1& a, const T2& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut UAF3: pure-constant container call returns Stock's lazy Eigen expression directly, zero heap temp, zero UAF)
  if constexpr (stan::is_constant_all<T1, T2>::value) {
    return apply_scalar_binary(a, b, [](const auto& c, const auto& d) { return log_modified_bessel_first_kind(c, d); });
  } else {
  //// (a pair with a column of more than min(50, chunk_size) rows, read by chunks: Stan's own
  ////  log_modified_bessel_first_kind chunk by chunk, NicoStan/auto_chunking_in_var/functions/
  ////  log_modified_bessel_first_kind.hpp)
  //// (cut BK1, then BL2: BK1 took a pair of numbers only, as its partials for vars were forward mode. With BL2 the
  ////  route's adjoint members run prim's body on vars, the element's own tape, so a pair with vars is chunked again)
  // if constexpr (::nico::chunked_functions::is_a_pair_run_by_chunks<T1, T2>() && stan::is_constant_all<T1, T2>::value) {
  if constexpr (::nico::chunked_functions::is_a_pair_run_by_chunks<T1, T2>()) {
    if (::nico::chunked_functions::elementwise_of_a_pair_runs_by_chunks(a, b)) {
      return ::nico::chunked_functions::elementwise_of_a_pair_by_chunks<
          ::nico::chunked_functions::log_modified_bessel_first_kind_run_by_chunks,
          ::nico::chunked_functions::result_of_a_pair_t<T1, T2>>(a, b);
    }
  }
  auto nico_body_of_the_call = [&]() {
    //// (cut SB6 (4), the named stop as the lambda's first statement, for every operand type)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("log_modified_bessel_first_kind",
                                                                  std::max(::nico::chunked_functions::elements_of_an_operand(a),
                                                                           ::nico::chunked_functions::elements_of_an_operand(b)));
#endif
  return apply_scalar_binary(a, b, [&](const auto& c, const auto& d) {
    return log_modified_bessel_first_kind(c, d);
  });
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value
                && !std::is_same<std::decay_t<T1>, std::vector<int>>::value
                && !std::is_same<std::decay_t<T2>, std::vector<int>>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_modified_bessel_first_kind>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_modified_bessel_first_kind, false>(
          [](const auto&... nico_a) { return log_modified_bessel_first_kind(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return log_modified_bessel_first_kind(nico_a...); }(a, b));
    } else {
      using d1_t = std::decay_t<T1>;
      using d2_t = std::decay_t<T2>;
      using v_t = return_type_t<T1, T2>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using arr_t = std::vector<v_t>;
      using dvec_map_t = Eigen::Map<const Eigen::Matrix<double, -1, 1>>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      //// (cut DM3: stanc's data row and matrix, Eigen::Map of the plain double types, as the plain ones; read by .data())
      constexpr bool rv1 = std::is_same<d1_t, rv_t>::value || std::is_same<d1_t, Eigen::Matrix<double, 1, -1>>::value
                           || std::is_same<d1_t, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value;
      constexpr bool rv2 = std::is_same<d2_t, rv_t>::value || std::is_same<d2_t, Eigen::Matrix<double, 1, -1>>::value
                           || std::is_same<d2_t, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value;
      constexpr bool a1 = std::is_same<d1_t, arr_t>::value || std::is_same<d1_t, std::vector<double>>::value;
      constexpr bool a2 = std::is_same<d2_t, arr_t>::value || std::is_same<d2_t, std::vector<double>>::value;
      constexpr bool m1 = std::is_same<d1_t, mat_t>::value || std::is_same<d1_t, Eigen::Matrix<double, -1, -1>>::value
                          || std::is_same<d1_t, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value;
      constexpr bool m2 = std::is_same<d2_t, mat_t>::value || std::is_same<d2_t, Eigen::Matrix<double, -1, -1>>::value
                          || std::is_same<d2_t, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value;
      constexpr bool s1 = std::is_same<d1_t, v_t>::value || std::is_arithmetic<d1_t>::value;
      constexpr bool s2 = std::is_same<d2_t, v_t>::value || std::is_arithmetic<d2_t>::value;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value) {
        if constexpr (rv1 && rv2) {
          if (a.size() == b.size() && a.size() > 0 && ::nico::auto_chunking::buffer_can_wait(a.size())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(a.size()))) {
            vec_t res;
            if constexpr (std::is_same<d1_t, rv_t>::value && std::is_same<d2_t, rv_t>::value) res = log_modified_bessel_first_kind(to_vector(a), to_vector(b));
            else if constexpr (std::is_same<d1_t, rv_t>::value) res = log_modified_bessel_first_kind(to_vector(a), dvec_map_t(b.data(), b.size()));
            else res = log_modified_bessel_first_kind(dvec_map_t(a.data(), a.size()), to_vector(b));
            if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return transpose(res);
          }
        } else if constexpr (rv1 && s2) {
          if (a.size() > 0 && ::nico::auto_chunking::buffer_can_wait(a.size())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(a.size()))) {
            vec_t res;
            if constexpr (std::is_same<d1_t, rv_t>::value) res = log_modified_bessel_first_kind(to_vector(a), b);
            else res = log_modified_bessel_first_kind(dvec_map_t(a.data(), a.size()), b);
            if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return transpose(res);
          }
        } else if constexpr (s1 && rv2) {
          if (b.size() > 0 && ::nico::auto_chunking::buffer_can_wait(b.size())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(b.size()))) {
            vec_t res;
            if constexpr (std::is_same<d2_t, rv_t>::value) res = log_modified_bessel_first_kind(a, to_vector(b));
            else res = log_modified_bessel_first_kind(a, dvec_map_t(b.data(), b.size()));
            if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return transpose(res);
          }
        } else if constexpr (a1 && a2) {
          const Eigen::Index N = static_cast<Eigen::Index>(a.size());
          if (a.size() == b.size() && N > 0 && ::nico::auto_chunking::buffer_can_wait(N)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(N))) {
            bool ok1 = true, ok2 = true;
            if constexpr (std::is_same<d1_t, arr_t>::value) ok1 = ::nico::auto_chunking::is_a_held_op_array(a) || ::nico::auto_chunking::is_a_nuisance_array(a);
            if constexpr (std::is_same<d2_t, arr_t>::value) ok2 = ::nico::auto_chunking::is_a_held_op_array(b) || ::nico::auto_chunking::is_a_nuisance_array(b);
            if (ok1 && ok2) {
              vec_t res;
              if constexpr (std::is_same<d1_t, arr_t>::value && std::is_same<d2_t, arr_t>::value) res = log_modified_bessel_first_kind(to_vector(a), to_vector(b));
              else if constexpr (std::is_same<d1_t, arr_t>::value) res = log_modified_bessel_first_kind(to_vector(a), dvec_map_t(b.data(), N));
              else res = log_modified_bessel_first_kind(dvec_map_t(a.data(), N), to_vector(b));
              if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return to_array_1d(res);
            }
          }
        } else if constexpr (a1 && s2) {
          const Eigen::Index N = static_cast<Eigen::Index>(a.size());
          bool ok1 = true;
          if constexpr (std::is_same<d1_t, arr_t>::value) ok1 = ::nico::auto_chunking::is_a_held_op_array(a) || ::nico::auto_chunking::is_a_nuisance_array(a);
          if (ok1 && N > 0 && ::nico::auto_chunking::buffer_can_wait(N)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(N))) {
            vec_t res;
            if constexpr (std::is_same<d1_t, arr_t>::value) res = log_modified_bessel_first_kind(to_vector(a), b);
            else res = log_modified_bessel_first_kind(dvec_map_t(a.data(), N), b);
            if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return to_array_1d(res);
          }
        } else if constexpr (s1 && a2) {
          const Eigen::Index N = static_cast<Eigen::Index>(b.size());
          bool ok2 = true;
          if constexpr (std::is_same<d2_t, arr_t>::value) ok2 = ::nico::auto_chunking::is_a_held_op_array(b) || ::nico::auto_chunking::is_a_nuisance_array(b);
          if (ok2 && N > 0 && ::nico::auto_chunking::buffer_can_wait(N)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(N))) {
            vec_t res;
            if constexpr (std::is_same<d2_t, arr_t>::value) res = log_modified_bessel_first_kind(a, to_vector(b));
            else res = log_modified_bessel_first_kind(a, dvec_map_t(b.data(), N));
            if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return to_array_1d(res);
          }
        } else if constexpr (m1 && (m2 || s2)) {
          const Eigen::Index R = a.rows();
          const Eigen::Index C = a.cols();
          bool dims_ok = true;
          if constexpr (m2) dims_ok = (b.rows() == R && b.cols() == C);
          auto nico_is_mat_held = [](const auto& m_in) -> bool {
            if constexpr (std::is_same<std::decay_t<decltype(m_in)>, mat_t>::value) {
              const auto& st = reinterpret_cast<const mat_st_t&>(m_in);
              return st.nico_in_columns();
            } else { return false; }
          };
          auto nico_is_mat_rows = [](const auto& m_in) -> bool {
            if constexpr (std::is_same<std::decay_t<decltype(m_in)>, mat_t>::value) {
              return reinterpret_cast<const mat_st_t&>(m_in).nico_in_rows();
            } else { return false; }
          };
          const bool nico_any_in_rows = nico_is_mat_rows(a) || nico_is_mat_rows(b);
          const bool nico_any_mat_held = nico_is_mat_held(a) || nico_is_mat_held(b);
          if (dims_ok && R > 0 && C > 0 && !nico_any_in_rows && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_any_mat_held) && ::nico::auto_chunking::buffer_can_wait(R)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
            if (true) {
              mat_t out;
              bool nico_out_init = false;
              bool all_held = true;
              for (Eigen::Index j = 0; j < C; j++) {
                vec_t col_j;
              auto get_c1 = [&]() {
                if constexpr (std::is_same<d1_t, mat_t>::value) return col(a, static_cast<size_t>(j + 1));
                else return dvec_map_t(a.data() + j * R, R);
              };
              if constexpr (m2) {
                auto get_c2 = [&]() {
                  if constexpr (std::is_same<d2_t, mat_t>::value) return col(b, static_cast<size_t>(j + 1));
                  else return dvec_map_t(b.data() + j * R, R);
                };
                col_j = log_modified_bessel_first_kind(get_c1(), get_c2());
              } else {
                col_j = log_modified_bessel_first_kind(get_c1(), b);
              }
                if (!reinterpret_cast<const col_st_t&>(col_j).nico_holds_an_operation()) {
                  all_held = false;
                  break;
                }
                auto& out_st = reinterpret_cast<mat_st_t&>(out);
                if (!nico_out_init) {
                  out_st.nico_wait(R, C);
                  nico_out_init = true;
                }
                const std::uintptr_t h = reinterpret_cast<const col_st_t&>(col_j).nico_operation();
                ::nico::auto_chunking::operation_is_shared(h);
                ::nico::auto_chunking::a_vector_holds_the_operation(h);
                out_st.nico_hold_the_column(j, h);
              }
              if (all_held && nico_out_init) {
                return out;
              }
            }
          }
          if (dims_ok && R > 0 && C > 0 && ::nico::auto_chunking::buffer_can_wait(C)
                     && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
            bool w_ok = true;
            if constexpr (std::is_same<d1_t, mat_t>::value) w_ok = w_ok && reinterpret_cast<const mat_st_t&>(a).nico_in_rows();
            if constexpr (std::is_same<d2_t, mat_t>::value) w_ok = w_ok && reinterpret_cast<const mat_st_t&>(b).nico_in_rows();
            if (w_ok) {
              auto prep_wide = [&](const auto& m_in, mat_t& buf) {
                if constexpr (!std::is_same<std::decay_t<decltype(m_in)>, mat_t>::value) {
                  (void)::nico::auto_chunking::hold_a_constant_matrix(buf, v_t(0.0), R, C);
                  buf = add(buf, m_in);
                }
              };
              mat_t a_wbuf, b_wbuf;
              prep_wide(a, a_wbuf);
              if constexpr (m2) prep_wide(b, b_wbuf);
              if (true) {
                mat_t out;
                bool nico_out_init = false;
                bool all_held = true;
                for (Eigen::Index i = 0; i < R; i++) {
                  vec_t row_i;
                auto get_r1 = [&]() {
                  if constexpr (std::is_same<d1_t, mat_t>::value) return to_vector(row(a, static_cast<size_t>(i + 1)));
                  else return to_vector(row(a_wbuf, static_cast<size_t>(i + 1)));
                };
                if constexpr (m2) {
                  auto get_r2 = [&]() {
                    if constexpr (std::is_same<d2_t, mat_t>::value) return to_vector(row(b, static_cast<size_t>(i + 1)));
                    else return to_vector(row(b_wbuf, static_cast<size_t>(i + 1)));
                  };
                  row_i = log_modified_bessel_first_kind(get_r1(), get_r2());
                } else {
                  row_i = log_modified_bessel_first_kind(get_r1(), b);
                }
                  if (!reinterpret_cast<const col_st_t&>(row_i).nico_holds_an_operation()) {
                    all_held = false;
                    break;
                  }
                  auto& out_st = reinterpret_cast<mat_st_t&>(out);
                  if (!nico_out_init) {
                    out_st.nico_wait_in_rows(R, C);
                    nico_out_init = true;
                  }
                  const std::uintptr_t h = reinterpret_cast<const col_st_t&>(row_i).nico_operation();
                  ::nico::auto_chunking::operation_is_shared(h);
                  ::nico::auto_chunking::a_vector_holds_the_operation(h);
                  out_st.nico_hold_the_row(i, h);
                }
                if (all_held && nico_out_init) {
                  return out;
                }
              }
            }
          }
        } else if constexpr (s1 && m2) {
          const Eigen::Index R = b.rows();
          const Eigen::Index C = b.cols();
          const auto& nico_bst = reinterpret_cast<const mat_st_t&>(b);
          const bool nico_b_in_cols = nico_bst.nico_in_columns();
          const bool nico_b_in_rows = nico_bst.nico_in_rows();
          if (R > 0 && C > 0 && !nico_b_in_rows && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_b_in_cols) && ::nico::auto_chunking::buffer_can_wait(R)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
            if (true) {
              mat_t out;
              bool nico_out_init = false;
              bool all_held = true;
              for (Eigen::Index j = 0; j < C; j++) {
                vec_t col_j;
              auto get_c2 = [&]() {
                if constexpr (std::is_same<d2_t, mat_t>::value) return col(b, static_cast<size_t>(j + 1));
                else return dvec_map_t(b.data() + j * R, R);
              };
              col_j = log_modified_bessel_first_kind(a, get_c2());
                if (!reinterpret_cast<const col_st_t&>(col_j).nico_holds_an_operation()) {
                  all_held = false;
                  break;
                }
                auto& out_st = reinterpret_cast<mat_st_t&>(out);
                if (!nico_out_init) {
                  out_st.nico_wait(R, C);
                  nico_out_init = true;
                }
                const std::uintptr_t h = reinterpret_cast<const col_st_t&>(col_j).nico_operation();
                ::nico::auto_chunking::operation_is_shared(h);
                ::nico::auto_chunking::a_vector_holds_the_operation(h);
                out_st.nico_hold_the_column(j, h);
              }
              if (all_held && nico_out_init) {
                return out;
              }
            }
          }
          if (R > 0 && C > 0 && ::nico::auto_chunking::buffer_can_wait(C)
                     && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
            bool w_ok = true;
            if constexpr (std::is_same<d2_t, mat_t>::value) w_ok = reinterpret_cast<const mat_st_t&>(b).nico_in_rows();
            if (w_ok) {
              mat_t b_wbuf;
              if constexpr (!std::is_same<d2_t, mat_t>::value) {
                (void)::nico::auto_chunking::hold_a_constant_matrix(b_wbuf, v_t(0.0), R, C);
                b_wbuf = add(b_wbuf, b);
              }
              if (true) {
                mat_t out;
                bool nico_out_init = false;
                bool all_held = true;
                for (Eigen::Index i = 0; i < R; i++) {
                  vec_t row_i;
                auto get_r2 = [&]() {
                  if constexpr (std::is_same<d2_t, mat_t>::value) return to_vector(row(b, static_cast<size_t>(i + 1)));
                  else return to_vector(row(b_wbuf, static_cast<size_t>(i + 1)));
                };
                row_i = log_modified_bessel_first_kind(a, get_r2());
                  if (!reinterpret_cast<const col_st_t&>(row_i).nico_holds_an_operation()) {
                    all_held = false;
                    break;
                  }
                  auto& out_st = reinterpret_cast<mat_st_t&>(out);
                  if (!nico_out_init) {
                    out_st.nico_wait_in_rows(R, C);
                    nico_out_init = true;
                  }
                  const std::uintptr_t h = reinterpret_cast<const col_st_t&>(row_i).nico_operation();
                  ::nico::auto_chunking::operation_is_shared(h);
                  ::nico::auto_chunking::a_vector_holds_the_operation(h);
                  out_st.nico_hold_the_row(i, h);
                }
                if (all_held && nico_out_init) {
                  return out;
                }
              }
            }
          }
        }
      }
      //// (ST1: no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(a)>, std::decay_t<decltype(b)>>::value) {
        namespace ncf = ::nico::chunked_functions;
        ncf::stop_if_stans_whole_body_would_run("log_modified_bessel_first_kind", std::max(ncf::elements_of_an_operand(a), ncf::elements_of_an_operand(b)));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    using nico_plain_fb = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    using d1_t = std::decay_t<T1>;
    using d2_t = std::decay_t<T2>;
    using v_t = return_type_t<T1, T2>;
    using vec_t = Eigen::Matrix<v_t, -1, 1>;
    using rv_t = Eigen::Matrix<v_t, 1, -1>;
    using arr_t = std::vector<v_t>;
    if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value
                  && std::is_same<d1_t, std::vector<int>>::value
                  && (std::is_same<d2_t, vec_t>::value || std::is_same<d2_t, rv_t>::value
                      || std::is_same<d2_t, arr_t>::value)) {
      const Eigen::Index n = static_cast<Eigen::Index>(b.size());
      if (::nico::auto_chunking::more_than_one_chunk() && n > 0
          && static_cast<Eigen::Index>(a.size()) == n
          && ::nico::auto_chunking::buffer_can_wait(n)
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n))) {
        auto run_vec = [&](const vec_t& bv) -> vec_t {
          bool all_same = true;
          const int a0 = a[0];
          for (Eigen::Index k = 1; k < n; k++) {
            if (a[static_cast<std::size_t>(k)] != a0) { all_same = false; break; }
          }
          if (all_same) return log_modified_bessel_first_kind(static_cast<double>(a0), bv);
          //// (the integers as numbers once, chunk by chunk, in the storage made once; then ONE call of Stan's own
          ////  function on them, no pieces joined by append_row)
          double* const numbers_of_the_integers = ::nico::auto_chunking::numbers_kept_for_a_read(static_cast<long>(n));
          ::nico::auto_chunking::for_each_chunk(static_cast<long>(n), [&](const long first, const long rows) {
            for (long k = first; k < first + rows; k++) {
              numbers_of_the_integers[k] = static_cast<double>(a[static_cast<std::size_t>(k)]);
            }
          });
          return log_modified_bessel_first_kind(Eigen::Map<const Eigen::Matrix<double, -1, 1>>(numbers_of_the_integers, n), bv);
        };
        if constexpr (std::is_same<d2_t, vec_t>::value) {
          if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n)) || reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, 1, 0>&>(b).nico_holds_an_operation()) {
            return nico_plain_fb(run_vec(b));
          }
        } else if constexpr (std::is_same<d2_t, rv_t>::value) {
          if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n)) || reinterpret_cast<const Eigen::DenseStorage<v_t, -1, 1, -1, 0>&>(b).nico_holds_an_operation()) {
            return nico_plain_fb(transpose(run_vec(to_vector(b))));
          }
        } else if constexpr (std::is_same<d2_t, arr_t>::value) {
          if (::nico::auto_chunking::is_a_held_op_array(b) || ::nico::auto_chunking::is_a_nuisance_array(b)) {
            return nico_plain_fb(to_array_1d(run_vec(to_vector(b))));
          }
        }
      }
    } else if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value
                         && std::is_same<d2_t, std::vector<int>>::value
                         && (std::is_same<d1_t, vec_t>::value || std::is_same<d1_t, rv_t>::value
                             || std::is_same<d1_t, arr_t>::value)) {
      const Eigen::Index n = static_cast<Eigen::Index>(a.size());
      if (::nico::auto_chunking::more_than_one_chunk() && n > 0
          && static_cast<Eigen::Index>(b.size()) == n
          && ::nico::auto_chunking::buffer_can_wait(n)
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n))) {
        auto run_vec = [&](const vec_t& av) -> vec_t {
          bool all_same = true;
          const int b0 = b[0];
          for (Eigen::Index k = 1; k < n; k++) {
            if (b[static_cast<std::size_t>(k)] != b0) { all_same = false; break; }
          }
          if (all_same) return log_modified_bessel_first_kind(av, static_cast<double>(b0));
          //// (the integers as numbers once, chunk by chunk, in the storage made once; then ONE call of Stan's own
          ////  function on them, no pieces joined by append_row)
          double* const numbers_of_the_integers = ::nico::auto_chunking::numbers_kept_for_a_read(static_cast<long>(n));
          ::nico::auto_chunking::for_each_chunk(static_cast<long>(n), [&](const long first, const long rows) {
            for (long k = first; k < first + rows; k++) {
              numbers_of_the_integers[k] = static_cast<double>(b[static_cast<std::size_t>(k)]);
            }
          });
          return log_modified_bessel_first_kind(av, Eigen::Map<const Eigen::Matrix<double, -1, 1>>(numbers_of_the_integers, n));
        };
        if constexpr (std::is_same<d1_t, vec_t>::value) {
          if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n)) || reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, 1, 0>&>(a).nico_holds_an_operation()) {
            return nico_plain_fb(run_vec(a));
          }
        } else if constexpr (std::is_same<d1_t, rv_t>::value) {
          if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n)) || reinterpret_cast<const Eigen::DenseStorage<v_t, -1, 1, -1, 0>&>(a).nico_holds_an_operation()) {
            return nico_plain_fb(transpose(run_vec(to_vector(a))));
          }
        } else if constexpr (std::is_same<d1_t, arr_t>::value) {
          if (::nico::auto_chunking::is_a_held_op_array(a) || ::nico::auto_chunking::is_a_nuisance_array(a)) {
            return nico_plain_fb(to_array_1d(run_vec(to_vector(a))));
          }
        }
      }
    }
    return nico_plain_fb(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
  }
  }
#endif
}

}  // namespace math
}  // namespace stan

#endif
