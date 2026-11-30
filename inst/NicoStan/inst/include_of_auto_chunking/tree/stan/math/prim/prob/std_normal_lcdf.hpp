#ifndef STAN_MATH_PRIM_PROB_STD_NORMAL_LCDF_HPP
#define STAN_MATH_PRIM_PROB_STD_NORMAL_LCDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/erf.hpp>
#include <stan/math/prim/fun/erfc.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log1p.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>
#include <limits>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_3_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

template <
    typename T_y,
    require_all_not_nonscalar_prim_or_rev_kernel_expression_t<T_y>* = nullptr>
inline return_type_t<T_y> std_normal_lcdf(const T_y& y) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/std_normal_lcdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(stan::math::size(y)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)) {
      return ::nico::chunked_functions::std_normal_lcdf_by_chunks(y);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y> {
#endif

  using T_partials_return = partials_return_t<T_y>;
  using std::exp;
  using std::fabs;
  using std::log;
  using std::pow;
  using T_y_ref = ref_type_t<T_y>;
  static constexpr const char* function = "std_normal_lcdf";
  T_y_ref y_ref = y;
  check_not_nan(function, "Random variable", y_ref);

  if (size_zero(y)) {
    return 0;
  }

  T_partials_return lcdf(0.0);
  auto ops_partials = make_partials_propagator(y_ref);

  scalar_seq_view<T_y_ref> y_vec(y_ref);
  size_t N = stan::math::size(y);

#if 0
  //// (the earlier whole-vector block, switched off and kept: it ran after the N partials of
  ////  make_partials_propagator were made during sampling)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    constexpr bool y_is_vec = is_vector<T_y>::value;
    const T_partials_return log_max_dbl
        = std::log(std::numeric_limits<T_partials_return>::max());
    T_partials_return sum_dy(0.0);
    for (size_t n = 0; n < N; n++) {
      const T_partials_return y_dbl = y_vec.val(n);
      const T_partials_return scaled_y = y_dbl * INV_SQRT_TWO;
      const T_partials_return x2 = scaled_y * scaled_y;

      if (scaled_y > 0.0) {
        lcdf += log1p(-0.5 * erfc(scaled_y));
        if (!is_not_nan(lcdf)) {
          lcdf = 0;
        }
      } else if (scaled_y > -20.0) {
        lcdf += std::log(erfc(-scaled_y)) + LOG_HALF;
      } else if (10.0 * std::log(std::fabs(scaled_y)) < log_max_dbl) {
        const T_partials_return x2_inv = 1.0 / x2;
        const T_partials_return x4_inv = x2_inv * x2_inv;
        const T_partials_return x6_inv = x4_inv * x2_inv;
        const T_partials_return x8_inv = x4_inv * x4_inv;
        const T_partials_return x10_inv = x8_inv * x2_inv;
        const T_partials_return temp_p
            = 0.000658749161529837803157 + 0.0160837851487422766278 * x2_inv
              + 0.125781726111229246204 * x4_inv
              + 0.360344899949804439429 * x6_inv
              + 0.305326634961232344035 * x8_inv
              + 0.0163153871373020978498 * x10_inv;
        const T_partials_return temp_q
            = -0.00233520497626869185443 - 0.0605183413124413191178 * x2_inv
              - 0.527905102951428412248 * x4_inv
              - 1.87295284992346047209 * x6_inv
              - 2.56852019228982242072 * x8_inv - x10_inv;
        lcdf += LOG_HALF + std::log(INV_SQRT_PI + (temp_p / temp_q) * x2_inv)
                - std::log(-scaled_y) - x2;
      } else {
        lcdf = stan::math::negative_infinity();
      }

      if constexpr (!is_constant_all<T_y>::value) {
        T_partials_return dnlcdf = 0.0;
        if (scaled_y > 2.9) {
          const T_partials_return t = 1.0 / (1.0 + 0.3275911 * scaled_y);
          const T_partials_return t2 = t * t;
          const T_partials_return t4 = t2 * t2;
          dnlcdf = INV_SQRT_PI
                   / (std::exp(x2) - 0.254829592 + 0.284496736 * t
                      - 1.421413741 * t2 + 1.453152027 * t2 * t
                      - 1.061405429 * t4);
        } else if (scaled_y > 2.5) {
          const T_partials_return t = scaled_y - 2.7;
          const T_partials_return t2 = t * t;
          const T_partials_return t4 = t2 * t2;
          dnlcdf = 0.0003849882382 - 0.002079084702 * t + 0.005229340880 * t2
                   - 0.008029540137 * t2 * t + 0.008232190507 * t4
                   - 0.005692364250 * t4 * t + 0.002399496363 * t4 * t2;
        } else if (scaled_y > 2.1) {
          const T_partials_return t = scaled_y - 2.3;
          const T_partials_return t2 = t * t;
          const T_partials_return t4 = t2 * t2;
          dnlcdf = 0.002846135439 - 0.01310032351 * t + 0.02732189391 * t2
                   - 0.03326906904 * t2 * t + 0.02482478940 * t4
                   - 0.009883071924 * t4 * t - 0.0002771362254 * t4 * t2;
        } else if (scaled_y > 1.5) {
          const T_partials_return t = scaled_y - 1.85;
          const T_partials_return t2 = t * t;
          const T_partials_return t4 = t2 * t2;
          dnlcdf = 0.01849212058 - 0.06876280470 * t + 0.1099906382 * t2
                   - 0.09274533184 * t2 * t + 0.03543327418 * t4
                   + 0.005644855518 * t4 * t - 0.01111434424 * t4 * t2;
        } else if (scaled_y > 0.8) {
          const T_partials_return t = scaled_y - 1.15;
          const T_partials_return t2 = t * t;
          const T_partials_return t4 = t2 * t2;
          dnlcdf = 0.1585747034 - 0.3898677543 * t + 0.3515963775 * t2
                   - 0.09748053605 * t2 * t - 0.04347986191 * t4
                   + 0.02182506378 * t4 * t + 0.01074751427 * t4 * t2;
        } else if (scaled_y > 0.1) {
          const T_partials_return t = scaled_y - 0.45;
          const T_partials_return t2 = t * t;
          const T_partials_return t4 = t2 * t2;
          dnlcdf = 0.6245634904 - 0.9521866949 * t + 0.3986215682 * t2
                   + 0.04700850676 * t2 * t - 0.03478651979 * t4
                   - 0.01772675404 * t4 * t + 0.0006577254811 * t4 * t2;
        } else if (10.0 * std::log(std::fabs(scaled_y)) < log_max_dbl) {
          const T_partials_return t = 1.0 / (1.0 - 0.3275911 * scaled_y);
          const T_partials_return t2 = t * t;
          const T_partials_return t4 = t2 * t2;
          dnlcdf = 2.0 * INV_SQRT_PI
                   / (0.254829592 * t - 0.284496736 * t2 + 1.421413741 * t2 * t
                      - 1.453152027 * t4 + 1.061405429 * t4 * t);
          if (scaled_y < -29.0) {
            dnlcdf += 0.0015065154280332 * x2 - 0.3993154819705530 * scaled_y
                      - 4.2919418242931700;
          } else if (scaled_y < -17.0) {
            dnlcdf += 0.0001263257217272 * x2 * scaled_y
                      + 0.0123586859488623 * x2 - 0.0860505264736028 * scaled_y
                      - 1.252783383752970;
          } else if (scaled_y < -7.0) {
            dnlcdf += 0.000471585349920831 * x2 * scaled_y
                      + 0.0296839305424034 * x2 + 0.207402143352332 * scaled_y
                      + 0.425316974683324;
          } else if (scaled_y < -3.9) {
            dnlcdf += -0.0006972280656443 * x2 * scaled_y
                      + 0.0068218494628567 * x2 + 0.0585761964460277 * scaled_y
                      + 0.1034397670201370;
          } else if (scaled_y < -2.1) {
            dnlcdf += -0.0018742199480885 * x2 * scaled_y
                      - 0.0097119598291202 * x2 - 0.0170137970924080 * scaled_y
                      - 0.0100428567412041;
          }
        } else {
          dnlcdf = stan::math::positive_infinity();
        }
        if constexpr (y_is_vec) {
          partials<0>(ops_partials)[n] += dnlcdf * INV_SQRT_TWO;
        } else {
          sum_dy += dnlcdf * INV_SQRT_TWO;
        }
      }
    }
    if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
      partials<0>(ops_partials)[0] += sum_dy;
    }
    return ops_partials.build(lcdf);
  }
#endif

  for (size_t n = 0; n < N; n++) {
    const T_partials_return y_dbl = y_vec.val(n);
    const T_partials_return scaled_y = y_dbl * INV_SQRT_TWO;
    const T_partials_return x2 = square(scaled_y);

    // Rigorous numerical approximations are applied here to deal with values
    // of |scaled_y|>>0. This is needed to deal with rare base-rate
    // logistic regression problems where it is useful to use an alternative
    // link function instead.
    //
    // use erfc() instead of erf() in order to retain precision
    // since for x>0 erfc()->0
    if (scaled_y > 0.0) {
      // CDF(x) = 1/2 + 1/2erf(x) = 1 - 1/2erfc(x)
      lcdf += log1p(-0.5 * erfc(scaled_y));
      if (!is_not_nan(lcdf)) {
        lcdf = 0;
      }
    } else if (scaled_y > -20.0) {
      // CDF(x) = 1/2 - 1/2erf(-x) = 1/2erfc(-x)
      lcdf += log(erfc(-scaled_y)) + LOG_HALF;
    } else if (10.0 * log(fabs(scaled_y))
               < log(std::numeric_limits<T_partials_return>::max())) {
      // entering territory where erfc(-x)~0
      // need to use direct numerical approximation of lcdf instead
      // the following based on W. J. Cody, Math. Comp. 23(107):631-638 (1969)
      // CDF(x) = 1/2erfc(-x)
      const T_partials_return x4 = pow(scaled_y, 4);
      const T_partials_return x6 = pow(scaled_y, 6);
      const T_partials_return x8 = pow(scaled_y, 8);
      const T_partials_return x10 = pow(scaled_y, 10);
      const T_partials_return temp_p
          = 0.000658749161529837803157 + 0.0160837851487422766278 / x2
            + 0.125781726111229246204 / x4 + 0.360344899949804439429 / x6
            + 0.305326634961232344035 / x8 + 0.0163153871373020978498 / x10;
      const T_partials_return temp_q
          = -0.00233520497626869185443 - 0.0605183413124413191178 / x2
            - 0.527905102951428412248 / x4 - 1.87295284992346047209 / x6
            - 2.56852019228982242072 / x8 - 1.0 / x10;
      lcdf += LOG_HALF + log(INV_SQRT_PI + (temp_p / temp_q) / x2)
              - log(-scaled_y) - x2;
    } else {
      // scaled_y^10 term will overflow
      lcdf = stan::math::negative_infinity();
    }

    if (!is_constant_all<T_y>::value) {
      // compute partial derivatives
      // based on analytic form given by:
      // dln(CDF)/dx = exp(-x^2)/(sqrt(pi)*(1/2+erf(x)/2)
      T_partials_return dnlcdf = 0.0;
      T_partials_return t = 0.0;
      T_partials_return t2 = 0.0;
      T_partials_return t4 = 0.0;

      // calculate using piecewise function
      // (due to instability / inaccuracy in the various approximations)
      if (scaled_y > 2.9) {
        // approximation derived from Abramowitz and Stegun (1964) 7.1.26
        t = 1.0 / (1.0 + 0.3275911 * scaled_y);
        t2 = square(t);
        t4 = pow(t, 4);
        dnlcdf = INV_SQRT_PI
                 / (exp(x2) - 0.254829592 + 0.284496736 * t - 1.421413741 * t2
                    + 1.453152027 * t2 * t - 1.061405429 * t4);
      } else if (scaled_y > 2.5) {
        // in the trouble area where all of the standard numerical
        // approximations are unstable - bridge the gap using Taylor
        // expansions of the analytic function
        // use Taylor expansion centred around x=2.7
        t = scaled_y - 2.7;
        t2 = square(t);
        t4 = pow(t, 4);
        dnlcdf = 0.0003849882382 - 0.002079084702 * t + 0.005229340880 * t2
                 - 0.008029540137 * t2 * t + 0.008232190507 * t4
                 - 0.005692364250 * t4 * t + 0.002399496363 * pow(t, 6);
      } else if (scaled_y > 2.1) {
        // use Taylor expansion centred around x=2.3
        t = scaled_y - 2.3;
        t2 = square(t);
        t4 = pow(t, 4);
        dnlcdf = 0.002846135439 - 0.01310032351 * t + 0.02732189391 * t2
                 - 0.03326906904 * t2 * t + 0.02482478940 * t4
                 - 0.009883071924 * t4 * t - 0.0002771362254 * pow(t, 6);
      } else if (scaled_y > 1.5) {
        // use Taylor expansion centred around x=1.85
        t = scaled_y - 1.85;
        t2 = square(t);
        t4 = pow(t, 4);
        dnlcdf = 0.01849212058 - 0.06876280470 * t + 0.1099906382 * t2
                 - 0.09274533184 * t2 * t + 0.03543327418 * t4
                 + 0.005644855518 * t4 * t - 0.01111434424 * pow(t, 6);
      } else if (scaled_y > 0.8) {
        // use Taylor expansion centred around x=1.15
        t = scaled_y - 1.15;
        t2 = square(t);
        t4 = pow(t, 4);
        dnlcdf = 0.1585747034 - 0.3898677543 * t + 0.3515963775 * t2
                 - 0.09748053605 * t2 * t - 0.04347986191 * t4
                 + 0.02182506378 * t4 * t + 0.01074751427 * pow(t, 6);
      } else if (scaled_y > 0.1) {
        // use Taylor expansion centred around x=0.45
        t = scaled_y - 0.45;
        t2 = square(t);
        t4 = pow(t, 4);
        dnlcdf = 0.6245634904 - 0.9521866949 * t + 0.3986215682 * t2
                 + 0.04700850676 * t2 * t - 0.03478651979 * t4
                 - 0.01772675404 * t4 * t + 0.0006577254811 * pow(t, 6);
      } else if (10.0 * log(fabs(scaled_y))
                 < log(std::numeric_limits<T_partials_return>::max())) {
        // approximation derived from Abramowitz and Stegun (1964) 7.1.26
        // use fact that erf(x)=-erf(-x)
        // Abramowitz and Stegun define this for -inf<x<0 but seems to be
        // accurate for -inf<x<0.1
        t = 1.0 / (1.0 - 0.3275911 * scaled_y);
        t2 = square(t);
        t4 = pow(t, 4);
        dnlcdf = 2.0 * INV_SQRT_PI
                 / (0.254829592 * t - 0.284496736 * t2 + 1.421413741 * t2 * t
                    - 1.453152027 * t4 + 1.061405429 * t4 * t);
        // check if we need to add a correction term
        // (from cubic fit of residuals)
        if (scaled_y < -29.0) {
          dnlcdf += 0.0015065154280332 * x2 - 0.3993154819705530 * scaled_y
                    - 4.2919418242931700;
        } else if (scaled_y < -17.0) {
          dnlcdf += 0.0001263257217272 * x2 * scaled_y + 0.0123586859488623 * x2
                    - 0.0860505264736028 * scaled_y - 1.252783383752970;
        } else if (scaled_y < -7.0) {
          dnlcdf += 0.000471585349920831 * x2 * scaled_y
                    + 0.0296839305424034 * x2 + 0.207402143352332 * scaled_y
                    + 0.425316974683324;
        } else if (scaled_y < -3.9) {
          dnlcdf += -0.0006972280656443 * x2 * scaled_y
                    + 0.0068218494628567 * x2 + 0.0585761964460277 * scaled_y
                    + 0.1034397670201370;
        } else if (scaled_y < -2.1) {
          dnlcdf += -0.0018742199480885 * x2 * scaled_y
                    - 0.0097119598291202 * x2 - 0.0170137970924080 * scaled_y
                    - 0.0100428567412041;
        }
      } else {
        dnlcdf = stan::math::positive_infinity();
      }

      if (!is_constant_all<T_y>::value) {
        partials<0>(ops_partials)[n] += dnlcdf * INV_SQRT_TWO;
      }
    }
  }

  return ops_partials.build(lcdf);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_std_normal_lcdf>(y)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_std_normal_lcdf, false>(
          [](const auto&... nico_a) { return std_normal_lcdf(nico_a...); }, y);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return std_normal_lcdf(nico_a...); }(y));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(y)>>::value) {
        namespace ncf = ::nico::chunked_functions;
        ncf::stop_if_stans_whole_body_would_run("std_normal_lcdf", ncf::elements_of_an_operand(y));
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
