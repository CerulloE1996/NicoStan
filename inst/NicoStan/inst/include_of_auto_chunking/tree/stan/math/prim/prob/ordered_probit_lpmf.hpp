#ifndef STAN_MATH_PRIM_PROB_ORDERED_PROBIT_LPMF_HPP
#define STAN_MATH_PRIM_PROB_ORDERED_PROBIT_LPMF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log_diff_exp.hpp>
#include <stan/math/prim/fun/log1m_exp.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size_mvt.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/prob/std_normal_lcdf.hpp>
#include <stan/math/prim/fun/vector_seq_view.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/erfc.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/log1p.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <limits>
#endif
#include <vector>
#include <cmath>

#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_1_of_autochunking_2.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

namespace stan {
namespace math {

#ifdef NICOSTAN_AUTO_CHUNKING
namespace internal {
template <bool NeedGrad>
inline void ordered_probit_std_normal_lcdf_vg(double y_dbl,
                                              double& lcdf_out,
                                              double& deriv_out) {
  using std::exp;
  using std::fabs;
  using std::log;
  using std::pow;
  const double scaled_y = y_dbl * INV_SQRT_TWO;
  const double x2 = square(scaled_y);
  static const double log_max_dbl
      = std::log(std::numeric_limits<double>::max());
  if (scaled_y > 0.0) {
    lcdf_out = log1p(-0.5 * erfc(scaled_y));
    if (!is_not_nan(lcdf_out)) {
      lcdf_out = 0.0;
    }
  } else if (scaled_y > -20.0) {
    lcdf_out = std::log(erfc(-scaled_y)) + LOG_HALF;
  } else if (10.0 * std::log(std::fabs(scaled_y)) < log_max_dbl) {
    const double x2_inv = 1.0 / x2;
    const double x4_inv = x2_inv * x2_inv;
    const double x6_inv = x4_inv * x2_inv;
    const double x8_inv = x4_inv * x4_inv;
    const double x10_inv = x8_inv * x2_inv;
    const double temp_p
        = 0.000658749161529837803157 + 0.0160837851487422766278 * x2_inv
          + 0.125781726111229246204 * x4_inv
          + 0.360344899949804439429 * x6_inv
          + 0.305326634961232344035 * x8_inv
          + 0.0163153871373020978498 * x10_inv;
    const double temp_q
        = -0.00233520497626869185443 - 0.0605183413124413191178 * x2_inv
          - 0.527905102951428412248 * x4_inv
          - 1.87295284992346047209 * x6_inv
          - 2.56852019228982242072 * x8_inv - x10_inv;
    lcdf_out = LOG_HALF + std::log(INV_SQRT_PI + (temp_p / temp_q) * x2_inv)
               - std::log(-scaled_y) - x2;
  } else {
    lcdf_out = stan::math::negative_infinity();
  }
  if constexpr (!NeedGrad) {
    deriv_out = 0.0;
    return;
  }
  double dnlcdf = 0.0;
  if (scaled_y > 2.9) {
    const double t = 1.0 / (1.0 + 0.3275911 * scaled_y);
    const double t2 = t * t;
    const double t4 = t2 * t2;
    dnlcdf = INV_SQRT_PI
             / (std::exp(x2) - 0.254829592 + 0.284496736 * t - 1.421413741 * t2
                + 1.453152027 * t2 * t - 1.061405429 * t4);
  } else if (scaled_y > 2.5) {
    const double t = scaled_y - 2.7;
    const double t2 = t * t;
    const double t4 = t2 * t2;
    dnlcdf = 0.0003849882382 - 0.002079084702 * t + 0.005229340880 * t2
             - 0.008029540137 * t2 * t + 0.008232190507 * t4
             - 0.005692364250 * t4 * t + 0.002399496363 * t4 * t2;
  } else if (scaled_y > 2.1) {
    const double t = scaled_y - 2.3;
    const double t2 = t * t;
    const double t4 = t2 * t2;
    dnlcdf = 0.002846135439 - 0.01310032351 * t + 0.02732189391 * t2
             - 0.03326906904 * t2 * t + 0.02482478940 * t4
             - 0.009883071924 * t4 * t - 0.0002771362254 * t4 * t2;
  } else if (scaled_y > 1.5) {
    const double t = scaled_y - 1.85;
    const double t2 = t * t;
    const double t4 = t2 * t2;
    dnlcdf = 0.01849212058 - 0.06876280470 * t + 0.1099906382 * t2
             - 0.09274533184 * t2 * t + 0.03543327418 * t4
             + 0.005644855518 * t4 * t - 0.01111434424 * t4 * t2;
  } else if (scaled_y > 0.8) {
    const double t = scaled_y - 1.15;
    const double t2 = t * t;
    const double t4 = t2 * t2;
    dnlcdf = 0.1585747034 - 0.3898677543 * t + 0.3515963775 * t2
             - 0.09748053605 * t2 * t - 0.04347986191 * t4
             + 0.02182506378 * t4 * t + 0.01074751427 * t4 * t2;
  } else if (scaled_y > 0.1) {
    const double t = scaled_y - 0.45;
    const double t2 = t * t;
    const double t4 = t2 * t2;
    dnlcdf = 0.6245634904 - 0.9521866949 * t + 0.3986215682 * t2
             + 0.04700850676 * t2 * t - 0.03478651979 * t4
             - 0.01772675404 * t4 * t + 0.0006577254811 * t4 * t2;
  } else if (10.0 * std::log(std::fabs(scaled_y)) < log_max_dbl) {
    const double t = 1.0 / (1.0 - 0.3275911 * scaled_y);
    const double t2 = t * t;
    const double t4 = t2 * t2;
    dnlcdf = 2.0 * INV_SQRT_PI
             / (0.254829592 * t - 0.284496736 * t2 + 1.421413741 * t2 * t
                - 1.453152027 * t4 + 1.061405429 * t4 * t);
    if (scaled_y < -29.0) {
      dnlcdf += 0.0015065154280332 * x2 - 0.3993154819705530 * scaled_y
                - 4.2919418242931700;
    } else if (scaled_y < -17.0) {
      dnlcdf += 0.0001263257217272 * x2 * scaled_y + 0.0123586859488623 * x2
                - 0.0860505264736028 * scaled_y - 1.252783383752970;
    } else if (scaled_y < -7.0) {
      dnlcdf += 0.000471585349920831 * x2 * scaled_y + 0.0296839305424034 * x2
                + 0.207402143352332 * scaled_y + 0.425316974683324;
    } else if (scaled_y < -3.9) {
      dnlcdf += -0.0006972280656443 * x2 * scaled_y + 0.0068218494628567 * x2
                + 0.0585761964460277 * scaled_y + 0.1034397670201370;
    } else if (scaled_y < -2.1) {
      dnlcdf += -0.0018742199480885 * x2 * scaled_y - 0.0097119598291202 * x2
                - 0.0170137970924080 * scaled_y - 0.0100428567412041;
    }
  } else {
    dnlcdf = stan::math::positive_infinity();
  }
  deriv_out = dnlcdf * INV_SQRT_TWO;
}
}  // namespace internal
#endif

/** \ingroup multivar_dists
 * Returns the (natural) log probability of the specified array
 * of integers given the vector of continuous locations and
 * array of specified cutpoints in an ordered probit model.
 *
 * <p>Typically the continuous location
 * will be the dot product of a vector of regression coefficients
 * and a vector of predictors for the outcome.
 *
 * @tparam propto True if calculating up to a proportion.
 * @tparam T_y Type of y variable - `int` or `std::vector<int>`.
 * @tparam T_loc Location type - Eigen vector or scalar.
 * @tparam T_cut Cut-point type - Eigen vector or a std vector of Eigen vectors.
 * @param y integer or Array of integers
 * @param lambda Location.
 * @param c Positive increasing vectors of cutpoints.
 * @return Log probability of outcome given location and
 * cutpoints.
 * @throw std::domain_error If the outcome is not between 1 and
 * the number of cutpoints plus 2; if the cutpoint vector contains a
 * non-positive or non-finite value; or if the cutpoint vector is not sorted in
 * ascending order.
 * @throw std::invalid_argument If y and lambda are different
 * lengths; if the cutpoint vector is empty; if y and the array of cutpoints are
 * of different lengths.
 */
template <bool propto, typename T_y, typename T_loc, typename T_cut>
return_type_t<T_loc, T_cut> ordered_probit_lpmf(const T_y& y,
                                                const T_loc& lambda,
                                                const T_cut& c) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/ordered_probit_lpmf.hpp: N locations of min(49, chunk_size) or more;
  ////  the categories read in place)
  if constexpr (::nico::chunked_functions::takes_plain_ordered_operands<T_y, T_loc, T_cut>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(math::size(lambda)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(lambda)
        && ::nico::chunked_functions::every_vector_is_a_plain_buffer(c)) {
      return ::nico::chunked_functions::ordered_probit_lpmf_by_chunks<propto>(y, lambda, c);
    }
  }
  //// (cut SB6 (2), cdb946f3's 01:0x: the stop inside the body, as gumbel_lpdf's, so a call the every_call route
  ////  below takes is never stopped; it stood before the lambda)
  auto nico_body_of_the_call = [&]() -> return_type_t<T_loc, T_cut> {
  //// (no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or more)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("ordered_probit_lpmf",
                                                                static_cast<long>(math::size(lambda)));
#endif

  using std::exp;
  using std::log;
  using T_lambda_ref = ref_type_t<T_loc>;
  static constexpr const char* function = "ordered_probit";

  check_nonzero_size(function, "Cut-points", c);
  int N = math::size(lambda);
  int C_l = size_mvt(c);
  vector_seq_view<T_cut> c_vec(c);
  int K = c_vec[0].size() + 1;

  check_consistent_sizes(function, "Integers", y, "Locations", lambda);
  if (C_l > 1) {
    check_size_match(function, "Length of location variables ", N,
                     "Number of cutpoint vectors ", C_l);
  }

  check_bounded(function, "Random variable", y, 1, K);
  scalar_seq_view<T_y> y_vec(y);
  check_nonzero_size(function, "First cutpoint set", c_vec[0]);
  for (int i = 0; i < size_mvt(c); ++i) {
    check_size_match(function, "One cutpoint set", K - 1, "First cutpoint set",
                     c_vec[i].size());
    check_ordered(function, "Cut-points", c_vec[i]);
    if (K > 2) {
      check_finite(function, "Final cut point", c_vec[i].coeff(K - 2));
    }
    check_finite(function, "First cut point", c_vec[i].coeff(0));
  }

  T_lambda_ref lambda_ref = lambda;
  check_finite(function, "Location parameter", lambda_ref);
  scalar_seq_view<T_lambda_ref> lambda_vec(lambda_ref);

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (the block of before the one density design, left here unused: one loop over every row, its partials in a
  ////  partials_propagator on the arena, N of them each gradient; never defined, so never compiled)
  if constexpr (std::is_same<partials_return_t<T_loc, T_cut>, double>::value) {
    if (::nico::auto_chunking::buffers_go_on_the_arena()
        && ::nico::auto_chunking::more_than_one_chunk()
        && !::nico::auto_chunking::inside_a_chunk()) {
      using T_c_ref = ref_type_t<T_cut>;
      T_c_ref c_ref = c;
      auto ops_partials = make_partials_propagator(lambda_ref, c_ref);
      constexpr bool need_grad = !is_constant_all<T_loc, T_cut>::value;
      constexpr bool lam_is_vec = is_vector<T_loc>::value;
      constexpr bool cut_is_stdvec = is_std_vector<T_cut>::value;
      const double lam_s = !lam_is_vec ? value_of(lambda_vec[0]) : 0.0;
      const auto& c0_val = value_of(c_vec[0]);
      double cut_grad[50];
      const bool use_cut_buf
          = !is_constant_all<T_cut>::value && !cut_is_stdvec && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(K));
      if (use_cut_buf) {
        for (int k = 0; k < K - 1; k++) cut_grad[k] = 0.0;
      }
      double lp = 0.0;
      double sum_dlam = 0.0;
      for (int i = 0; i < N; i++) {
        const int y_i = y_vec[i];
        const int K_i = cut_is_stdvec ? (static_cast<int>(c_vec[i].size()) + 1) : K;
        const double lam_i = lam_is_vec ? value_of(lambda_vec[i]) : lam_s;
        const auto& c_i_val = cut_is_stdvec ? value_of(c_vec[i]) : c0_val;
        if (y_i == 1) {
          const double z = c_i_val.coeff(0) - lam_i;
          double lc = 0.0, dlc = 0.0;
          internal::ordered_probit_std_normal_lcdf_vg<need_grad>(z, lc, dlc);
          lp += lc;
          if constexpr (!is_constant_all<T_loc>::value) {
            if constexpr (lam_is_vec) partials<0>(ops_partials)[i] += -dlc;
            else sum_dlam += -dlc;
          }
          if constexpr (!is_constant_all<T_cut>::value) {
            if constexpr (cut_is_stdvec) {
              partials_vec<1>(ops_partials)[i][0] += dlc;
            } else if (use_cut_buf) {
              cut_grad[0] += dlc;
            } else {
              partials<1>(ops_partials)[0] += dlc;
            }
          }
        } else if (y_i == K_i) {
          const double z = lam_i - c_i_val.coeff(K_i - 2);
          double lc = 0.0, dlc = 0.0;
          internal::ordered_probit_std_normal_lcdf_vg<need_grad>(z, lc, dlc);
          lp += lc;
          if constexpr (!is_constant_all<T_loc>::value) {
            if constexpr (lam_is_vec) partials<0>(ops_partials)[i] += dlc;
            else sum_dlam += dlc;
          }
          if constexpr (!is_constant_all<T_cut>::value) {
            if constexpr (cut_is_stdvec) {
              partials_vec<1>(ops_partials)[i][K_i - 2] += -dlc;
            } else if (use_cut_buf) {
              cut_grad[K_i - 2] += -dlc;
            } else {
              partials<1>(ops_partials)[K_i - 2] += -dlc;
            }
          }
        } else {
          const double z_hi = c_i_val.coeff(y_i - 1) - lam_i;
          const double z_lo = c_i_val.coeff(y_i - 2) - lam_i;
          double lc_hi = 0.0, dlc_hi = 0.0;
          double lc_lo = 0.0, dlc_lo = 0.0;
          internal::ordered_probit_std_normal_lcdf_vg<need_grad>(z_hi, lc_hi,
                                                      dlc_hi);
          internal::ordered_probit_std_normal_lcdf_vg<need_grad>(z_lo, lc_lo,
                                                      dlc_lo);
          lp += log_diff_exp(lc_hi, lc_lo);
          if constexpr (need_grad) {
            const double diff_lc = lc_lo - lc_hi;
            const double inv_expm1 = 1.0 / std::expm1(diff_lc);
            const double g_hi = -dlc_hi * inv_expm1;
            const double g_lo = dlc_lo * std::exp(diff_lc) * inv_expm1;
            if constexpr (!is_constant_all<T_loc>::value) {
              if constexpr (lam_is_vec) partials<0>(ops_partials)[i] += -(g_hi + g_lo);
              else sum_dlam += -(g_hi + g_lo);
            }
            if constexpr (!is_constant_all<T_cut>::value) {
              if constexpr (cut_is_stdvec) {
                partials_vec<1>(ops_partials)[i][y_i - 1] += g_hi;
                partials_vec<1>(ops_partials)[i][y_i - 2] += g_lo;
              } else if (use_cut_buf) {
                cut_grad[y_i - 1] += g_hi;
                cut_grad[y_i - 2] += g_lo;
              } else {
                partials<1>(ops_partials)[y_i - 1] += g_hi;
                partials<1>(ops_partials)[y_i - 2] += g_lo;
              }
            }
          }
        }
      }
      if constexpr (!is_constant_all<T_loc>::value && !lam_is_vec) {
        partials<0>(ops_partials)[0] += sum_dlam;
      }
      if constexpr (!is_constant_all<T_cut>::value && !cut_is_stdvec) {
        if (use_cut_buf) {
          for (int k = 0; k < K - 1; k++) {
            partials<1>(ops_partials)[k] += cut_grad[k];
          }
        }
      }
      return ops_partials.build(lp);
    }
  }
#endif

  return_type_t<T_loc, T_cut> logp_n(0.0);

  for (int i = 0; i < N; ++i) {
    int K = c_vec[i].size() + 1;

    if (y_vec[i] == 1) {
      logp_n += std_normal_lcdf(c_vec[i].coeff(0) - lambda_vec[i]);
    } else if (y_vec[i] == K) {
      logp_n += std_normal_lcdf(lambda_vec[i] - c_vec[i].coeff(K - 2));
    } else {
      logp_n += log_diff_exp(
          std_normal_lcdf(c_vec[i].coeff(y_vec[i] - 1) - lambda_vec[i]),
          std_normal_lcdf(c_vec[i].coeff(y_vec[i] - 2) - lambda_vec[i]));
    }
  }
  return logp_n;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(lambda), decltype(c)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_ordered_probit_lpmf>(y, lambda, c)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_ordered_probit_lpmf, propto>(
          [](const auto&... nico_a) { return ordered_probit_lpmf<propto>(nico_a...); }, y, lambda, c);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(lambda), decltype(c)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return ordered_probit_lpmf<propto>(nico_a...); }(y, lambda, c));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_loc, typename T_cut>
return_type_t<T_loc, T_cut> ordered_probit_lpmf(const T_y& y,
                                                const T_loc& lambda,
                                                const T_cut& c) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the call without propto, Stan's propto false: chunk by chunk as above, before the engine's route)
  if constexpr (::nico::chunked_functions::takes_plain_ordered_operands<T_y, T_loc, T_cut>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(math::size(lambda)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(lambda)
        && ::nico::chunked_functions::every_vector_is_a_plain_buffer(c)) {
      return ::nico::chunked_functions::ordered_probit_lpmf_by_chunks<false>(y, lambda, c);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_loc, T_cut> {
#endif

  return ordered_probit_lpmf<false>(y, lambda, c);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(lambda), decltype(c)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_ordered_probit_lpmf>(y, lambda, c)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_ordered_probit_lpmf, false>(
          [](const auto&... nico_a) { return ordered_probit_lpmf(nico_a...); }, y, lambda, c);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(lambda), decltype(c)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return ordered_probit_lpmf(nico_a...); }(y, lambda, c));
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
