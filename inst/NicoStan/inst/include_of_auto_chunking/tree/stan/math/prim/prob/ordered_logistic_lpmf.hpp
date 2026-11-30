#ifndef STAN_MATH_PRIM_PROB_ORDERED_LOGISTIC_LPMF_HPP
#define STAN_MATH_PRIM_PROB_ORDERED_LOGISTIC_LPMF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_array_or_scalar.hpp>
#include <stan/math/prim/fun/as_value_array_or_scalar.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/inv_logit.hpp>
#include <stan/math/prim/fun/is_integer.hpp>
#include <stan/math/prim/fun/log1p_exp.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/log1m_exp.hpp>
#endif
#include <stan/math/prim/fun/log_inv_logit_diff.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_mvt.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/fun/vector_seq_view.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <cmath>
#endif
#include <vector>

#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_1_of_autochunking_2.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup multivar_dists
 * Returns the (natural) log probability of the specified array
 * of integers given the vector of continuous locations and
 * specified cutpoints in an ordered logistic model.
 *
 * <p>Typically the continuous location
 * will be the dot product of a vector of regression coefficients
 * and a vector of predictors for the outcome
 *
  \f[
    \frac{\partial }{\partial \lambda} =
    \begin{cases}\\
    -\mathrm{logit}^{-1}(\lambda - c_1) & \mbox{if } k = 1,\\
    -(((1-e^{c_{k-1}-c_{k-2}})^{-1} - \mathrm{logit}^{-1}(c_{k-2}-\lambda)) +
    ((1-e^{c_{k-2}-c_{k-1}})^{-1} - \mathrm{logit}^{-1}(c_{k-1}-\lambda)))
    & \mathrm{if } 1 < k < K, \mathrm{and}\\
    \mathrm{logit}^{-1}(c_{K-2}-\lambda) & \mathrm{if } k = K.
    \end{cases}
  \f]

  \f[
    \frac{\partial }{\partial \lambda} =
    \begin{cases}
    -\mathrm{logit}^{-1}(\lambda - c_1) & \text{if } k = 1,\\
    -(((1-e^{c_{k-1}-c_{k-2}})^{-1} - \mathrm{logit}^{-1}(c_{k-2}-\lambda)) +
    ((1-e^{c_{k-2}-c_{k-1}})^{-1} - \mathrm{logit}^{-1}(c_{k-1}-\lambda)))
    & \text{if } 1 < k < K, \text{ and}\\
    \mathrm{logit}^{-1}(c_{K-2}-\lambda) & \text{if } k = K.
    \end{cases}
  \f]
 *
 * @tparam propto True if calculating up to a proportion.
 * @tparam T_y Y variable type (integer or array of integers).
 * @tparam T_loc Location type.
 * @tparam T_cut Cut-point type.
 * @param y Array of integers
 * @param lambda Vector of continuous location variables.
 * @param c Positive increasing vector of cutpoints.
 * @return Log probability of outcome given location and
 * cutpoints.
 * @throw std::domain_error If the outcome is not between 1 and
 * the number of cutpoints plus 2; if the cutpoint vector is
 * empty; if the cutpoint vector contains a non-positive,
 * non-finite value; or if the cutpoint vector is not sorted in
 * ascending order.
 * @throw std::invalid_argument If y and lambda are different
 * lengths.
 */
template <bool propto, typename T_y, typename T_loc, typename T_cut,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_loc, T_cut>* = nullptr>
return_type_t<T_loc, T_cut> ordered_logistic_lpmf(const T_y& y,
                                                  const T_loc& lambda,
                                                  const T_cut& c) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/ordered_logistic_lpmf.hpp: N locations more than
  ////  min(49, chunk_size); the categories read in place)
  if constexpr (::nico::chunked_functions::takes_plain_ordered_operands<T_y, T_loc, T_cut>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(math::size(lambda)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(lambda)
        && ::nico::chunked_functions::every_vector_is_a_plain_buffer(c)) {
      return ::nico::chunked_functions::ordered_logistic_lpmf_by_chunks<propto>(y, lambda, c);
    }
  }
  //// (cut SB6 (1) and (2), cdb946f3's 01:0x / 01:1x: the stop inside the body, as gumbel_lpdf's, so a call the
  ////  every_call route below takes is never stopped, and under stock's own include_summand test, so a propto all-data
  ////  call returns 0; it stood before the lambda)
  auto nico_body_of_the_call = [&]() -> return_type_t<T_loc, T_cut> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(49, chunk_size) elements)
  if constexpr (include_summand<propto, T_loc, T_cut>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("ordered_logistic_lpmf",
                                                                  static_cast<long>(math::size(lambda)));
  }
#endif

  using T_partials_return = partials_return_t<T_loc, T_cut>;
  using T_cuts_val = partials_return_t<T_cut>;
  using T_y_ref = ref_type_t<T_y>;
  using T_lambda_ref = ref_type_if_not_constant_t<T_loc>;
  using T_cut_ref = ref_type_if_not_constant_t<T_cut>;
  using Eigen::Array;
  static constexpr const char* function = "ordered_logistic";

  T_cut_ref c_ref = c;
  vector_seq_view<T_cut_ref> c_vec(c_ref);
  int N = math::size(lambda);
  int C_l = size_mvt(c);

  check_consistent_sizes(function, "Integers", y, "Locations", lambda);
  if (C_l > 1) {
    check_size_match(function, "Length of location variables ", N,
                     "Number of cutpoint vectors ", C_l);
  }

  T_y_ref y_ref = y;
  T_lambda_ref lambda_ref = lambda;

  scalar_seq_view<T_y_ref> y_seq(y_ref);

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (the block of before the one density design, left here unused: one loop over every row, its partials in a
  ////  partials_propagator on the arena, N of them each gradient; never defined, so never compiled)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    check_finite(function, "Location parameter", lambda_ref);
    if (C_l == 0 || N == 0) {
      return 0;
    }
    int K = c_vec[0].size() + 1;
    check_bounded(function, "Random variable", y_ref, 1, K);

    for (int i = 0; i < C_l; i++) {
      check_size_match(function, "One cutpoint set", c_vec[i].size(),
                       "First cutpoint set", K - 1);
      check_ordered(function, "Cut-points", c_vec[i]);
      if (K > 1) {
        const auto& c_i_val = value_of(c_vec[i]);
        if (K > 2) {
          check_finite(function, "Final cut-point", c_i_val.coeff(K - 2));
        }
        check_finite(function, "First cut-point", c_i_val.coeff(0));
      }
    }
    if constexpr (!include_summand<propto, T_loc, T_cut>::value) {
      return 0.0;
    }

    scalar_seq_view<T_lambda_ref> lam_seq(lambda_ref);
    auto ops_partials = make_partials_propagator(lambda_ref, c_ref);
    if (K == 1) {
      return ops_partials.build(0.0);
    }
    constexpr bool need_lam = !is_constant_all<T_loc>::value;
    constexpr bool need_cut = !is_constant_all<T_cut>::value;
    constexpr bool lam_is_vec = is_vector<T_loc>::value;

    double pre_l1me[50];
    double pre_inv_1m_ecd[50];
    double pre_ecd_over_1m_ecd[50];
    const bool use_pre = (C_l == 1 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(K)));
    if (use_pre && K > 2) {
      const auto& c0_val = value_of(c_vec[0]);
      for (int k = 0; k + 2 < K; k++) {
        const double diff_k = c0_val.coeff(k) - c0_val.coeff(k + 1);
        pre_l1me[k] = log1m_exp(diff_k);
        if constexpr (need_lam || need_cut) {
          const double ecd = std::exp(diff_k);
          const double inv_1m = 1.0 / (1.0 - ecd);
          pre_inv_1m_ecd[k] = inv_1m;
          pre_ecd_over_1m_ecd[k] = ecd * inv_1m;
        }
      }
    }

    double cut_grad[50];
    const bool use_cut_buf = need_cut && use_pre;
    if (use_cut_buf) {
      for (int k = 0; k < K - 1; k++) cut_grad[k] = 0.0;
    }
    const double lam_s = !lam_is_vec ? value_of(lam_seq[0]) : 0.0;
    const auto& c0_ref_val = value_of(c_vec[0]);
    double logp = 0.0;
    double sum_dlam = 0.0;
    for (int i = 0; i < N; i++) {
      const int y_i = y_seq[i];
      const double lam_i = lam_is_vec ? value_of(lam_seq[i]) : lam_s;
      const auto& c_i_val = (C_l == 1) ? c0_ref_val : value_of(c_vec[i]);
      if (y_i == 1) {
        const double cut1 = lam_i - c_i_val.coeff(0);
        const double e1 = std::exp(-std::abs(cut1));
        logp += (cut1 > 0.0 ? -cut1 : 0.0) - std::log1p(e1);
        if constexpr (need_lam || need_cut) {
          const double d2 = 1.0 - (cut1 > 0.0 ? e1 : 1.0) / (1.0 + e1);
          if constexpr (need_lam) {
            if constexpr (lam_is_vec) partials<0>(ops_partials)[i] = -d2;
            else sum_dlam -= d2;
          }
          if constexpr (need_cut) {
            if (use_cut_buf) cut_grad[0] += d2;
            else partials_vec<1>(ops_partials)[i][0] += d2;
          }
        }
      } else if (y_i == K) {
        const double cut2 = lam_i - c_i_val.coeff(K - 2);
        const double e2 = std::exp(-std::abs(cut2));
        logp += (cut2 <= 0.0 ? cut2 : 0.0) - std::log1p(e2);
        if constexpr (need_lam || need_cut) {
          const double d1 = (cut2 > 0.0 ? e2 : 1.0) / (1.0 + e2);
          if constexpr (need_lam) {
            if constexpr (lam_is_vec) partials<0>(ops_partials)[i] = d1;
            else sum_dlam += d1;
          }
          if constexpr (need_cut) {
            if (use_cut_buf) cut_grad[K - 2] -= d1;
            else partials_vec<1>(ops_partials)[i][K - 2] -= d1;
          }
        }
      } else {
        const double cut_y1 = c_i_val.coeff(y_i - 1);
        const double cut_y2 = c_i_val.coeff(y_i - 2);
        const double cut2 = lam_i - cut_y2;
        const double cut1 = lam_i - cut_y1;
        const double e1 = std::exp(-std::abs(cut1));
        const double e2 = std::exp(-std::abs(cut2));
        const double m_l1pe_cut1
            = (cut1 > 0.0 ? -cut1 : 0.0) - std::log1p(e1);
        const double m_l1pe_m_cut2
            = (cut2 <= 0.0 ? cut2 : 0.0) - std::log1p(e2);
        const double l1me
            = use_pre ? pre_l1me[y_i - 2] : log1m_exp(cut_y2 - cut_y1);
        logp += m_l1pe_m_cut2 + l1me + m_l1pe_cut1;
        if constexpr (need_lam || need_cut) {
          double inv_1m_ecd, ecd_over_1m;
          if (use_pre) {
            inv_1m_ecd = pre_inv_1m_ecd[y_i - 2];
            ecd_over_1m = pre_ecd_over_1m_ecd[y_i - 2];
          } else {
            const double ecd = std::exp(cut_y2 - cut_y1);
            inv_1m_ecd = 1.0 / (1.0 - ecd);
            ecd_over_1m = ecd * inv_1m_ecd;
          }
          const double op_e1 = 1.0 + e1;
          const double op_e2 = 1.0 + e2;
          const double inv_1pe1_1pe2 = 1.0 / (op_e1 * op_e2);
          const double d1
              = (cut2 > 0.0 ? e2 : 1.0) * op_e1 * inv_1pe1_1pe2 + ecd_over_1m;
          const double d2
              = inv_1m_ecd - (cut1 > 0.0 ? e1 : 1.0) * op_e2 * inv_1pe1_1pe2;
          if constexpr (need_lam) {
            if constexpr (lam_is_vec) partials<0>(ops_partials)[i] = d1 - d2;
            else sum_dlam += d1 - d2;
          }
          if constexpr (need_cut) {
            if (use_cut_buf) {
              cut_grad[y_i - 1] += d2;
              cut_grad[y_i - 2] -= d1;
            } else {
              partials_vec<1>(ops_partials)[i][y_i - 1] += d2;
              partials_vec<1>(ops_partials)[i][y_i - 2] -= d1;
            }
          }
        }
      }
    }
    if constexpr (need_lam && !lam_is_vec) {
      partials<0>(ops_partials)[0] += sum_dlam;
    }
    if constexpr (need_cut) {
      if (use_cut_buf) {
        for (int k = 0; k < K - 1; k++) {
          partials_vec<1>(ops_partials)[0][k] += cut_grad[k];
        }
      }
    }
    return ops_partials.build(logp);
  }
#endif

  decltype(auto) lambda_val = to_ref(as_value_array_or_scalar(lambda_ref));

  check_finite(function, "Location parameter", lambda_val);
  if (C_l == 0 || N == 0) {
    return 0;
  }
  int K = c_vec[0].size() + 1;
  check_bounded(function, "Random variable", y_ref, 1, K);

  for (int i = 0; i < C_l; i++) {
    check_size_match(function, "One cutpoint set", c_vec[i].size(),
                     "First cutpoint set", K - 1);
    check_ordered(function, "Cut-points", c_vec[i]);
    if (K > 1) {
      if (K > 2) {
        check_finite(function, "Final cut-point", c_vec[i].coeff(K - 2));
      }
      check_finite(function, "First cut-point", c_vec[i].coeff(0));
    }
  }
  if (!include_summand<propto, T_loc, T_cut>::value) {
    return 0.0;
  }

  scalar_seq_view<decltype(lambda_val)> lam_vec(lambda_val);
  T_partials_return logp(0.0);
  Array<T_cuts_val, -1, 1> cuts_y1(N), cuts_y2(N);
  for (int i = 0; i < N; i++) {
    int c = y_seq[i];
    if (c != K) {
      cuts_y1.coeffRef(i) = value_of(c_vec[i].coeff(c - 1));
    } else {
      cuts_y1.coeffRef(i) = INFINITY;
    }
    if (c != 1) {
      cuts_y2.coeffRef(i) = value_of(c_vec[i].coeff(c - 2));
    } else {
      cuts_y2.coeffRef(i) = -INFINITY;
    }
  }

  Array<T_partials_return, -1, 1> cut2 = lambda_val - cuts_y2;
  Array<T_partials_return, -1, 1> cut1 = lambda_val - cuts_y1;

  // Not immediately evaluating next two expressions benefits performance
  auto m_log_1p_exp_cut1
      = (cut1 > 0.0).select(-cut1, 0) - (-cut1.abs()).exp().log1p();
  auto m_log_1p_exp_m_cut2
      = (cut2 <= 0.0).select(cut2, 0) - (-cut2.abs()).exp().log1p();

  if (is_vector<T_y>::value) {
    Eigen::Map<const Eigen::Matrix<value_type_t<T_y>, -1, 1>> y_vec(
        y_seq.data(), y_seq.size());
    auto log1m_exp_cuts_diff = log1m_exp(cut1 - cut2);
    logp = y_vec.cwiseEqual(1)
               .select(m_log_1p_exp_cut1,
                       y_vec.cwiseEqual(K).select(m_log_1p_exp_m_cut2,
                                                  m_log_1p_exp_m_cut2
                                                      + log1m_exp_cuts_diff
                                                      + m_log_1p_exp_cut1))
               .sum();
  } else {
    if (y_seq[0] == 1) {
      logp = m_log_1p_exp_cut1.sum();
    } else if (y_seq[0] == K) {
      logp = m_log_1p_exp_m_cut2.sum();
    } else {
      logp = (m_log_1p_exp_m_cut2 + log1m_exp(cut1 - cut2).array()
              + m_log_1p_exp_cut1)
                 .sum();
    }
  }

  auto ops_partials = make_partials_propagator(lambda_ref, c_ref);
  if (!is_constant_all<T_loc, T_cut>::value) {
    Array<T_partials_return, -1, 1> exp_m_cut1 = exp(-cut1);
    Array<T_partials_return, -1, 1> exp_m_cut2 = exp(-cut2);
    Array<T_partials_return, -1, 1> exp_cuts_diff = exp(cuts_y2 - cuts_y1);
    Array<T_partials_return, -1, 1> d1
        = (cut2 > 0).select(exp_m_cut2 / (1 + exp_m_cut2), 1 / (1 + exp(cut2)))
          - exp_cuts_diff / (exp_cuts_diff - 1);
    Array<T_partials_return, -1, 1> d2
        = 1 / (1 - exp_cuts_diff)
          - (cut1 > 0).select(exp_m_cut1 / (1 + exp_m_cut1),
                              1 / (1 + exp(cut1)));
    if (!is_constant_all<T_loc>::value) {
      partials<0>(ops_partials) = d1 - d2;
    }
    if (!is_constant_all<T_cut>::value) {
      for (int i = 0; i < N; i++) {
        int c = y_seq[i];
        if (c != K) {
          partials_vec<1>(ops_partials)[i][c - 1] += d2.coeff(i);
        }
        if (c != 1) {
          partials_vec<1>(ops_partials)[i][c - 2] -= d1.coeff(i);
        }
      }
    }
  }
  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(lambda), decltype(c)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_ordered_logistic_lpmf>(y, lambda, c)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_ordered_logistic_lpmf, propto>(
          [](const auto&... nico_a) { return ordered_logistic_lpmf<propto>(nico_a...); }, y, lambda, c);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(lambda), decltype(c)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return ordered_logistic_lpmf<propto>(nico_a...); }(y, lambda, c));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_loc, typename T_cut>
return_type_t<T_loc, T_cut> ordered_logistic_lpmf(const T_y& y,
                                                  const T_loc& lambda,
                                                  const T_cut& c) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the call without propto, Stan's propto false: chunk by chunk as above, before the engine's route)
  if constexpr (::nico::chunked_functions::takes_plain_ordered_operands<T_y, T_loc, T_cut>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(math::size(lambda)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(lambda)
        && ::nico::chunked_functions::every_vector_is_a_plain_buffer(c)) {
      return ::nico::chunked_functions::ordered_logistic_lpmf_by_chunks<false>(y, lambda, c);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_loc, T_cut> {
#endif

  return ordered_logistic_lpmf<false>(y, lambda, c);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(lambda), decltype(c)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_ordered_logistic_lpmf>(y, lambda, c)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_ordered_logistic_lpmf, false>(
          [](const auto&... nico_a) { return ordered_logistic_lpmf(nico_a...); }, y, lambda, c);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(lambda), decltype(c)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return ordered_logistic_lpmf(nico_a...); }(y, lambda, c));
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
