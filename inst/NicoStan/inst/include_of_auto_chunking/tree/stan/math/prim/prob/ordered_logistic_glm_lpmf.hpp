#ifndef STAN_MATH_PRIM_PROB_ORDERED_LOGISTIC_GLM_LPMF_HPP
#define STAN_MATH_PRIM_PROB_ORDERED_LOGISTIC_GLM_LPMF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_1_of_autochunking_2.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <algorithm>
#include <stdexcept>
#include <type_traits>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/as_array_or_scalar.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/isfinite.hpp>
#include <stan/math/prim/fun/log1m_exp.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>

namespace stan {
namespace math {


/** \ingroup multivar_dists
 * Returns the log PMF of the ordinal regression Generalized Linear Model
 * (GLM). This is equivalent to and faster than ordered_logistic_lpmf(y, x *
 * beta, cuts).
 *
 * @tparam T_y type of integer vector of classes. It can be either
 * `std::vector<int>` or `int`.
 * @tparam T_x type of the matrix of independent variables (features)
 * @tparam T_beta type of the vector of weights
 * @tparam T_cuts type of the vector of cutpoints
 *
 * @param y a scalar or vector of classes. If it is a scalar it will be
 * broadcast - used for all instances. Values should be between 1 and number
 * of classes, including endpoints.
 * @param x design matrix or row vector. If it is a row vector it will be
 * broadcast - used for all instances.
 * @param beta weight vector
 * @param cuts cutpoints vector
 * @return log probability
 * @throw std::domain_error If any class is not between 1 and
 * the number of cutpoints plus 2 or if the cutpoint vector is not sorted in
 * ascending order or any input is not finite
 * @throw std::invalid_argument if container sizes mismatch.
 */
template <bool propto, typename T_y, typename T_x, typename T_beta,
          typename T_cuts, require_matrix_t<T_x>* = nullptr,
          require_all_col_vector_t<T_beta, T_cuts>* = nullptr>
return_type_t<T_x, T_beta, T_cuts> ordered_logistic_glm_lpmf(
    const T_y& y, const T_x& x, const T_beta& beta, const T_cuts& cuts) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/ordered_logistic_glm_lpmf.hpp: rows of x more than
  ////  min(50, chunk_size); the categories and x read in place. Agent 1's entry, as it is in
  ////  /tmp/chat_d_task1/stan_functions/agent_1/overlay/stan/math/prim/prob/ordered_logistic_glm_lpmf.hpp)
  if constexpr (::nico::chunked_functions::takes_plain_ordered_glm_operands<T_y, T_x, T_beta, T_cuts>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.rows()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(beta)
        && ::nico::chunked_functions::rows_are_read_by_chunks(cuts)) {
      return ::nico::chunked_functions::ordered_logistic_glm_lpmf_by_chunks<propto>(y, x, beta, cuts);
    }
  }
  //// (cut SB6 (1) and (2), cdb946f3's 01:0x / 01:1x: the stop inside the body, as gumbel_lpdf's, so a call the
  ////  every_call route below takes is never stopped, and under stock's own include_summand test (:119), so a propto
  ////  all-data call returns 0; it stood before the lambda)
  auto nico_body_of_the_call = [&]() -> return_type_t<T_x, T_beta, T_cuts> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  //// (the count of the stop is x's total elements, x.size() = N K, not its rows)
  if constexpr (include_summand<propto, T_x, T_beta, T_cuts>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("ordered_logistic_glm_lpmf",
                                                                  static_cast<long>(x.size()));
  }
#endif

  using Eigen::Array;
  using Eigen::Matrix;
  using std::exp;
  using std::isfinite;
  constexpr int T_x_rows = T_x::RowsAtCompileTime;
  using T_cuts_partials = partials_return_t<T_cuts>;
  using T_xbeta_partials = partials_return_t<T_x, T_beta>;
  using T_partials_return = partials_return_t<T_y, T_x, T_beta, T_cuts>;
  typedef typename std::conditional_t<
      T_x_rows == 1, T_xbeta_partials,
      Eigen::Matrix<T_xbeta_partials, -1, 1>>
      T_location;
  using T_y_ref = ref_type_t<T_y>;
  using T_x_ref = ref_type_if_not_constant_t<T_x>;
  using T_beta_ref = ref_type_if_not_constant_t<T_beta>;
  using T_cuts_ref = ref_type_if_not_constant_t<T_cuts>;

  const size_t N_instances = T_x_rows == 1 ? stan::math::size(y) : x.rows();
  const size_t N_attributes = x.cols();
  const size_t N_classes = stan::math::size(cuts) + 1;

  static constexpr const char* function = "ordered_logistic_glm_lpmf";
  check_consistent_size(function, "Vector of dependent variables", y,
                        N_instances);
  check_consistent_size(function, "Weight vector", beta, N_attributes);
  T_y_ref y_ref = y;
  T_cuts_ref cuts_ref = cuts;
  const auto& cuts_val = value_of(cuts_ref);
  const auto& cuts_val_vec = to_ref(as_column_vector_or_scalar(cuts_val));
  check_bounded(function, "Vector of dependent variables", y_ref, 1, N_classes);
  check_ordered(function, "Cut-points", cuts_val_vec);
  if (N_classes > 1) {
    if (N_classes > 2) {
      check_finite(function, "Final cut-point", cuts_val_vec[N_classes - 2]);
    }
    check_finite(function, "First cut-point", cuts_val_vec[0]);
  }

  if (size_zero(y, cuts)) {
    return 0;
  }
  if (!include_summand<propto, T_x, T_beta, T_cuts>::value) {
    return 0;
  }

  T_x_ref x_ref = x;
  T_beta_ref beta_ref = beta;

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (NicoStan, 25 Nov: the old fixed 32-row block, with its whole-size partials made in the call, is removed. This
  ////  tree has no chunked route for this function yet (one is in
  ////  /tmp/chat_d_task1/stan_functions/agent_1/overlay, not merged here), so above min(50, chunk_size) rows during an
  ////  evaluation a named error, never Stan's whole-size body, his rules B03 / G04. The copy of this file before the
  ////  edit is in /tmp/chat_d_task1/stan_functions/fixed_width_part_0_copies_of_the_31_files_before_the_edits_25_Nov)
  if constexpr (!is_constant_all<T_x, T_beta, T_cuts>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(N_instances))) {
      throw std::domain_error(
          "auto-chunking: ordered_logistic_glm_lpmf of more than min(50, chunk_size) rows cannot run by chunks yet");
    }
  }
#endif

  const auto& x_val = to_ref_if<!is_constant<T_beta>::value>(value_of(x_ref));
  const auto& beta_val = value_of(beta_ref);

  const auto& beta_val_vec = to_ref_if<!is_constant<T_x>::value>(
      as_column_vector_or_scalar(beta_val));

  scalar_seq_view<T_y_ref> y_seq(y_ref);
  Array<T_cuts_partials, -1, 1> cuts_y1(N_instances), cuts_y2(N_instances);
  for (int i = 0; i < N_instances; i++) {
    int c = y_seq[i];
    if (c != N_classes) {
      cuts_y1.coeffRef(i) = cuts_val_vec.coeff(c - 1);
    } else {
      cuts_y1.coeffRef(i) = INFINITY;
    }
    if (c != 1) {
      cuts_y2.coeffRef(i) = cuts_val_vec.coeff(c - 2);
    } else {
      cuts_y2.coeffRef(i) = -INFINITY;
    }
  }

  T_location location = x_val * beta_val_vec;
  if (!isfinite(sum(location))) {
    check_finite(function, "Weight vector", beta);
    check_finite(function, "Matrix of independent variables", x);
  }

  Array<T_partials_return, -1, 1> cut2
      = as_array_or_scalar(location) - cuts_y2;
  Array<T_partials_return, -1, 1> cut1
      = as_array_or_scalar(location) - cuts_y1;

  // Not immediately evaluating next two expressions benefits performance
  auto m_log_1p_exp_cut1
      = (cut1 > 0.0).select(-cut1, 0) - (-cut1.abs()).exp().log1p();
  auto m_log_1p_exp_m_cut2
      = (cut2 <= 0.0).select(cut2, 0) - (-cut2.abs()).exp().log1p();

  T_partials_return logp(0);
  if (is_vector<T_y>::value) {
    Eigen::Map<const Eigen::Matrix<int, -1, 1>> y_vec(y_seq.data(),
                                                                  y_seq.size());
    logp = y_vec.cwiseEqual(1)
               .select(m_log_1p_exp_cut1,
                       y_vec.cwiseEqual(N_classes).select(
                           m_log_1p_exp_m_cut2,
                           m_log_1p_exp_m_cut2 + log1m_exp(cut1 - cut2).array()
                               + m_log_1p_exp_cut1))
               .sum();
  } else {
    if (y_seq[0] == 1) {
      logp = m_log_1p_exp_cut1.sum();
    } else if (y_seq[0] == N_classes) {
      logp = m_log_1p_exp_m_cut2.sum();
    } else {
      logp = (m_log_1p_exp_m_cut2 + log1m_exp(cut1 - cut2).array()
              + m_log_1p_exp_cut1)
                 .sum();
    }
  }

  auto ops_partials = make_partials_propagator(x_ref, beta_ref, cuts_ref);
  if (!is_constant_all<T_x, T_beta, T_cuts>::value) {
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
    if (!is_constant_all<T_x, T_beta>::value) {
      Matrix<T_partials_return, 1, -1> location_derivative = d1 - d2;
      if (!is_constant_all<T_x>::value) {
        if (T_x_rows == 1) {
          edge<0>(ops_partials).partials_
              = beta_val_vec * location_derivative.sum();
        } else {
          edge<0>(ops_partials).partials_
              = (beta_val_vec * location_derivative).transpose();
        }
      }
      if (!is_constant_all<T_beta>::value) {
        if (T_x_rows == 1) {
          edge<1>(ops_partials).partials_
              = (location_derivative * x_val.replicate(N_instances, 1))
                    .transpose();
        } else {
          edge<1>(ops_partials).partials_
              = (location_derivative * x_val).transpose();
        }
      }
    }
    if (!is_constant_all<T_cuts>::value) {
      for (int i = 0; i < N_instances; i++) {
        int c = y_seq[i];
        if (c != N_classes) {
          partials<2>(ops_partials)[c - 1] += d2.coeff(i);
        }
        if (c != 1) {
          partials<2>(ops_partials)[c - 2] -= d1.coeff(i);
        }
      }
    }
  }
  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(x), decltype(beta), decltype(cuts)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_ordered_logistic_glm_lpmf>(y, x, beta, cuts)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_ordered_logistic_glm_lpmf, propto>(
          [](const auto&... nico_a) { return ordered_logistic_glm_lpmf<propto>(nico_a...); }, y, x, beta, cuts);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(x), decltype(beta), decltype(cuts)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return ordered_logistic_glm_lpmf<propto>(nico_a...); }(y, x, beta, cuts));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_x, typename T_beta, typename T_cuts>
return_type_t<T_x, T_beta, T_cuts> ordered_logistic_glm_lpmf(
    const T_y& y, const T_x& x, const T_beta& beta, const T_cuts& cuts) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the call without propto, Stan's propto false: chunk by chunk as above, before the engine's route; agent 1's)
  if constexpr (::nico::chunked_functions::takes_plain_ordered_glm_operands<T_y, T_x, T_beta, T_cuts>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.rows()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(beta)
        && ::nico::chunked_functions::rows_are_read_by_chunks(cuts)) {
      return ::nico::chunked_functions::ordered_logistic_glm_lpmf_by_chunks<false>(y, x, beta, cuts);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_x, T_beta, T_cuts> {
#endif

  return ordered_logistic_glm_lpmf<false>(y, x, beta, cuts);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(x), decltype(beta), decltype(cuts)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_ordered_logistic_glm_lpmf>(y, x, beta, cuts)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_ordered_logistic_glm_lpmf, false>(
          [](const auto&... nico_a) { return ordered_logistic_glm_lpmf(nico_a...); }, y, x, beta, cuts);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(x), decltype(beta), decltype(cuts)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return ordered_logistic_glm_lpmf(nico_a...); }(y, x, beta, cuts));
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
