#ifndef STAN_MATH_PRIM_FUN_POISSON_BINOMIAL_LOG_PROBS_HPP
#define STAN_MATH_PRIM_FUN_POISSON_BINOMIAL_LOG_PROBS_HPP

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/log_sum_exp.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/vector_seq_view.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_0.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <algorithm>
#include <array>
#include <cstddef>
#include <new>
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Returns the last row of the log probability matrix of the Poisson-Binomial
 * distribution given the number of successes and a vector of success
 * probabilities.
 *
 * @tparam T_theta template expression
 * @param y numbers of successes
 * @param theta N-dimensional vector of success probabilities for each trial
 * @return the last row of the computed log probability matrix
 */
template <typename T_theta, typename T_scalar = scalar_type_t<T_theta>,
          require_eigen_vector_t<T_theta>* = nullptr>
plain_type_t<T_theta> poisson_binomial_log_probs(int y, const T_theta& theta) {
  int size_theta = theta.size();
#ifdef NICOSTAN_AUTO_CHUNKING
      //// (chunk by chunk in its own file, functions/poisson_binomial_log_probs.hpp: a plain column of vars of more
      ////  than min(48, chunk_size - 1) trials during an evaluation, read by chunks; the table in the store of the
      ////  evaluation, the result held over two stores; the route below is kept for any other call)
      if constexpr (::nico::chunked_functions::poisson_binomial_log_probs_has_a_chunked_route<T_theta>::value) {
          if (::nico::chunked_functions::poisson_binomial_log_probs_runs_by_chunks(y, theta)) {
              plain_type_t<T_theta> nico_result;
              ::nico::chunked_functions::poisson_binomial_log_probs_by_chunks(nico_result, y, theta);
              return nico_result;
          }
      }
      //// -------------------------------------------------------------------------------------
      //// Compute DP row in pre-allocated buffer (stack for y at most 47, so y + 1 at most 48 entries, arena otherwise)
      if constexpr (std::is_same<
                        T_scalar,
                        stan::math::var_value<double>>::value) {
          if (::nico::auto_chunking::buffers_go_on_the_arena()
              && ::nico::auto_chunking::more_than_one_chunk()
              && y >= 0
              && size_theta >= 0) {
              const auto adl_log = [](
                  const auto& scalar_val) {
                  return log(scalar_val);
              };
              const auto adl_log1m = [](
                  const auto& scalar_val) {
                  return log1m(scalar_val);
              };
              const auto adl_log_sum_exp = [](
                  const auto& first_val,
                  const auto& second_val) {
                  return log_sum_exp(
                      first_val,
                      second_val);
              };
              bool held_col = false;
              bool held_row = false;
              Eigen::Matrix<stan::math::var, -1, 1> held_col_vec;
              if constexpr (std::is_same<
                                typename std::decay<T_theta>::type,
                                Eigen::Matrix<stan::math::var, -1, 1>>::value) {
                  held_col = reinterpret_cast<
                      const Eigen::DenseStorage<
                          stan::math::var,
                          -1,
                          -1,
                          1,
                          0>&>(theta).nico_holds_an_operation();
              } else if constexpr (std::is_same<
                                       typename std::decay<T_theta>::type,
                                       Eigen::Matrix<stan::math::var, 1, -1>>::value) {
                  if (reinterpret_cast<
                          const Eigen::DenseStorage<
                              stan::math::var,
                              -1,
                              1,
                              -1,
                              Eigen::RowMajor>&>(theta).nico_holds_an_operation()) {
                      held_col_vec = stan::math::to_vector(theta);
                      held_row = reinterpret_cast<
                          const Eigen::DenseStorage<
                              stan::math::var,
                              -1,
                              -1,
                              1,
                              0>&>(held_col_vec).nico_holds_an_operation();
                  }
              }
              //// (the small row of at most 48 entries, made only when chunk_size is above 48; else Stan's own body below)
              if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(48L)) {
              std::array<stan::math::var, 48> small_row_buf;
              stan::math::var* row_ptr = nullptr;
              if (y <= 47) {
                  row_ptr = small_row_buf.data();
                  row_ptr[0] = stan::math::var(0.0);
              } else {
                  row_ptr = ::nico::auto_chunking::vars_on_the_arena(
                      static_cast<Eigen::Index>(y + 1));
                  const stan::math::var init_zero = stan::math::var(0.0);
                  for (int init_idx = 0; init_idx <= y; init_idx++) {
                      new (&row_ptr[init_idx]) stan::math::var(init_zero);
                  }
              }
              for (int trial_idx = 0; trial_idx < size_theta; trial_idx++) {
                  stan::math::var th_i;
                  if constexpr (std::is_same<
                                    typename std::decay<T_theta>::type,
                                    Eigen::Matrix<stan::math::var, -1, 1>>::value) {
                      if (held_col) {
                          th_i = ::nico::auto_chunking::element_of_a_held_vector(
                              theta,
                              static_cast<Eigen::Index>(trial_idx));
                      } else {
                          th_i = theta.coeff(static_cast<Eigen::Index>(trial_idx));
                      }
                  } else if constexpr (std::is_same<
                                           typename std::decay<T_theta>::type,
                                           Eigen::Matrix<stan::math::var, 1, -1>>::value) {
                      if (held_row) {
                          th_i = ::nico::auto_chunking::element_of_a_held_vector(
                              held_col_vec,
                              static_cast<Eigen::Index>(trial_idx));
                      } else {
                          th_i = theta.coeff(static_cast<Eigen::Index>(trial_idx));
                      }
                  } else {
                      th_i = theta.coeff(static_cast<Eigen::Index>(trial_idx));
                  }
                  const stan::math::var log_theta_i = adl_log(th_i);
                  const stan::math::var log1m_theta_i = adl_log1m(th_i);
                  if (trial_idx < y) {
                      row_ptr[trial_idx + 1]
                          = row_ptr[trial_idx] + log_theta_i;
                  }
                  const int max_succ = std::min<int>(
                      y,
                      trial_idx);
                  for (int succ_idx = max_succ - 1; succ_idx >= 0; succ_idx--) {
                      row_ptr[succ_idx + 1] = adl_log_sum_exp(
                          row_ptr[succ_idx] + log_theta_i,
                          row_ptr[succ_idx + 1] + log1m_theta_i);
                  }
                  row_ptr[0] = row_ptr[0] + log1m_theta_i;
              }
              plain_type_t<T_theta> res = ::nico::chunked_var::stans_own_body(
                  [&]() {
                      return plain_type_t<T_theta>(y + 1);
                  });
              for (int out_idx = 0; out_idx <= y; out_idx++) {
                  res.coeffRef(static_cast<Eigen::Index>(out_idx))
                      = row_ptr[out_idx];
              }
              return res;
              }
          }
      }
#endif
  plain_type_t<T_theta> log_theta = log(theta);
  plain_type_t<T_theta> log1m_theta = log1m(theta);

  Eigen::Matrix<T_scalar, -1, -1> alpha(size_theta + 1,
                                                                y + 1);

  // alpha[i, j] = log prob of j successes in first i trials
  alpha(0, 0) = 0.0;
  for (int i = 0; i < size_theta; ++i) {
    // no success in i trials
    alpha(i + 1, 0) = alpha(i, 0) + log1m_theta[i];

    // 0 < j < i successes in i trials
    for (int j = 0; j < std::min(y, i); ++j) {
      alpha(i + 1, j + 1) = log_sum_exp(alpha(i, j) + log_theta[i],
                                        alpha(i, j + 1) + log1m_theta[i]);
    }

    // i successes in i trials
    if (i < y) {
      alpha(i + 1, i + 1) = alpha(i, i) + log_theta(i);
    }
  }

  return alpha.row(size_theta);
}

template <typename T_y, typename T_theta, require_vt_integral<T_y>* = nullptr>
auto poisson_binomial_log_probs(const T_y& y, const T_theta& theta) {
  using T_scalar = scalar_type_t<T_theta>;
  size_t max_sizes = std::max(stan::math::size(y), size_mvt(theta));
  std::vector<Eigen::Matrix<T_scalar, -1, 1>> result(max_sizes);
  scalar_seq_view<T_y> y_vec(y);
  vector_seq_view<T_theta> theta_vec(theta);

  for (size_t i = 0; i < max_sizes; ++i) {
    result[i] = poisson_binomial_log_probs(y_vec[i], theta_vec[i]);
  }

  return result;
}

}  // namespace math
}  // namespace stan
#endif
