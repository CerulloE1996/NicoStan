#ifndef NICOSTAN_AUTO_CHUNKING_IN_VAR_FUNCTIONS_ONE_DENSITY_IN_CHUNKS_NORMAL_ID_GLM_HPP
#define NICOSTAN_AUTO_CHUNKING_IN_VAR_FUNCTIONS_ONE_DENSITY_IN_CHUNKS_NORMAL_ID_GLM_HPP
//// normal_id_glm_lpdf on more than min(50, chunk_size) rows, chunk by chunk: Stan's own maths of
//// stan/math/prim/prob/normal_id_glm_lpdf.hpp in its order (y_scaled = (y - x beta - alpha) / sigma, its partials and
//// its log density), the rows cut by the calculator (for_each_chunk), every var operand and its partial in one list of
//// vars and one list of partials in the storage made once, the chunk's x beta in one chunk-sized store taken once
//// before the chunk loop, and one node on the main tape (partials_of_vars_in_the_storage_made_once) that adds its
//// adjoint times the partials into the vars. Nothing about a model; under min(50, chunk_size) rows Stan's own body runs.
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <cmath>
#include <new>
#include <type_traits>

namespace nico {
namespace auto_chunking {
//// (the engine's own, defined after Stan Math in the engine's pieces)
inline double* numbers_in_storage_made_once(const long n);
//// (cut PB1: the numbers of the evaluation, which a loop chunk's flush gives back with its window)
inline double* numbers_of_the_evaluation(const long n);
inline long chunk_size_of(const long R);
struct first_rows_of_the_chunks_of_a_length;
inline const first_rows_of_the_chunks_of_a_length* first_rows_given_for(const long R);
template <typename Body>
inline void for_each_chunk_of(const long R,
                              const long chunk_size,
                              const Body& body);
}  // namespace auto_chunking
namespace chunked_var {
template <typename V>
struct partials_of_vars_in_the_storage_made_once;
}  // namespace chunked_var
}  // namespace nico

namespace stan {
namespace math {
namespace internal {

//// (the number of entries a var operand adds to the lists: its size when it holds vars, else none)
template <typename T>
inline long entries_of_a_var_operand(const T& operand) {

      if constexpr (is_constant_all<T>::value) {
            return 0;
      } else {
            return static_cast<long>(stan::math::size(operand));
      }

}

//// (the vars of an operand written into the list at its place, in Eigen's order of its elements; none for numbers)
template <typename V, typename T>
inline void write_the_vars_of_an_operand(V* vars, const long first, const T& operand) {

      if constexpr (!is_constant_all<T>::value) {
            if constexpr (is_stan_scalar<T>::value) {
                  new (&vars[first]) V(operand);
            } else {
                  for (long k = 0; k < static_cast<long>(stan::math::size(operand)); k++) {
                        new (&vars[first + k]) V(operand.coeff(k));
                  }
            }
      }

}

template <bool propto, typename T_y, typename T_x, typename T_alpha, typename T_beta, typename T_scale>
inline return_type_t<T_y, T_x, T_alpha, T_beta, T_scale> normal_id_glm_lpdf_in_chunks(
    const T_y& y_ref, const T_x& x_ref, const T_alpha& alpha_ref, const T_beta& beta_ref, const T_scale& sigma_ref) {

      using V = return_type_t<T_y, T_x, T_alpha, T_beta, T_scale>;
      static constexpr const char* function = "normal_id_glm_lpdf";
      const long N = static_cast<long>(x_ref.rows());
      const long K = static_cast<long>(x_ref.cols());

      //// (Stan's own checks, in its order: the scale first, then the finite check after the sum, below)
      check_positive_finite(function, "Scale vector", value_of(sigma_ref));
      if (size_zero(y_ref, sigma_ref)) {
            return V(0.0);
      }
      if constexpr (!include_summand<propto, T_y, T_x, T_alpha, T_beta, T_scale>::value) {
            return V(0.0);
      }

      //// (the places of each var operand in the lists: y, x (column after column, Eigen's order), alpha, beta, sigma)
      const long place_of_y = 0;
      const long place_of_x = place_of_y + entries_of_a_var_operand(y_ref);
      const long place_of_alpha = place_of_x + entries_of_a_var_operand(x_ref);
      const long place_of_beta = place_of_alpha + entries_of_a_var_operand(alpha_ref);
      const long place_of_sigma = place_of_beta + entries_of_a_var_operand(beta_ref);
      const long entries = place_of_sigma + entries_of_a_var_operand(sigma_ref);

      //// (the two lists, from the storage made once: sized by the sizing gradients, refilled at every gradient)
      static_assert(sizeof(V) == sizeof(double), "a var is one pointer, the size of a number");
      V* const vars = reinterpret_cast<V*>(::nico::auto_chunking::numbers_in_storage_made_once(entries));
      double* const partials = ::nico::auto_chunking::numbers_in_storage_made_once(entries);
      write_the_vars_of_an_operand(vars, place_of_y, y_ref);
      write_the_vars_of_an_operand(vars, place_of_x, x_ref);
      write_the_vars_of_an_operand(vars, place_of_alpha, alpha_ref);
      write_the_vars_of_an_operand(vars, place_of_beta, beta_ref);
      write_the_vars_of_an_operand(vars, place_of_sigma, sigma_ref);
      for (long k = 0; k < entries; k++) {
            partials[k] = 0.0;
      }

      //// (beta's numbers, K of them, and the chunk's x beta, one chunk-sized store: both taken once, before the chunk
      ////  loop, from the storage made once)
      //// (cut PB1: read only in this call, so from the numbers of the evaluation, given back with
      ////  a loop chunk's window, never left to grow with the iterations in the engine holder)
      double* const beta_values = ::nico::auto_chunking::numbers_of_the_evaluation(K);
      {
            scalar_seq_view<T_beta> beta_seq(beta_ref);
            for (long j = 0; j < K; j++) {
                  beta_values[j] = value_of(beta_seq[j]);
            }
      }
      const Eigen::Map<const Eigen::Matrix<double, -1, 1>> beta_val(beta_values, K);
      //// (cut GL1, CC5's form: rows of x, K numbers each, so the calculator's elements of one chunk over K, as CC1; a chunk
      ////  list given for N keeps its own boundaries)
      const long rows_of_a_chunk = ::nico::auto_chunking::first_rows_given_for(N) != nullptr
                                       ? ::nico::auto_chunking::chunk_size_of(N)
                                       : std::max(1L, ::nico::auto_chunking::chunk_size_of(N * std::max(1L, K)) / std::max(1L, K));
      //// (cut PB1: in-call only, from the numbers of the evaluation, as beta's above)
      double* const x_beta_of_the_chunk = ::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk);

      scalar_seq_view<T_scale> sigma_seq(sigma_ref);
      const double sigma_scalar = value_of(sigma_seq[0]);
      //// (cut NG2: stock's inv_sigma of a scalar sigma, made once, 1.0 / sigma)
      const double inv_sigma_scalar = 1.0 / sigma_scalar;
      double y_scaled_sq_sum = 0.0;
      double log_sigma_sum = 0.0;
      double sum_of_mu_derivative = 0.0;

      ::nico::auto_chunking::for_each_chunk_of(N, rows_of_a_chunk, [&](const long first_row, const long rows) {
            Eigen::Map<Eigen::Matrix<double, -1, 1>> x_beta(x_beta_of_the_chunk, rows);
            //// (x beta of the chunk's rows: Stan's x_val * beta_val, on the chunk's rows of x)
            if constexpr (is_constant_all<T_x>::value) {
                  x_beta.noalias() = x_ref.middleRows(first_row, rows) * beta_val;
            } else {
                  //// (cut NG3: stock's column-major gemv order, x_beta += x.col(j) beta_j on the chunk's rows, each
                  ////  column's run read in place; before, row by row across the columns, a stride of N a step, kept:)
                  // for (long i = 0; i < rows; i++) {
                  //       double s = 0.0;
                  //       for (long j = 0; j < K; j++) {
                  //             s += x_ref.coeff(first_row + i, j).val() * beta_values[j];
                  //       }
                  //       x_beta.coeffRef(i) = s;
                  // }
                  x_beta.setZero();
                  for (long j = 0; j < K; j++) {
                        const double beta_j = beta_values[j];
                        for (long i = 0; i < rows; i++) {
                              x_beta.coeffRef(i) += x_ref.coeff(first_row + i, j).val() * beta_j;
                        }
                  }
            }
            //// (cut NG2: Stan's own expressions of prim/prob/normal_id_glm_lpdf.hpp on the chunk's rows, in the chunk's
            ////  one store: y_scaled = (y - x beta - alpha) * inv_sigma, sum(y_scaled * y_scaled), then in place
            ////  mu_derivative = inv_sigma * y_scaled; a vector operand read as its segment of
            ////  as_column_vector_or_scalar(value_of(.)), as stock reads it; a scalar sigma's inv_sigma made once)
            Eigen::Map<Eigen::Array<double, -1, 1>> y_scaled(x_beta_of_the_chunk, rows);
            if constexpr (is_vector<T_y>::value) {
                  y_scaled = as_column_vector_or_scalar(value_of(y_ref)).segment(first_row, rows).array() - y_scaled;
            } else {
                  y_scaled = value_of(y_ref) - y_scaled;
            }
            if constexpr (is_vector<T_alpha>::value) {
                  y_scaled -= as_column_vector_or_scalar(value_of(alpha_ref)).segment(first_row, rows).array();
            } else {
                  y_scaled -= value_of(alpha_ref);
            }
            if constexpr (is_vector<T_scale>::value) {
                  y_scaled *= as_column_vector_or_scalar(value_of(sigma_ref)).segment(first_row, rows).array().inverse();
                  y_scaled_sq_sum += (y_scaled * y_scaled).sum();
                  if constexpr (include_summand<propto, T_scale>::value) {
                        log_sigma_sum += as_column_vector_or_scalar(value_of(sigma_ref)).segment(first_row, rows).array().log().sum();
                  }
                  if constexpr (!is_constant_all<T_scale>::value) {
                        Eigen::Map<Eigen::Array<double, -1, 1>>(partials + place_of_sigma + first_row, rows)
                            += (y_scaled * y_scaled - 1.0)
                               * as_column_vector_or_scalar(value_of(sigma_ref)).segment(first_row, rows).array().inverse();
                  }
                  y_scaled *= as_column_vector_or_scalar(value_of(sigma_ref)).segment(first_row, rows).array().inverse();
            } else {
                  y_scaled *= inv_sigma_scalar;
                  y_scaled_sq_sum += (y_scaled * y_scaled).sum();
                  y_scaled *= inv_sigma_scalar;
            }
            //// (the store now holds the chunk's mu_derivative: Stan's partials of the chunk's rows)
            if constexpr (!is_constant_all<T_y>::value && is_vector<T_y>::value) {
                  Eigen::Map<Eigen::Array<double, -1, 1>>(partials + place_of_y + first_row, rows) -= y_scaled;
            }
            if constexpr (!is_constant_all<T_alpha>::value && is_vector<T_alpha>::value) {
                  Eigen::Map<Eigen::Array<double, -1, 1>>(partials + place_of_alpha + first_row, rows) += y_scaled;
            }
            if constexpr ((!is_constant_all<T_y>::value && !is_vector<T_y>::value)
                          || (!is_constant_all<T_alpha>::value && !is_vector<T_alpha>::value)) {
                  sum_of_mu_derivative += y_scaled.sum();
            }
            if constexpr (!is_constant_all<T_x>::value) {
                  //// (x's partial, stock's (beta mu_derivative')': the chunk's rows of x held column after column)
                  Eigen::Map<Eigen::Matrix<double, -1, -1>>(partials + place_of_x, N, K).middleRows(first_row, rows).noalias()
                      += y_scaled.matrix() * beta_val.transpose();
                  if constexpr (!is_constant_all<T_beta>::value) {
                        //// (beta's partial: x transposed times mu_derivative, added up across the chunks)
                        //// (cut NG3 b: stock's x_val' mu_derivative, a dot product down each column of the chunk's rows;
                        ////  before, row by row across the columns, a stride of N a step, kept:)
                        // for (long i = 0; i < rows; i++) {
                        //       const long n = first_row + i;
                        //       for (long j = 0; j < K; j++) {
                        //             partials[place_of_beta + j] += value_of(x_ref.coeff(n, j)) * y_scaled.coeff(i);
                        //       }
                        // }
                        for (long j = 0; j < K; j++) {
                              double s = 0.0;
                              for (long i = 0; i < rows; i++) s += value_of(x_ref.coeff(first_row + i, j)) * y_scaled.coeff(i);
                              partials[place_of_beta + j] += s;
                        }
                  }
            }
            //// (cut NG1: beta's partial as stock's own product, x^T mu_derivative (prim/prob/normal_id_glm_lpdf.hpp),
            ////  one Eigen gemv a chunk over the chunk's rows of the data x read in place, in place of a loop over K a
            ////  row at stride N; the chunk's sums added into beta's partials, chunk after chunk)
            if constexpr (!is_constant_all<T_beta>::value && is_constant_all<T_x>::value) {
                  Eigen::Map<Eigen::Matrix<double, -1, 1>>(partials + place_of_beta, K).noalias()
                      += x_ref.middleRows(first_row, rows).transpose() * x_beta;
            }
      });
      //// (cut NG2: a scalar operand's partial, stock's own formula, once after the chunks)
      if constexpr (!is_constant_all<T_y>::value && !is_vector<T_y>::value) {
            partials[place_of_y] = -sum_of_mu_derivative;
      }
      if constexpr (!is_constant_all<T_alpha>::value && !is_vector<T_alpha>::value) {
            partials[place_of_alpha] = sum_of_mu_derivative;
      }
      if constexpr (!is_constant_all<T_scale>::value && !is_vector<T_scale>::value) {
            partials[place_of_sigma] = (y_scaled_sq_sum - static_cast<double>(N)) * inv_sigma_scalar;
      }

      //// (Stan's own finite check, as it makes it: only when the sum is not finite)
      if (!std::isfinite(y_scaled_sq_sum)) {
            check_finite(function, "Vector of dependent variables", value_of(y_ref));
            check_finite(function, "Weight vector", beta_val);
            check_finite(function, "Intercept", value_of(alpha_ref));
            check_finite(function, "Matrix of independent variables", y_scaled_sq_sum);
      }
      //// (Stan's own log density, its terms in its order)
      double logp = 0.0;
      if constexpr (include_summand<propto>::value) {
            logp += NEG_LOG_SQRT_TWO_PI * static_cast<double>(N);
      }
      if constexpr (include_summand<propto, T_scale>::value) {
            if constexpr (is_vector<T_scale>::value) {
                  logp -= log_sigma_sum;
            } else {
                  logp -= static_cast<double>(N) * std::log(sigma_scalar);
            }
      }
      logp -= 0.5 * y_scaled_sq_sum;
      return V(new ::nico::chunked_var::partials_of_vars_in_the_storage_made_once<V>(logp, vars, partials, entries));

}

}  // namespace internal
}  // namespace math
}  // namespace stan
#endif
