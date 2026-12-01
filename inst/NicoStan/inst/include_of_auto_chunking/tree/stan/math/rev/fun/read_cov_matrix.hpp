#ifndef STAN_MATH_REV_FUN_READ_COV_MATRIX_HPP
#define STAN_MATH_REV_FUN_READ_COV_MATRIX_HPP

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/read_corr_L.hpp>
#include <stan/math/rev/fun/read_cov_L.hpp>
#include <stan/math/rev/fun/multiply_lower_tri_self_transpose.hpp>
#include <stan/math/rev/fun/rows_dot_product.hpp>
#include <stan/math/prim/fun/read_cov_matrix.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_3.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_0.hpp>
#endif

namespace stan {
namespace math {

/**
 * A generally worse alternative to call prior to evaluating the
 * density of an elliptical distribution
 *
 * @tparam T_CPCs type of CPCs vector (must be a `var_value<T>` where `T`
 *  inherits from EigenBase)
 * @tparam T_sds type of sds vector (must be a `var_value<T>` where `T`
 *  inherits from EigenBase)
 * @param CPCs on (-1, 1)
 * @param sds on (0, inf)
 * @param log_prob the log probability value to increment with the Jacobian
 * @return Covariance matrix for specified partial correlations.
 */
template <typename T_CPCs, typename T_sds,
          require_all_var_vector_t<T_CPCs, T_sds>* = nullptr>
var_value<Eigen::Matrix<double, -1, -1>> read_cov_matrix(const T_CPCs& CPCs, const T_sds& sds,
                                           scalar_type_t<T_CPCs>& log_prob) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<scalar_type_t<T_CPCs>>, stan::math::var_value<double>>::value) {
    const long K = static_cast<long>(sds.rows());
    if (::nico::chunked_functions::read_of_a_correlation_runs_by_chunks(CPCs, &sds, K)) {
      return ::nico::chunked_functions::read_of_a_correlation_as_var_matrix_by_chunks<var_value<Eigen::Matrix<double, -1, -1>>>(CPCs, &sds, K, true, &log_prob);
    }
  }
#endif
  return multiply_lower_tri_self_transpose(read_cov_L(CPCs, sds, log_prob));
}

/**
 * Builds a covariance matrix from CPCs and standard deviations
 *
 * @tparam T_CPCs type of CPCs vector (must be a `var_value<T>` where `T`
 *  inherits from EigenBase)
 * @tparam T_sds type of sds vector (must be a `var_value<T>` where `T`
 *  inherits from EigenBase)
 * @param CPCs in (-1, 1)
 * @param sds in (0, inf)
 */
template <typename T_CPCs, typename T_sds,
          require_all_var_vector_t<T_CPCs, T_sds>* = nullptr>
inline var_value<Eigen::Matrix<double, -1, -1>> read_cov_matrix(const T_CPCs& CPCs,
                                                  const T_sds& sds) {
  size_t K = sds.rows();

  //// (the old route of a fixed width of 32, with stores of every row made in the call, removed 25 Nov: Stan's own
  ////  body below; the file before the edit: fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)
  //// (corrected 25 Nov, no fallback, his rules B03 / G04: the K x K var_value result is itself a whole container,
  ////  so above min(50, chunk_size) elements it stops with the error naming it)
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_functions::read_of_a_correlation_runs_by_chunks(CPCs, &sds, static_cast<long>(K))) {
    return ::nico::chunked_functions::read_of_a_correlation_as_var_matrix_by_chunks<var_value<Eigen::Matrix<double, -1, -1>>>(CPCs, &sds, static_cast<long>(K), true,
                                                                                                                              static_cast<stan::math::var_value<double>*>(nullptr));
  }
  ::nico::chunked_functions::stop_when_it_cannot_run_by_chunks_yet(
      "auto-chunking: read_cov_matrix into a var_value matrix bigger than min(50, chunk_size) cannot run by chunks "
      "yet", static_cast<long>(K) * static_cast<long>(K));
#endif
  var_value<Eigen::Matrix<double, -1, -1>> corr_L = read_corr_L(CPCs, K);
  var_value<Eigen::Matrix<double, -1, -1>> prod
      = sds.val().matrix().asDiagonal() * corr_L.val();

  reverse_pass_callback([sds, corr_L, prod]() mutable {
    corr_L.adj() += sds.val().matrix().asDiagonal() * prod.adj();
    sds.adj() += (prod.adj().cwiseProduct(corr_L.val())).rowwise().sum();
  });

  return multiply_lower_tri_self_transpose(prod);
}

}  // namespace math
}  // namespace stan

#endif
