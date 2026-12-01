#ifndef STAN_MATH_REV_FUN_READ_COV_L_HPP
#define STAN_MATH_REV_FUN_READ_COV_L_HPP

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/log.hpp>
#include <stan/math/rev/fun/read_corr_L.hpp>
#include <stan/math/rev/fun/sum.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/read_cov_L.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <cmath>
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_3.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_0.hpp>
#endif

namespace stan {
namespace math {

/**
 * This is the function that should be called prior to evaluating
 * the density of any elliptical distribution
 *
 * @tparam T_CPCs type of CPCs vector (must be a `var_value<T>` where `T`
 *  inherits from EigenBase)
 * @tparam T_sds type of sds vector (must be a `var_value<T>` where `T`
 *  inherits from EigenBase)
 * @param CPCs on (-1, 1)
 * @param sds on (0, inf)
 * @param log_prob the log probability value to increment with the Jacobian
 * @return Cholesky factor of covariance matrix for specified
 * partial correlations.
 */
template <typename T_CPCs, typename T_sds,
          require_any_var_vector_t<T_CPCs, T_sds>* = nullptr,
          require_vt_same<T_CPCs, T_sds>* = nullptr>
inline auto read_cov_L(const T_CPCs& CPCs, const T_sds& sds,
                       scalar_type_t<T_CPCs>& log_prob) {
  size_t K = sds.rows();
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::auto_chunking::more_than_one_chunk() && K >= 1 && K <= 6 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(K * K))) {
    using mat_d_t = Eigen::Matrix<double, -1, -1>;
    const Eigen::Index Ki = static_cast<Eigen::Index>(K);
    double sum_log_sds = 0.0;
    const auto& sds_v = sds.val();
    for (Eigen::Index i = 0; i < Ki; i++) {
      sum_log_sds += std::log(sds_v.coeff(i));
    }
    log_prob += (sum_log_sds + LOG_TWO) * static_cast<double>(K);
    auto corr_L = read_corr_L(CPCs, K, log_prob);
    arena_t<mat_d_t> res_val(Ki, Ki);
    arena_t<mat_d_t> res_adj(Ki, Ki);
    res_val.setZero();
    res_adj.setZero();
    const auto& cl_v = corr_L.val();
    for (Eigen::Index j = 0; j < Ki; j++) {
      for (Eigen::Index i = j; i < Ki; i++) {
        res_val.coeffRef(i, j) = sds_v.coeff(i) * cl_v.coeff(i, j);
      }
    }
    var_value<mat_d_t> res(res_val, res_adj);
    reverse_pass_callback([sds, corr_L, log_prob, res]() mutable {
      const Eigen::Index Ki_rev = sds.size();
      const auto& s_v = sds.val();
      auto s_a = sds.adj();
      const auto& cl_v_rev = corr_L.val();
      auto cl_a_rev = corr_L.adj();
      const auto& r_a = res.adj();
      const double lp_scale = static_cast<double>(Ki_rev) * log_prob.adj();
      bool any_nz = (lp_scale != 0.0);
      for (Eigen::Index i = 0; i < Ki_rev && !any_nz; i++) {
        for (Eigen::Index j = 0; j <= i; j++) {
          if (r_a.coeff(i, j) != 0.0) { any_nz = true; break; }
        }
      }
      if (!any_nz) return;
      for (Eigen::Index i = 0; i < Ki_rev; i++) {
        const double sv = s_v.coeff(i);
        double s_acc = lp_scale / sv;
        for (Eigen::Index j = 0; j <= i; j++) {
          const double ra = r_a.coeff(i, j);
          cl_a_rev.coeffRef(i, j) += sv * ra;
          s_acc += ra * cl_v_rev.coeff(i, j);
        }
        s_a.coeffRef(i) += s_acc;
      }
    });
    return res;
  }
  if constexpr (std::is_same<std::decay_t<scalar_type_t<T_CPCs>>, stan::math::var_value<double>>::value) {
    if (::nico::chunked_functions::read_of_a_correlation_runs_by_chunks(CPCs, &sds, static_cast<long>(K))) {
      return ::nico::chunked_functions::read_of_a_correlation_as_var_matrix_by_chunks<var_value<Eigen::Matrix<double, -1, -1>>>(CPCs, &sds, static_cast<long>(K), false, &log_prob);
    }
  }
  //// (agent 063, 25 Nov, no fallback, his rules B03 / G04, as rev/fun/read_cov_matrix.hpp and rev/fun/rep_matrix.hpp:
  ////  the K x K var_value result is itself a whole container, so above min(50, chunk_size) elements it stops with
  ////  the error naming it instead of running Stan's whole body below)
  ::nico::chunked_functions::stop_when_it_cannot_run_by_chunks_yet(
      "auto-chunking: read_cov_L into a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet",
      static_cast<long>(K) * static_cast<long>(K));
#endif
  // adjust due to transformation from correlations to covariances
  log_prob += (sum(log(sds.val())) + LOG_TWO) * K;

  auto corr_L = read_corr_L(CPCs, K, log_prob);
  var_value<Eigen::Matrix<double, -1, -1>> res
      = sds.val().matrix().asDiagonal() * corr_L.val();

  reverse_pass_callback([sds, corr_L, log_prob, res]() mutable {
    size_t K = sds.size();

    corr_L.adj() += sds.val().matrix().asDiagonal() * res.adj();
    sds.adj() += (res.adj().cwiseProduct(corr_L.val())).rowwise().sum();

    sds.adj() += (K * log_prob.adj() / sds.val().array()).matrix();
  });

  return res;
}

}  // namespace math
}  // namespace stan

#endif
