#ifndef STAN_MATH_REV_FUN_READ_CORR_L_HPP
#define STAN_MATH_REV_FUN_READ_CORR_L_HPP

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/core/operator_multiplication.hpp>
#include <stan/math/prim/fun/read_corr_L.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <array>
#endif
#include <cmath>
#include <complex>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_3.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_0.hpp>
#endif

namespace stan {
namespace math {

/**
 * Return the Cholesky factor of the correlation matrix of the
 * specified dimensionality corresponding to the specified
 * canonical partial correlations.
 *
 * It is generally better to work with the Cholesky factor rather
 * than the correlation matrix itself when the determinant,
 * inverse, etc. of the correlation matrix is needed for some
 * statistical calculation.
 *
 * <p>See <code>read_corr_matrix(Array, size_t, T)</code>
 * for more information.
 *
 * @tparam T type of input vector (must be a `var_value<S>` where `S`
 *  inherits from EigenBase)
 * @param CPCs The (K choose 2) canonical partial correlations in
 * (-1, 1).
 * @param K Dimensionality of correlation matrix.
 * @return Cholesky factor of correlation matrix for specified
 * canonical partial correlations.
 */
template <typename T, require_var_vector_t<T>* = nullptr>
auto read_corr_L(const T& CPCs, size_t K) {  // on (-1, 1)
  using ret_type = var_value<Eigen::Matrix<double, -1, -1>>;

  if (K == 0) {
    return ret_type(Eigen::Matrix<double, -1, -1>());
  }
  if (K == 1) {
    return ret_type(Eigen::Matrix<double, -1, -1>::Identity(1, 1));
  }

  using std::sqrt;
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::auto_chunking::more_than_one_chunk() && K >= 2 && K <= 6 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(K * K))) {
    using mat_d_t = Eigen::Matrix<double, -1, -1>;
    const Eigen::Index Ki = static_cast<Eigen::Index>(K);
    arena_t<mat_d_t> res_val(Ki, Ki);
    arena_t<mat_d_t> res_adj(Ki, Ki);
    res_val.setZero();
    res_adj.setZero();
    std::array<double, 7> acc_buf{};
    std::array<double, 21> sq_buf{};
    for (size_t k = 0; k < K - 1; k++) {
      acc_buf[k] = 1.0;
    }
    const auto& cpc_v = CPCs.val();
    size_t pos = 0;
    size_t pull = K - 1;
    res_val.coeffRef(0, 0) = 1.0;
    for (size_t r = 0; r < pull; r++) {
      const double c = cpc_v.coeff(static_cast<Eigen::Index>(r));
      res_val.coeffRef(static_cast<Eigen::Index>(1 + r), 0) = c;
      acc_buf[r] = 1.0 - c * c;
    }
    for (size_t i = 1; i < K - 1; i++) {
      pos += pull;
      pull = K - 1 - i;
      res_val.coeffRef(static_cast<Eigen::Index>(i),
                       static_cast<Eigen::Index>(i))
          = sqrt(acc_buf[i - 1]);
      for (size_t r = 0; r < pull; r++) {
        const double c = cpc_v.coeff(static_cast<Eigen::Index>(pos + r));
        const size_t ak = i + r;
        const double sq_a = sqrt(acc_buf[ak]);
        sq_buf[pos + r] = sq_a;
        res_val.coeffRef(static_cast<Eigen::Index>(i + 1 + r),
                         static_cast<Eigen::Index>(i))
            = c * sq_a;
        acc_buf[ak] *= (1.0 - c * c);
      }
    }
    res_val.coeffRef(Ki - 1, Ki - 1) = sqrt(acc_buf[K - 2]);
    var_value<mat_d_t> L_res(res_val, res_adj);
    reverse_pass_callback([CPCs, sq_buf, K, L_res]() mutable {
      std::array<double, 7> acc_adj{};
      const Eigen::Index Ki_rev = static_cast<Eigen::Index>(K);
      const auto& cpc_v_rev = CPCs.val();
      auto cpc_a_rev = CPCs.adj();
      const auto& L_v = L_res.val();
      const auto& L_a = L_res.adj();
      bool any_nz = false;
      for (Eigen::Index j = 0; j < Ki_rev && !any_nz; j++) {
        for (Eigen::Index i = j; i < Ki_rev; i++) {
          if (L_a.coeff(i, j) != 0.0) { any_nz = true; break; }
        }
      }
      if (!any_nz) return;
      acc_adj[K - 2] += 0.5 * L_a.coeff(Ki_rev - 1, Ki_rev - 1)
                        / L_v.coeff(Ki_rev - 1, Ki_rev - 1);
      Eigen::Index pos_rev = CPCs.size() - 1;
      for (size_t i = K - 2; i > 0; --i) {
        const size_t pull_rev = K - 1 - i;
        for (size_t r = 0; r < pull_rev; r++) {
          const Eigen::Index idx = pos_rev + static_cast<Eigen::Index>(r);
          const double c = cpc_v_rev.coeff(idx);
          const double one_m_c2 = 1.0 - c * c;
          const size_t ak = i + r;
          const double sq_a = sq_buf[static_cast<size_t>(idx)];
          const double acc_before = sq_a * sq_a;
          const double la = L_a.coeff(static_cast<Eigen::Index>(i + 1 + r),
                                      static_cast<Eigen::Index>(i));
          cpc_a_rev.coeffRef(idx) += la * sq_a - 2.0 * acc_adj[ak] * acc_before * c;
          acc_adj[ak] = acc_adj[ak] * one_m_c2 + 0.5 * la * c / sq_a;
        }
        acc_adj[i - 1] += 0.5
                          * L_a.coeff(static_cast<Eigen::Index>(i),
                                      static_cast<Eigen::Index>(i))
                          / L_v.coeff(static_cast<Eigen::Index>(i),
                                      static_cast<Eigen::Index>(i));
        pos_rev -= static_cast<Eigen::Index>(pull_rev + 1);
      }
      const size_t pull0 = K - 1;
      for (size_t r = 0; r < pull0; r++) {
        const Eigen::Index ri = static_cast<Eigen::Index>(r);
        cpc_a_rev.coeffRef(ri)
            += L_a.coeff(ri + 1, 0) - 2.0 * acc_adj[r] * cpc_v_rev.coeff(ri);
      }
    });
    return L_res;
  }
  if (::nico::chunked_functions::read_of_a_correlation_runs_by_chunks(CPCs, static_cast<const T*>(nullptr), static_cast<long>(K))) {
    return ::nico::chunked_functions::read_of_a_correlation_as_var_matrix_by_chunks<ret_type>(CPCs, static_cast<const T*>(nullptr), static_cast<long>(K), false,
                                                                                              static_cast<stan::math::var_value<double>*>(nullptr));
  }
  //// (cut RC5, read_cov_L's form (rev/fun/read_cov_L.hpp :92-97), his rules B03 / G04: the K x K result and Stan's
  ////  arena L below are whole containers, so above min(50, chunk_size) elements it stops with the error naming it)
  ::nico::chunked_functions::stop_when_it_cannot_run_by_chunks_yet("auto-chunking: read_corr_L into a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet",
                                                                   static_cast<long>(K) * static_cast<long>(K));
#endif
  arena_t<Eigen::Array<double, -1, 1>> arena_acc = Eigen::Array<double, -1, 1>::Ones(K - 1);
  // Cholesky factor of correlation matrix
  arena_t<Eigen::Matrix<double, -1, -1>> L = Eigen::Matrix<double, -1, -1>::Zero(K, K);

  size_t pos = 0;
  size_t pull = K - 1;

  L(0, 0) = 1.0;
  L.col(0).tail(pull) = CPCs.val().head(pull);
  arena_acc.tail(pull) = 1.0 - CPCs.val().head(pull).array().square();
  for (size_t i = 1; i < (K - 1); i++) {
    pos += pull;
    pull = K - 1 - i;

    const auto& cpc_seg = CPCs.val().array().segment(pos, pull);
    L.coeffRef(i, i) = sqrt(arena_acc.coeff(i - 1));
    L.col(i).tail(pull) = cpc_seg * arena_acc.tail(pull).sqrt();
    arena_acc.tail(pull) = arena_acc.tail(pull) * (1.0 - cpc_seg.square());
  }

  L.coeffRef(K - 1, K - 1) = sqrt(arena_acc.coeff(K - 2));

  arena_t<ret_type> L_res = L;

  reverse_pass_callback([CPCs, arena_acc, K, L_res]() mutable {
    Eigen::Array<double, -1, 1> acc_val = arena_acc;
    Eigen::Array<double, -1, 1> acc_adj = Eigen::Array<double, -1, 1>::Zero(K - 1);

    acc_adj.coeffRef(K - 2) += 0.5 * L_res.adj().coeff(K - 1, K - 1)
                               / L_res.val().coeff(K - 1, K - 1);

    int pos = CPCs.size() - 1;
    for (size_t i = K - 2; i > 0; --i) {
      int pull = K - 1 - i;

      const auto& cpc_seg_val = CPCs.val().array().segment(pos, pull);
      auto cpc_seg_adj = CPCs.adj().array().segment(pos, pull);
      acc_val.tail(pull) /= 1.0 - cpc_seg_val.square();
      cpc_seg_adj
          -= 2.0 * acc_adj.tail(pull) * acc_val.tail(pull) * cpc_seg_val;
      acc_adj.tail(pull)
          = (acc_adj.tail(pull).array() * (1.0 - cpc_seg_val.square())).eval();
      cpc_seg_adj
          += L_res.adj().array().col(i).tail(pull) * acc_val.tail(pull).sqrt();
      acc_adj.tail(pull) += 0.5 * L_res.adj().array().col(i).tail(pull)
                            * cpc_seg_val / acc_val.tail(pull).sqrt();
      acc_adj.coeffRef(i - 1)
          += 0.5 * L_res.adj().coeff(i, i) / L_res.val().coeff(i, i);

      pos -= pull + 1;
    }

    int pull = K - 1;
    CPCs.adj().array().head(pull)
        -= 2.0 * acc_adj.tail(pull) * CPCs.val().array().head(pull);
    CPCs.adj().head(pull) += L_res.adj().col(0).tail(pull);
  });

  return ret_type(L_res);
}

/**
 * Return the Cholesky factor of the correlation matrix of the
 * specified dimensionality corresponding to the specified
 * canonical partial correlations, incrementing the specified
 * scalar reference with the log absolute determinant of the
 * Jacobian of the transformation.
 *
 * <p>The implementation is Ben Goodrich's Cholesky
 * factor-based approach to the C-vine method of:
 *
 * <ul><li> Daniel Lewandowski, Dorota Kurowicka, and Harry Joe,
 * Generating random correlation matrices based on vines and
 * extended onion method Journal of Multivariate Analysis 100
 * (2009) 1989–2001 </li></ul>
 *
 * @tparam T type of input vector (must be a `var_value<S>` where `S`
 *  inherits from EigenBase)
 * @param CPCs The (K choose 2) canonical partial correlations in
 * (-1, 1).
 * @param K Dimensionality of correlation matrix.
 * @param log_prob Reference to variable to increment with the log
 * Jacobian determinant.
 * @return Cholesky factor of correlation matrix for specified
 * partial correlations.
 */
template <typename T1, typename T2, require_var_vector_t<T1>* = nullptr,
          require_stan_scalar_t<T2>* = nullptr>
auto read_corr_L(const T1& CPCs, size_t K, T2& log_prob) {
  using ret_val_type = Eigen::Matrix<double, -1, -1>;
  using ret_type = var_value<Eigen::Matrix<double, -1, -1>>;

  if (K == 0) {
    return ret_type(ret_val_type());
  }
  if (K == 1) {
    return ret_type(Eigen::Matrix<double, -1, -1>::Identity(1, 1));
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<T2>, stan::math::var_value<double>>::value) {
    if (::nico::chunked_functions::read_of_a_correlation_runs_by_chunks(CPCs, static_cast<const T1*>(nullptr), static_cast<long>(K))) {
      return ::nico::chunked_functions::read_of_a_correlation_as_var_matrix_by_chunks<ret_type>(CPCs, static_cast<const T1*>(nullptr), static_cast<long>(K), false, &log_prob);
    }
  }
#endif
  size_t pos = 0;
  double acc_val = 0;
  // no need to abs() because this Jacobian determinant
  // is strictly positive (and triangular)
  // see inverse of Jacobian in equation 11 of LKJ paper
  for (size_t k = 1; k <= (K - 2); k++) {
    for (size_t i = k + 1; i <= K; i++) {
      acc_val += (K - k - 1) * log1m(square(CPCs.val().coeff(pos)));
      pos++;
    }
  }

  log_prob += 0.5 * acc_val;

#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::auto_chunking::more_than_one_chunk()) {
    reverse_pass_callback([K, CPCs, log_prob]() mutable {
      const double scale = log_prob.adj();
      const auto& cpc_v_rev = CPCs.val();
      auto cpc_a_rev = CPCs.adj();
      size_t pos_rev = static_cast<size_t>(CPCs.size()) - 2;
      for (size_t k = K - 2; k >= 1; --k) {
        const double fac = scale * static_cast<double>(K - k - 1);
        for (size_t i = K; i >= k + 1; --i) {
          const double c = cpc_v_rev.coeff(static_cast<Eigen::Index>(pos_rev));
          cpc_a_rev.coeffRef(static_cast<Eigen::Index>(pos_rev))
              -= fac * c / (1.0 - c * c);
          --pos_rev;
        }
      }
    });
    return read_corr_L(CPCs, K);
  }
#endif
  reverse_pass_callback([K, CPCs, log_prob]() mutable {
    double acc_adj = log_prob.adj() * 0.5;

    size_t pos = CPCs.size() - 2;
    for (size_t k = K - 2; k >= 1; --k) {
      for (size_t i = K; i >= k + 1; --i) {
        CPCs.adj().coeffRef(pos) -= 2.0 * acc_adj * (K - k - 1)
                                    * CPCs.val().coeff(pos)
                                    / (1.0 - square(CPCs.val().coeff(pos)));
        pos--;
      }
    }
  });

  return read_corr_L(CPCs, K);
}

}  // namespace math
}  // namespace stan
#endif
