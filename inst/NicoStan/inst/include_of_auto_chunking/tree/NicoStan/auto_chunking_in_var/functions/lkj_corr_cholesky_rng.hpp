#pragma once
//// lkj_corr_cholesky_rng, its K x K result in the storage made once (functions/draws_of_an_rng_in_storage_made_once.hpp,
//// eigen_of_draws_in_storage_made_once): Stan's own body of stan/math/prim/prob/lkj_corr_cholesky_rng.hpp (its check,
//// its CPCs drawn by beta_rng in its order from the same generator) and then Stan's own body of read_corr_L(CPCs, K)
//// (stock prim/fun/read_corr_L.hpp, the double overload, line for line), with its CPCs, its acc and its L each in their
//// own block made once instead of the Eigen::Array / Eigen::Matrix Stan makes. Stock's temp (a copy of each CPCs
//// segment) is read in place from the CPCs block. Copied from functions/normal_rng.hpp.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/prob/beta_rng.hpp>
#include <cmath>
#include <cstddef>

namespace nico {
namespace chunked_functions {

//// (the K x K factor as a writable view of its block; lkj_corr_rng reads it from here)
template <class RNG>
inline Eigen::Map<Eigen::Matrix<double, -1, -1>> lkj_corr_cholesky_rng_in_a_block_made_once(const std::size_t K,
                                                                                            const double eta,
                                                                                            RNG& rng) {

      using std::sqrt;
      static constexpr const char* function = "lkj_corr_cholesky_rng";
      stan::math::check_positive(function, "Shape parameter", eta);
      const Eigen::Index n_CPCs = static_cast<Eigen::Index>((K * (K - 1)) / 2);
      Eigen::Map<Eigen::Matrix<double, -1, -1>> CPCs
          = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(n_CPCs, 1);
      double alpha = eta + 0.5 * (K - 1);
      unsigned int count = 0;
      for (std::size_t i = 0; i < (K - 1); i++) {
            alpha -= 0.5;
            for (std::size_t j = i + 1; j < K; j++) {
                  CPCs(count, 0) = 2.0 * stan::math::beta_rng(alpha, alpha, rng) - 1.0;
                  count++;
            }
      }
      //// (read_corr_L(CPCs, K), stock's double body)
      const Eigen::Index Ki = static_cast<Eigen::Index>(K);
      Eigen::Map<Eigen::Matrix<double, -1, -1>> L = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(Ki, Ki);
      if (K == 0) {
            return L;
      }
      if (K == 1) {
            L.setIdentity();
            return L;
      }
      Eigen::Map<Eigen::Matrix<double, -1, -1>> acc = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(Ki - 1, 1);
      acc.setOnes();
      L.setZero();
      Eigen::Index position = 0;
      Eigen::Index pull = Ki - 1;
      L(0, 0) = 1.0;
      L.col(0).tail(pull) = CPCs.col(0).head(pull);
      acc.col(0).tail(pull).array() = 1.0 - CPCs.col(0).head(pull).array().square();
      for (Eigen::Index i = 1; i < (Ki - 1); i++) {
            position += pull;
            pull--;
            L(i, i) = sqrt(acc(i - 1, 0));
            L.col(i).tail(pull).array() = CPCs.col(0).segment(position, pull).array() * acc.col(0).tail(pull).array().sqrt();
            acc.col(0).tail(pull).array() *= 1.0 - CPCs.col(0).segment(position, pull).array().square();
      }
      L(Ki - 1, Ki - 1) = sqrt(acc(Ki - 2, 0));
      return L;

}

template <class RNG>
inline Eigen::Map<const Eigen::Matrix<double, -1, -1>> lkj_corr_cholesky_rng_into_storage_made_once(const std::size_t K,
                                                                                                   const double eta,
                                                                                                   RNG& rng) {

      Eigen::Map<Eigen::Matrix<double, -1, -1>> L = lkj_corr_cholesky_rng_in_a_block_made_once(K, eta, rng);
      return Eigen::Map<const Eigen::Matrix<double, -1, -1>>(L.data(), L.rows(), L.cols());

}

}  // namespace chunked_functions
}  // namespace nico
