#pragma once
//// lkj_corr_rng, its K x K result in the storage made once (functions/draws_of_an_rng_in_storage_made_once.hpp,
//// eigen_of_draws_in_storage_made_once): Stan's own body of stan/math/prim/prob/lkj_corr_rng.hpp, its check, then
//// lkj_corr_cholesky_rng (functions/lkj_corr_cholesky_rng.hpp, its factor in its own block), then Stan's own body of
//// multiply_lower_tri_self_transpose (stock prim/fun/multiply_lower_tri_self_transpose.hpp, the double overload) written
//// into the result block. Stock's Lt = L.transpose() copy is read in place: Lt.col(m).head(k) is L.row(m).head(k).
//// Copied from functions/normal_rng.hpp.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <NicoStan/auto_chunking_in_var/functions/lkj_corr_cholesky_rng.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <cstddef>

namespace nico {
namespace chunked_functions {

template <class RNG>
inline Eigen::Map<const Eigen::Matrix<double, -1, -1>> lkj_corr_rng_into_storage_made_once(const std::size_t K,
                                                                                          const double eta,
                                                                                          RNG& rng) {

      static constexpr const char* function = "lkj_corr_rng";
      stan::math::check_positive(function, "Shape parameter", eta);
      Eigen::Map<Eigen::Matrix<double, -1, -1>> L = lkj_corr_cholesky_rng_in_a_block_made_once(K, eta, rng);
      //// (multiply_lower_tri_self_transpose(L), stock's double body)
      const int Kr = static_cast<int>(L.rows());
      Eigen::Map<Eigen::Matrix<double, -1, -1>> LLt
          = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(Kr, Kr);
      if (Kr == 0) {
            return Eigen::Map<const Eigen::Matrix<double, -1, -1>>(LLt.data(), 0, 0);
      }
      if (Kr == 1) {
            LLt(0, 0) = L(0, 0) * L(0, 0);
            return Eigen::Map<const Eigen::Matrix<double, -1, -1>>(LLt.data(), 1, 1);
      }
      const int J = static_cast<int>(L.cols());
      for (int m = 0; m < Kr; ++m) {
            const int k = (J < m + 1) ? J : m + 1;
            LLt(m, m) = L.row(m).head(k).squaredNorm();
            for (int n = (m + 1); n < Kr; ++n) {
                  LLt(n, m) = LLt(m, n) = L.row(m).head(k).dot(L.row(n).head(k));
            }
      }
      return Eigen::Map<const Eigen::Matrix<double, -1, -1>>(LLt.data(), Kr, Kr);

}

}  // namespace chunked_functions
}  // namespace nico
