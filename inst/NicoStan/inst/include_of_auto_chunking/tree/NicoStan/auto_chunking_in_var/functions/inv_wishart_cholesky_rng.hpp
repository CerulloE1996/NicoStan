#pragma once
//// inv_wishart_cholesky_rng, its K x K result in the storage made once (functions/draws_of_an_rng_in_storage_made_once.hpp,
//// eigen_of_draws_in_storage_made_once): Stan's own body of stan/math/prim/prob/inv_wishart_cholesky_rng.hpp (its checks
//// in its order, B drawn by normal_rng and chi_square_rng in its order from the same generator, B in its own block made
//// once instead of the Eigen::Matrix Stan makes), then mdivide_right_tri_low(L_S, B) = L_S tri_low(B)^-1 as Stan's
//// mdivide_right_tri<Eigen::Lower> does it for numbers (stock prim/fun/mdivide_right_tri.hpp: the transposed lower
//// triangle of B solved against L_S transposed), solved in place in the result block, which first holds L_S.
//// Copied from functions/normal_rng.hpp.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/prob/normal_rng.hpp>
#include <stan/math/prim/prob/chi_square_rng.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <class RNG>
inline Eigen::Map<const Eigen::Matrix<double, -1, -1>> inv_wishart_cholesky_rng_into_storage_made_once(
    const double nu,
    const Eigen::Matrix<double, -1, -1>& L_S,
    RNG& rng) {

      static constexpr const char* function = "inv_wishart_cholesky_rng";
      const Eigen::Index k = L_S.rows();
      stan::math::check_square(function, "Cholesky Scale matrix", L_S);
      stan::math::check_greater(function, "degrees of freedom > dims - 1", nu, k - 1);
      stan::math::check_cholesky_factor(function, "Cholesky Scale matrix", L_S);
      Eigen::Map<Eigen::Matrix<double, -1, -1>> B = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(k, k);
      B.setZero();
      for (int j = 0; j < k; ++j) {
            for (int i = 0; i < j; ++i) {
                  B(j, i) = stan::math::normal_rng(0, 1, rng);
            }
            B(j, j) = std::sqrt(stan::math::chi_square_rng(nu - k + j + 1, rng));
      }
      //// (mdivide_right_tri_low(L_S, B), stock's checks, then its solve, in place)
      stan::math::check_square("mdivide_right_tri", "A", B);
      stan::math::check_multiplicable("mdivide_right_tri", "b", L_S, "A", B);
      Eigen::Map<Eigen::Matrix<double, -1, -1>> result
          = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(L_S.rows(), k);
      if (k == 0) {
            return Eigen::Map<const Eigen::Matrix<double, -1, -1>>(result.data(), L_S.rows(), 0);
      }
      result = L_S;
      auto result_transposed = result.transpose();
      B.template triangularView<Eigen::Lower>().transpose().solveInPlace(result_transposed);
      return Eigen::Map<const Eigen::Matrix<double, -1, -1>>(result.data(), result.rows(), result.cols());

}

}  // namespace chunked_functions
}  // namespace nico
