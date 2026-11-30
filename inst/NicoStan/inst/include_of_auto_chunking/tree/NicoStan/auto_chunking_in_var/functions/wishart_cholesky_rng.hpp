#pragma once
//// The chunked route of Stan's Wishart Cholesky draw, its K x K result and its K x K working matrix B each in its own
//// block of the storage made once (functions/draws_of_an_rng_in_storage_made_once.hpp:
//// eigen_of_draws_in_storage_made_once): Stan's own body of stan/math/prim/prob/wishart_cholesky_rng.hpp (the tree's
//// own header, its body inside nico_body_of_the_call), its checks in its order and its draws in its order from the
//// same generator; B = Zero(k, k) is a block set to zero and filled in Stan's order, and
//// L_S.triangularView<Lower>() * B.transpose() is written with noalias into the result's block, given as a view
//// (Eigen::Map<const ...>). Copied from functions/normal_rng.hpp.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/prob/chi_square_rng.hpp>
#include <stan/math/prim/prob/normal_rng.hpp>
#include <cmath>
#include <type_traits>

namespace nico {
namespace chunked_functions {

template <typename T_L, class RNG>
inline Eigen::Map<const std::decay_t<T_L>> wishart_cholesky_rng_into_storage_made_once(double nu,
                                                                                       const T_L& L_S,
                                                                                       RNG& rng) {

      using matrix_of_numbers = std::decay_t<T_L>;
      static constexpr const char* function = "wishart_cholesky_rng";
      stan::math::index_type_t<matrix_of_numbers> k = L_S.rows();
      stan::math::check_greater(function, "degrees of freedom > dims - 1", nu, k - 1);
      stan::math::check_square(function, "Cholesky Scale matrix", L_S);
      stan::math::check_cholesky_factor(function, "Cholesky Scale matrix", L_S);

      Eigen::Map<matrix_of_numbers> B = eigen_of_draws_in_storage_made_once<matrix_of_numbers>(k, k);
      B.setZero();
      for (int j = 0; j < k; ++j) {
            for (int i = 0; i < j; ++i) {
                  B(i, j) = stan::math::normal_rng(0, 1, rng);
            }
            B(j, j) = std::sqrt(stan::math::chi_square_rng(nu - j, rng));
      }
      Eigen::Map<matrix_of_numbers> result = eigen_of_draws_in_storage_made_once<matrix_of_numbers>(k, k);
      result.noalias() = L_S.template triangularView<Eigen::Lower>() * B.transpose();
      return Eigen::Map<const matrix_of_numbers>(result.data(), k, k);

}

}  // namespace chunked_functions
}  // namespace nico
