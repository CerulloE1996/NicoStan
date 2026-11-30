#pragma once
//// The chunked route of Stan's Wishart draw, its K x K result and every K x K working matrix in its own block of the
//// storage made once (functions/draws_of_an_rng_in_storage_made_once.hpp: eigen_of_draws_in_storage_made_once):
//// Stan's own body of stan/math/prim/prob/wishart_rng.hpp (the tree's own header, its body inside
//// nico_body_of_the_call), its checks in its order and its draws in its order from the same generator.
//// Where Stan makes a matrix, the same maths is written into a block made once:
////   S.llt()                   -> Eigen's own in-place step of LLT::compute (Traits::inplace_decomposition =
////                                internal::llt_inplace<double, Lower>::blocked) on a block holding a copy of S;
////                                -1 is Eigen's Success, so check_pos_definite(function, name, llt)'s own test
////                                (info != Success or a diagonal not > 0) and its own message are kept
////   llt_of_S.matrixU()        -> Eigen's Traits::getU for Lower: the factor's adjoint, its upper triangle
////   B = Zero(k, k)            -> a block set to zero, filled in Stan's order
////   B * llt_of_S.matrixU()    -> written with noalias into a block
////   crossprod(M)              -> Stan's own tcrossprod(M.transpose()) body (prim/fun/tcrossprod.hpp): setZero,
////                                selfadjointView<Upper>().rankUpdate(M.transpose()), then the lower triangle
////                                copied from the upper one, as Stan's conversion of the self-adjoint view does
//// and given as a view (Eigen::Map<const ...>) of the result's block. Copied from functions/normal_rng.hpp.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/prob/chi_square_rng.hpp>
#include <stan/math/prim/prob/normal_rng.hpp>
#include <cmath>
#include <type_traits>

namespace nico {
namespace chunked_functions {

template <typename T_S, class RNG>
inline Eigen::Map<const std::decay_t<T_S>> wishart_rng_into_storage_made_once(double nu,
                                                                              const T_S& S,
                                                                              RNG& rng) {

      using matrix_of_numbers = std::decay_t<T_S>;
      static constexpr const char* function = "wishart_rng";
      stan::math::index_type_t<matrix_of_numbers> k = S.rows();
      stan::math::check_square(function, "scale parameter", S);
      stan::math::check_symmetric(function, "scale parameter", S);
      stan::math::check_greater(function, "degrees of freedom > dims - 1", nu, k - 1);

      Eigen::Map<matrix_of_numbers> factor_of_S = eigen_of_draws_in_storage_made_once<matrix_of_numbers>(k, k);
      factor_of_S = S;
      const Eigen::Index place_of_a_failure = Eigen::internal::llt_inplace<double, Eigen::Lower>::blocked(factor_of_S);
      if (place_of_a_failure != -1 || !(factor_of_S.diagonal().array() > 0.0).all()) {
            //// (check_pos_definite("wishart_rng", "scale parameter", llt_of_S), its own message)
            stan::math::throw_domain_error("wishart_rng", "Matrix", " is not positive definite", "scale parameter");
      }

      Eigen::Map<matrix_of_numbers> B = eigen_of_draws_in_storage_made_once<matrix_of_numbers>(k, k);
      B.setZero();
      for (int j = 0; j < k; ++j) {
            for (int i = 0; i < j; ++i) {
                  B(i, j) = stan::math::normal_rng(0, 1, rng);
            }
            B(j, j) = std::sqrt(stan::math::chi_square_rng(nu - j, rng));
      }
      Eigen::Map<matrix_of_numbers> B_times_U = eigen_of_draws_in_storage_made_once<matrix_of_numbers>(k, k);
      B_times_U.noalias() = B * factor_of_S.adjoint().template triangularView<Eigen::Upper>();

      //// (crossprod(M) = tcrossprod(M.transpose()), Stan's own body: 0 rows gives the empty matrix; else
      ////  setZero, rankUpdate of the upper triangle, the full symmetric matrix as the result)
      Eigen::Map<matrix_of_numbers> result = eigen_of_draws_in_storage_made_once<matrix_of_numbers>(k, k);
      //// (cut WR1, cdb946f3's 05:4x: stock's to_ref evaluates M = (B U)^T into a plain column-major matrix, so the same
      ////  into a block made once, and the rank update reads it, Eigen's own kernel of that storage order)
      Eigen::Map<matrix_of_numbers> M_ref = eigen_of_draws_in_storage_made_once<matrix_of_numbers>(k, k);
      M_ref = B_times_U.transpose();
      if (k == 1) {
            //// (stock's one row: M_ref * M_ref.transpose())
            result.noalias() = M_ref * M_ref.transpose();
      } else if (k > 0) {
            result.setZero().template selfadjointView<Eigen::Upper>().rankUpdate(M_ref);
            for (Eigen::Index j = 0; j < k; ++j) {
                  for (Eigen::Index i = j + 1; i < k; ++i) {
                        result(i, j) = result(j, i);
                  }
            }
      }
      return Eigen::Map<const matrix_of_numbers>(result.data(), k, k);

}

}  // namespace chunked_functions
}  // namespace nico
