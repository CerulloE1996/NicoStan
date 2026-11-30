#pragma once
//// matrix_normal_prec_rng, its m x n result in the storage made once (functions/draws_of_an_rng_in_storage_made_once.hpp,
//// eigen_of_draws_in_storage_made_once): Stan's own body of stan/math/prim/prob/matrix_normal_prec_rng.hpp (the tree's
//// own header, lines 43-120), its checks in its order and its draws in its order from the same generator. Every
//// working matrix (the factors of Sigma and D, X, the transposed solve W, Y) and both stddev columns are their own
//// blocks made once. No Eigen LDLT object is made: each factor is Eigen's own in-place LDLT on its block, agent 077's
//// ldlt_in_place_of_a_block (functions/inv_wishart_rng.hpp:49-67; ldlt_inplace<Lower>::unblocked, LDLT.h:300, its
//// transpositions in the storage made once). Stan's check_pos_semidefinite(LDLT) (prim/err/check_pos_semidefinite.hpp:
//// 61-67) is written out with its own message. ldlt.matrixU() is the factor's adjoint as a unit upper triangle
//// (LDLT.h:480-482), vectorD() its diagonal, and its solve(B) copies B then solves in place, so each solve is done in
//// place on its block. The products with transpositionsP() are Eigen's own row / column swaps
//// (Eigen/src/Core/Transpositions.h transposition_matrix_product: P' * Y swaps rows k = m-1 .. 0; Y * P swaps columns
//// k = 0 .. n-1), done in place on Y; then Y += Mu (stock's Mu + (...), a + b = b + a).
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inv_wishart_rng.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <boost/random/normal_distribution.hpp>
#include <boost/random/variate_generator.hpp>

namespace nico {
namespace chunked_functions {

template <class RNG>
inline Eigen::Map<const Eigen::Matrix<double, -1, -1>> matrix_normal_prec_rng_into_storage_made_once(
    const Eigen::Matrix<double, -1, -1>& Mu,
    const Eigen::Matrix<double, -1, -1>& Sigma,
    const Eigen::Matrix<double, -1, -1>& D,
    RNG& rng) {

      using boost::normal_distribution;
      using boost::variate_generator;
      using matrix_in_a_block = Eigen::Map<Eigen::Matrix<double, -1, -1>>;
      using column_in_a_block = Eigen::Map<Eigen::Matrix<double, -1, 1>>;
      static constexpr const char* function = "matrix_normal_prec_rng";
      stan::math::check_positive(function, "Sigma rows", Sigma.rows());
      stan::math::check_finite(function, "Sigma", Sigma);
      stan::math::check_symmetric(function, "Sigma", Sigma);
      stan::math::check_positive(function, "D rows", D.rows());
      stan::math::check_finite(function, "D", D);
      stan::math::check_symmetric(function, "D", D);
      stan::math::check_size_match(function, "Rows of location parameter", Mu.rows(), "Rows of Sigma", Sigma.rows());
      stan::math::check_size_match(function, "Columns of location parameter", Mu.cols(), "Rows of D", D.rows());
      stan::math::check_finite(function, "Location parameter", Mu);

      //// (stock's Sigma_ldlt(Sigma) and D_ldlt(D))
      matrix_in_a_block factor_of_Sigma
          = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(Sigma.rows(), Sigma.cols());
      factor_of_Sigma = Sigma;
      int* transpositions_of_Sigma = nullptr;
      bool Sigma_is_positive = false;
      const bool Sigma_factored = ldlt_in_place_of_a_block(factor_of_Sigma, transpositions_of_Sigma, Sigma_is_positive);
      matrix_in_a_block factor_of_D = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(D.rows(), D.cols());
      factor_of_D = D;
      int* transpositions_of_D = nullptr;
      bool D_is_positive = false;
      const bool D_factored = ldlt_in_place_of_a_block(factor_of_D, transpositions_of_D, D_is_positive);

      //// (check_pos_semidefinite(function, "Sigma", Sigma_ldlt); check_pos_semidefinite(function, "D", D_ldlt);)
      //// (cut MR4, cdb946f3's note: stock's test, every number of vectorD at least 0, so a NaN in the diagonal throws as
      ////  in stock)
      if (!Sigma_factored || !(factor_of_Sigma.diagonal().array() >= 0.0).all()) {
            stan::math::throw_domain_error(function, "Sigma", "is not positive semi-definite.", "");
      }
      if (!D_factored || !(factor_of_D.diagonal().array() >= 0.0).all()) {
            stan::math::throw_domain_error(function, "D", "is not positive semi-definite.", "");
      }

      const int m = Sigma.rows();
      const int n = D.rows();
      variate_generator<RNG&, normal_distribution<> > std_normal_rng{rng, normal_distribution<>(0, 1)};

      //// (X = sqrt[DS]^(-1) C sqrt[DD]^(-1), as stock)
      matrix_in_a_block X = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(m, n);
      column_in_a_block row_stddev = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, 1>>(m, 1);
      row_stddev = factor_of_Sigma.diagonal().array().inverse().sqrt().matrix();
      column_in_a_block col_stddev = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, 1>>(n, 1);
      col_stddev = factor_of_D.diagonal().array().inverse().sqrt().matrix();
      for (int col = 0; col < n; ++col) {
            for (int row = 0; row < m; ++row) {
                  const double stddev = row_stddev(row) * col_stddev(col);
                  X(row, col) = stddev * std_normal_rng();
            }
      }

      //// (Sigma_ldlt.matrixU().solve(X), in place on X)
      factor_of_Sigma.transpose().triangularView<Eigen::UnitUpper>().solveInPlace(X);
      //// (D_ldlt.matrixU().solve(X'), in place on its block W)
      matrix_in_a_block W = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(n, m);
      W = X.transpose();
      factor_of_D.transpose().triangularView<Eigen::UnitUpper>().solveInPlace(W);
      //// (Y = Mu + PS' W' PD)
      matrix_in_a_block Y = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(m, n);
      Y = W.transpose();
      for (Eigen::Index k = m - 1; k >= 0; --k) {
            const Eigen::Index j = transpositions_of_Sigma[k];
            if (j != k) {
                  Y.row(k).swap(Y.row(j));
            }
      }
      for (Eigen::Index k = 0; k < n; ++k) {
            const Eigen::Index j = transpositions_of_D[k];
            if (j != k) {
                  Y.col(k).swap(Y.col(j));
            }
      }
      Y += Mu;
      return Eigen::Map<const Eigen::Matrix<double, -1, -1>>(Y.data(), m, n);

}

}  // namespace chunked_functions
}  // namespace nico
