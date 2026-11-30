#pragma once
//// gaussian_dlm_obs_rng, its r x T draws y, the three LDLT factors of V, W and C0 and the working columns (theta_t,
//// the mean, z) each in its own block of the storage made once (eigen_of_draws_in_storage_made_once,
//// functions/draws_of_an_rng_in_storage_made_once.hpp:66-75): Stan's own body of
//// stan/math/prim/prob/gaussian_dlm_obs_rng.hpp (the tree's own header, its body below the gate), its checks in its
//// order, each factor Eigen's own in-place LDLT run on its block (agent 077's ldlt_in_place_of_a_block,
//// functions/inv_wishart_rng.hpp:46-66, the algorithm V.ldlt() runs; its transpositions in the storage made once),
//// Stan's check_pos_semidefinite of an LDLT (prim/err/check_pos_semidefinite.hpp:61-67) written out with its own
//// message, and its draws in its order from the same generator: Stan's internal::multi_normal_semidefinite_rng (same
//// header, lines 31-55) term for term, z(i) = sqrt(D(i)) * draw, then mu + P' (L z), written into the blocks taken
//// once before the loop over T instead of the Eigen vectors Stan makes at each step. V is taken into its block first
//// (as a matrix, or as the diagonal of a vector, as stock's second overload makes it) and checked there. The result
//// is a read-only Map of y.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inv_wishart_rng.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <boost/random/normal_distribution.hpp>
#include <boost/random/variate_generator.hpp>
#include <algorithm>
#include <cmath>

namespace nico {
namespace chunked_functions {

//// (Stan's check_pos_semidefinite of an LDLT, prim/err/check_pos_semidefinite.hpp:61-67, on a factor in its block:
////  info() != Success or a negative entry of vectorD())
inline void check_pos_semidefinite_of_a_block(const char* function,
                                              const char* name,
                                              const bool factored,
                                              const Eigen::Map<Eigen::Matrix<double, -1, -1>>& factor) {

      //// (cut MR4, cdb946f3's note: stock's test, every number of vectorD at least 0, so a NaN in the diagonal throws as
      ////  in stock)
      if (!factored || !(factor.diagonal().array() >= 0.0).all()) {
            stan::math::throw_domain_error(function, name, "is not positive semi-definite.", "");
      }

}

//// (Stan's internal::multi_normal_semidefinite_rng, its draws in its order, into out by reference: z the block of M
////  numbers taken once; S_ldlt.vectorD() the factor's diagonal, matrixL() its unit lower triangle, transpositionsP()'
////  its swaps applied last to first (Eigen's transposition_matrix_product, Transposed); mu is read before out is
////  written, so out may not be mu)
template <typename T_mu, class RNG>
inline void multi_normal_semidefinite_rng_into_its_block(const T_mu& mu,
                                                         const Eigen::Map<Eigen::Matrix<double, -1, -1>>& factor,
                                                         const int* transpositions_of_the_factor,
                                                         RNG& rng,
                                                         Eigen::Ref<Eigen::Matrix<double, -1, 1>> z,
                                                         Eigen::Ref<Eigen::Matrix<double, -1, 1>> out) {

      using boost::normal_distribution;
      using boost::variate_generator;
      variate_generator<RNG&, normal_distribution<> > std_normal_rng{rng, normal_distribution<>(0, 1)};
      const Eigen::Index M = factor.rows();
      for (Eigen::Index i = 0; i < M; i++) {
            z(i) = std::sqrt(factor(i, i)) * std_normal_rng();
      }
      out.noalias() = factor.template triangularView<Eigen::UnitLower>() * z;
      for (Eigen::Index k = M - 1; k >= 0; --k) {
            const Eigen::Index j = transpositions_of_the_factor[k];
            if (j != k) {
                  std::swap(out(k), out(j));
            }
      }
      out += mu;

}

template <typename T_V, class RNG>
inline Eigen::Map<const Eigen::Matrix<double, -1, -1>> gaussian_dlm_obs_rng_into_storage_made_once(
    const Eigen::Matrix<double, -1, -1>& F,
    const Eigen::Matrix<double, -1, -1>& G,
    const T_V& V,
    const Eigen::Matrix<double, -1, -1>& W,
    const Eigen::Matrix<double, -1, 1>& m0,
    const Eigen::Matrix<double, -1, -1>& C0,
    const int T,
    RNG& rng) {

      using matrix_in_a_block = Eigen::Map<Eigen::Matrix<double, -1, -1>>;
      static constexpr const char* function = "gaussian_dlm_obs_rng";
      using stan::math::check_finite;
      using stan::math::check_positive;
      using stan::math::check_size_match;
      using stan::math::check_square;
      using stan::math::check_symmetric;

      const int r = F.cols();  // number of variables
      const int n = G.rows();  // number of states

      //// (V into its block first: as given, or the matrix of its diagonal as stock's second overload makes it)
      matrix_in_a_block V_factor = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(V.rows(), V.cols());
      V_factor = V;

      check_size_match(function, "rows of F", F.rows(), "rows of G", n);
      check_finite(function, "F", F);
      check_square(function, "G", G);
      check_finite(function, "G", G);
      check_size_match(function, "rows of V", V_factor.rows(), "cols of F", r);
      check_finite(function, "V", V_factor);
      check_positive(function, "V rows", V_factor.rows());
      check_symmetric(function, "V", V_factor);
      check_size_match(function, "rows of W", W.rows(), "rows of G", n);
      check_finite(function, "W", W);
      check_positive(function, "W rows", W.rows());
      check_symmetric(function, "W", W);
      check_size_match(function, "rows of W", W.rows(), "rows of G", n);
      check_size_match(function, "size of m0", m0.size(), "rows of G", n);
      check_finite(function, "m0", m0);
      check_size_match(function, "rows of C0", C0.rows(), "rows of G", n);
      check_finite(function, "C0", C0);
      check_positive(function, "C0 rows", C0.rows());
      check_symmetric(function, "C0", C0);
      check_positive(function, "T", T);

      //// (each factor in place in its own block: V_ldlt, W_ldlt, C0_ldlt, each checked as Stan checks it)
      int* transpositions_of_V = nullptr;
      bool V_is_positive = false;
      const bool V_factored = ldlt_in_place_of_a_block(V_factor, transpositions_of_V, V_is_positive);
      check_pos_semidefinite_of_a_block(function, "V", V_factored, V_factor);
      matrix_in_a_block W_factor = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(n, n);
      W_factor = W;
      int* transpositions_of_W = nullptr;
      bool W_is_positive = false;
      const bool W_factored = ldlt_in_place_of_a_block(W_factor, transpositions_of_W, W_is_positive);
      check_pos_semidefinite_of_a_block(function, "W", W_factored, W_factor);
      matrix_in_a_block C0_factor = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(n, n);
      C0_factor = C0;
      int* transpositions_of_C0 = nullptr;
      bool C0_is_positive = false;
      const bool C0_factored = ldlt_in_place_of_a_block(C0_factor, transpositions_of_C0, C0_is_positive);
      check_pos_semidefinite_of_a_block(function, "C0", C0_factored, C0_factor);

      //// (the draws and the working columns, each taken once before the loop over T)
      matrix_in_a_block y = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(r, T);
      matrix_in_a_block theta_t = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(n, 1);
      const int m = std::max(n, r);
      matrix_in_a_block mean = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(m, 1);
      matrix_in_a_block z = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(m, 1);

      multi_normal_semidefinite_rng_into_its_block(m0, C0_factor, transpositions_of_C0, rng, z.col(0).head(n),
                                                   theta_t.col(0));
      for (int t = 0; t < T; ++t) {
            mean.col(0).head(n).noalias() = G * theta_t.col(0);
            multi_normal_semidefinite_rng_into_its_block(mean.col(0).head(n), W_factor, transpositions_of_W, rng,
                                                         z.col(0).head(n), theta_t.col(0));
            mean.col(0).head(r).noalias() = F.transpose() * theta_t.col(0);
            multi_normal_semidefinite_rng_into_its_block(mean.col(0).head(r), V_factor, transpositions_of_V, rng,
                                                         z.col(0).head(r), y.col(t));
      }
      return Eigen::Map<const Eigen::Matrix<double, -1, -1>>(y.data(), r, T);

}

}  // namespace chunked_functions
}  // namespace nico
