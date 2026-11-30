#pragma once
//// inv_wishart_rng, its K x K result in the storage made once (functions/draws_of_an_rng_in_storage_made_once.hpp,
//// eigen_of_draws_in_storage_made_once): Stan's own body of stan/math/prim/prob/inv_wishart_rng.hpp, its checks in its
//// order, then line for line the bodies it calls: the LDLT solve for S_inv, wishart_rng(nu, S_inv, rng) (stock
//// prim/prob/wishart_rng.hpp: its checks, its LLT, B drawn in its order from the same generator,
//// crossprod(B * llt.matrixU()) as stock's tcrossprod does it, an Upper rankUpdate), inverse_spd (stock
//// prim/fun/inverse_spd.hpp: 0.5 (m + m'), its LDLT and its checks, the solve against the identity), and
//// 0.5 (asym' + asym). Every K x K working matrix (S_inv, the factor of S, the factor of S_inv, B, B U, the Wishart
//// draw, mmt, asym) is its own block made once. No Eigen::LDLT / Eigen::LLT object is made: each factor is Eigen's own
//// in-place algorithm run on its block, the one those objects run (Eigen/src/Cholesky/LDLT.h:300
//// ldlt_inplace<Lower>::unblocked, its transpositions and its workspace in the storage made once; LLT.h:339
//// llt_inplace<double, Lower>::blocked), and each solve is LDLT.h's _solve_impl_transposed step for step, in place.
//// Stan's check_pos_definite of an LDLT / an LLT (prim/err/check_pos_definite.hpp) is written out with its own messages.
//// (wishart_rng's own chunked file, functions/wishart_rng.hpp of agent 081, takes a whole double matrix S, so S_inv in
////  its block would be copied into a whole matrix to call it; its body is written here on the blocks instead.)
//// Copied from functions/normal_rng.hpp.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/prob/normal_rng.hpp>
#include <stan/math/prim/prob/chi_square_rng.hpp>
#include <cmath>
#include <limits>

namespace nico {
namespace chunked_functions {

//// (the transpositions Eigen's ldlt_inplace<Lower>::unblocked writes, LDLT.h:305/313/328/378: its StorageIndex,
////  setIdentity() and coeffRef(k), on k integers in the storage made once. Eigen's Map<Transpositions> maps const
////  indices (Transpositions.h:206) and Eigen::Transpositions allocates, so neither can be written in place)
struct transpositions_in_the_storage_made_once {

      using StorageIndex = int;
      int* first;
      Eigen::Index n;
      void setIdentity() {
            for (Eigen::Index i = 0; i < n; ++i) {
                  first[i] = static_cast<int>(i);
            }
      }
      int& coeffRef(const Eigen::Index i) {
            return first[i];
      }

};

//// (Eigen's LDLT<Lower>::compute on a block, in place: its transpositions in the storage made once; true when
////  Eigen's info() would be Success, and factor_is_positive as its isPositive())
inline bool ldlt_in_place_of_a_block(Eigen::Map<Eigen::Matrix<double, -1, -1>>& factor,
                                     int*& transpositions_of_the_factor,
                                     bool& factor_is_positive) {

      const Eigen::Index k = factor.rows();
      void* place_of_the_view = nullptr;
      transpositions_of_the_factor = ::nico::auto_chunking::integers_in_storage_made_once(
          static_cast<std::size_t>(k > 0 ? k : 1), place_of_the_view);
      transpositions_in_the_storage_made_once transpositions{transpositions_of_the_factor, k};
      Eigen::Map<Eigen::Matrix<double, -1, -1>> workspace_of_the_factor
          = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(k, 1);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> temp(workspace_of_the_factor.data(), k);
      Eigen::internal::SignMatrix sign = Eigen::internal::ZeroSign;
      const bool succeeded = Eigen::internal::ldlt_inplace<Eigen::Lower>::unblocked(factor, transpositions, temp, sign);
      factor_is_positive = (sign == Eigen::internal::PositiveSemiDef || sign == Eigen::internal::ZeroSign);
      return succeeded;

}

//// (Eigen's LDLT::solve(dst) into dst, in place: LDLT.h _solve_impl_transposed<true>, step for step)
inline void solve_in_place_by_the_ldlt_of_a_block(const Eigen::Map<Eigen::Matrix<double, -1, -1>>& factor,
                                                  const int* transpositions_of_the_factor,
                                                  Eigen::Map<Eigen::Matrix<double, -1, -1>>& dst) {

      using std::abs;
      const Eigen::Index k = factor.rows();
      for (Eigen::Index i = 0; i < k; ++i) {
            const Eigen::Index j = transpositions_of_the_factor[i];
            if (j != i) {
                  dst.row(i).swap(dst.row(j));
            }
      }
      factor.template triangularView<Eigen::UnitLower>().solveInPlace(dst);
      const double tolerance = (std::numeric_limits<double>::min)();
      for (Eigen::Index i = 0; i < k; ++i) {
            if (abs(factor(i, i)) > tolerance) {
                  dst.row(i) /= factor(i, i);
            } else {
                  dst.row(i).setZero();
            }
      }
      factor.template triangularView<Eigen::UnitLower>().transpose().solveInPlace(dst);
      for (Eigen::Index i = k - 1; i >= 0; --i) {
            const Eigen::Index j = transpositions_of_the_factor[i];
            if (j != i) {
                  dst.row(i).swap(dst.row(j));
            }
      }

}

template <class RNG>
inline Eigen::Map<const Eigen::Matrix<double, -1, -1>> inv_wishart_rng_into_storage_made_once(
    const double nu,
    const Eigen::Matrix<double, -1, -1>& S,
    RNG& rng) {

      using matrix_in_a_block = Eigen::Map<Eigen::Matrix<double, -1, -1>>;
      static constexpr const char* function = "inv_wishart_rng";
      const Eigen::Index k = S.rows();
      stan::math::check_greater(function, "degrees of freedom > dims - 1", nu, k - 1);
      stan::math::check_square(function, "scale parameter", S);
      stan::math::check_symmetric(function, "scale parameter", S);
      matrix_in_a_block S_inv = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(k, k);
      S_inv.setIdentity();
      //// (the LDLT of S, ldlt_of_S = S.ldlt(); check_pos_definite("inv_wishart_rng", "scale parameter", ldlt_of_S))
      matrix_in_a_block factor_of_S = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(k, k);
      factor_of_S = S;
      int* transpositions_of_S = nullptr;
      bool S_is_positive = false;
      const bool S_factored = ldlt_in_place_of_a_block(factor_of_S, transpositions_of_S, S_is_positive);
      if (!S_factored || !S_is_positive || !(factor_of_S.diagonal().array() > 0.0).all()) {
            stan::math::throw_domain_error("inv_wishart_rng", "LDLT decomposition of", " failed", "scale parameter");
      }
      //// (S_inv = ldlt_of_S.solve(S_inv))
      solve_in_place_by_the_ldlt_of_a_block(factor_of_S, transpositions_of_S, S_inv);

      //// (wishart_rng(nu, S_inv, rng), stock's body)
      stan::math::check_square("wishart_rng", "scale parameter", S_inv);
      stan::math::check_symmetric("wishart_rng", "scale parameter", S_inv);
      stan::math::check_greater("wishart_rng", "degrees of freedom > dims - 1", nu, k - 1);
      //// (the LLT of S_inv, llt_of_S = S.llt(); check_pos_definite("wishart_rng", "scale parameter", llt_of_S))
      matrix_in_a_block factor_of_S_inv = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(k, k);
      factor_of_S_inv = S_inv;
      const bool S_inv_factored = (Eigen::internal::llt_inplace<double, Eigen::Lower>::blocked(factor_of_S_inv) == -1);
      if (!S_inv_factored || !(factor_of_S_inv.diagonal().array() > 0.0).all()) {
            stan::math::throw_domain_error("wishart_rng", "Matrix", " is not positive definite", "scale parameter");
      }
      matrix_in_a_block B = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(k, k);
      B.setZero();
      for (int j = 0; j < k; ++j) {
            for (int i = 0; i < j; ++i) {
                  B(i, j) = stan::math::normal_rng(0, 1, rng);
            }
            B(j, j) = std::sqrt(stan::math::chi_square_rng(nu - j, rng));
      }
      //// (B * llt_of_S.matrixU(), matrixU() = the factor's adjoint, its upper triangle)
      matrix_in_a_block B_times_U = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(k, k);
      B_times_U.noalias() = B * factor_of_S_inv.transpose().template triangularView<Eigen::Upper>();
      //// (crossprod(M) = tcrossprod(M'): result.setZero().selfadjointView<Upper>().rankUpdate(M'), made whole)
      matrix_in_a_block draw_of_the_wishart = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(k, k);
      draw_of_the_wishart.setZero();
      if (k == 1) {
            draw_of_the_wishart.noalias() = B_times_U.transpose() * B_times_U;
      } else if (k > 1) {
            draw_of_the_wishart.template selfadjointView<Eigen::Upper>().rankUpdate(B_times_U.transpose());
            draw_of_the_wishart.template triangularView<Eigen::StrictlyLower>() = draw_of_the_wishart.transpose();
      }

      //// (inverse_spd(draw_of_the_wishart), stock's body)
      matrix_in_a_block result = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(k, k);
      if (k == 0) {
            return Eigen::Map<const Eigen::Matrix<double, -1, -1>>(result.data(), 0, 0);
      }
      stan::math::check_symmetric("inverse_spd", "m", draw_of_the_wishart);
      matrix_in_a_block mmt = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(k, k);
      mmt = 0.5 * (draw_of_the_wishart + draw_of_the_wishart.transpose());
      int* transpositions_of_mmt = nullptr;
      bool mmt_is_positive = false;
      const bool mmt_factored = ldlt_in_place_of_a_block(mmt, transpositions_of_mmt, mmt_is_positive);
      if (!mmt_factored) {
            stan::math::throw_domain_error("invese_spd", "LDLT factor failed", "", "");
      }
      if (!mmt_is_positive) {
            stan::math::throw_domain_error("invese_spd", "matrix not positive definite", "", "");
      }
      stan::math::check_positive("inverse_spd", "matrix not positive definite", mmt.diagonal());
      matrix_in_a_block asym = eigen_of_draws_in_storage_made_once<Eigen::Matrix<double, -1, -1>>(k, k);
      asym.setIdentity();
      solve_in_place_by_the_ldlt_of_a_block(mmt, transpositions_of_mmt, asym);

      result = 0.5 * (asym.transpose() + asym);  // ensure symmetry (stock's line)
      return Eigen::Map<const Eigen::Matrix<double, -1, -1>>(result.data(), k, k);

}

}  // namespace chunked_functions
}  // namespace nico
