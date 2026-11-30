#ifndef STAN_MATH_PRIM_FUN_GENERALIZED_INVERSE_HPP
#define STAN_MATH_PRIM_FUN_GENERALIZED_INVERSE_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/inverse.hpp>
#include <stan/math/prim/fun/generalized_inverse.hpp>

namespace stan {
namespace math {

/**
 * Returns the Moore-Penrose generalized inverse of the specified matrix.
 *
 * The method is based on the Cholesky computation of the transform as specified
 *  in
 *
 * <ul><li> Courrieu, Pierre. 2008.  Fast Computation of Moore-Penrose Inverse
 Matrices.
 * <i>arXiv</i> <b>0804.4809</b> </li></ul>
 *
 * @tparam EigMat type of the matrix (must be derived from `Eigen::MatrixBase`)
 *
 * @param G specified matrix
 * @return Generalized inverse of the matrix (an empty matrix if the specified
 * matrix has size zero).
 */
template <typename EigMat, require_eigen_t<EigMat>* = nullptr,
          require_not_vt_var<EigMat>* = nullptr>
inline Eigen::Matrix<value_type_t<EigMat>, EigMat::ColsAtCompileTime,
                     EigMat::RowsAtCompileTime>
generalized_inverse(const EigMat& G) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<value_type_t<EigMat>, EigMat::ColsAtCompileTime, EigMat::RowsAtCompileTime> {
  //// (cut SB6 (4): a matrix of numbers too, Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("generalized_inverse", static_cast<long>(G.size()));
#endif
  const auto& G_ref = to_ref(G);
  if (G_ref.size() == 0)
    return {};
#ifdef NICOSTAN_AUTO_CHUNKING
  if (G_ref.rows() == G_ref.cols()) {
    Eigen::CompleteOrthogonalDecomposition<
        Eigen::Matrix<value_type_t<EigMat>, EigMat::RowsAtCompileTime,
                      EigMat::ColsAtCompileTime>>
        complete_ortho_decomp_G(G_ref);
    if (!(complete_ortho_decomp_G.rank() < G_ref.rows())) {
      return inverse(G_ref);
    } else {
      return complete_ortho_decomp_G.pseudoInverse();
    }
  }
#else

  if (G_ref.rows() == G_ref.cols()) {
    Eigen::CompleteOrthogonalDecomposition<
        Eigen::Matrix<value_type_t<EigMat>, EigMat::RowsAtCompileTime,
                      EigMat::ColsAtCompileTime>>
        complete_ortho_decomp_G = G_ref.completeOrthogonalDecomposition();
    if (!(complete_ortho_decomp_G.rank() < G_ref.rows()))
      return inverse(G_ref);
    else
      return complete_ortho_decomp_G.pseudoInverse();
  }
#endif

  if (G_ref.rows() < G_ref.cols()) {
    return (G_ref * G_ref.transpose()).ldlt().solve(G_ref).transpose();
  } else {
    return (G_ref.transpose() * G_ref).ldlt().solve(G_ref.transpose());
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(G)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_generalized_inverse>(G)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_generalized_inverse, false>(
          [](const auto&... nico_a) { return generalized_inverse(nico_a...); }, G);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(G)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return generalized_inverse(nico_a...); }(G));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

}  // namespace math
}  // namespace stan

#endif
