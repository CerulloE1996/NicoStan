#ifndef STAN_MATH_REV_FUN_EIGENDECOMPOSE_HPP
#define STAN_MATH_REV_FUN_EIGENDECOMPOSE_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_1.hpp>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/value_of_rec.hpp>
#include <stan/math/prim/err/check_symmetric.hpp>
#include <stan/math/prim/err/check_nonzero_size.hpp>
#include <stan/math/prim/fun/typedefs.hpp>
#include <stan/math/prim/fun/eigendecompose_sym.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/rev/fun/eigenvectors_sym.hpp>
#include <stan/math/rev/fun/eigenvalues_sym.hpp>
#include <type_traits>
#include <utility>
#endif

namespace stan {
namespace math {

/**
 * Return the decomposition of the specified symmetric matrix.
 *
 * @tparam T type of input matrix.
 * @param m Specified matrix.
 * @return A tuple V,D where V is a matrix where the columns are the
 * eigenvectors of m, and D is a column vector of the eigenvalues of m.
 * The eigenvalues are in ascending order of magnitude, with the eigenvectors
 * provided in the same order.
 */
template <typename T, require_rev_matrix_t<T>* = nullptr>
inline auto eigendecompose_sym(const T& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the chunked route: a square matrix of vars bigger than min(50, chunk_size) elements, read by chunks, goes to
  ////  functions/eigendecompose_sym_by_columns.hpp; stock's own check first, as stock runs it before its solve)
  if (::nico::chunked_functions::square_matrix_runs_by_chunks(m)) {
    // check_symmetric("eigendecompose_sym", "m", m);
    //// (stock's check runs on the K x K values in the store, before the solve: symmetric_eigen_run_by_columns,
    ////  square_matrix_of_vars_run_by_columns.hpp; here it read the held m whole)
    return ::nico::chunked_functions::eigendecompose_sym_by_chunks(m);
  }
  auto nico_body_of_the_call = [&]() {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("eigendecompose_sym", ::nico::chunked_functions::elements_of_an_operand(m));
#endif
  using eigval_return_t = return_var_matrix_t<Eigen::Matrix<double, -1, 1>, T>;
  using eigvec_return_t = return_var_matrix_t<T>;

  if (unlikely(m.size() == 0)) {
    return std::make_tuple(eigvec_return_t(Eigen::Matrix<double, -1, -1>(0, 0)),
                           eigval_return_t(Eigen::Matrix<double, -1, 1>(0)));
  }
  check_symmetric("eigendecompose_sym", "m", m);

  auto arena_m = to_arena(m);
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, -1, -1>> solver(arena_m.val());
  arena_t<eigval_return_t> eigenvals = solver.eigenvalues();
  arena_t<eigvec_return_t> eigenvecs = solver.eigenvectors();

  reverse_pass_callback([eigenvals, arena_m, eigenvecs]() mutable {
    // eigenvalue reverse calculation
    auto value_adj = eigenvecs.val_op() * eigenvals.adj().asDiagonal()
                     * eigenvecs.val_op().transpose();
    // eigenvector reverse calculation
    const auto p = arena_m.val().cols();
    Eigen::Matrix<double, -1, -1> f
        = (1
           / (eigenvals.val_op().rowwise().replicate(p).transpose()
              - eigenvals.val_op().rowwise().replicate(p))
                 .array());
    f.diagonal().setZero();
    auto vector_adj
        = eigenvecs.val_op()
          * f.cwiseProduct(eigenvecs.val_op().transpose() * eigenvecs.adj_op())
          * eigenvecs.val_op().transpose();

    arena_m.adj() += value_adj + vector_adj;
  });

  return std::make_tuple(std::move(eigvec_return_t(eigenvecs)),
                         std::move(eigval_return_t(eigenvals)));
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_eigendecompose_sym>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_eigendecompose_sym, false>(
          [](const auto&... nico_a) { return eigendecompose_sym(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return eigendecompose_sym(nico_a...); }(m));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
      using mat_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
      const auto& m_st = reinterpret_cast<const mat_st_t&>(m);
      const Eigen::Index R = m.rows();
      const Eigen::Index C = m.cols();
      if (R > 0 && C > 0 && R == C && ::nico::auto_chunking::more_than_one_chunk()
          && (m_st.nico_in_columns() || m_st.nico_in_rows()
              || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))))) {
        return std::make_tuple(eigenvectors_sym(m), eigenvalues_sym(m));
      }
    }
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

}  // namespace math
}  // namespace stan
#endif
