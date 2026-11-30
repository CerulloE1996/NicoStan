#ifndef STAN_MATH_REV_FUN_SVD_HPP
#define STAN_MATH_REV_FUN_SVD_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_3.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/jacobi_svd_routes_declared.hpp>
#include <tuple>
#include <type_traits>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/value_of.hpp>
#include <stan/math/prim/err/check_nonzero_size.hpp>
#include <stan/math/prim/fun/typedefs.hpp>
#include <stan/math/prim/fun/svd.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/rev/fun/svd_U.hpp>
#include <stan/math/rev/fun/svd_V.hpp>
#include <stan/math/rev/fun/singular_values.hpp>
#include <type_traits>
#include <utility>
#endif

namespace stan {
namespace math {

/**
 * Given input matrix m, return the singular value decomposition (U,D,V)
 * such that `m = U*diag(D)*V^{T}`
 *
 * Adjoint update equation comes from Equation (4) in Differentiable Programming
 * Tensor Networks(H. Liao, J. Liu, et al., arXiv:1903.09650).
 *
 * @tparam EigMat type of input matrix
 * @param m MxN input matrix
 * @return a tuple (U,D,V) where U is an orthogonal matrix, D a vector of
 * singular values (in decreasing order), and V an orthogonal matrix
 */
template <typename EigMat, require_rev_matrix_t<EigMat>* = nullptr>
inline auto svd(const EigMat& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var_value or a plain matrix of vars of more than min(50, chunk_size) elements: Stan's own body below over the
  ////  store of the evaluation, Eigen's JacobiSVD steps and Stan's own reverse by chunks of columns,
  ////  functions/jacobi_svd_in_the_store.hpp)
  if constexpr (is_var_matrix<std::decay_t<EigMat>>::value
                || std::is_same<std::decay_t<EigMat>, plain_type_t<EigMat>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(m.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(m)) {
      return ::nico::chunked_functions::svd_by_chunks<
          std::tuple<return_var_matrix_t<Eigen::Matrix<double, -1, -1>, EigMat>,
                     return_var_matrix_t<Eigen::Matrix<double, -1, 1>, EigMat>,
                     return_var_matrix_t<Eigen::Matrix<double, -1, -1>, EigMat>>>(m);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  auto nico_body_of_the_call = [&]() {
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("svd", static_cast<long>(m.size()));
#endif
  using mat_ret_type = return_var_matrix_t<Eigen::Matrix<double, -1, -1>, EigMat>;
  using vec_ret_type = return_var_matrix_t<Eigen::Matrix<double, -1, 1>, EigMat>;

  if (unlikely(m.size() == 0)) {
    return std::make_tuple(mat_ret_type(Eigen::Matrix<double, -1, -1>(0, 0)),
                           vec_ret_type(Eigen::Matrix<double, -1, 1>(0, 1)),
                           mat_ret_type(Eigen::Matrix<double, -1, -1>(0, 0)));
  }

  const int M = std::min(m.rows(), m.cols());
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (no fallback, his rules B03 / G04, 25 Nov: the old route of a fixed width of 32 is gone; no chunked route of
  ////  the decomposition exists yet, so a matrix bigger than min(50, chunk_size) stops with the error naming it)
  ::nico::chunked_functions::stop_when_it_cannot_run_by_chunks_yet(
      "auto-chunking: svd of a matrix of vars bigger than min(50, chunk_size) cannot run by chunks yet",
      static_cast<long>(m.size()));
#endif
  auto arena_m = to_arena(m);

  Eigen::JacobiSVD<Eigen::Matrix<double, -1, -1>> svd(
      arena_m.val(), Eigen::ComputeThinU | Eigen::ComputeThinV);

  auto singular_values_d = svd.singularValues();
  //// (the old route of a fixed width of 32 for at most 7 singular values removed 25 Nov: Stan's own body below; the
  ////  file before the edit: fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)

  arena_t<Eigen::Matrix<double, -1, -1>> arena_Fp(M, M);
  arena_t<Eigen::Matrix<double, -1, -1>> arena_Fm(M, M);

  for (int i = 0; i < M; i++) {
    for (int j = 0; j < M; j++) {
      double a = 1.0 / (singular_values_d[j] - singular_values_d[i]);
      double b = 1.0 / (singular_values_d[i] + singular_values_d[j]);
      arena_Fp(i, j) = a + b;
      arena_Fm(i, j) = a - b;
    }
  }
  arena_Fp.diagonal().setZero();
  arena_Fm.diagonal().setZero();

  arena_t<vec_ret_type> singular_values = singular_values_d;
  arena_t<mat_ret_type> arena_U = svd.matrixU();
  arena_t<mat_ret_type> arena_V = svd.matrixV();

  reverse_pass_callback([arena_m, arena_U, singular_values, arena_V, arena_Fp,
                         arena_Fm]() mutable {
    // SVD-U reverse mode
    Eigen::Matrix<double, -1, -1> UUadjT = arena_U.val_op().transpose() * arena_U.adj_op();
    auto u_adj
        = .5 * arena_U.val_op()
              * (arena_Fp.array() * (UUadjT - UUadjT.transpose()).array())
                    .matrix()
              * arena_V.val_op().transpose()
          + (Eigen::Matrix<double, -1, -1>::Identity(arena_m.rows(), arena_m.rows())
             - arena_U.val_op() * arena_U.val_op().transpose())
                * arena_U.adj_op()
                * singular_values.val_op().asDiagonal().inverse()
                * arena_V.val_op().transpose();
    // Singular values reverse mode
    auto d_adj = arena_U.val_op() * singular_values.adj().asDiagonal()
                 * arena_V.val_op().transpose();
    // SVD-V reverse mode
    Eigen::Matrix<double, -1, -1> VTVadj = arena_V.val_op().transpose() * arena_V.adj_op();
    auto v_adj
        = 0.5 * arena_U.val_op()
              * (arena_Fm.array() * (VTVadj - VTVadj.transpose()).array())
                    .matrix()
              * arena_V.val_op().transpose()
          + arena_U.val_op() * singular_values.val_op().asDiagonal().inverse()
                * arena_V.adj_op().transpose()
                * (Eigen::Matrix<double, -1, -1>::Identity(arena_m.cols(), arena_m.cols())
                   - arena_V.val_op() * arena_V.val_op().transpose());

    arena_m.adj() += u_adj + d_adj + v_adj;
  });

  return std::make_tuple(mat_ret_type(arena_U), vec_ret_type(singular_values),
                         mat_ret_type(arena_V));
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_svd>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_svd, false>(
          [](const auto&... nico_a) { return svd(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return svd(nico_a...); }(m));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    if constexpr (std::is_same<std::decay_t<EigMat>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
      using mat_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
      const auto& m_st = reinterpret_cast<const mat_st_t&>(m);
      const Eigen::Index R = m.rows();
      const Eigen::Index C = m.cols();
      if (R > 0 && C > 0 && ::nico::auto_chunking::more_than_one_chunk()
          && (m_st.nico_in_columns() || m_st.nico_in_rows()
              || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R)))
              || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))))) {
        return std::make_tuple(svd_U(m), singular_values(m), svd_V(m));
      }
    }
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

}  // namespace math
}  // namespace stan

#endif
