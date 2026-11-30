#ifndef STAN_MATH_REV_FUN_QUAD_FORM_SYM_HPP
#define STAN_MATH_REV_FUN_QUAD_FORM_SYM_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <algorithm>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/quad_form.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/quad_form_sym.hpp>
#include <type_traits>

#ifdef NICOSTAN_AUTO_CHUNKING
//// (a K x M matrix B by chunks of its columns, defined in functions/quad_form_sym.hpp)
namespace nico {
namespace chunked_functions {

template <typename Result, typename TA, typename TB>
Result quad_form_sym_by_columns(const TA& A,
                                const TB& B);

}  // namespace chunked_functions
}  // namespace nico
#endif

namespace stan {
namespace math {

/**
 * Return the quadratic form \f$ B^T A B \f$ of a symmetric matrix.
 *
 * Symmetry of the resulting matrix is guaranteed.
 *
 * @tparam EigMat1 type of the first (symmetric) matrix
 * @tparam EigMat2 type of the second matrix
 *
 * @param A symmetric matrix
 * @param B second matrix
 * @return The quadratic form, which is a symmetric matrix of size Cb.
 * If \c B is a column vector returns a scalar.
 * @throws std::invalid_argument if A is not symmetric, or if A cannot be
 * multiplied by B
 */
template <typename EigMat1, typename EigMat2,
          require_all_eigen_t<EigMat1, EigMat2>* = nullptr,
          require_any_vt_var<EigMat1, EigMat2>* = nullptr>
inline auto quad_form_sym(const EigMat1& A, const EigMat2& B) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a plain matrix A of numbers or vars and a plain matrix B of vars, of min(49, chunk_size) elements or more: stock's
  ////  checks and stock's quad_form(A, B, true) on chunks of B's columns, functions/quad_form_sym.hpp; a matrix the engine
  ////  holds in columns or rows is read one line after another)
  if constexpr ((std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<double, -1, -1>>::value
                 || std::is_same<std::decay_t<EigMat1>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                 || std::is_same<std::decay_t<EigMat1>, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value
                 || std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<var_value<double>, -1, -1>>::value)
                && std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<var_value<double>, -1, -1>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(std::max(static_cast<long>(A.size()), static_cast<long>(B.size())))
        && A.rows() == A.cols() && A.rows() > 0 && B.cols() > 0) {
      return ::nico::chunked_functions::quad_form_sym_by_columns<Eigen::Matrix<var_value<double>, -1, -1>>(A, B);
    }
  }
  auto nico_body_of_the_call = [&]() {
    //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements whilst an
    ////  evaluation runs outside a chunk, as fdim.hpp)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("quad_form_sym",
                                                                  std::max(static_cast<long>(A.size()),
                                                                           static_cast<long>(B.size())));
#endif

  check_multiplicable("quad_form_sym", "A", A, "B", B);
  const auto& A_ref = to_ref(A);
  check_symmetric("quad_form_sym", "A", A_ref);
  return quad_form(A_ref, B, true);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(B)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_quad_form_sym>(A, B)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_quad_form_sym, false>(
          [](const auto&... nico_a) { return quad_form_sym(nico_a...); }, A, B);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(B)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return quad_form_sym(nico_a...); }(A, B));
    } else {
      if constexpr ((std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                     || std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<double, -1, -1>>::value)
                    && (std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                        || std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<double, -1, -1>>::value
                        || std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                        || std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<double, -1, 1>>::value)) {
        const Eigen::Index N = B.rows();
        const Eigen::Index K = B.cols();
        auto nico_is_held = [](const auto& obj) -> bool {
          using Obj = std::decay_t<decltype(obj)>;
          if constexpr (std::is_same<Obj, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
            using st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>;
            const auto& st = reinterpret_cast<const st_t&>(obj);
            return st.nico_holds_an_operation() || st.nico_is_a_nuisance() || st.nico_waits();
          } else if constexpr (std::is_same<Obj, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
            using st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, 0>;
            const auto& st = reinterpret_cast<const st_t&>(obj);
            return st.nico_holds_an_operation() || st.nico_is_a_nuisance_row() || st.nico_waits();
          } else if constexpr (std::is_same<Obj, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
            using st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
            const auto& st = reinterpret_cast<const st_t&>(obj);
            return st.nico_in_columns() || st.nico_in_rows();
          } else {
            return false;
          }
        };
        if (A.rows() == A.cols() && A.cols() == N && N > 0 && K > 0 && K <= 6 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(K * K))
            && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(N)) || nico_is_held(A) || nico_is_held(B))
            && ::nico::auto_chunking::buffer_can_wait(N)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(N))) {
          check_multiplicable("quad_form_sym", "A", A, "B", B);
          check_symmetric("quad_form_sym", "A", A);
          return nico_plain_of_the_call(stan::math::quad_form(A, B, true));
        }
      }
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
