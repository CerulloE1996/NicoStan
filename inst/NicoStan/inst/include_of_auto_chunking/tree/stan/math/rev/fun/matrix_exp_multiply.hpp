#ifndef STAN_MATH_REV_FUN_MATRIX_EXP_MULTIPLY_HPP
#define STAN_MATH_REV_FUN_MATRIX_EXP_MULTIPLY_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/multiply.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/matrix_exp.hpp>

namespace stan {
namespace math {

/**
 * Wrapper of matrix_exp_action function for a more literal name
 *
 * @tparam Ta type of the matrix A
 * @tparam Tb type of the matrix B
 *
 * @param[in] A Matrix
 * @param[in] B Matrix
 * @return exponential of A multiplies B
 */
template <typename Ta, typename Tb, require_all_eigen_t<Ta, Tb>* = nullptr,
          require_any_st_autodiff<Ta, Tb>* = nullptr>
inline Eigen::Matrix<return_type_t<Ta, Tb>, -1, Tb::ColsAtCompileTime>
matrix_exp_multiply(const Ta& A, const Tb& B) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 090, 25 Nov: Stan's own body is two calls, multiply(matrix_exp(A), B) (line below the checks), each with its
  ////  own wiring: matrix_exp (prim/fun/matrix_exp.hpp, its own stop above min(50, chunk_size)) and multiply (its chunked
  ////  route, functions/multiply.hpp). Above min(50, chunk_size) they run as Stan writes them, outside stans_own_body, so
  ////  each takes its own route or stops by name; this function makes no container of its own)
  if (::nico::chunked_functions::runs_by_chunks(
          static_cast<long>(A.size() > B.size() ? A.size() : B.size()))) {
    check_square("matrix_exp_multiply", "input matrix", A);
    check_multiplicable("matrix_exp_multiply", "A", A, "B", B);
    return multiply(matrix_exp(A), B);
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<return_type_t<Ta, Tb>, -1, Tb::ColsAtCompileTime> {
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("matrix_exp_multiply",
                                                                static_cast<long>(A.size() + B.size()));
#endif

  check_square("matrix_exp_multiply", "input matrix", A);
  check_multiplicable("matrix_exp_multiply", "A", A, "B", B);
  if (A.size() == 0) {
    return {0, B.cols()};
  }

  return multiply(matrix_exp(A), B);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(B)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_matrix_exp_multiply>(A, B)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_matrix_exp_multiply, false>(
          [](const auto&... nico_a) { return matrix_exp_multiply(nico_a...); }, A, B);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(B)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return matrix_exp_multiply(nico_a...); }(A, B));
    } else {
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
      if (A.rows() == A.cols() && A.cols() == B.rows()
          && A.rows() > 0 && A.rows() <= 6 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(A.rows() * A.rows())) && B.cols() > 0
          && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(B.cols())) || nico_is_held(A) || nico_is_held(B))
          && ::nico::auto_chunking::buffer_can_wait(B.cols())
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(B.cols()))) {
        check_square("matrix_exp_multiply", "input matrix", A);
        check_multiplicable("matrix_exp_multiply", "A", A, "B", B);
        return nico_plain_of_the_call(stan::math::multiply(stan::math::matrix_exp(A), B));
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
