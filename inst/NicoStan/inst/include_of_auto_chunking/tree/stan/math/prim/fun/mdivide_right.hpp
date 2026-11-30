#ifndef STAN_MATH_PRIM_FUN_MDIVIDE_RIGHT_HPP
#define STAN_MATH_PRIM_FUN_MDIVIDE_RIGHT_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/inverse.hpp>
#include <stan/math/prim/fun/mdivide_left.hpp>
#include <stan/math/prim/fun/multiply.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Returns the solution of the system xA=b.
 *
 * @tparam EigMat1 type of the right-hand side matrix or vector
 * @tparam EigMat2 type of the second matrix
 *
 * @param A Matrix.
 * @param b Right hand side matrix or vector.
 * @return x = b A^-1, solution of the linear system.
 * @throws std::domain_error if A is not square or the rows of b don't
 * match the size of A.
 */
template <typename EigMat1, typename EigMat2,
          require_all_eigen_t<EigMat1, EigMat2>* = nullptr,
          require_all_not_vt_fvar<EigMat1, EigMat2>* = nullptr>
inline Eigen::Matrix<return_type_t<EigMat1, EigMat2>,
                     EigMat1::RowsAtCompileTime, EigMat2::ColsAtCompileTime>
mdivide_right(const EigMat1& b, const EigMat2& A) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<return_type_t<EigMat1, EigMat2>, EigMat1::RowsAtCompileTime, EigMat2::ColsAtCompileTime> {
#endif
  using T_return = return_type_t<EigMat1, EigMat2>;
  check_square("mdivide_right", "A", A);
  check_multiplicable("mdivide_right", "b", b, "A", A);
  if (A.size() == 0) {
    return {b.rows(), 0};
  }

  return Eigen::Matrix<T_return, EigMat2::RowsAtCompileTime,
                       EigMat2::ColsAtCompileTime>(A)
      .transpose()
      .lu()
      .solve(Eigen::Matrix<T_return, -1, -1>(b)
                 .transpose())
      .transpose();
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(b), decltype(A)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_mdivide_right>(b, A)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_mdivide_right, false>(
          [](const auto&... nico_a) { return mdivide_right(nico_a...); }, b, A);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(b), decltype(A)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return mdivide_right(nico_a...); }(b, A));
    } else {
      using v_t = return_type_t<EigMat1, EigMat2>;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value
                    && (std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<v_t, 1, -1>>::value
                        || std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<double, 1, -1>>::value
                        //// (cut MG3: stanc's data row and data matrix, as the plain ones)
                        || std::is_same<std::decay_t<EigMat1>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value)
                    && (std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<v_t, -1, -1>>::value
                        || std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<double, -1, -1>>::value
                        || std::is_same<std::decay_t<EigMat2>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value)) {
        const Eigen::Index K = A.rows();
        bool b_held = false;
        if constexpr (std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<v_t, 1, -1>>::value) {
          b_held = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, 1, -1, 0>&>(b).nico_holds_an_operation();
        }
        bool a_held = false;
        if constexpr (std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<v_t, -1, -1>>::value) {
          const auto& ast = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, -1, 0>&>(A);
          a_held = ast.nico_in_columns() || ast.nico_in_rows();
        }
        if (::nico::auto_chunking::more_than_one_chunk()
            && K > 0 && A.cols() == K && b.cols() == K && (b_held || a_held)) {
          return nico_plain_of_the_call(transpose(mdivide_left(transpose(A), transpose(b))));
        }
      }
      if constexpr (std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                    && (std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                        || std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<double, -1, -1>>::value
                        //// (cut MG3: stanc's data matrix, as the plain one)
                        || std::is_same<std::decay_t<EigMat1>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value)
                    && (std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                        || std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<double, -1, -1>>::value
                        || std::is_same<std::decay_t<EigMat2>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value)) {
        bool b_in_cols = false;
        bool b_in_rows = false;
        if constexpr (std::is_same<std::decay_t<EigMat1>,
                                   Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
          using mat_st_t = Eigen::DenseStorage<value_type_t<EigMat1>, -1, -1, -1, 0>;
          const auto& b_st = reinterpret_cast<const mat_st_t&>(b);
          b_in_cols = b_st.nico_in_columns();
          b_in_rows = b_st.nico_in_rows();
        }
        bool a_held = false;
        if constexpr (std::is_same<std::decay_t<EigMat2>,
                                   Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
          using mat_st_t = Eigen::DenseStorage<value_type_t<EigMat2>, -1, -1, -1, 0>;
          const auto& a_st = reinterpret_cast<const mat_st_t&>(A);
          a_held = a_st.nico_in_columns() || a_st.nico_in_rows();
        }
        if (A.rows() == A.cols() && b.cols() == A.rows() && A.rows() > 0 && b.rows() > 0) {
          if (b_in_rows && !a_held && ::nico::auto_chunking::more_than_one_chunk()
              && ::nico::auto_chunking::buffer_can_wait(A.rows())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(A.rows()))) {
            if constexpr (std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<double, -1, -1>>::value
                          //// (cut MG3: stanc's data matrix, as the plain one)
                          || std::is_same<std::decay_t<EigMat2>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value) {
              using vec_t = Eigen::Matrix<v_t, -1, 1>;
              using mat_t = Eigen::Matrix<v_t, -1, -1>;
              using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
              using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
              const Eigen::Index R = b.rows();
              const Eigen::Index K = A.rows();
              mat_t out;
              auto& out_st = reinterpret_cast<mat_st_t&>(out);
              bool out_init = false;
              bool all_held = true;
              const auto& b_st_r = reinterpret_cast<const mat_st_t&>(b);
              for (Eigen::Index i = 0; i < R; i++) {
                const std::uintptr_t rh = b_st_r.nico_operation_of_the_row(i);
                vec_t b_row_i;
                ::nico::auto_chunking::operation_is_shared(rh);
                reinterpret_cast<col_st_t&>(b_row_i).nico_hold(rh, K);
                vec_t ri = mdivide_left(transpose(A), b_row_i);
                if (!reinterpret_cast<const col_st_t&>(ri).nico_holds_an_operation()) {
                  all_held = false; break;
                }
                if (!out_init) { out_st.nico_wait_in_rows(R, K); out_init = true; }
                const std::uintptr_t h = reinterpret_cast<const col_st_t&>(ri).nico_operation();
                ::nico::auto_chunking::operation_is_shared(h);
                ::nico::auto_chunking::a_vector_holds_the_operation(h);
                out_st.nico_hold_the_row(i, h);
              }
              if (all_held && out_init) return out;
            }
          }
          if ((!b_in_rows && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(b.rows())) || b_in_cols)
               && ::nico::auto_chunking::buffer_can_wait(b.rows())
               && ::nico::auto_chunking::rows_are_cut(static_cast<long>(b.rows())))
              || (a_held && ::nico::auto_chunking::more_than_one_chunk())) {
            return multiply(b, inverse(A));
          }
        }
      }
      //// (agent 089, 25 Nov: no route above took the call: Stan's own whole body never runs above min(50, chunk_size)
      ////  elements)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
          "mdivide_right", static_cast<long>(A.size() > b.size() ? A.size() : b.size()));
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    //// (agent 089, 25 Nov: the same stop before Stan's own whole body)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
        "mdivide_right", static_cast<long>(A.size() > b.size() ? A.size() : b.size()));
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

}  // namespace math
}  // namespace stan

#endif
