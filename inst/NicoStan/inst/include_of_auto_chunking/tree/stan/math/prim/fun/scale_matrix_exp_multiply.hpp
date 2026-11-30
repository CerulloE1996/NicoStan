#ifndef STAN_MATH_PRIM_FUN_SCALE_MATRIX_EXP_MULTIPLY_HPP
#define STAN_MATH_PRIM_FUN_SCALE_MATRIX_EXP_MULTIPLY_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/matrix_exp.hpp>
#include <stan/math/prim/fun/matrix_exp_action_handler.hpp>
#include <stan/math/prim/fun/multiply.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <cstddef>
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Return product of exp(At) and B, where A is a NxN double matrix,
 * B is a NxCb double matrix, and t is a double.
 *
 * Specialized for double values for efficiency.
 *
 * @tparam EigMat1 type of the first matrix
 * @tparam EigMat2 type of the second matrix
 *
 * @param[in] A Matrix
 * @param[in] B Matrix
 * @param[in] t double
 * @return exponential of At multiplied by B
 */
template <typename EigMat1, typename EigMat2,
          require_all_eigen_vt<std::is_arithmetic, EigMat1, EigMat2>* = nullptr>
inline Eigen::Matrix<double, -1, EigMat2::ColsAtCompileTime>
scale_matrix_exp_multiply(const double& t, const EigMat1& A, const EigMat2& B) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut SM-STOP, matrix_exp_multiply's own form: numbers only; no chunked route takes
  ////  matrix_exp_action_handler().action(A, B, t) yet (its K x Cb working matrices are whole): Stan's own whole body
  ////  never runs at min(49, chunk_size) elements or more whilst an evaluation runs)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "scale_matrix_exp_multiply", static_cast<long>(A.size() > B.size() ? A.size() : B.size()));
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<double, -1, EigMat2::ColsAtCompileTime> {
#endif
  check_square("scale_matrix_exp_multiply", "input matrix", A);
  check_multiplicable("scale_matrix_exp_multiply", "A", A, "B", B);
  if (A.size() == 0) {
    return {0, B.cols()};
  }

  return matrix_exp_action_handler().action(A, B, t);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(t), decltype(A), decltype(B)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_scale_matrix_exp_multiply>(t, A, B)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_scale_matrix_exp_multiply, false>(
          [](const auto&... nico_a) { return scale_matrix_exp_multiply(nico_a...); }, t, A, B);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(t), decltype(A), decltype(B)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return scale_matrix_exp_multiply(nico_a...); }(t, A, B));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return product of exp(At) and B, where A is a NxN matrix,
 * B is a NxCb matrix and t is a scalar.
 *
 * Generic implementation when arguments are not all double.
 *
 * @tparam Tt type of \c t
 * @tparam EigMat1 type of the first matrix
 * @tparam EigMat2 type of the second matrix
 * @param[in] A Matrix
 * @param[in] B Matrix
 * @param[in] t double
 * @return exponential of At multiplied by B
 */
template <typename Tt, typename EigMat1, typename EigMat2,
          require_all_eigen_t<EigMat1, EigMat2>* = nullptr,
          require_any_autodiff_t<Tt, value_type_t<EigMat1>,
                                 value_type_t<EigMat2>>* = nullptr>
inline Eigen::Matrix<return_type_t<Tt, EigMat1, EigMat2>, -1,
                     EigMat2::ColsAtCompileTime>
scale_matrix_exp_multiply(const Tt& t, const EigMat1& A, const EigMat2& B) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<return_type_t<Tt, EigMat1, EigMat2>, -1, EigMat2::ColsAtCompileTime> {
#endif
  check_square("scale_matrix_exp_multiply", "input matrix", A);
  check_multiplicable("scale_matrix_exp_multiply", "A", A, "B", B);
  if (A.size() == 0) {
    return {0, B.cols()};
  }

  return multiply(matrix_exp(multiply(A, t)), B);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(t), decltype(A), decltype(B)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_scale_matrix_exp_multiply>(t, A, B)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_scale_matrix_exp_multiply, false>(
          [](const auto&... nico_a) { return scale_matrix_exp_multiply(nico_a...); }, t, A, B);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(t), decltype(A), decltype(B)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return scale_matrix_exp_multiply(nico_a...); }(t, A, B));
    } else {
      using v_t = return_type_t<Tt, EigMat1, EigMat2>;
      using mat_v_t = Eigen::Matrix<v_t, -1, -1>;
      using mat_d_t = Eigen::Matrix<double, -1, -1>;
      if constexpr (std::is_same<nico_plain_of_the_call, mat_v_t>::value
                    && (std::is_same<std::decay_t<EigMat1>, mat_v_t>::value || std::is_same<std::decay_t<EigMat1>, mat_d_t>::value)
                    && (std::is_same<std::decay_t<EigMat2>, mat_v_t>::value || std::is_same<std::decay_t<EigMat2>, mat_d_t>::value)) {
        bool b_held = false;
        if constexpr (std::is_same<std::decay_t<EigMat2>, mat_v_t>::value) {
          const auto& bst = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, -1, 0>&>(B);
          b_held = bst.nico_in_rows() || bst.nico_in_columns();
        }
        bool a_held = false;
        bool a_in_cols = false;
        if constexpr (std::is_same<std::decay_t<EigMat1>, mat_v_t>::value) {
          const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& ast
              = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(A);
          a_in_cols = ast.nico_in_columns();
          a_held = a_in_cols || ast.nico_in_rows();
        }
        const bool a_is_const_dbl
            = std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<double, -1, -1>>::value
              && std::is_arithmetic<Tt>::value;
        const bool a_size_ok
            //// (cut SM2: at most 6 x 6 = 36 elements and fewer than min(49, chunk_size), never the 49 of a 7 x 7)
            = (A.rows() <= 6 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(A.size())))
              || (a_is_const_dbl && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(A.size())));
        if (A.rows() == A.cols()
            && A.cols() == B.rows()
            && a_size_ok
            && (b_held
                || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(B.cols()))
                    && ::nico::auto_chunking::buffer_can_wait(B.cols())
                    && ::nico::auto_chunking::rows_are_cut(static_cast<long>(B.cols()))))) {
          if (A.size() == 0) {
            return mat_v_t(
                0,
                B.cols());
          }
          if constexpr (std::is_same<std::decay_t<EigMat1>, mat_v_t>::value) {
            if (a_held) {
              const Eigen::Index K = A.rows();
              if (!(::nico::auto_chunking::buffer_can_wait(K)
                    && ::nico::auto_chunking::rows_are_cut(static_cast<long>(K)))) {
                //// (cut SM4: A's K x K values in the store of the evaluation made once, viewed through a Map (the form of
                ////  gp_matern32_cov's GM1), each read straight from the operation A's table holds for its line, as
                ////  sub_col.hpp reads its rows; no vector or matrix made. A line no operation holds stops, named)
                static_assert(sizeof(stan::math::var_value<double>) == sizeof(double), "an autodiff value fits in one number");
                stan::math::var_value<double>* const a_local_room = reinterpret_cast<stan::math::var_value<double>*>(::nico::auto_chunking::numbers_of_the_evaluation(static_cast<long>(K * K)));
                for (Eigen::Index k = 0; k < K * K; k++) new (&a_local_room[k]) stan::math::var_value<double>();
                Eigen::Map<Eigen::Matrix<stan::math::var_value<double>, -1, -1>> a_local(a_local_room, K, K);
                const std::uintptr_t* const table_of_A
                    = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(A).nico_table();
                for (Eigen::Index l = 0; l < K; l++) {
                  const std::uintptr_t entry = table_of_A[l];
                  const std::uintptr_t h = entry >> 3;
                  if (!((entry & 7) == 1 && h > 0 && (h & (static_cast<std::uintptr_t>(1) << 50)) == 0)) {
                    ::nico::auto_chunking::never_run_unchunked("scale_matrix_exp_multiply: a line of A not held by an operation",
                                                               static_cast<long>(K * K));
                  }
                  ::nico::auto_chunking::operation_is_shared(h);
                  for (Eigen::Index e = 0; e < K; e++) {
                    const stan::math::var_value<double> v
                        = ::nico::auto_chunking::row_of_an_operation(static_cast<long>(h) - 1, static_cast<long>(e));
                    if (a_in_cols) a_local.coeffRef(e, l) = v;
                    else a_local.coeffRef(l, e) = v;
                  }
                }
                stan::math::check_square(
                    "scale_matrix_exp_multiply",
                    "input matrix",
                    a_local);
                stan::math::check_multiplicable(
                    "scale_matrix_exp_multiply",
                    "A",
                    a_local,
                    "B",
                    B);
                const auto run_expm = [](
                    const auto& mat_in,
                    const auto& t_in,
                    const auto& b_in) {
                  return stan::math::multiply(
                      stan::math::matrix_exp(
                          stan::math::multiply(
                              mat_in,
                              t_in)),
                      b_in);
                };
                return run_expm(
                    a_local,
                    t,
                    B);
              }
            }
          }
          stan::math::check_square(
              "scale_matrix_exp_multiply",
              "input matrix",
              A);
          stan::math::check_multiplicable(
              "scale_matrix_exp_multiply",
              "A",
              A,
              "B",
              B);
          return stan::math::multiply(
              stan::math::matrix_exp(
                  stan::math::multiply(
                      A,
                      t)),
              B);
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
