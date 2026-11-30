#ifndef STAN_MATH_PRIM_FUN_QR_HPP
#define STAN_MATH_PRIM_FUN_QR_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/qr_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <algorithm>
#include <tuple>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/add.hpp>
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/multiply.hpp>
#include <stan/math/prim/fun/qr_Q.hpp>
#include <stan/math/prim/fun/qr_R.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/tail.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#endif

namespace stan {
namespace math {

/**
 * Returns the fat QR decomposition
 *
 * @tparam EigMat type of the matrix
 * @param m Matrix.
 * @return A tuple containing (Q,R):
 * 1. Orthogonal matrix with maximal columns
 * 2. Upper triangular matrix with maximal rows
 */
template <typename EigMat, require_eigen_t<EigMat>* = nullptr>
std::tuple<Eigen::Matrix<value_type_t<EigMat>, -1, -1>,
           Eigen::Matrix<value_type_t<EigMat>, -1, -1>>
qr(const EigMat& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a matrix of vars of more than min(50, chunk_size) elements: Stan's own body below, step for step, over the store
  ////  of the evaluation, functions/householder_qr_in_the_store.hpp; a matrix of numbers has nothing to chunk, its
  ////  derivatives none: Stan's own body runs)
  if constexpr (is_var<value_type_t<EigMat>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(m.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(m)) {
      return ::nico::chunked_functions::qr_by_chunks<
          std::tuple<Eigen::Matrix<value_type_t<EigMat>, -1, -1>, Eigen::Matrix<value_type_t<EigMat>, -1, -1>>>(m);
    }
    //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("qr", static_cast<long>(m.size()));
  }
  auto nico_body_of_the_call = [&]() -> std::tuple<Eigen::Matrix<value_type_t<EigMat>, -1, -1>, Eigen::Matrix<value_type_t<EigMat>, -1, -1>> {
#endif
  using matrix_t
      = Eigen::Matrix<value_type_t<EigMat>, -1, -1>;
  if (unlikely(m.size() == 0)) {
    return std::make_tuple(matrix_t(0, 0), matrix_t(0, 0));
  }

  Eigen::HouseholderQR<matrix_t> qr(m.rows(), m.cols());
  qr.compute(m);
  matrix_t Q = qr.householderQ();
  const int min_size = std::min(m.rows(), m.cols());
  for (int i = 0; i < min_size; i++) {
    if (qr.matrixQR().coeff(i, i) < 0) {
      Q.col(i) *= -1.0;
    }
  }
  matrix_t R = qr.matrixQR();
  if (m.rows() > m.cols()) {
    R.bottomRows(m.rows() - m.cols()).setZero();
  }
  for (int i = 0; i < min_size; i++) {
    for (int j = 0; j < i; j++) {
      R.coeffRef(i, j) = 0.0;
    }
    if (R(i, i) < 0) {
      R.row(i) *= -1.0;
    }
  }
  return std::make_tuple(std::move(Q), std::move(R));
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_qr>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_qr, false>(
          [](const auto&... nico_a) { return qr(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return qr(nico_a...); }(m));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    using v_t = value_type_t<EigMat>;
    using vec_t = Eigen::Matrix<v_t, -1, 1>;
    using mat_t = Eigen::Matrix<v_t, -1, -1>;
    using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
    using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
    if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value
                  && std::is_same<std::decay_t<EigMat>, mat_t>::value) {
      const Eigen::Index R = m.rows();
      const Eigen::Index C = m.cols();
      const auto& m_st = reinterpret_cast<const mat_st_t&>(m);
      const bool m_held = m_st.nico_in_columns() || m_st.nico_in_rows();
      const bool small_wide_ok = (R > 0 && R <= 6 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R * R)) && C > R
                                  && m_st.nico_in_rows()
                                  && ::nico::auto_chunking::buffer_can_wait(C)
                                  && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))
                                  && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C - R)));
      if (::nico::auto_chunking::more_than_one_chunk() && R > 0 && C > 0
          && !small_wide_ok
          && (m_held
              || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R)))
              || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))))) {
        return std::make_tuple(qr_Q(m), qr_R(m));
      }
      if (small_wide_ok) {
        mat_t M_tails;
        auto& mt_st = reinterpret_cast<mat_st_t&>(M_tails);
        bool mt_init = false;
        mat_t M_left = ::nico::chunked_var::stans_own_body([&]() -> mat_t { return mat_t(R, R); });
        bool all_held = true;
        for (Eigen::Index i = 0; i < R; i++) {
          const vec_t r_i = to_vector(row(m, static_cast<size_t>(i + 1)));
          if (!reinterpret_cast<const col_st_t&>(r_i).nico_holds_an_operation()) {
            all_held = false;
            break;
          }
          for (Eigen::Index j = 0; j < R; j++) {
            M_left.coeffRef(i, j) = ::nico::auto_chunking::element_of_a_held_vector(r_i, j);
          }
          const vec_t t_i = tail(r_i, static_cast<int>(C - R));
          if (!reinterpret_cast<const col_st_t&>(t_i).nico_holds_an_operation()) {
            all_held = false;
            break;
          }
          if (!mt_init) {
            mt_st.nico_wait_in_rows(R, C - R);
            mt_init = true;
          }
          const std::uintptr_t th = reinterpret_cast<const col_st_t&>(t_i).nico_operation();
          ::nico::auto_chunking::operation_is_shared(th);
          ::nico::auto_chunking::a_vector_holds_the_operation(th);
          mt_st.nico_hold_the_row(i, th);
        }
        if (all_held && mt_init) {
          auto qr_pair = ::nico::chunked_var::stans_own_body([&]() -> std::pair<mat_t, mat_t> {
            Eigen::HouseholderQR<mat_t> qr_left(R, R);
            qr_left.compute(M_left);
            mat_t Q_loc = qr_left.householderQ();
            mat_t R_loc = qr_left.matrixQR();
            for (Eigen::Index i = 0; i < R; i++) {
              for (Eigen::Index j = 0; j < i; j++) {
                R_loc.coeffRef(i, j) = 0.0;
              }
              if (qr_left.matrixQR().coeff(i, i) < 0) {
                Q_loc.col(i) *= -1.0;
                R_loc.row(i) *= -1.0;
              }
            }
            return std::make_pair(std::move(Q_loc), std::move(R_loc));
          });
          mat_t Q = std::move(qr_pair.first);
          mat_t R_left = std::move(qr_pair.second);
          mat_t R_out;
          auto& out_st = reinterpret_cast<mat_st_t&>(R_out);
          bool out_init = false;
          for (Eigen::Index i = 0; i < R; i++) {
            vec_t r_right = multiply(Q.coeff(0, i), to_vector(row(M_tails, 1)));
            for (Eigen::Index p = 1; p < R; p++) {
              r_right = add(r_right, multiply(Q.coeff(p, i), to_vector(row(M_tails, static_cast<size_t>(p + 1)))));
            }
            vec_t r_left = ::nico::chunked_var::stans_own_body([&]() -> vec_t { return vec_t(R); });
            for (Eigen::Index j = 0; j < R; j++) {
              r_left.coeffRef(j) = R_left.coeff(i, j);
            }
            vec_t out_row = append_row(r_left, r_right);
            if (!reinterpret_cast<const col_st_t&>(out_row).nico_holds_an_operation()) {
              all_held = false;
              break;
            }
            if (!out_init) {
              out_st.nico_wait_in_rows(R, C);
              out_init = true;
            }
            const std::uintptr_t h = reinterpret_cast<const col_st_t&>(out_row).nico_operation();
            ::nico::auto_chunking::operation_is_shared(h);
            ::nico::auto_chunking::a_vector_holds_the_operation(h);
            out_st.nico_hold_the_row(i, h);
          }
          if (all_held && out_init) {
            return std::make_tuple(std::move(Q), std::move(R_out));
          }
        }
      }
    }
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

}  // namespace math
}  // namespace stan

#endif
