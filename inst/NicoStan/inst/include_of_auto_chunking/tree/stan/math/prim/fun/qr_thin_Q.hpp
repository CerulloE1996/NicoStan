#ifndef STAN_MATH_PRIM_FUN_QR_THIN_Q_HPP
#define STAN_MATH_PRIM_FUN_QR_THIN_Q_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/qr_declared.hpp>
#endif

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <algorithm>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/dot_product.hpp>
#include <stan/math/prim/fun/dot_self.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/multiply.hpp>
#include <stan/math/prim/fun/qr_Q.hpp>
#include <stan/math/prim/fun/sqrt.hpp>
#include <stan/math/prim/fun/subtract.hpp>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#endif

namespace stan {
namespace math {

/**
 * Returns the orthogonal factor of the thin QR decomposition
 *
 * @tparam EigMat type of the matrix
 * @param m Matrix.
 * @return Orthogonal matrix with minimal columns
 */
template <typename EigMat, require_eigen_t<EigMat>* = nullptr>
Eigen::Matrix<value_type_t<EigMat>, -1, -1> qr_thin_Q(
    const EigMat& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a matrix of vars of more than min(50, chunk_size) elements: Stan's own body below, step for step, over the store
  ////  of the evaluation, functions/householder_qr_in_the_store.hpp; a matrix of numbers has nothing to chunk, its
  ////  derivatives none: Stan's own body runs)
  if constexpr (is_var<value_type_t<EigMat>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(m.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(m)) {
      return ::nico::chunked_functions::qr_thin_Q_by_chunks<Eigen::Matrix<value_type_t<EigMat>, -1, -1>>(m);
    }
    //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("qr_thin_Q", static_cast<long>(m.size()));
  }
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<value_type_t<EigMat>, -1, -1> {
#endif
  using matrix_t
      = Eigen::Matrix<value_type_t<EigMat>, -1, -1>;
  if (unlikely(m.size() == 0)) {
    return matrix_t(0, 0);
  }
  Eigen::HouseholderQR<matrix_t> qr(m.rows(), m.cols());
  qr.compute(m);
  const int min_size = std::min(m.rows(), m.cols());
  matrix_t Q = qr.householderQ() * matrix_t::Identity(m.rows(), min_size);
  for (int i = 0; i < min_size; i++) {
    if (qr.matrixQR().coeff(i, i) < 0) {
      Q.col(i) *= -1.0;
    }
  }
  return Q;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_qr_thin_Q>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_qr_thin_Q, false>(
          [](const auto&... nico_a) { return qr_thin_Q(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return qr_thin_Q(nico_a...); }(m));
    } else {
      using v_t = value_type_t<EigMat>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      //// (cut QT1, A1: this block of the matrix of vars is a two-pass Gram-Schmidt, not stock's HouseholderQR (stock
      ////  2.6.2 prim/fun/qr_thin_Q.hpp :26-29); a call that reaches here passed the named stop above, so Stan's own
      ////  body runs it)
#if 0
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value
                    && std::is_same<std::decay_t<EigMat>, mat_t>::value
                    && std::is_same<nico_plain_of_the_call, mat_t>::value) {
        const Eigen::Index R = m.rows();
        const Eigen::Index C = m.cols();
        using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
        using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
        const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& m_st
            = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(m);
        const bool m_in_cols = m_st.nico_in_columns();
        const bool m_in_rows = m_st.nico_in_rows();
        if (R >= C
            && C > 0
            && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || m_in_cols || m_in_rows)
            && ::nico::auto_chunking::buffer_can_wait(R)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
          mat_t out;
          auto& out_st = reinterpret_cast<mat_st_t&>(out);
          bool out_init = false;
          bool ok = true;
          for (Eigen::Index j = 0; j < C; j++) {
            vec_t v = col(m, static_cast<size_t>(j + 1));
            for (int pass = 0; pass < 2; pass++) {
              for (Eigen::Index i = 0; i < j; i++) {
                vec_t qi = col(out, static_cast<size_t>(i + 1));
                const v_t rij = dot_product(qi, v);
                v = subtract(v, multiply(qi, rij));
              }
            }
            const v_t rjj = sqrt(dot_self(v));
            if (!std::isfinite(rjj.val()) || rjj.val() <= 1e-12) {
              ok = false;
              break;
            }
            vec_t qj = multiply(v, inv(rjj));
            if (!reinterpret_cast<const col_st_t&>(qj).nico_holds_an_operation()) {
              ok = false;
              break;
            }
            if (!out_init) {
              out_st.nico_wait(R, C);
              out_init = true;
            }
            const std::uintptr_t h = reinterpret_cast<const col_st_t&>(qj).nico_operation();
            ::nico::auto_chunking::operation_is_shared(h);
            ::nico::auto_chunking::a_vector_holds_the_operation(h);
            out_st.nico_hold_the_column(j, h);
          }
          if (ok && out_init) {
            return out;
          }
        } else if (R > 0
                   && C > R
                   && (m_in_cols || m_in_rows)
                   && ::nico::auto_chunking::buffer_can_wait(C)
                   && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
          return stan::math::qr_Q(m);
        }
      }
#endif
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
