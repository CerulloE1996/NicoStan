#ifndef STAN_MATH_PRIM_FUN_QR_THIN_R_HPP
#define STAN_MATH_PRIM_FUN_QR_THIN_R_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/qr_declared.hpp>
#endif

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <algorithm>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/add.hpp>
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/cholesky_decompose.hpp>
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/crossprod.hpp>
#include <stan/math/prim/fun/dot_product.hpp>
#include <stan/math/prim/fun/dot_self.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/multiply.hpp>
#include <stan/math/prim/fun/qr_Q.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/sqrt.hpp>
#include <stan/math/prim/fun/subtract.hpp>
#include <stan/math/prim/fun/head.hpp>
#include <stan/math/prim/fun/tail.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#endif

namespace stan {
namespace math {
#ifdef NICOSTAN_AUTO_CHUNKING
namespace internal {

//// -------------------------------------------------------------------------------------
//// Two-phase square-root helper so rev/fun sqrt overloads resolve cleanly via ADL.
//// -------------------------------------------------------------------------------------
template <typename T_x>
inline T_x qr_sqrt(
    const T_x& val) {

      if constexpr (std::is_arithmetic<T_x>::value) {
            return std::sqrt(val);
      } else {
            return sqrt(val);
      }

}

//// -------------------------------------------------------------------------------------
//// Householder QR upper factor on wide row-held matrices without large local buffers.
//// -------------------------------------------------------------------------------------
template <typename EigMat>
inline bool qr_wide_R_held_rows(
    const EigMat& m,
    Eigen::Matrix<stan::math::var_value<double>, -1, -1>& r_out) {

      const Eigen::Index num_rows = m.rows();
      const Eigen::Index num_cols = m.cols();
      const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& m_st
          = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(m);
      const bool m_is_held = m_st.nico_in_rows() || m_st.nico_in_columns();
      if (num_rows <= 0
          || num_cols <= num_rows
          || !m_is_held
          || !::nico::auto_chunking::buffer_can_wait(num_cols)
          || !::nico::auto_chunking::rows_are_cut(static_cast<long>(num_cols))) {
            return false;
      }

      const Eigen::Matrix<stan::math::var_value<double>, -1, -1> q_mat
          = stan::math::qr_Q(m);
      const Eigen::Matrix<stan::math::var_value<double>, -1, -1> p_mat
          = stan::math::multiply(
              stan::math::transpose(q_mat),
              m);
      const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& p_st
          = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(p_mat);
      if (!p_st.nico_in_rows() && !p_st.nico_in_columns()) {
            return false;
      }

      Eigen::Matrix<stan::math::var_value<double>, -1, 1> zeros_full;
      bool have_zeros = ::nico::auto_chunking::hold_a_constant_vector(
          zeros_full,
          stan::math::var_value<double>(0.0),
          num_cols);
      if (!have_zeros) {
            const Eigen::Matrix<stan::math::var_value<double>, -1, 1> first_row
                = stan::math::to_vector(stan::math::row(
                    p_mat,
                    static_cast<std::size_t>(1)));
            zeros_full = stan::math::subtract(
                first_row,
                first_row);
            have_zeros = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(zeros_full).nico_holds_an_operation();
      }
      if (!have_zeros) {
            return false;
      }

      Eigen::Matrix<stan::math::var_value<double>, -1, -1> work;
      Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& work_st
          = reinterpret_cast<Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(work);
      work_st.nico_wait_in_rows(
          num_rows,
          num_cols);

      for (Eigen::Index k = 0; k < num_rows; k++) {
            Eigen::Matrix<stan::math::var_value<double>, -1, 1> row_k
                = stan::math::to_vector(stan::math::row(
                    p_mat,
                    static_cast<std::size_t>(k + 1)));
            if (k > 0) {
                  row_k = stan::math::append_row(
                      stan::math::head(
                          zeros_full,
                          static_cast<std::size_t>(k)),
                      stan::math::tail(
                          row_k,
                          static_cast<std::size_t>(num_cols - k)));
            }
            const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>& row_k_st
                = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(row_k);
            if (!row_k_st.nico_holds_an_operation()) {
                  return false;
            }
            const std::uintptr_t rk_handle = row_k_st.nico_operation();
            ::nico::auto_chunking::operation_is_shared(rk_handle);
            ::nico::auto_chunking::a_vector_holds_the_operation(rk_handle);
            work_st.nico_hold_the_row(
                k,
                rk_handle);
      }

      r_out = std::move(work);
      return true;

}

}  // namespace internal
#endif

/**
 * Returns the upper triangular factor of the thin QR decomposition
 *
 * @tparam EigMat type of the matrix
 * @param m Matrix.
 * @return Upper triangular matrix with minimal rows
 */
template <typename EigMat, require_eigen_t<EigMat>* = nullptr>
Eigen::Matrix<value_type_t<EigMat>, -1, -1> qr_thin_R(
    const EigMat& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 092, 25 Nov: a matrix of vars of more than min(50, chunk_size) elements: Stan's own body below, step for
  ////  step, over the store of the evaluation, functions/householder_qr_in_the_store.hpp; a matrix of numbers has
  ////  nothing to chunk, its derivatives none: Stan's own body runs)
  if constexpr (is_var<value_type_t<EigMat>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(m.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(m)) {
      return ::nico::chunked_functions::qr_thin_R_by_chunks<Eigen::Matrix<value_type_t<EigMat>, -1, -1>>(m);
    }
  }
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<value_type_t<EigMat>, -1, -1> {
    //// (no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or more; cut
    ////  SB6 (4): the stop is the lambda's first statement for every type)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("qr_thin_R", static_cast<long>(m.size()));
#endif
  using matrix_t
      = Eigen::Matrix<value_type_t<EigMat>, -1, -1>;
  if (unlikely(m.size() == 0)) {
    return matrix_t(0, 0);
  }
  Eigen::HouseholderQR<matrix_t> qr(m.rows(), m.cols());
  qr.compute(m);
  const int min_size = std::min(m.rows(), m.cols());
  matrix_t R = qr.matrixQR().topLeftCorner(min_size, m.cols());
  R.template triangularView<Eigen::StrictlyLower>().setZero();
  for (int i = 0; i < min_size; ++i) {
    if (R(i, i) < 0) {
      R.row(i) *= -1.0;
    }
  }
  return R;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_qr_thin_R>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_qr_thin_R, false>(
          [](const auto&... nico_a) { return qr_thin_R(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return qr_thin_R(nico_a...); }(m));
    } else {
      using v_t = value_type_t<EigMat>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      //// (cut QR3: the routes below are not Stan's HouseholderQR; kept, never built)
#if 0
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value
                    && std::is_same<std::decay_t<EigMat>, mat_t>::value
                    && std::is_same<nico_plain_of_the_call, mat_t>::value) {
        const Eigen::Index R = m.rows();
        const Eigen::Index C = m.cols();
        using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
        using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
        const auto& m_st = reinterpret_cast<const mat_st_t&>(m);
        const bool m_in_cols = m_st.nico_in_columns();
        const bool held_R = (::nico::auto_chunking::buffer_can_wait(C)
                             && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C)));
        const bool small_R = !held_R;
        if (R >= C && C > 0 && C <= 16 && (held_R || (small_R && C <= 6 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C * C))))
            && ((::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || m_in_cols || m_st.nico_in_rows()))
            && ::nico::auto_chunking::buffer_can_wait(R)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
          vec_t seed;
          bool ok = true;
          if (held_R) {
            seed = stan::math::rep_vector(
                stan::math::var_value<double>(0.0),
                static_cast<int>(C));
            ok = reinterpret_cast<const col_st_t&>(seed).nico_holds_an_operation();
          }
          mat_t Q_tmp;
          auto& q_st = reinterpret_cast<mat_st_t&>(Q_tmp);
          bool q_init = false;
          mat_t R_out;
          auto& r_st = reinterpret_cast<mat_st_t&>(R_out);
          bool r_init = false;
          if (small_R) {
            R_out = ::nico::chunked_var::stans_own_body([&]() -> mat_t {
              return mat_t(
                  C,
                  C);
            });
            for (Eigen::Index jj = 0; jj < C; jj++) {
              for (Eigen::Index ii = jj + 1; ii < C; ii++) {
                R_out.coeffRef(
                    ii,
                    jj) = v_t(0.0);
              }
            }
            r_init = true;
          }
          for (Eigen::Index j = 0; ok && j < C; j++) {
            vec_t v = stan::math::col(
                m,
                static_cast<std::size_t>(j + 1));
            vec_t r0_acc;
            vec_t r1_acc;
            if (held_R && j > 0) {
              r0_acc = seed;
              r1_acc = seed;
            }
            for (int pass = 0; pass < 2; pass++) {
              Eigen::Matrix<stan::math::var_value<double>, -1, 1> blk_v = ::nico::chunked_var::stans_own_body([]() -> Eigen::Matrix<stan::math::var_value<double>, -1, 1> { return Eigen::Matrix<stan::math::var_value<double>, -1, 1>(50); });
              Eigen::Index nb = 0;
              for (Eigen::Index i = 0; i < j; i++) {
                const vec_t qi = stan::math::col(
                    Q_tmp,
                    static_cast<std::size_t>(i + 1));
                const v_t rij = stan::math::dot_product(
                    qi,
                    v);
                if (small_R) {
                  R_out.coeffRef(
                      i,
                      j) = (pass == 0)
                      ? rij
                      : (R_out.coeff(
                             i,
                             j) + rij);
                } else {
                  blk_v.coeffRef(nb++) = rij;
                  if (nb == 48 || i + 1 == j) {
                    vec_t piece = ::nico::chunked_var::stans_own_body([&]() -> vec_t {
                      vec_t p(nb);
                      for (Eigen::Index k = 0; k < nb; k++) p.coeffRef(k) = blk_v.coeff(k);
                      return p;
                    });
                    if (pass == 0) {
                      r0_acc = stan::math::append_row(
                          r0_acc,
                          piece);
                    } else {
                      r1_acc = stan::math::append_row(
                          r1_acc,
                          piece);
                    }
                    nb = 0;
                  }
                }
                v = stan::math::subtract(
                    v,
                    stan::math::multiply(
                        qi,
                        rij));
              }
            }
            const auto run_sqrt = [](const auto& x_in) {
              return sqrt(x_in);
            };
            const v_t rjj = run_sqrt(stan::math::dot_self(v));
            if (!std::isfinite(rjj.val()) || rjj.val() <= 1e-12) {
              ok = false;
              break;
            }
            if (small_R) {
              R_out.coeffRef(
                  j,
                  j) = rjj;
            } else {
              vec_t r_full;
              if (j == 0) {
                r_full = stan::math::append_row(
                    seed,
                    rjj);
              } else {
                r_full = stan::math::append_row(
                    stan::math::add(
                        r0_acc,
                        r1_acc),
                    rjj);
              }
              const Eigen::Index rem = C - (j + 1);
              if (rem > 0) {
                r_full = stan::math::append_row(
                    r_full,
                    stan::math::head(
                        seed,
                        static_cast<int>(rem)));
              }
              vec_t r_col = stan::math::tail(
                  r_full,
                  static_cast<int>(C));
              if (!reinterpret_cast<const col_st_t&>(r_col).nico_holds_an_operation()) {
                ok = false;
                break;
              }
              if (!r_init) {
                r_st.nico_wait(
                    C,
                    C);
                r_init = true;
              }
              const std::uintptr_t rh = reinterpret_cast<const col_st_t&>(r_col).nico_operation();
              ::nico::auto_chunking::operation_is_shared(rh);
              ::nico::auto_chunking::a_vector_holds_the_operation(rh);
              r_st.nico_hold_the_column(
                  j,
                  rh);
            }
            if (j + 1 < C) {
              vec_t qj = stan::math::multiply(
                  v,
                  stan::math::var_value<double>(1.0) / rjj);
              if (!reinterpret_cast<const col_st_t&>(qj).nico_holds_an_operation()) {
                ok = false;
                break;
              }
              if (!q_init) {
                q_st.nico_wait(
                    R,
                    C - 1);
                q_init = true;
              }
              const std::uintptr_t qh = reinterpret_cast<const col_st_t&>(qj).nico_operation();
              ::nico::auto_chunking::operation_is_shared(qh);
              ::nico::auto_chunking::a_vector_holds_the_operation(qh);
              q_st.nico_hold_the_column(
                  j,
                  qh);
            }
          }
          if (ok && r_init) {
            return R_out;
          }
        } else if (R >= C
                   && C > 16
                   && !::nico::auto_chunking::rows_are_cut(static_cast<long>(C))
                   && (m_in_cols || m_st.nico_in_rows())
                   && ::nico::auto_chunking::buffer_can_wait(R)
                   && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
          const Eigen::Matrix<stan::math::var_value<double>, -1, -1> gram_mat
              = stan::math::multiply(
                  stan::math::transpose(m),
                  m);
          //// Generic lambda defers unqualified ADL lookup of rev cholesky_decompose to Phase 2.
          const auto nico_chol_fn = [](const auto& g_in) {
            return cholesky_decompose(g_in);
          };
          const Eigen::Matrix<stan::math::var_value<double>, -1, -1> chol_l
              = nico_chol_fn(gram_mat);
          return stan::math::transpose(chol_l);
        } else if (R >= C
                   && C > 16
                   && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))
                   && ::nico::auto_chunking::buffer_can_wait(C)
                   && (m_in_cols || m_st.nico_in_rows())
                   && ::nico::auto_chunking::buffer_can_wait(R)
                   && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
          const auto run_crossprod = [](const auto& mat_in) {
            return stan::math::crossprod(mat_in);
          };
          const auto nico_chol_fn = [](const auto& g_in) {
            return cholesky_decompose(g_in);
          };
          const auto nico_mdiv_fn = [](
              const auto& b_in,
              const auto& u_in) {
            return stan::math::mdivide_right_tri<Eigen::Upper>(
                b_in,
                u_in);
          };
          const Eigen::Matrix<stan::math::var_value<double>, -1, -1> gram_mat
              = run_crossprod(m);
          Eigen::Matrix<stan::math::var_value<double>, -1, -1> chol_l;
          if (stan::math::internal::qr_chol_decompose_rec(
                  gram_mat,
                  chol_l,
                  nico_chol_fn,
                  nico_mdiv_fn)) {
            return stan::math::transpose(chol_l);
          }
        } else if (R > 0
                   && C > R
                   && (m_in_cols || m_st.nico_in_rows())
                   && ::nico::auto_chunking::buffer_can_wait(C)
                   && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
          Eigen::Matrix<stan::math::var_value<double>, -1, -1> r_wide;
          if (stan::math::internal::qr_wide_R_held_rows(
                  m,
                  r_wide)) {
            return r_wide;
          }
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
