#ifndef STAN_MATH_PRIM_FUN_INVERSE_SPD_HPP
#define STAN_MATH_PRIM_FUN_INVERSE_SPD_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inverse_spd_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/add.hpp>
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/fabs.hpp>
#include <stan/math/prim/fun/max.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/subtract.hpp>
#include <stan/math/prim/fun/tail.hpp>
#include <stan/math/prim/fun/chol2inv.hpp>
#include <stan/math/prim/fun/cholesky_decompose.hpp>
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/multiply.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Returns the inverse of the specified symmetric, pos/neg-definite matrix.
 *
 * @tparam EigMat type of elements in the matrix
 * @param m specified matrix
 * @return Inverse of the matrix (an empty matrix if the specified matrix has
 * size zero).
 * @throw std::invalid_argument if the matrix is not symmetric.
 * @throw std::domain_error if the matrix is not positive definite.
 */
template <typename EigMat>
#ifdef NICOSTAN_AUTO_CHUNKING
//// (agent 101, 25 Nov: a result of numbers is a view of its numbers in the storage made once; a result of vars is
////  stock's own type, Matrix<value_type_t<EigMat>, -1, -1>)
inline ::nico::chunked_functions::result_of_rows_solved_t<promote_scalar_t<value_type_t<EigMat>, Eigen::Matrix<double, -1, -1>>>
#else
inline Eigen::Matrix<value_type_t<EigMat>, -1, -1>
#endif
inverse_spd(const EigMat& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<value_type_t<EigMat>, -1, -1> {
#endif
  using Eigen::LDLT;
  using Eigen::Matrix;
  using Scalar = value_type_t<EigMat>;
  if (m.size() == 0) {
    return {};
  }
  const Eigen::Ref<const plain_type_t<EigMat>>& m_ref = m;
  check_symmetric("inverse_spd", "m", m_ref);
  plain_type_t<EigMat> mmt = 0.5 * (m_ref + m_ref.transpose());
  LDLT<plain_type_t<EigMat>> ldlt(mmt);
  if (ldlt.info() != Eigen::Success) {
    throw_domain_error("invese_spd", "LDLT factor failed", "", "");
  }
  if (!ldlt.isPositive()) {
    throw_domain_error("invese_spd", "matrix not positive definite", "", "");
  }
  Matrix<Scalar, -1, 1> diag_ldlt = ldlt.vectorD();
  check_positive("inverse_spd", "matrix not positive definite", diag_ldlt);

  return ldlt.solve(
      Eigen::Matrix<Scalar, -1, -1>::Identity(
          m.rows(), m.cols()));
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  //// (agent 101, 25 Nov: the K rows of I solved through mmt's LDLT held once, functions/inverse_spd.hpp)
  using nico_plain_of_the_result = std::decay_t<decltype(nico_body_of_the_call())>;
  const long nico_elements = ::nico::chunked_functions::elements_of_rows_solved(
      static_cast<long>(m.rows()), static_cast<long>(m.rows()));
  //// (cut IS2: for a matrix of numbers only; the reverse of its autodiff form was not Stan's route. Cut IS3: a plain
  ////  matrix of vars too, through Stan's own LDLT steps and their reverse, functions/inverse_spd.hpp)
  if constexpr (::nico::chunked_functions::is_an_operand_of_rows_solved<EigMat>()
                && std::decay_t<EigMat>::RowsAtCompileTime == -1) {
    bool nico_m_read = true;
    if constexpr (std::is_same<std::decay_t<EigMat>, Eigen::Matrix<stan::math::var, -1, -1>>::value) {
      const auto& nico_st
          = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(m);
      nico_m_read = !(nico_st.nico_in_columns()
                      && (nico_st.nico_operation_of_the_column(0) & (static_cast<std::uintptr_t>(1) << 50)) != 0);
    } else {
      nico_m_read = ::nico::chunked_functions::is_read_in_place_by_rows(m);
    }
    if (::nico::chunked_functions::runs_by_chunks(nico_elements)
        && nico_m_read
        && m.rows() > 0 && m.rows() == m.cols()) {
      return ::nico::chunked_functions::inverse_spd_by_chunks<nico_plain_of_the_result>(m);
    }
  }
  if constexpr (std::is_same<value_type_t<EigMat>, double>::value) {
    //// (no chunked route took the call: Stan's own whole body never runs above min(48, chunk_size - 1) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("inverse_spd", nico_elements);
    //// (at most min(48, chunk_size - 1) elements, or no evaluation runs: Stan's own body, its result given in the storage
    ////  made once, as tcrossprod does)
    const nico_plain_of_the_result nico_result = ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
    Eigen::Map<nico_plain_of_the_result> nico_view
        = ::nico::chunked_functions::eigen_of_draws_in_storage_made_once<nico_plain_of_the_result>(
            nico_result.rows(), nico_result.cols());
    nico_view = nico_result;
    return nico_view;
  } else {
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inverse_spd>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inverse_spd, false>(
          [](const auto&... nico_a) { return inverse_spd(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return inverse_spd(nico_a...); }(m));
    } else {
      using v_t = value_type_t<EigMat>;
      //// (cut IS2: the arms below take a Cholesky route where Stan's body solves through LDLT; kept, never built)
#if 0
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value
                    && std::is_same<std::decay_t<EigMat>, Eigen::Matrix<v_t, -1, -1>>::value) {
        if (m.rows() == m.cols() && m.rows() > 0) {
          const Eigen::Index K = m.rows();
          const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& mst
              = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(m);
          const bool m_in_cols = mst.nico_in_columns()
              && (mst.nico_operation_of_the_column(0)
                  & (static_cast<std::uintptr_t>(1) << 50)) == 0;
          const bool m_in_rows = mst.nico_in_rows();
          const bool m_held = m_in_cols || m_in_rows;
          const bool cut_K = (::nico::auto_chunking::buffer_can_wait(K)
                              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(K)));
          if (!cut_K && K <= 6 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(K * K))) {
            if (K == 1) {
              stan::math::var_value<double> m00(0.0);
              if (m_in_cols) {
                const Eigen::Matrix<stan::math::var_value<double>, -1, 1> c0
                    = stan::math::col(
                        m,
                        static_cast<std::size_t>(1));
                const bool c0_held
                    = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(c0).nico_holds_an_operation();
                m00 = c0_held
                    ? ::nico::auto_chunking::element_of_a_held_vector(
                        c0,
                        0)
                    : c0.coeff(0);
              } else if (m_in_rows) {
                const Eigen::Matrix<stan::math::var_value<double>, -1, 1> r0
                    = stan::math::to_vector(stan::math::row(
                        m,
                        static_cast<std::size_t>(1)));
                const bool r0_held
                    = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(r0).nico_holds_an_operation();
                m00 = r0_held
                    ? ::nico::auto_chunking::element_of_a_held_vector(
                        r0,
                        0)
                    : r0.coeff(0);
              } else {
                m00 = m.coeff(
                    0,
                    0);
              }
              stan::math::check_positive(
                  "inverse_spd",
                  "matrix not positive definite",
                  m00);
              Eigen::Matrix<stan::math::var_value<double>, -1, -1> out
                  = ::nico::chunked_var::stans_own_body([]() -> Eigen::Matrix<stan::math::var_value<double>, -1, -1> {
                        return Eigen::Matrix<stan::math::var_value<double>, -1, -1>(
                            1,
                            1);
                    });
              out.coeffRef(
                  0,
                  0)
                  = stan::math::var_value<double>(1.0) / m00;
              return out;
            }
            Eigen::Matrix<stan::math::var_value<double>, -1, -1> mmt
                = ::nico::chunked_var::stans_own_body([&]() -> Eigen::Matrix<stan::math::var_value<double>, -1, -1> {
                      return Eigen::Matrix<stan::math::var_value<double>, -1, -1>(
                          K,
                          K);
                  });
            if (m_in_cols) {
              for (Eigen::Index j = 0; j < K; j++) {
                const Eigen::Matrix<stan::math::var_value<double>, -1, 1> cj
                    = stan::math::col(
                        m,
                        static_cast<std::size_t>(j + 1));
                const bool cj_held
                    = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(cj).nico_holds_an_operation();
                for (Eigen::Index i = 0; i < K; i++) {
                  mmt.coeffRef(
                      i,
                      j)
                      = cj_held
                      ? ::nico::auto_chunking::element_of_a_held_vector(
                          cj,
                          i)
                      : cj.coeff(i);
                }
              }
            } else if (m_in_rows) {
              for (Eigen::Index i = 0; i < K; i++) {
                const Eigen::Matrix<stan::math::var_value<double>, -1, 1> ri
                    = stan::math::to_vector(stan::math::row(
                        m,
                        static_cast<std::size_t>(i + 1)));
                const bool ri_held
                    = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(ri).nico_holds_an_operation();
                for (Eigen::Index j = 0; j < K; j++) {
                  mmt.coeffRef(
                      i,
                      j)
                      = ri_held
                      ? ::nico::auto_chunking::element_of_a_held_vector(
                          ri,
                          j)
                      : ri.coeff(j);
                }
              }
            } else {
              for (Eigen::Index j = 0; j < K; j++) {
                for (Eigen::Index i = 0; i < K; i++) {
                  mmt.coeffRef(
                      i,
                      j)
                      = m.coeff(
                          i,
                          j);
                }
              }
            }
            stan::math::check_symmetric(
                "inverse_spd",
                "m",
                mmt);
            for (Eigen::Index i = 0; i < K; i++) {
              for (Eigen::Index j = i + 1; j < K; j++) {
                const stan::math::var_value<double> sym_val
                    = 0.5
                      * (mmt.coeff(
                             i,
                             j)
                         + mmt.coeff(
                             j,
                             i));
                mmt.coeffRef(
                    i,
                    j)
                    = sym_val;
                mmt.coeffRef(
                    j,
                    i)
                    = sym_val;
              }
            }
            const auto run_inv_spd = [](const auto& spd_in) {
              return chol2inv(cholesky_decompose(spd_in));
            };
            return run_inv_spd(mmt);
          }
          if ((::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(K)) || m_held) && cut_K) {
            const auto run_inv_spd = [](const auto& spd_in) {
              return chol2inv(cholesky_decompose(spd_in));
            };
            const auto max_abs = [](const auto& m_in) {
              return max(fabs(m_in));
            };
            const Eigen::Index s_seed = std::max<Eigen::Index>(
                static_cast<Eigen::Index>(65),
                K);
            const Eigen::Matrix<stan::math::var_value<double>, -1, 1> z_seed
                = stan::math::rep_vector(
                      stan::math::var_value<double>(0.0),
                      static_cast<int>(s_seed));
            if (reinterpret_cast<
                    const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(
                    z_seed).nico_holds_an_operation()) {
              Eigen::Matrix<stan::math::var_value<double>, -1, -1> mmt;
              Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& mmt_st
                  = reinterpret_cast<
                        Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(mmt);
              mmt_st.nico_wait(
                  K,
                  K);
              bool all_held = true;
              if (m_held) {
                const Eigen::Matrix<stan::math::var_value<double>, -1, -1> m_cols
                    = m_in_rows ? stan::math::transpose(m) : m;
                const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& m_cols_st
                    = reinterpret_cast<
                          const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(
                          m_cols);
                double asym = 0.0;
                for (Eigen::Index j = 0; j < K; j++) {
                  Eigen::Matrix<stan::math::var_value<double>, -1, 1> col_j;
                  const std::uintptr_t h_col = m_cols_st.nico_operation_of_the_column(j);
                  ::nico::auto_chunking::operation_is_shared(h_col);
                  reinterpret_cast<
                      Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(
                      col_j).nico_hold(
                          h_col,
                          K);
                  Eigen::Matrix<stan::math::var_value<double>, -1, 1> row_acc = z_seed;
                  for (Eigen::Index pos = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); pos < K; pos += nico_piece) {
                    const Eigen::Index blk = (K - pos < nico_piece) ? (K - pos) : nico_piece;
                    Eigen::Map<Eigen::Matrix<stan::math::var_value<double>, -1, 1>> tile(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                    for (Eigen::Index q = 0; q < blk; q++) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> col_q;
                      const std::uintptr_t h_q = m_cols_st.nico_operation_of_the_column(pos + q);
                      ::nico::auto_chunking::operation_is_shared(h_q);
                      reinterpret_cast<
                          Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(
                          col_q).nico_hold(
                              h_q,
                              K);
                      tile.coeffRef(q) = ::nico::auto_chunking::element_of_a_held_vector(
                          col_q,
                          j);
                    }
                    row_acc = stan::math::append_row(
                        row_acc,
                        tile);
                  }
                  const Eigen::Matrix<stan::math::var_value<double>, -1, 1> row_j_t
                      = stan::math::tail(
                            row_acc,
                            static_cast<int>(K));
                  const double col_asym = max_abs(
                                              stan::math::subtract(
                                                  col_j,
                                                  row_j_t))
                                              .val();
                  if (!(col_asym <= asym)) {
                    asym = col_asym;
                  }
                  const Eigen::Matrix<stan::math::var_value<double>, -1, 1> sym_col
                      = stan::math::multiply(
                            stan::math::add(
                                col_j,
                                row_j_t),
                            0.5);
                  const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>& sym_st
                      = reinterpret_cast<
                            const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(
                            sym_col);
                  if (!sym_st.nico_holds_an_operation()) {
                    all_held = false;
                    break;
                  }
                  const std::uintptr_t h_sym = sym_st.nico_operation();
                  ::nico::auto_chunking::operation_is_shared(h_sym);
                  ::nico::auto_chunking::a_vector_holds_the_operation(h_sym);
                  mmt_st.nico_hold_the_column(
                      j,
                      h_sym);
                }
                if (!(asym <= 1e-8)) {
                  Eigen::Matrix<double, 2, 2> bad;
                  bad(
                      0,
                      0)
                      = 0.0;
                  bad(
                      0,
                      1)
                      = asym;
                  bad(
                      1,
                      0)
                      = 0.0;
                  bad(
                      1,
                      1)
                      = 0.0;
                  stan::math::check_symmetric(
                      "inverse_spd",
                      "m",
                      bad);
                }
              } else {
                stan::math::check_symmetric(
                    "inverse_spd",
                    "m",
                    m);
                for (Eigen::Index j = 0; j < K; j++) {
                  Eigen::Matrix<stan::math::var_value<double>, -1, 1> col_acc = z_seed;
                  for (Eigen::Index pos = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); pos < K; pos += nico_piece) {
                    const Eigen::Index blk = (K - pos < nico_piece) ? (K - pos) : nico_piece;
                    Eigen::Map<Eigen::Matrix<stan::math::var_value<double>, -1, 1>> tile(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                    for (Eigen::Index q = 0; q < blk; q++) {
                      tile.coeffRef(q) = 0.5
                          * (m.coeff(
                                 pos + q,
                                 j)
                             + m.coeff(
                                 j,
                                 pos + q));
                    }
                    col_acc = stan::math::append_row(
                        col_acc,
                        tile);
                  }
                  const Eigen::Matrix<stan::math::var_value<double>, -1, 1> sym_col
                      = stan::math::tail(
                            col_acc,
                            static_cast<int>(K));
                  const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>& sym_st
                      = reinterpret_cast<
                            const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(
                            sym_col);
                  if (!sym_st.nico_holds_an_operation()) {
                    all_held = false;
                    break;
                  }
                  const std::uintptr_t h_sym = sym_st.nico_operation();
                  ::nico::auto_chunking::operation_is_shared(h_sym);
                  ::nico::auto_chunking::a_vector_holds_the_operation(h_sym);
                  mmt_st.nico_hold_the_column(
                      j,
                      h_sym);
                }
              }
              if (all_held) {
                return run_inv_spd(mmt);
              }
            }
          }
        }
      }
#endif
      //// (no chunked route took the call: Stan's own whole body never runs above min(48, chunk_size - 1) elements)
      if constexpr (!std::is_arithmetic<value_type_t<EigMat>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
            "inverse_spd", ::nico::chunked_functions::elements_of_an_operand(m));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    //// (no chunked route took the call: Stan's own whole body never runs above min(48, chunk_size - 1) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("inverse_spd", nico_elements);
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
  }
#endif
}

}  // namespace math
}  // namespace stan

#endif
