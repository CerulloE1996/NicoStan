#ifndef STAN_MATH_PRIM_FUN_QR_Q_HPP
#define STAN_MATH_PRIM_FUN_QR_Q_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/qr_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <algorithm>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/cholesky_decompose.hpp>
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/crossprod.hpp>
#include <stan/math/prim/fun/dot_product.hpp>
#include <stan/math/prim/fun/dot_self.hpp>
#include <stan/math/prim/fun/head.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/mdivide_right_tri.hpp>
#include <stan/math/prim/fun/multiply.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/segment.hpp>
#include <stan/math/prim/fun/sqrt.hpp>
#include <stan/math/prim/fun/subtract.hpp>
#include <stan/math/prim/fun/tail.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <new>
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
inline T_x qr_Q_sqrt(
    const T_x& val) {

      if constexpr (std::is_arithmetic<T_x>::value) {
            return std::sqrt(val);
      } else {
            return sqrt(val);
      }

}

//// -------------------------------------------------------------------------------------
//// Extract an uncut subblock into an arena-backed Eigen::Map (zero containers of 49 or more).
//// -------------------------------------------------------------------------------------
inline bool qr_extract_uncut_subblock_to_map(
    const Eigen::Matrix<stan::math::var_value<double>, -1, -1>& src_mat,
    const Eigen::Index row_off,
    const Eigen::Index col_off,
    const Eigen::Index n_rows,
    const Eigen::Index n_cols,
    Eigen::Map<Eigen::Matrix<stan::math::var_value<double>, -1, -1>>& dst_map) {

      const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& src_st
          = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(src_mat);
      const bool src_in_cols = src_st.nico_in_columns();
      const bool src_in_rows = src_st.nico_in_rows();
      if (src_in_cols) {
            for (Eigen::Index j = 0; j < n_cols; j++) {
                  const Eigen::Matrix<stan::math::var_value<double>, -1, 1> cj
                      = stan::math::col(
                          src_mat,
                          static_cast<std::size_t>(col_off + j + 1));
                  const bool cj_held
                      = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(cj).nico_holds_an_operation();
                  for (Eigen::Index i = 0; i < n_rows; i++) {
                        dst_map.coeffRef(
                            i,
                            j)
                            = cj_held
                            ? ::nico::auto_chunking::element_of_a_held_vector(
                                cj,
                                row_off + i)
                            : cj.coeff(row_off + i);
                  }
            }
            return true;
      }
      if (src_in_rows) {
            for (Eigen::Index i = 0; i < n_rows; i++) {
                  const Eigen::Matrix<stan::math::var_value<double>, -1, 1> ri
                      = stan::math::to_vector(stan::math::row(
                          src_mat,
                          static_cast<std::size_t>(row_off + i + 1)));
                  const bool ri_held
                      = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(ri).nico_holds_an_operation();
                  for (Eigen::Index j = 0; j < n_cols; j++) {
                        dst_map.coeffRef(
                            i,
                            j)
                            = ri_held
                            ? ::nico::auto_chunking::element_of_a_held_vector(
                                ri,
                                col_off + j)
                            : ri.coeff(col_off + j);
                  }
            }
            return true;
      }
      for (Eigen::Index j = 0; j < n_cols; j++) {
            for (Eigen::Index i = 0; i < n_rows; i++) {
                  dst_map.coeffRef(
                      i,
                      j)
                      = src_mat.coeff(
                          row_off + i,
                          col_off + j);
            }
      }
      return true;

}

//// -------------------------------------------------------------------------------------
//// Pack an uncut dense matrix column slice into a held chunked column vector via 25-tiles.
//// -------------------------------------------------------------------------------------
inline Eigen::Matrix<stan::math::var_value<double>, -1, 1> qr_pack_vec_from_parts(
    const Eigen::Matrix<stan::math::var_value<double>, -1, 1>& zero_seed,
    const Eigen::Matrix<stan::math::var_value<double>, -1, -1>& top_mat,
    const Eigen::Index top_col,
    const bool use_top_zeros,
    const Eigen::Index n_top,
    const Eigen::Matrix<stan::math::var_value<double>, -1, -1>& bot_mat,
    const Eigen::Index bot_col,
    const Eigen::Index n_bot) {

      Eigen::Matrix<stan::math::var_value<double>, -1, 1> acc = zero_seed;
      if (use_top_zeros) {
            if (n_top > 0) {
                  acc = stan::math::append_row(
                      acc,
                      stan::math::head(
                          zero_seed,
                          static_cast<std::size_t>(n_top)));
            }
      } else {
            for (Eigen::Index r0 = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); r0 < n_top; r0 += nico_piece) {
                  const Eigen::Index blk = (n_top - r0 < nico_piece) ? (n_top - r0) : nico_piece;
                  //// (HV1: the tile's blk vars, at most min(48, chunk_size - 1), from the tape's arena, the chunk's
                  ////  own workspace, viewed by a Map; never a vector sized at run time)
                  Eigen::Map<Eigen::Matrix<stan::math::var_value<double>, -1, 1>> tile(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                  for (Eigen::Index q = 0; q < blk; q++) {
                        tile.coeffRef(q) = top_mat.coeff(
                            r0 + q,
                            top_col);
                  }
                  acc = stan::math::append_row(
                      acc,
                      tile);
            }
      }
      for (Eigen::Index r0 = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); r0 < n_bot; r0 += nico_piece) {
            const Eigen::Index blk = (n_bot - r0 < nico_piece) ? (n_bot - r0) : nico_piece;
            Eigen::Map<Eigen::Matrix<stan::math::var_value<double>, -1, 1>> tile(::nico::auto_chunking::vars_on_the_arena(blk), blk);
            for (Eigen::Index q = 0; q < blk; q++) {
                  tile.coeffRef(q) = bot_mat.coeff(
                      r0 + q,
                      bot_col);
            }
            acc = stan::math::append_row(
                acc,
                tile);
      }
      return stan::math::tail(
          acc,
          static_cast<int>(n_top + n_bot));

}

//// -------------------------------------------------------------------------------------
//// Read one column vector of a matrix cleanly regardless of held or unheld storage.
//// -------------------------------------------------------------------------------------
inline bool qr_extract_held_subcol(
    const Eigen::Matrix<stan::math::var_value<double>, -1, -1>& src_mat,
    const Eigen::Index row_off,
    const Eigen::Index n_rows,
    const Eigen::Index col_idx,
    const Eigen::Matrix<stan::math::var_value<double>, -1, 1>& zero_seed,
    Eigen::Matrix<stan::math::var_value<double>, -1, 1>& out_col) {

      const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& src_st
          = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(src_mat);
      if (src_st.nico_in_columns()) {
            const Eigen::Matrix<stan::math::var_value<double>, -1, 1> full_col
                = stan::math::col(
                    src_mat,
                    static_cast<std::size_t>(col_idx + 1));
            out_col = (n_rows == src_mat.rows() && row_off == 0)
                ? full_col
                : stan::math::segment(
                    full_col,
                    static_cast<std::size_t>(row_off + 1),
                    static_cast<std::size_t>(n_rows));
            return reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(out_col).nico_holds_an_operation();
      }
      if (src_st.nico_in_rows()) {
            const Eigen::Matrix<stan::math::var_value<double>, -1, 1> full_col
                = stan::math::col(
                    src_mat,
                    static_cast<std::size_t>(col_idx + 1));
            if (reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(full_col).nico_holds_an_operation()) {
                  out_col = (n_rows == src_mat.rows() && row_off == 0)
                      ? full_col
                      : stan::math::segment(
                          full_col,
                          static_cast<std::size_t>(row_off + 1),
                          static_cast<std::size_t>(n_rows));
                  return reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(out_col).nico_holds_an_operation();
            }
            return false;
      }
      Eigen::Matrix<stan::math::var_value<double>, -1, 1> acc = zero_seed;
      for (Eigen::Index r0 = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); r0 < n_rows; r0 += nico_piece) {
            const Eigen::Index blk = (n_rows - r0 < nico_piece) ? (n_rows - r0) : nico_piece;
            Eigen::Map<Eigen::Matrix<stan::math::var_value<double>, -1, 1>> tile(::nico::auto_chunking::vars_on_the_arena(blk), blk);
            for (Eigen::Index q = 0; q < blk; q++) {
                  tile.coeffRef(q) = src_mat.coeff(
                      row_off + r0 + q,
                      col_idx);
            }
            acc = stan::math::append_row(
                acc,
                tile);
      }
      out_col = stan::math::tail(
          acc,
          static_cast<int>(n_rows));
      return reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(out_col).nico_holds_an_operation();

}

//// -------------------------------------------------------------------------------------
//// Recursive 2x2 block Cholesky factor on symmetric SPD column-held or unheld matrices.
//// -------------------------------------------------------------------------------------
template <typename CholFn, typename MdivFn, typename TG>
inline bool qr_chol_decompose_rec(
    const TG& g_mat,
    Eigen::Matrix<stan::math::var_value<double>, -1, -1>& l_out,
    const CholFn& run_chol,
    const MdivFn& run_mdiv) {

      const Eigen::Index K = g_mat.rows();
      if (K <= 0 || g_mat.cols() != K) {
            return false;
      }
      //// (cut QR1: a Map over the store of the evaluation is read only through the uncut arm below, never the held one)
      if constexpr (!std::is_same<std::decay_t<TG>, stan::math::matrix_v>::value) {
            if (::nico::auto_chunking::rows_are_cut(static_cast<long>(K)) && ::nico::auto_chunking::buffer_can_wait(K)) return false;
      }
      if (!::nico::auto_chunking::rows_are_cut(static_cast<long>(K))
          || !::nico::auto_chunking::buffer_can_wait(K)) {
            stan::math::var_value<double>* const g_ptr
                = ::nico::auto_chunking::vars_on_the_arena(K * K);
            for (Eigen::Index idx = 0; idx < K * K; idx++) {
                  ::new (static_cast<void*>(g_ptr + idx)) stan::math::var_value<double>(0.0);
            }
            Eigen::Map<Eigen::Matrix<stan::math::var_value<double>, -1, -1>> g_map(
                g_ptr,
                K,
                K);
            if constexpr (std::is_same<std::decay_t<TG>, stan::math::matrix_v>::value) {
                  qr_extract_uncut_subblock_to_map(g_mat, 0, 0, K, K, g_map);
            } else {
                  //// (cut QR1: a Map over the store of the evaluation, copied element by element, no Matrix made)
                  g_map = g_mat;
            }
            for (Eigen::Index i = 0; i < K; i++) {
                  for (Eigen::Index j = i + 1; j < K; j++) {
                        const stan::math::var_value<double> sym_v
                            = 0.5
                              * (g_map.coeff(
                                     i,
                                     j)
                                 + g_map.coeff(
                                     j,
                                     i));
                        g_map.coeffRef(
                            i,
                            j)
                            = sym_v;
                        g_map.coeffRef(
                            j,
                            i)
                            = sym_v;
                  }
            }
            //// (cut QR2: Stan's whole factor of an uncut block of min(49, chunk_size) elements or more stops by name)
            ::nico::chunked_functions::stop_if_stans_whole_body_would_run("qr_Q: the Cholesky factor of an uncut block", static_cast<long>(K * K));
            l_out = ::nico::chunked_var::stans_own_body([&]() -> Eigen::Matrix<stan::math::var_value<double>, -1, -1> {
                  return run_chol(g_map);
              });
            return true;
      }
      const Eigen::Index K1 = (K + 1) / 2;
      const Eigen::Index K2 = K - K1;
      const bool cut_K1 = (::nico::auto_chunking::buffer_can_wait(K1)
                           && ::nico::auto_chunking::rows_are_cut(static_cast<long>(K1)));
      const bool cut_K2 = (::nico::auto_chunking::buffer_can_wait(K2)
                           && ::nico::auto_chunking::rows_are_cut(static_cast<long>(K2)));
      const Eigen::Index s_len = std::max<Eigen::Index>(
          65,
          K);
      const Eigen::Matrix<stan::math::var_value<double>, -1, 1> z_seed
          = stan::math::rep_vector(
              stan::math::var_value<double>(0.0),
              static_cast<int>(s_len));
      if (!reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(z_seed).nico_holds_an_operation()) {
            return false;
      }
      if (!cut_K1 && !cut_K2) {
            stan::math::var_value<double>* const g11_ptr
                = ::nico::auto_chunking::vars_on_the_arena(K1 * K1);
            stan::math::var_value<double>* const g21_ptr
                = ::nico::auto_chunking::vars_on_the_arena(K2 * K1);
            stan::math::var_value<double>* const g22_ptr
                = ::nico::auto_chunking::vars_on_the_arena(K2 * K2);
            for (Eigen::Index idx = 0; idx < K1 * K1; idx++) {
                  ::new (static_cast<void*>(g11_ptr + idx)) stan::math::var_value<double>(0.0);
            }
            for (Eigen::Index idx = 0; idx < K2 * K1; idx++) {
                  ::new (static_cast<void*>(g21_ptr + idx)) stan::math::var_value<double>(0.0);
            }
            for (Eigen::Index idx = 0; idx < K2 * K2; idx++) {
                  ::new (static_cast<void*>(g22_ptr + idx)) stan::math::var_value<double>(0.0);
            }
            Eigen::Map<Eigen::Matrix<stan::math::var_value<double>, -1, -1>> g11_map(
                g11_ptr,
                K1,
                K1);
            Eigen::Map<Eigen::Matrix<stan::math::var_value<double>, -1, -1>> g21_map(
                g21_ptr,
                K2,
                K1);
            Eigen::Map<Eigen::Matrix<stan::math::var_value<double>, -1, -1>> g22_map(
                g22_ptr,
                K2,
                K2);
            qr_extract_uncut_subblock_to_map(
                g_mat,
                0,
                0,
                K1,
                K1,
                g11_map);
            qr_extract_uncut_subblock_to_map(
                g_mat,
                K1,
                0,
                K2,
                K1,
                g21_map);
            qr_extract_uncut_subblock_to_map(
                g_mat,
                K1,
                K1,
                K2,
                K2,
                g22_map);
            auto blocks_pair = ::nico::chunked_var::stans_own_body([&]() -> std::pair<
                                                                            Eigen::Matrix<stan::math::var_value<double>, -1, -1>,
                                                                            std::pair<
                                                                                Eigen::Matrix<stan::math::var_value<double>, -1, -1>,
                                                                                Eigen::Matrix<stan::math::var_value<double>, -1, -1>>> {
                  for (Eigen::Index i = 0; i < K1; i++) {
                        for (Eigen::Index j = i + 1; j < K1; j++) {
                              const stan::math::var_value<double> sym_v
                                  = 0.5
                                    * (g11_map.coeff(
                                           i,
                                           j)
                                       + g11_map.coeff(
                                           j,
                                           i));
                              g11_map.coeffRef(
                                  i,
                                  j)
                                  = sym_v;
                              g11_map.coeffRef(
                                  j,
                                  i)
                                  = sym_v;
                        }
                  }
                  const Eigen::Matrix<stan::math::var_value<double>, -1, -1> L11
                      = run_chol(g11_map);
                  const Eigen::Matrix<stan::math::var_value<double>, -1, -1> L21
                      = L11.template triangularView<Eigen::Lower>()
                            .solve(g21_map.transpose())
                            .transpose()
                            .eval();
                  Eigen::Matrix<stan::math::var_value<double>, -1, -1> S22
                      = g22_map - L21 * L21.transpose();
                  for (Eigen::Index i = 0; i < K2; i++) {
                        for (Eigen::Index j = i + 1; j < K2; j++) {
                              const stan::math::var_value<double> sym_v
                                  = 0.5
                                    * (S22.coeff(
                                           i,
                                           j)
                                       + S22.coeff(
                                           j,
                                           i));
                              S22.coeffRef(
                                  i,
                                  j)
                                  = sym_v;
                              S22.coeffRef(
                                  j,
                                  i)
                                  = sym_v;
                        }
                  }
                  const Eigen::Matrix<stan::math::var_value<double>, -1, -1> L22
                      = run_chol(S22);
                  return std::make_pair(
                      L11,
                      std::make_pair(
                          L21,
                          L22));
              });
            const Eigen::Matrix<stan::math::var_value<double>, -1, -1>& L11 = blocks_pair.first;
            const Eigen::Matrix<stan::math::var_value<double>, -1, -1>& L21 = blocks_pair.second.first;
            const Eigen::Matrix<stan::math::var_value<double>, -1, -1>& L22 = blocks_pair.second.second;
            Eigen::Matrix<stan::math::var_value<double>, -1, -1> out;
            Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& out_st
                = reinterpret_cast<Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(out);
            out_st.nico_wait(
                K,
                K);
            for (Eigen::Index j = 0; j < K1; j++) {
                  const Eigen::Matrix<stan::math::var_value<double>, -1, 1> col_j
                      = qr_pack_vec_from_parts(
                          z_seed,
                          L11,
                          j,
                          false,
                          K1,
                          L21,
                          j,
                          K2);
                  const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>& cj_st
                      = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(col_j);
                  if (!cj_st.nico_holds_an_operation()) {
                        return false;
                  }
                  const std::uintptr_t h = cj_st.nico_operation();
                  ::nico::auto_chunking::operation_is_shared(h);
                  ::nico::auto_chunking::a_vector_holds_the_operation(h);
                  out_st.nico_hold_the_column(
                      j,
                      h);
            }
            for (Eigen::Index j = 0; j < K2; j++) {
                  const Eigen::Matrix<stan::math::var_value<double>, -1, 1> col_j
                      = qr_pack_vec_from_parts(
                          z_seed,
                          L11,
                          0,
                          true,
                          K1,
                          L22,
                          j,
                          K2);
                  const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>& cj_st
                      = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(col_j);
                  if (!cj_st.nico_holds_an_operation()) {
                        return false;
                  }
                  const std::uintptr_t h = cj_st.nico_operation();
                  ::nico::auto_chunking::operation_is_shared(h);
                  ::nico::auto_chunking::a_vector_holds_the_operation(h);
                  out_st.nico_hold_the_column(
                      K1 + j,
                      h);
            }
            l_out = std::move(out);
            return true;
      }

      stan::math::var_value<double>* g11_ptr = nullptr;
      Eigen::Matrix<stan::math::var_value<double>, -1, -1> G11;
      if (cut_K1) {
            Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& g11_st
                = reinterpret_cast<Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(G11);
            g11_st.nico_wait(
                K1,
                K1);
            for (Eigen::Index j = 0; j < K1; j++) {
                  Eigen::Matrix<stan::math::var_value<double>, -1, 1> cj;
                  if (!qr_extract_held_subcol(
                          g_mat,
                          0,
                          K1,
                          j,
                          z_seed,
                          cj)) {
                        return false;
                  }
                  const std::uintptr_t h
                      = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(cj).nico_operation();
                  ::nico::auto_chunking::operation_is_shared(h);
                  ::nico::auto_chunking::a_vector_holds_the_operation(h);
                  g11_st.nico_hold_the_column(
                      j,
                      h);
            }
      } else {
            g11_ptr = ::nico::auto_chunking::vars_on_the_arena(K1 * K1);
            for (Eigen::Index idx = 0; idx < K1 * K1; idx++) {
                  ::new (static_cast<void*>(g11_ptr + idx)) stan::math::var_value<double>(0.0);
            }
            Eigen::Map<Eigen::Matrix<stan::math::var_value<double>, -1, -1>> g11_map(
                g11_ptr,
                K1,
                K1);
            qr_extract_uncut_subblock_to_map(
                g_mat,
                0,
                0,
                K1,
                K1,
                g11_map);
      }

      Eigen::Matrix<stan::math::var_value<double>, -1, -1> L11;
      const bool l11_made = cut_K1 ? qr_chol_decompose_rec(G11, L11, run_chol, run_mdiv)
                                   : qr_chol_decompose_rec(Eigen::Map<stan::math::matrix_v>(g11_ptr, K1, K1), L11, run_chol, run_mdiv);
      if (!l11_made) {
            return false;
      }

      Eigen::Matrix<stan::math::var_value<double>, -1, -1> L21;
      if (cut_K2) {
            Eigen::Matrix<stan::math::var_value<double>, -1, -1> G21;
            Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& g21_st
                = reinterpret_cast<Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(G21);
            g21_st.nico_wait(
                K2,
                K1);
            for (Eigen::Index j = 0; j < K1; j++) {
                  Eigen::Matrix<stan::math::var_value<double>, -1, 1> cj;
                  if (!qr_extract_held_subcol(
                          g_mat,
                          K1,
                          K2,
                          j,
                          z_seed,
                          cj)) {
                        return false;
                  }
                  const std::uintptr_t h
                      = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(cj).nico_operation();
                  ::nico::auto_chunking::operation_is_shared(h);
                  ::nico::auto_chunking::a_vector_holds_the_operation(h);
                  g21_st.nico_hold_the_column(
                      j,
                      h);
            }
            L21 = run_mdiv(
                G21,
                stan::math::transpose(L11));
      } else {
            return false;
      }

      Eigen::Matrix<stan::math::var_value<double>, -1, -1> S22;
      Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& s22_st
          = reinterpret_cast<Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(S22);
      s22_st.nico_wait(
          K2,
          K2);
      for (Eigen::Index j = 0; j < K2; j++) {
            Eigen::Matrix<stan::math::var_value<double>, -1, 1> g22_col;
            if (!qr_extract_held_subcol(
                    g_mat,
                    K1,
                    K2,
                    K1 + j,
                    z_seed,
                    g22_col)) {
                  return false;
            }
            const Eigen::Matrix<stan::math::var_value<double>, -1, 1> l21_row
                = stan::math::to_vector(stan::math::row(
                    L21,
                    static_cast<std::size_t>(j + 1)));
            const Eigen::Matrix<stan::math::var_value<double>, -1, 1> s22_col
                = stan::math::subtract(
                    g22_col,
                    stan::math::multiply(
                        L21,
                        l21_row));
            const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>& sc_st
                = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(s22_col);
            if (!sc_st.nico_holds_an_operation()) {
                  return false;
            }
            const std::uintptr_t h = sc_st.nico_operation();
            ::nico::auto_chunking::operation_is_shared(h);
            ::nico::auto_chunking::a_vector_holds_the_operation(h);
            s22_st.nico_hold_the_column(
                j,
                h);
      }

      Eigen::Matrix<stan::math::var_value<double>, -1, -1> L22;
      if (!qr_chol_decompose_rec(
              S22,
              L22,
              run_chol,
              run_mdiv)) {
            return false;
      }

      Eigen::Matrix<stan::math::var_value<double>, -1, -1> out;
      Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& out_st
          = reinterpret_cast<Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(out);
      out_st.nico_wait(
          K,
          K);
      for (Eigen::Index j = 0; j < K1; j++) {
            Eigen::Matrix<stan::math::var_value<double>, -1, 1> top_col;
            Eigen::Matrix<stan::math::var_value<double>, -1, 1> bot_col;
            if (!qr_extract_held_subcol(
                    L11,
                    0,
                    K1,
                    j,
                    z_seed,
                    top_col)) {
                  return false;
            }
            if (!qr_extract_held_subcol(
                    L21,
                    0,
                    K2,
                    j,
                    z_seed,
                    bot_col)) {
                  return false;
            }
            const Eigen::Matrix<stan::math::var_value<double>, -1, 1> col_j
                = stan::math::append_row(
                    top_col,
                    bot_col);
            const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>& cj_st
                = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(col_j);
            if (!cj_st.nico_holds_an_operation()) {
                  return false;
            }
            const std::uintptr_t h = cj_st.nico_operation();
            ::nico::auto_chunking::operation_is_shared(h);
            ::nico::auto_chunking::a_vector_holds_the_operation(h);
            out_st.nico_hold_the_column(
                j,
                h);
      }
      const Eigen::Matrix<stan::math::var_value<double>, -1, 1> z_top
          = stan::math::head(
              z_seed,
              static_cast<std::size_t>(K1));
      for (Eigen::Index j = 0; j < K2; j++) {
            Eigen::Matrix<stan::math::var_value<double>, -1, 1> bot_col;
            if (!qr_extract_held_subcol(
                    L22,
                    0,
                    K2,
                    j,
                    z_seed,
                    bot_col)) {
                  return false;
            }
            const Eigen::Matrix<stan::math::var_value<double>, -1, 1> col_j
                = stan::math::append_row(
                    z_top,
                    bot_col);
            const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>& cj_st
                = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(col_j);
            if (!cj_st.nico_holds_an_operation()) {
                  return false;
            }
            const std::uintptr_t h = cj_st.nico_operation();
            ::nico::auto_chunking::operation_is_shared(h);
            ::nico::auto_chunking::a_vector_holds_the_operation(h);
            out_st.nico_hold_the_column(
                K1 + j,
                h);
      }
      l_out = std::move(out);
      return true;

}

}  // namespace internal
#endif

/**
 * Returns the orthogonal factor of the fat QR decomposition
 *
 * @tparam EigMat type of the matrix
 * @param m Matrix.
 * @return Orthogonal matrix with maximal columns
 */
template <typename EigMat, require_eigen_t<EigMat>* = nullptr>
Eigen::Matrix<value_type_t<EigMat>, -1, -1> qr_Q(
    const EigMat& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a matrix of vars of more than min(48, chunk_size - 1) elements: Stan's own body below, step for step, over the store
  ////  of the evaluation, functions/householder_qr_in_the_store.hpp; a matrix of numbers has nothing to chunk, its
  ////  derivatives none: Stan's own body runs)
  if constexpr (is_var<value_type_t<EigMat>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(m.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(m)) {
      return ::nico::chunked_functions::qr_Q_by_chunks<Eigen::Matrix<value_type_t<EigMat>, -1, -1>>(m);
    }
  }
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<value_type_t<EigMat>, -1, -1> {
    //// (no chunked route took the call: Stan's own whole body never runs above min(48, chunk_size - 1) elements; cut
    ////  SB6 (4): the stop is the lambda's first statement for every type, counting the larger of m and the fat Q,
    ////  R x R)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("qr_Q",
                                                                  std::max(static_cast<long>(m.size()),
                                                                           static_cast<long>(m.rows()) * static_cast<long>(m.rows())));
#endif
  using matrix_t
      = Eigen::Matrix<value_type_t<EigMat>, -1, -1>;
  if (unlikely(m.size() == 0)) {
    return matrix_t(0, 0);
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
  return Q;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_qr_Q>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_qr_Q, false>(
          [](const auto&... nico_a) { return qr_Q(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return qr_Q(nico_a...); }(m));
    } else {
      using v_t = value_type_t<EigMat>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      //// (cut QR3: the routes below are CholeskyQR and Gram-Schmidt, not Stan's HouseholderQR; kept, never built)
#if 0
      if constexpr (std::is_same<value_type_t<EigMat>, stan::math::var_value<double>>::value
                    && std::is_same<std::decay_t<EigMat>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
        const Eigen::Index R = m.rows();
        const Eigen::Index C = m.cols();
        const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& m_st
            = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(m);
        const bool m_in_rows = m_st.nico_in_rows();
        const bool m_in_cols = m_st.nico_in_columns();
        const bool m_is_held = m_in_rows || m_in_cols;
        if (R > 0
            && R <= 6
            && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R * R))
            && C > R
            && m_is_held
            && ::nico::auto_chunking::buffer_can_wait(C)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
          Eigen::Matrix<stan::math::var_value<double>, -1, -1> M_left
              = ::nico::chunked_var::stans_own_body([&]() -> Eigen::Matrix<stan::math::var_value<double>, -1, -1> {
                    return Eigen::Matrix<stan::math::var_value<double>, -1, -1>(
                        R,
                        R);
                });
          bool all_held = true;
          if (m_in_rows) {
            for (Eigen::Index i = 0; i < R; i++) {
              const Eigen::Matrix<stan::math::var_value<double>, -1, 1> ri
                  = stan::math::to_vector(stan::math::row(
                      m,
                      static_cast<std::size_t>(i + 1)));
              if (!reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(ri).nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              for (Eigen::Index j = 0; j < R; j++) {
                M_left.coeffRef(
                    i,
                    j)
                    = ::nico::auto_chunking::element_of_a_held_vector(
                        ri,
                        j);
              }
            }
          } else {
            for (Eigen::Index j = 0; j < R; j++) {
              const Eigen::Matrix<stan::math::var_value<double>, -1, 1> cj
                  = stan::math::col(
                      m,
                      static_cast<std::size_t>(j + 1));
              const bool cj_held
                  = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(cj).nico_holds_an_operation();
              for (Eigen::Index i = 0; i < R; i++) {
                M_left.coeffRef(
                    i,
                    j)
                    = cj_held
                    ? ::nico::auto_chunking::element_of_a_held_vector(
                        cj,
                        i)
                    : cj.coeff(i);
              }
            }
          }
          if (all_held) {
            Eigen::Matrix<stan::math::var_value<double>, -1, -1> Q
                = ::nico::chunked_var::stans_own_body([&]() -> Eigen::Matrix<stan::math::var_value<double>, -1, -1> {
              Eigen::HouseholderQR<Eigen::Matrix<stan::math::var_value<double>, -1, -1>> qr_left(
                  R,
                  R);
              qr_left.compute(M_left);
              Eigen::Matrix<stan::math::var_value<double>, -1, -1> Q_loc = qr_left.householderQ();
              for (Eigen::Index i = 0; i < R; i++) {
                if (qr_left.matrixQR().coeff(
                        i,
                        i) < 0) {
                  Q_loc.col(i) *= -1.0;
                }
              }
              return Q_loc;
            });
            return Q;
          }
        } else if (R >= 8
                   && C > R
                   && m_is_held
                   && ::nico::auto_chunking::buffer_can_wait(C)
                   && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))
                   && !::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
          stan::math::var_value<double>* const m_left_ptr
              = ::nico::auto_chunking::vars_on_the_arena(static_cast<Eigen::Index>(R * R));
          for (Eigen::Index idx = 0; idx < R * R; idx++) {
            ::new (static_cast<void*>(m_left_ptr + idx)) stan::math::var_value<double>(0.0);
          }
          Eigen::Map<Eigen::Matrix<stan::math::var_value<double>, -1, -1>> m_left_map(
              m_left_ptr,
              R,
              R);
          stan::math::internal::qr_extract_uncut_subblock_to_map(
              m,
              0,
              0,
              R,
              R,
              m_left_map);
          Eigen::Matrix<stan::math::var_value<double>, -1, -1> Q_uncut
              = ::nico::chunked_var::stans_own_body([&]() -> Eigen::Matrix<stan::math::var_value<double>, -1, -1> {
            Eigen::HouseholderQR<Eigen::Matrix<stan::math::var_value<double>, -1, -1>> qr_left(
                R,
                R);
            qr_left.compute(m_left_map);
            Eigen::Matrix<stan::math::var_value<double>, -1, -1> Q_loc = qr_left.householderQ();
            for (Eigen::Index i = 0; i < R; i++) {
              if (qr_left.matrixQR().coeff(
                      i,
                      i) < 0) {
                Q_loc.col(i) *= -1.0;
              }
            }
            return Q_loc;
          });
          return Q_uncut;
        } else if (R >= 8
                   && R <= 16
                   && C > R
                   && m_is_held
                   && ::nico::auto_chunking::buffer_can_wait(C)
                   && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))
                   && ::nico::auto_chunking::buffer_can_wait(R)
                   && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
          Eigen::Matrix<stan::math::var_value<double>, -1, -1> q_out;
          Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& q_st
              = reinterpret_cast<Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(q_out);
          bool q_init = false;
          bool orth_ok = true;
          for (Eigen::Index j = 0; j < R; j++) {
            Eigen::Matrix<stan::math::var_value<double>, -1, 1> v
                = stan::math::col(
                    m,
                    static_cast<std::size_t>(j + 1));
            for (int pass = 0; pass < 2; pass++) {
              for (Eigen::Index i = 0; i < j; i++) {
                const Eigen::Matrix<stan::math::var_value<double>, -1, 1> qi
                    = stan::math::col(
                        q_out,
                        static_cast<std::size_t>(i + 1));
                const stan::math::var_value<double> rij
                    = stan::math::dot_product(
                        qi,
                        v);
                v = stan::math::subtract(
                    v,
                    stan::math::multiply(
                        qi,
                        rij));
              }
            }
            const stan::math::var_value<double> rjj
                = stan::math::internal::qr_Q_sqrt(stan::math::dot_self(v));
            if (!std::isfinite(rjj.val()) || rjj.val() <= 1e-12) {
              orth_ok = false;
              break;
            }
            const Eigen::Matrix<stan::math::var_value<double>, -1, 1> qj
                = stan::math::multiply(
                    v,
                    stan::math::var_value<double>(1.0) / rjj);
            const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>& qj_st
                = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(qj);
            if (!qj_st.nico_holds_an_operation()) {
              orth_ok = false;
              break;
            }
            if (!q_init) {
              q_st.nico_wait(
                  R,
                  R);
              q_init = true;
            }
            const std::uintptr_t q_handle = qj_st.nico_operation();
            ::nico::auto_chunking::operation_is_shared(q_handle);
            ::nico::auto_chunking::a_vector_holds_the_operation(q_handle);
            q_st.nico_hold_the_column(
                j,
                q_handle);
          }
          if (orth_ok && q_init) {
            return q_out;
          }
        } else if (R > 16
                   && C > R
                   && m_is_held
                   && ::nico::auto_chunking::buffer_can_wait(C)
                   && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))
                   && ::nico::auto_chunking::buffer_can_wait(R)
                   && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
          Eigen::Matrix<stan::math::var_value<double>, -1, -1> m_left;
          Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& ml_st
              = reinterpret_cast<Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(m_left);
          bool ml_init = false;
          bool ml_ok = true;
          for (Eigen::Index j = 0; j < R; j++) {
            const Eigen::Matrix<stan::math::var_value<double>, -1, 1> col_j
                = stan::math::col(
                    m,
                    static_cast<std::size_t>(j + 1));
            const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>& cj_st
                = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(col_j);
            if (!cj_st.nico_holds_an_operation()) {
              ml_ok = false;
              break;
            }
            if (!ml_init) {
              ml_st.nico_wait(
                  R,
                  R);
              ml_init = true;
            }
            const std::uintptr_t cj_handle = cj_st.nico_operation();
            ::nico::auto_chunking::operation_is_shared(cj_handle);
            ::nico::auto_chunking::a_vector_holds_the_operation(cj_handle);
            ml_st.nico_hold_the_column(
                j,
                cj_handle);
          }
          if (ml_ok && ml_init) {
            const auto run_crossprod = [](const auto& mat_in) {
              return stan::math::crossprod(mat_in);
            };
            const auto run_chol = [](const auto& g_in) {
              return cholesky_decompose(g_in);
            };
            const auto run_mdiv = [](
                const auto& b_in,
                const auto& u_in) {
              return stan::math::mdivide_right_tri<Eigen::Upper>(
                  b_in,
                  u_in);
            };
            const Eigen::Matrix<stan::math::var_value<double>, -1, -1> gram_left
                = run_crossprod(m_left);
            Eigen::Matrix<stan::math::var_value<double>, -1, -1> chol_l;
            if (stan::math::internal::qr_chol_decompose_rec(
                    gram_left,
                    chol_l,
                    run_chol,
                    run_mdiv)) {
              return run_mdiv(
                  m_left,
                  stan::math::transpose(chol_l));
            }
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
