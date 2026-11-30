#ifndef STAN_MATH_REV_FUN_CSR_MATRIX_TIMES_VECTOR_HPP
#define STAN_MATH_REV_FUN_CSR_MATRIX_TIMES_VECTOR_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/csr_matrix_times_vector_declared.hpp>
#include <stan/math/prim/fun/add.hpp>
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/cumulative_sum.hpp>
#include <stan/math/prim/fun/elt_multiply.hpp>
#include <stan/math/prim/fun/head.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/subtract.hpp>
#include <stan/math/prim/fun/tail.hpp>
#include <algorithm>
#include <cstddef>
#include <type_traits>
namespace nico {
namespace auto_chunking {
//// (the engine's calculator, defined after Stan Math in the engine's pieces, as
////  functions/one_density_in_chunks_normal_id_glm.hpp declares it)
inline long chunk_size_of(const long R);
inline long chunk_size_of_the_model();
}  // namespace auto_chunking
}  // namespace nico
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/to_soa_sparse_matrix.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/csr_u_to_z.hpp>
#include <stan/math/prim/fun/csr_matrix_times_vector.hpp>
#include <vector>

namespace stan {
namespace math {

namespace internal {
/**
 * `vari` for csr_matrix_times_vector
 * @note `csr_matrix_times_vector` uses the old inheritance
 *  style to set up the reverse pass because of a linking
 *  issue on windows when using flto.
 *
 * @tparam Result_ Either a type inheriting from `Eigen::DenseBase` with scalar
 * type `var` or a `var<T>` where `T` inherits from `Eigen::DenseBase`
 * @tparam WMat_ Either a type inheriting from `Eigen::DenseBase` with scalar
 * type `var` or `double`. Or a `var<T>` where `T` inherits from
 * `Eigen::SparseBase`
 * @tparam B_ Either a type inheriting from `Eigen::DenseBase` with scalar type
 * `var` or `double`. Or a `var<T>` where `T` inherits from `Eigen::DenseBase`
 *
 */
template <typename Result_, typename WMat_, typename B_>
struct csr_adjoint : public vari {
  std::decay_t<Result_> res_;
  std::decay_t<WMat_> w_mat_;
  std::decay_t<B_> b_;

  template <typename T1, typename T2, typename T3>
  csr_adjoint(T1&& res, T2&& w_mat, T3&& b)
      : vari(0.0),
        res_(std::forward<T1>(res)),
        w_mat_(std::forward<T2>(w_mat)),
        b_(std::forward<T3>(b)) {}

  void chain() { chain_internal(res_, w_mat_, b_); }

  /**
   * Overload for calculating adjoints of `w_mat` and `b`
   * @tparam Result Either a type inheriting from `Eigen::DenseBase` with scalar
   * type `var` or a `var<T>` where `T` inherits from `Eigen::DenseBase`
   * @tparam WMat Either a type inheriting from `Eigen::DenseBase` with scalar
   * type `var`. Or a `var<T>` where `T` inherits from `Eigen::SparseBase`
   * @tparam B Either a type inheriting from `Eigen::DenseBase` with scalar type
   * `var`. Or a `var<T>` where `T` inherits from `Eigen::DenseBase`
   * @param res The vector result of the forward pass calculation
   * @param w_mat A sparse matrix
   * @param b A vector
   */
  template <typename Result, typename WMat, typename B,
            require_rev_matrix_t<WMat>* = nullptr,
            require_rev_matrix_t<B>* = nullptr>
  inline void chain_internal(Result&& res, WMat&& w_mat, B&& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (std::is_same<std::decay_t<WMat>,
                               var_value<Eigen::SparseMatrix<double, Eigen::RowMajor>>>::value) {
      //// (NicoStan, 25 Nov: the rows of the reverse in chunks of the calculator's chunk size, chunk_size_of(m), in
      ////  place of the old fixed 32; nothing is stored, each row's adjoints added in place. The copy of this file
      ////  before the edit is in
      ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_0_copies_of_the_31_files_before_the_edits_25_Nov)
      if (::nico::auto_chunking::more_than_one_chunk() && res.size() > 0) {
        const Eigen::Index m = res.size();
        const Eigen::Index rows_of_a_chunk
            = std::max<Eigen::Index>(1, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of(m)));
        const auto* outer = w_mat.val().outerIndexPtr();
        const auto* inner = w_mat.val().innerIndexPtr();
        const double* w_val = w_mat.val().valuePtr();
        double* w_adj = w_mat.adj().valuePtr();
        for (Eigen::Index r0 = 0; r0 < m; r0 += rows_of_a_chunk) {
          const Eigen::Index rlen = (r0 + rows_of_a_chunk <= m) ? rows_of_a_chunk : (m - r0);
          for (Eigen::Index rr = 0; rr < rlen; rr++) {
            const Eigen::Index i = r0 + rr;
            const double gi = res.adj().coeff(i);
            if (gi == 0.0) {
              continue;
            }
            const auto start_k = outer[i];
            const auto end_k = outer[i + 1];
            for (auto k = start_k; k < end_k; k++) {
              const Eigen::Index col = inner[k];
              w_adj[k] += gi * b.val().coeff(col);
              b.adj().coeffRef(col) += gi * w_val[k];
            }
          }
        }
        return;
      }
    }
#endif
    w_mat.adj() += res.adj() * b.val().transpose();
    b.adj() += w_mat.val().transpose() * res.adj();
  }

  /**
   * Overload for calculating adjoints of `w_mat`
   * @tparam Result Either a type inheriting from `Eigen::DenseBase` with scalar
   * type `var` or a `var<T>` where `T` inherits from `Eigen::DenseBase`
   * @tparam WMat Either a type inheriting from `Eigen::DenseBase` with scalar
   * type `var`. Or a `var<T>` where `T` inherits from `Eigen::SparseBase`
   * @tparam B Either a type inheriting from `Eigen::DenseBase` with scalar type
   * `double`
   * @param res The vector result of the forward pass calculation
   * @param w_mat A sparse matrix
   * @param b A vector
   */
  template <typename Result, typename WMat, typename B,
            require_rev_matrix_t<WMat>* = nullptr,
            require_not_rev_matrix_t<B>* = nullptr>
  inline void chain_internal(Result&& res, WMat&& w_mat, B&& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (std::is_same<std::decay_t<WMat>,
                               var_value<Eigen::SparseMatrix<double, Eigen::RowMajor>>>::value) {
      if (::nico::auto_chunking::more_than_one_chunk() && res.size() > 0) {
        const Eigen::Index m = res.size();
        const Eigen::Index rows_of_a_chunk
            = std::max<Eigen::Index>(1, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of(m)));
        const auto* outer = w_mat.val().outerIndexPtr();
        const auto* inner = w_mat.val().innerIndexPtr();
        double* w_adj = w_mat.adj().valuePtr();
        for (Eigen::Index r0 = 0; r0 < m; r0 += rows_of_a_chunk) {
          const Eigen::Index rlen = (r0 + rows_of_a_chunk <= m) ? rows_of_a_chunk : (m - r0);
          for (Eigen::Index rr = 0; rr < rlen; rr++) {
            const Eigen::Index i = r0 + rr;
            const double gi = res.adj().coeff(i);
            if (gi == 0.0) {
              continue;
            }
            const auto start_k = outer[i];
            const auto end_k = outer[i + 1];
            for (auto k = start_k; k < end_k; k++) {
              w_adj[k] += gi * b.coeff(inner[k]);
            }
          }
        }
        return;
      }
    }
#endif
    w_mat.adj() += res.adj() * b.transpose();
  }

  /**
   * Overload for calculating adjoints of `b`
   * @tparam Result Either a type inheriting from `Eigen::DenseBase` with scalar
   * type `var` or a `var<T>` where `T` inherits from `Eigen::DenseBase`
   * @tparam WMat Either a type inheriting from `Eigen::DenseBase` with scalar
   * type `double`
   * @tparam B Either a type inheriting from `Eigen::DenseBase` with scalar type
   * `var` or a `var<T>` where `T` inherits from `Eigen::DenseBase`
   * @param res The vector result of the forward pass calculation
   * @param w_mat A sparse matrix
   * @param b A vector
   */
  template <typename Result, typename WMat, typename B,
            require_not_rev_matrix_t<WMat>* = nullptr,
            require_rev_matrix_t<B>* = nullptr>
  inline void chain_internal(Result&& res, WMat&& w_mat, B&& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (std::is_same<std::decay_t<WMat>,
                               Eigen::Map<const Eigen::SparseMatrix<double, Eigen::RowMajor>>>::value) {
      if (::nico::auto_chunking::more_than_one_chunk() && res.size() > 0) {
        const Eigen::Index m = res.size();
        const Eigen::Index rows_of_a_chunk
            = std::max<Eigen::Index>(1, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of(m)));
        const auto* outer = w_mat.outerIndexPtr();
        const auto* inner = w_mat.innerIndexPtr();
        const double* w_val = w_mat.valuePtr();
        for (Eigen::Index r0 = 0; r0 < m; r0 += rows_of_a_chunk) {
          const Eigen::Index rlen = (r0 + rows_of_a_chunk <= m) ? rows_of_a_chunk : (m - r0);
          for (Eigen::Index rr = 0; rr < rlen; rr++) {
            const Eigen::Index i = r0 + rr;
            const double gi = res.adj().coeff(i);
            if (gi == 0.0) {
              continue;
            }
            const auto start_k = outer[i];
            const auto end_k = outer[i + 1];
            for (auto k = start_k; k < end_k; k++) {
              b.adj().coeffRef(inner[k]) += gi * w_val[k];
            }
          }
        }
        return;
      }
    }
#endif
    b.adj() += w_mat.transpose() * res.adj();
  }
};

/**
 * Helper function to construct the csr_adjoint struct.
 * @tparam Result_ Either a type inheriting from `Eigen::DenseBase` with scalar
 * type `var` or a `var<T>` where `T` inherits from `Eigen::DenseBase`
 * @tparam WMat_ Either a type inheriting from `Eigen::DenseBase` with scalar
 * type `var` or `double`. Or a `var<T>` where `T` inherits from
 * `Eigen::SparseBase`
 * @tparam B_ Either a type inheriting from `Eigen::DenseBase` with scalar type
 * `var` or `double`. Or a `var<T>` where `T` inherits from `Eigen::DenseBase`
 *
 * @param res The vector result of the forward pass calculation
 * @param w_mat A sparse matrix
 * @param b A vector
 */
template <typename Result_, typename WMat_, typename B_>
inline void make_csr_adjoint(Result_&& res, WMat_&& w_mat, B_&& b) {
  new csr_adjoint<std::decay_t<Result_>, std::decay_t<WMat_>, std::decay_t<B_>>(
      std::forward<Result_>(res), std::forward<WMat_>(w_mat),
      std::forward<B_>(b));
  return;
}
}  // namespace internal

/**
 * \addtogroup csr_format
 * Return the multiplication of the sparse matrix (specified by
 * by values and indexing) by the specified dense vector.
 *
 * The sparse matrix X of dimension m by n is represented by the
 * vector w (of values), the integer array v (containing one-based
 * column index of each value), the integer array u (containing
 * one-based indexes of where each row starts in w).
 *
 * @tparam T1 type of the sparse matrix
 * @tparam T2 type of the dense vector
 * @param m Number of rows in matrix.
 * @param n Number of columns in matrix.
 * @param w Vector of non-zero values in matrix.
 * @param v Column index of each non-zero value, same
 *          length as w.
 * @param u Index of where each row starts in w, length equal to
 *          the number of rows plus one.
 * @param b Eigen vector which the matrix is multiplied by.
 * @return Dense vector for the product.
 * @throw std::domain_error if m and n are not positive or are nan.
 * @throw std::domain_error if the implied sparse matrix and b are
 *                          not multiplicable.
 * @throw std::invalid_argument if m/n/w/v/u are not internally
 *   consistent, as defined by the indexing scheme.  Extractors are
 *   defined in Stan which guarantee a consistent set of m/n/w/v/u
 *   for a given sparse matrix.
 * @throw std::out_of_range if any of the indexes are out of range.
 */
template <typename T1, typename T2, require_any_rev_matrix_t<T1, T2>* = nullptr>
inline auto csr_matrix_times_vector(int m, int n, const T1& w,
                                    const std::vector<int>& v,
                                    const std::vector<int>& u, const T2& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/csr_matrix_times_vector.hpp (agent 031, 25 Nov): w and b each a column
  ////  of numbers or of vars, more than min(49, chunk_size) elements in all during an evaluation; the result the
  ////  engine's held column over two stores of the evaluation, filled in by reference)
  if constexpr ((std::is_same<std::decay_t<T1>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                 || std::is_same<std::decay_t<T1>, Eigen::Matrix<double, -1, 1>>::value)
                && (std::is_same<std::decay_t<T2>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                    || std::is_same<std::decay_t<T2>, Eigen::Matrix<double, -1, 1>>::value)) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(w.size() + b.size()) + static_cast<long>(m))
        && ::nico::chunked_functions::rows_are_read_by_chunks(w)
        && ::nico::chunked_functions::rows_are_read_by_chunks(b)) {
      promote_scalar_t<var, std::decay_t<T2>> nico_result;
      ::nico::chunked_functions::csr_matrix_times_vector_by_chunks(nico_result, m, n, w, v, u, b);
      return nico_result;
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or more)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "csr_matrix_times_vector", static_cast<long>(w.size() + b.size()) + static_cast<long>(m));
#if 0
  //// (the earlier held-operation route of this file, commented out by agent 031, 25 Nov: it made whole vectors
  ////  during sampling (cumulative_sum, append_row, gather) and ran before the stop above)
  if constexpr (!is_var_matrix<T1>::value && !is_var_matrix<T2>::value
                && (std::is_same<std::decay_t<T1>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                    || std::is_same<std::decay_t<T1>, Eigen::Matrix<double, -1, 1>>::value)
                && (std::is_same<std::decay_t<T2>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                    || std::is_same<std::decay_t<T2>, Eigen::Matrix<double, -1, 1>>::value)) {
    using v_t = stan::math::var_value<double>;
    using vec_v_t = Eigen::Matrix<v_t, -1, 1>;
    using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
    if (m > 0
        && ::nico::auto_chunking::buffers_go_on_the_arena()
        && ::nico::auto_chunking::more_than_one_chunk()) {
      bool w_held = false;
      bool b_held = false;
      if constexpr (std::is_same<std::decay_t<T1>, vec_v_t>::value) {
        w_held = reinterpret_cast<const col_st_t&>(w).nico_holds_an_operation();
      }
      if constexpr (std::is_same<std::decay_t<T2>, vec_v_t>::value) {
        b_held = reinterpret_cast<const col_st_t&>(b).nico_holds_an_operation();
      }
      const bool need_chunked = w_held || b_held
          || ::nico::auto_chunking::rows_are_cut(static_cast<long>(m))
          || ::nico::auto_chunking::rows_are_cut(static_cast<long>(w.size()))
          || ::nico::auto_chunking::rows_are_cut(static_cast<long>(b.size()));
      if (need_chunked) {
        check_positive("csr_matrix_times_vector", "m", m);
        check_positive("csr_matrix_times_vector", "n", n);
        check_size_match("csr_matrix_times_vector", "n", n, "b", b.size());
        check_size_match("csr_matrix_times_vector", "w", w.size(), "v", v.size());
        check_size_match("csr_matrix_times_vector", "m", m, "u", u.size() - 1);
        check_size_match("csr_matrix_times_vector", "u/z",
                         u[m - 1] + csr_u_to_z(u, m - 1) - 1, "v", v.size());
        for (int idx_v : v) {
          check_range("csr_matrix_times_vector", "v[]", n, idx_v);
        }
        const int nnz = static_cast<int>(w.size());
        if (nnz == 0) {
          return rep_vector(v_t(0.0), m);
        }
        bool u_valid = true;
        for (std::size_t ui = 0; ui < u.size(); ui++) {
          if (u[ui] < 1 || u[ui] > nnz + 1) {
            u_valid = false;
            break;
          }
        }
        if (u_valid) {
          bool have_bg = false;
          vec_v_t b_g;
          if constexpr (std::is_same<std::decay_t<T2>, vec_v_t>::value) {
            if (b_held) {
              b_g = ::nico::auto_chunking::gather_by_an_index(b, v);
              have_bg = true;
            } else if (::nico::auto_chunking::rows_are_cut(static_cast<long>(nnz))) {
              //// (NicoStan, 25 Nov, in place of the old fixed tile of 24 and seed of 65: the tile, the calculator's
              ////  chunk size of the nnz values, never more than min(48, chunk_size - 1) and a multiple of 4, so each
              ////  tile stays a small container; the seed, min(49, chunk_size), the smallest length the engine holds.
              ////  The copy of this file before the edits is in
              ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_0_copies_of_the_31_files_before_the_edits_25_Nov)
              const long small_of_rule_0 = std::max(1L, std::min(48L, 4L * ((::nico::auto_chunking::chunk_size_of_the_model() - 1L) / 4L)));
              const int seed = static_cast<int>(std::min(49L, ::nico::auto_chunking::chunk_size_of_the_model()));
              const int tile_of_b = static_cast<int>(std::max(
                  1L, std::min(small_of_rule_0, ::nico::auto_chunking::chunk_size_of(static_cast<long>(nnz)))));
              const int S_nnz = (nnz > seed) ? nnz : seed;
              vec_v_t z_seed = rep_vector(v_t(0.0), S_nnz);
              if (reinterpret_cast<const col_st_t&>(z_seed).nico_holds_an_operation()) {
                vec_v_t acc = z_seed;
                for (int pos = 0; pos < nnz; pos += tile_of_b) {
                  const int blk = (nnz - pos < tile_of_b) ? (nnz - pos) : tile_of_b;
                  vec_v_t tile = ::nico::chunked_var::stans_own_body([&]() -> vec_v_t {
                    vec_v_t t(blk);
                    for (int k = 0; k < blk; k++) {
                      t.coeffRef(k) = b.coeff(v[static_cast<std::size_t>(pos + k)] - stan::error_index::value);
                    }
                    return t;
                  });
                  acc = append_row(acc, tile);
                }
                b_g = tail(acc, nnz);
                have_bg = reinterpret_cast<const col_st_t&>(b_g).nico_holds_an_operation();
              }
            } else if (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(nnz))) {
              b_g = ::nico::chunked_var::stans_own_body([&]() -> vec_v_t {
                vec_v_t t(nnz);
                for (int k = 0; k < nnz; k++) {
                  t.coeffRef(k) = b.coeff(v[static_cast<std::size_t>(k)] - stan::error_index::value);
                }
                return t;
              });
              have_bg = true;
            }
          } else if (::nico::auto_chunking::rows_are_cut(static_cast<long>(n))) {
            vec_v_t b_v = add(rep_vector(v_t(0.0), n), b);
            b_g = ::nico::auto_chunking::gather_by_an_index(b_v, v);
            have_bg = true;
          } else if (::nico::auto_chunking::rows_are_cut(static_cast<long>(nnz))) {
            //// (as above: the tile and seed from the calculator and min(49, chunk_size), no constant)
            const long small_of_rule_0 = std::max(1L, std::min(48L, 4L * ((::nico::auto_chunking::chunk_size_of_the_model() - 1L) / 4L)));
            const int seed = static_cast<int>(std::min(49L, ::nico::auto_chunking::chunk_size_of_the_model()));
            const int tile_of_b = static_cast<int>(std::max(
                1L, std::min(small_of_rule_0, ::nico::auto_chunking::chunk_size_of(static_cast<long>(nnz)))));
            const int S_nnz = (nnz > seed) ? nnz : seed;
            vec_v_t z_seed = rep_vector(v_t(0.0), S_nnz);
            if (reinterpret_cast<const col_st_t&>(z_seed).nico_holds_an_operation()) {
              vec_v_t acc = z_seed;
              for (int pos = 0; pos < nnz; pos += tile_of_b) {
                const int blk = (nnz - pos < tile_of_b) ? (nnz - pos) : tile_of_b;
                vec_v_t tile = ::nico::chunked_var::stans_own_body([&]() -> vec_v_t {
                  vec_v_t t(blk);
                  for (int k = 0; k < blk; k++) {
                    t.coeffRef(k) = v_t(b.coeff(v[static_cast<std::size_t>(pos + k)] - stan::error_index::value));
                  }
                  return t;
                });
                acc = append_row(acc, tile);
              }
              b_g = tail(acc, nnz);
              have_bg = reinterpret_cast<const col_st_t&>(b_g).nico_holds_an_operation();
            }
          }
          if (have_bg) {
            vec_v_t prod = elt_multiply(w, b_g);
            vec_v_t cs = cumulative_sum(prod);
            vec_v_t s0 = append_row(v_t(0.0), cs);
            vec_v_t su = ::nico::auto_chunking::gather_by_an_index(s0, u);
            return subtract(tail(su, m), head(su, m));
          }
        }
      }
    }
  }
#endif
  auto nico_body_of_the_call = [&]() {
#endif

  using sparse_val_mat
      = Eigen::Map<const Eigen::SparseMatrix<double, Eigen::RowMajor>>;
  using sparse_dense_mul_type
      = decltype((std::declval<sparse_val_mat>() * value_of(b)).eval());
  using return_t = return_var_matrix_t<sparse_dense_mul_type, T1, T2>;

  check_positive("csr_matrix_times_vector", "m", m);
  check_positive("csr_matrix_times_vector", "n", n);
  check_size_match("csr_matrix_times_vector", "n", n, "b", b.size());
  check_size_match("csr_matrix_times_vector", "w", w.size(), "v", v.size());
  check_size_match("csr_matrix_times_vector", "m", m, "u", u.size() - 1);
  check_size_match("csr_matrix_times_vector", "u/z",
                   u[m - 1] + csr_u_to_z(u, m - 1) - 1, "v", v.size());
  for (int i : v) {
    check_range("csr_matrix_times_vector", "v[]", n, i);
  }
  std::vector<int, arena_allocator<int>> v_arena(v.size());
  std::transform(v.begin(), v.end(), v_arena.begin(),
                 [](auto&& x) { return x - 1; });
  std::vector<int, arena_allocator<int>> u_arena(u.size());
  std::transform(u.begin(), u.end(), u_arena.begin(),
                 [](auto&& x) { return x - 1; });
  using sparse_var_value_t
      = var_value<Eigen::SparseMatrix<double, Eigen::RowMajor>>;
  if (!is_constant<T2>::value && !is_constant<T1>::value) {
    arena_t<promote_scalar_t<var, T2>> b_arena = b;
    sparse_var_value_t w_mat_arena
        = to_soa_sparse_matrix<Eigen::RowMajor>(m, n, w, u_arena, v_arena);
    arena_t<return_t> res = w_mat_arena.val() * value_of(b_arena);
    stan::math::internal::make_csr_adjoint(res, w_mat_arena, b_arena);
    return return_t(res);
  } else if (!is_constant<T2>::value) {
    arena_t<promote_scalar_t<var, T2>> b_arena = b;
    auto w_val_arena = to_arena(value_of(w));
    sparse_val_mat w_val_mat(m, n, w_val_arena.size(), u_arena.data(),
                             v_arena.data(), w_val_arena.data());
    arena_t<return_t> res = w_val_mat * value_of(b_arena);
    stan::math::internal::make_csr_adjoint(res, w_val_mat, b_arena);
    return return_t(res);
  } else {
    sparse_var_value_t w_mat_arena
        = to_soa_sparse_matrix<Eigen::RowMajor>(m, n, w, u_arena, v_arena);
    auto b_arena = to_arena(value_of(b));
    arena_t<return_t> res = w_mat_arena.val() * b_arena;
    stan::math::internal::make_csr_adjoint(res, w_mat_arena, b_arena);
    return return_t(res);
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m), decltype(n), decltype(w), decltype(v), decltype(u), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_csr_matrix_times_vector>(m, n, w, v, u, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_csr_matrix_times_vector, false>(
          [](const auto&... nico_a) { return csr_matrix_times_vector(nico_a...); }, m, n, w, v, u, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m), decltype(n), decltype(w), decltype(v), decltype(u), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return csr_matrix_times_vector(nico_a...); }(m, n, w, v, u, b));
    } else {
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
