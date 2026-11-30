#ifndef STAN_MATH_PRIM_FUN_CSR_MATRIX_TIMES_VECTOR_HPP
#define STAN_MATH_PRIM_FUN_CSR_MATRIX_TIMES_VECTOR_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/csr_u_to_z.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/dot_product.hpp>
#include <vector>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/add.hpp>
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/cumulative_sum.hpp>
#include <stan/math/prim/fun/elt_multiply.hpp>
#include <stan/math/prim/fun/head.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/subtract.hpp>
#include <stan/math/prim/fun/tail.hpp>
#include <cstddef>
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * @defgroup csr_format Compressed Sparse Row matrix format.
 *  A compressed Sparse Row (CSR) sparse matrix is defined by four
 *  component vectors labeled w, v, and u.  They are defined as:
 *    - w: the non-zero values in the sparse matrix.
 *    - v: column index for each value in w,  as a result this
 *      is the same length as w.
 *    - u: index of where each row starts in w,  length
 *      is equal to the number of rows plus one.  Last entry is
 *      one-past-the-end in w, following the Eigen spec.
 *  Indexing is either zero-based or one-based depending on the value of
 *  stan::error_index::value.  Following the definition of the format in
 *  Eigen, we allow for unused garbage values in w/v which are never read.
 *  All indexing _internal_ to a given function is zero-based.
 *
 *  With only m/n/w/v/u in hand, it is possible to check all
 *  dimensions are sane _except_ the column dimension since it is
 *  implicit.  The error-checking strategy is to check all dimensions
 *  except the column dimension before any work is done inside a
 *  function.  The column index is checked as it is constructed and
 *  used for each entry.  If the column index is not needed it is
 *  not checked.  As a result indexing mistakes might produce non-sensical
 *  operations but out-of-bounds indexing will be caught.
 *
 *  Except for possible garbage values in w/v/u, memory usage is
 *  calculated from the number of non-zero entries (NNZE) and the number of
 *  rows (NR):  2*NNZE + 2*NR + 1.
 */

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
template <typename T1, typename T2,
          require_all_not_rev_matrix_t<T1, T2>* = nullptr>
inline Eigen::Matrix<return_type_t<T1, T2>, -1, 1>
csr_matrix_times_vector(int m, int n, const T1& w, const std::vector<int>& v,
                        const std::vector<int>& u, const T2& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  {
    using v_t = return_type_t<T1, T2>;
    using vec_t = Eigen::Matrix<v_t, -1, 1>;
    using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
    if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value) {
      if (m > 0
          && ::nico::auto_chunking::buffers_go_on_the_arena()
          && ::nico::auto_chunking::more_than_one_chunk()) {
        bool b_held = false;
        if constexpr (std::is_same<std::decay_t<T2>, vec_t>::value) {
          b_held = reinterpret_cast<const col_st_t&>(b).nico_holds_an_operation();
        }
        bool w_held = false;
        if constexpr (std::is_same<std::decay_t<T1>, vec_t>::value) {
          w_held = reinterpret_cast<const col_st_t&>(w).nico_holds_an_operation();
        }
        const bool need_chunked = b_held || w_held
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
            vec_t b_g;
            if constexpr (std::is_same<std::decay_t<T2>, vec_t>::value) {
              if (b_held) {
                b_g = ::nico::auto_chunking::gather_by_an_index(b, v);
                have_bg = true;
              } else if (::nico::auto_chunking::rows_are_cut(static_cast<long>(nnz))) {
                const int S_nnz = (nnz > 65) ? nnz : 65;
                vec_t z_seed = rep_vector(v_t(0.0), S_nnz);
                if (reinterpret_cast<const col_st_t&>(z_seed).nico_holds_an_operation()) {
                  vec_t acc = z_seed;
                  //// (cut HV1: the piece from the calculator, min(48, chunk_size - 1), and the tile a Map over the tape's arena)
                  for (int pos = 0, nico_piece = static_cast<int>(std::max<long>(1, std::min<long>(48, ::nico::auto_chunking::chunk_size_of_the_model() - 1))); pos < nnz; pos += nico_piece) {
                    const int blk = (nnz - pos < nico_piece) ? (nnz - pos) : nico_piece;
                    Eigen::Map<vec_t> tile(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                    ::nico::chunked_var::stans_own_body([&]() -> bool {
                      for (int k = 0; k < blk; k++) {
                        tile.coeffRef(k) = b.coeff(v[static_cast<std::size_t>(pos + k)] - stan::error_index::value);
                      }
                      return true;
                    });
                    acc = append_row(acc, tile);
                  }
                  b_g = tail(acc, nnz);
                  have_bg = reinterpret_cast<const col_st_t&>(b_g).nico_holds_an_operation();
                }
              } else if (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(nnz))) {
                b_g = ::nico::chunked_var::stans_own_body([&]() -> vec_t {
                  vec_t t(nnz);
                  for (int k = 0; k < nnz; k++) {
                    t.coeffRef(k) = b.coeff(v[static_cast<std::size_t>(k)] - stan::error_index::value);
                  }
                  return t;
                });
                have_bg = true;
              }
            } else if (::nico::auto_chunking::rows_are_cut(static_cast<long>(n))) {
              vec_t b_v = add(rep_vector(v_t(0.0), n), b);
              b_g = ::nico::auto_chunking::gather_by_an_index(b_v, v);
              have_bg = true;
            } else if (::nico::auto_chunking::rows_are_cut(static_cast<long>(nnz))) {
              const int S_nnz = (nnz > 65) ? nnz : 65;
              vec_t z_seed = rep_vector(v_t(0.0), S_nnz);
              if (reinterpret_cast<const col_st_t&>(z_seed).nico_holds_an_operation()) {
                vec_t acc = z_seed;
                //// (cut HV1: the piece from the calculator, min(48, chunk_size - 1), and the tile a Map over the tape's arena)
                for (int pos = 0, nico_piece = static_cast<int>(std::max<long>(1, std::min<long>(48, ::nico::auto_chunking::chunk_size_of_the_model() - 1))); pos < nnz; pos += nico_piece) {
                  const int blk = (nnz - pos < nico_piece) ? (nnz - pos) : nico_piece;
                  Eigen::Map<vec_t> tile(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                  ::nico::chunked_var::stans_own_body([&]() -> bool {
                    for (int k = 0; k < blk; k++) {
                      tile.coeffRef(k) = v_t(b.coeff(v[static_cast<std::size_t>(pos + k)] - stan::error_index::value));
                    }
                    return true;
                  });
                  acc = append_row(acc, tile);
                }
                b_g = tail(acc, nnz);
                have_bg = reinterpret_cast<const col_st_t&>(b_g).nico_holds_an_operation();
              }
            }
            if (have_bg) {
              vec_t prod = elt_multiply(w, b_g);
              vec_t cs = cumulative_sum(prod);
              vec_t s0 = append_row(v_t(0.0), cs);
              vec_t su = ::nico::auto_chunking::gather_by_an_index(s0, u);
              return subtract(tail(su, m), head(su, m));
            }
          }
        }
      }
    }
  }
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<return_type_t<T1, T2>, -1, 1> {
#endif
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
#ifdef NICOSTAN_AUTO_CHUNKING
  if (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(m)) && ::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()) {
    scalar_seq_view<T1> w_seq(w);
    scalar_seq_view<T2> b_seq(b);
    Eigen::Matrix<return_type_t<T1, T2>, -1, 1> out(m);
    for (int row = 0; row < m; row++) {
      const int row_start = u[static_cast<std::size_t>(row)] - 1;
      const int row_end = u[static_cast<std::size_t>(row) + 1] - 1;
      return_type_t<T1, T2> acc(0.0);
      for (int k = row_start; k < row_end; k++) {
        acc += w_seq[static_cast<std::size_t>(k)]
               * b_seq[static_cast<std::size_t>(v[static_cast<std::size_t>(k)] - 1)];
      }
      out.coeffRef(row) = acc;
    }
    return out;
  }
  //// (cut CS3: no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or
  ////  more)
  if constexpr (std::is_same<return_type_t<T1, T2>, stan::math::var_value<double>>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
        "csr_matrix_times_vector", static_cast<long>(w.size()) + static_cast<long>(m));
  }
#endif
  std::vector<int> v_zero_based(v.size());
  std::transform(v.begin(), v.end(), v_zero_based.begin(),
                 [](auto&& x) { return x - 1; });
  std::vector<int> u_zero_based(u.size());
  std::transform(u.begin(), u.end(), u_zero_based.begin(),
                 [](auto&& x) { return x - 1; });
  // u_zero_based[u.size()] = w.size();
  auto&& w_ref = to_ref(w);
  Eigen::Map<const Eigen::SparseMatrix<scalar_type_t<T1>, Eigen::RowMajor>>
      w_mat(m, n, w_ref.size(), u_zero_based.data(), v_zero_based.data(),
            w_ref.data());
  return w_mat * b;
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
