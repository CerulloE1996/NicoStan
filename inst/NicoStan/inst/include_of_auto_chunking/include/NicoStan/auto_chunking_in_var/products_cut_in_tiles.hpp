#pragma once

//// -------------------------------------------------------------------------------------------------------------
//// A * B (R x K times K x C) cut where no other route of a product takes it: A's rows with B's rows or columns,
//// A's columns with the product's values, or anything else that grows with N. Held by its values in column-major
//// order; a tile (rows of one or more columns of A * B) is one operation: the sum over reduce_sum_static's
//// pieces q of K of A[rows, q] * B[q, columns] in doubles, each piece's blocks read from A's and B's own values
//// (held states, borrowed vars or the data in place), and one reverse callback of Stan's derivative of a
//// product on each piece (A_q's adjoints += adj * B_q', B_q's += A_q' * adj), the data read again from its own
//// values. Nothing of R, K or C is made whole: a tile's rows are reduce_sum_static's pieces of R, its inner
//// values those of K.
//// -------------------------------------------------------------------------------------------------------------

#include <NicoStan/auto_chunking_in_var/connection.hpp>

#include <algorithm>
#include <type_traits>

namespace nico {
namespace chunked_var {

//// an operand of a product read by its own (row, column): value (i, j) is at i * step_of_a_row + j *
//// step_of_a_column of a state's values (vars: held, or borrowed) or of the arena's values (data: borrowed, or
//// copied once)
struct operand_of_the_tiles {

      chunked_state* state = nullptr;
      const double* values = nullptr;
      Eigen::Index step_of_a_row = 1;
      Eigen::Index step_of_a_column = 1;

      Eigen::Index index_of(Eigen::Index i,
                            Eigen::Index j) const {

            return i * step_of_a_row + j * step_of_a_column;

      }

};

//// the values of an operand X (rows x cols) as one of the tiles': vars through a held container's state (or the
//// state of the container it is the transpose of), else its vars borrowed; data borrowed from a map (or the map
//// it is the transpose of), else copied to the arena once, column-major
template <typename X>
inline operand_of_the_tiles operand_of_the_tiles_of(const X& x) {

      using P = std::decay_t<X>;
      operand_of_the_tiles out;
      out.step_of_a_row = 1;
      out.step_of_a_column = x.rows();
      if constexpr (stan::is_var<stan::scalar_type_t<P>>::value) {
            if constexpr (values_by_columns_v<P>) {
                  out.state = column_major_values_of(x);
            } else if constexpr (is_transpose_of_var_values<P>::value) {
                  //// (value (i, j) is value (j, i) of the container it is the transpose of, of x.cols() rows)
                  out.state = values_as_a_state(x.nestedExpression());
                  out.step_of_a_row = x.cols();
                  out.step_of_a_column = 1;
            } else {
                  out.state = values_as_a_state(x);
            }
      } else {
            if constexpr (is_map_of_a_plain<P>::value) {
                  out.values = x.data();
            } else if constexpr (is_transpose_of_a_map_of_a_plain<P>::value) {
                  out.values = x.nestedExpression().data();
                  out.step_of_a_row = x.cols();
                  out.step_of_a_column = 1;
            } else {
                  out.values = values_of_the_arena<double>(x);
            }
      }
      return out;

}

//// rows [r0, r0 + n) (or rows[0], ..., rows[n - 1] when rows is not null) of columns [j0, j0 + m) of a var
//// operand, column-major, on the current tape: a run of its values per column when its rows are in a run
inline void block_of_the_vars(const operand_of_the_tiles& x,
                              const int* rows,
                              Eigen::Index r0,
                              Eigen::Index n,
                              Eigen::Index j0,
                              Eigen::Index m,
                              var* out) {

      if (n <= 0 || m <= 0) return;
      if (rows == nullptr && x.step_of_a_row == 1) {
            for (Eigen::Index j = 0; j < m; ++j) x.state->values_in(x.index_of(r0, j0 + j), n, out + j * n);
            return;
      }
      int* at = stan::math::ChainableStack::instance_->memalloc_.alloc_array<int>(n * m);
      for (Eigen::Index j = 0; j < m; ++j) {
            for (Eigen::Index i = 0; i < n; ++i) {
                  at[i + j * n] = static_cast<int>(x.index_of(rows == nullptr ? r0 + i : rows[i], j0 + j));
            }
      }
      x.state->values_at(at, n * m, out);

}

//// the same block of a data operand
inline void block_of_the_values(const operand_of_the_tiles& x,
                                const int* rows,
                                Eigen::Index r0,
                                Eigen::Index n,
                                Eigen::Index j0,
                                Eigen::Index m,
                                double* out) {

      for (Eigen::Index j = 0; j < m; ++j) {
            for (Eigen::Index i = 0; i < n; ++i) {
                  out[i + j * n] = x.values[x.index_of(rows == nullptr ? r0 + i : rows[i], j0 + j)];
            }
      }

}

//// the values of a block (n x m, column-major) of an operand: from the block's vars when it has them, else
//// from the operand's own data
template <typename V>
inline void values_of_the_block(const operand_of_the_tiles& x,
                                const V* vars,
                                const int* rows,
                                Eigen::Index r0,
                                Eigen::Index n,
                                Eigen::Index j0,
                                Eigen::Index m,
                                double* out) {

      if (vars != nullptr) {
            for (Eigen::Index k = 0; k < n * m; ++k) out[k] = vars[k].val();
      } else {
            block_of_the_values(x, rows, r0, n, j0, m, out);
      }

}

//// A * B (R x C) by its values in column-major order, read in tiles (V: the product's scalar, var)
template <typename V>
struct tiles_of_a_product_state final : public chunked_state {

      using matrix_of_v = Eigen::Matrix<V, -1, -1>;

      const operand_of_the_tiles a_;
      const operand_of_the_tiles b_;
      const Eigen::Index R_;
      const Eigen::Index K_;

      tiles_of_a_product_state(Eigen::Index R,
                               Eigen::Index K,
                               Eigen::Index C,
                               operand_of_the_tiles a,
                               operand_of_the_tiles b) : chunked_state(R * C), a_(a), b_(b), R_(R), K_(K) {}

      //// value idx[i] is row idx[i] % R of column idx[i] / R: the values asked of each column in one tile of the
      //// rows asked of it
      void make_rows_at(const int* idx,
                        Eigen::Index n,
                        var* out) override {

            if (n <= 0) return;
            auto& memory = stan::math::ChainableStack::instance_->memalloc_;
            int* order = memory.alloc_array<int>(n);
            for (Eigen::Index i = 0; i < n; ++i) order[i] = static_cast<int>(i);
            std::stable_sort(order, order + n, [&](int i, int j) { return idx[i] / R_ < idx[j] / R_; });
            int* rows = memory.alloc_array<int>(n);
            var* made = memory.alloc_array<var>(n);
            Eigen::Index i = 0;
            while (i < n) {
                  const Eigen::Index c = idx[order[i]] / R_;
                  Eigen::Index m = 0;
                  for (; i + m < n && idx[order[i + m]] / R_ == c; ++m) {
                        rows[m] = static_cast<int>(idx[order[i + m]] - c * R_);
                  }
                  tile(rows, 0, m, c, 1, made, m);
                  for (Eigen::Index j = 0; j < m; ++j) out[order[i + j]] = made[j];
                  i += m;
            }

      }

 protected:

      //// values [begin, begin + n): whole columns in tiles of reduce_sum_static's pieces of R by every column of
      //// them, a part of a column in tiles of its pieces
      void make_rows(Eigen::Index begin,
                     Eigen::Index n,
                     var* out) override {

            const Eigen::Index end = begin + n;
            const Eigen::Index cs = is_cut(R_) ? static_cast<Eigen::Index>(chunk_size_of(R_)) : R_;
            Eigen::Index k = begin;
            while (k < end) {
                  const Eigen::Index c = k / R_;
                  const Eigen::Index r = k - c * R_;
                  var* to = out + (k - begin);
                  if (r == 0 && end - k >= R_) {
                        const Eigen::Index w = (end - k) / R_;
                        for_each_piece_of(0, R_, cs, [&](Eigen::Index r0, Eigen::Index m) {

                              tile(nullptr, r0, m, c, w, to + r0, R_);

                        });
                        k += w * R_;
                  } else {
                        const Eigen::Index m = std::min(end - k, R_ - r);
                        for_each_piece_of(r, r + m, cs, [&](Eigen::Index r0, Eigen::Index m0) {

                              tile(nullptr, r0, m0, c, 1, to + (r0 - r), m0);

                        });
                        k += m;
                  }
            }

      }

 private:

      //// rows [r0, r0 + n) (or rows[0], ..., rows[n - 1]) of columns [c0, c0 + w) of A * B, value (i, j) written
      //// at out[i + j * stride]: one operation, the sum over reduce_sum_static's pieces q of K of A[rows, q] *
      //// B[q, columns] in doubles, and one reverse callback of Stan's derivative of a product on each piece
      void tile(const int* rows,
                Eigen::Index r0,
                Eigen::Index n,
                Eigen::Index c0,
                Eigen::Index w,
                V* out,
                Eigen::Index stride) {

            if (n <= 0 || w <= 0) return;
            //// (no call inside is taken over)
            making_the_rows_scope making;
            auto& memory = stan::math::ChainableStack::instance_->memalloc_;
            const Eigen::Index K = K_;
            const Eigen::Index cs = std::max<Eigen::Index>(1, is_cut(K) ? chunk_size_of(K) : K);
            const Eigen::Index widest = std::min(cs, K);
            //// (the vars of each piece's blocks, kept for the reverse: A's n x m block of piece q at n * q0,
            //// B's m x w block at q0 * w; the data read again from its own values, its rows kept when given)
            V* a_vars = a_.state != nullptr ? memory.alloc_array<V>(n * K) : nullptr;
            V* b_vars = b_.state != nullptr ? memory.alloc_array<V>(K * w) : nullptr;
            int* rows_kept = nullptr;
            if (rows != nullptr && a_vars == nullptr) {
                  rows_kept = memory.alloc_array<int>(n);
                  std::copy(rows, rows + n, rows_kept);
            }
            for_each_piece_of(0, K, cs, [&](Eigen::Index q0, Eigen::Index m) {

                  if (a_vars != nullptr) block_of_the_vars(a_, rows, r0, n, q0, m, a_vars + n * q0);
                  if (b_vars != nullptr) block_of_the_vars(b_, nullptr, q0, m, c0, w, b_vars + q0 * w);

            });
            Eigen::Matrix<double, -1, -1> sum = Eigen::Matrix<double, -1, -1>::Zero(n, w);
            Eigen::Matrix<double, -1, -1> a_values(n, widest);
            Eigen::Matrix<double, -1, -1> b_values(widest, w);
            for_each_piece_of(0, K, cs, [&](Eigen::Index q0, Eigen::Index m) {

                  values_of_the_block(a_, a_vars == nullptr ? nullptr : a_vars + n * q0, rows, r0, n, q0, m,
                                      a_values.data());
                  values_of_the_block(b_, b_vars == nullptr ? nullptr : b_vars + q0 * w, nullptr, q0, m, c0, w,
                                      b_values.data());
                  sum.noalias() += Eigen::Map<const Eigen::Matrix<double, -1, -1>>(a_values.data(), n, m)
                                   * Eigen::Map<const Eigen::Matrix<double, -1, -1>>(b_values.data(), m, w);

            });
            V* made = memory.alloc_array<V>(n * w);
            for (Eigen::Index k = 0; k < n * w; ++k) made[k] = V(sum.data()[k]);
            const operand_of_the_tiles a = a_;
            const operand_of_the_tiles b = b_;
            stan::math::reverse_pass_callback([a, b, rows_kept, r0, n, c0, w, K, cs, widest, a_vars, b_vars,
                                               made]() {

                  Eigen::Matrix<double, -1, -1> adjoints(n, w);
                  for (Eigen::Index k = 0; k < n * w; ++k) adjoints.data()[k] = made[k].adj();
                  Eigen::Matrix<double, -1, -1> a_values(n, widest);
                  Eigen::Matrix<double, -1, -1> b_values(widest, w);
                  for_each_piece_of(0, K, cs, [&](Eigen::Index q0, Eigen::Index m) {

                        //// (A's values for B's adjoints, B's values for A's)
                        if (b_vars != nullptr) {
                              values_of_the_block(a, a_vars == nullptr ? nullptr : a_vars + n * q0, rows_kept, r0,
                                                  n, q0, m, a_values.data());
                              Eigen::Map<matrix_of_v>(b_vars + q0 * w, m, w).adj()
                                  += Eigen::Map<const Eigen::Matrix<double, -1, -1>>(a_values.data(), n, m).transpose()
                                     * adjoints;
                        }
                        if (a_vars != nullptr) {
                              values_of_the_block(b, b_vars == nullptr ? nullptr : b_vars + q0 * w, nullptr, q0,
                                                  m, c0, w, b_values.data());
                              Eigen::Map<matrix_of_v>(a_vars + n * q0, n, m).adj()
                                  += adjoints
                                     * Eigen::Map<const Eigen::Matrix<double, -1, -1>>(b_values.data(), m, w).transpose();
                        }

                  });

            });
            for (Eigen::Index j = 0; j < w; ++j) {
                  for (Eigen::Index i = 0; i < n; ++i) out[i + j * stride] = made[i + j * n];
            }

      }

};

//// true when A * B grows with N where no other route of a product takes it (asked after them: A's rows, A's
//// columns or B's rows or columns of var cut, or the product's values cut)
template <typename TA,
          typename TB>
inline bool nico_takes_over_product_by_tiles(const TA& A,
                                             const TB& B) {

      if (inside_a_piece() || N_chunks_of_the_model <= 1) return false;
      if constexpr (!stan::is_eigen<TA>::value || !stan::is_eigen<TB>::value) {
            return false;
      } else {
            const bool A_var = stan::is_var<stan::scalar_type_t<std::decay_t<TA>>>::value;
            const bool B_var = stan::is_var<stan::scalar_type_t<std::decay_t<TB>>>::value;
            const bool cut = (A_var && (is_cut(A.rows()) || is_cut(A.cols())))
                             || (B_var && (is_cut(B.rows()) || is_cut(B.cols()))) || is_cut(A.rows() * B.cols());
            //// (counted with no route by nico_takes_over_product, asked before it: this is its route, so that
            //// count is taken back)
            if (cut) number_without_a_route -= 1;
            return cut;
      }

}

//// A * B as Plain (a column vector, a row vector or a matrix): held by its values when they are cut, else those
//// values made on the current tape (one piece)
template <typename Plain,
          typename TA,
          typename TB>
inline Plain nico_defer_product_by_tiles_as(const TA& A,
                                            const TB& B) {

      const Eigen::Index R = A.rows();
      const Eigen::Index K = A.cols();
      const Eigen::Index C = B.cols();
      auto* state = new tiles_of_a_product_state<typename Plain::Scalar>(R,
                                                                         K,
                                                                         C,
                                                                         operand_of_the_tiles_of(A),
                                                                         operand_of_the_tiles_of(B));
      Plain out;
      if (!is_cut(R * C)) {
            out.resize(R, C);
            state->values_in(0, R * C, out.data());
            return out;
      }
      if constexpr (std::is_same<Plain, var_matrix>::value) {
            storage_of(out).nico_defer(state, R, C);
      } else {
            storage_of(out).nico_defer(state, R * C);
      }
      return out;

}

}  // namespace chunked_var
}  // namespace nico
