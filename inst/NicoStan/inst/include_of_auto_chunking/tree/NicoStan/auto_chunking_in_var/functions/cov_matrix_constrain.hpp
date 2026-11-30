#pragma once
//// cov_matrix_constrain of K + (K (K - 1)) / 2 free values y into a K x K covariance matrix x, chunk by chunk (the one
//// design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of
//// stan/math/prim/constraint/cov_matrix_constrain.hpp (its body for a column of vars), in its order: row m of L takes
//// its m free values below the diagonal as they are and exp of the next on the diagonal; lp += K log(2), then
//// lp += (K - k + 1) log(L(k, k)) for each k; x = multiply_lower_tri_self_transpose(L), Stan's
//// stan/math/rev/fun/multiply_lower_tri_self_transpose.hpp: value L L^T, reverse
//// L.adj += ((x.adj^T + x.adj) L) lower part. Run chunk by chunk: over the free values in Stan's order (row by row,
//// the row and column carried from chunk to chunk), and over the K K elements of x for the product and its reverse.
//// The one place Stan's own order is not kept: Stan's product is Eigen's blocked product, whose order of the sums an
//// element-by-element sum cannot keep, so each element of x (and of L's adjoint) is summed in k's (b's) order here; the
//// sums differ in their last bits. L, x's values and adjoints, and L's adjoints sit in the store of the evaluation made
//// once (numbers_of_the_evaluation); x is the caller's matrix, filled in by reference with handles onto x's two stores
//// (hold_a_matrix_over_two_stores_of_the_evaluation, functions/stochastic_column_constrain.hpp, agent 14's, used as it
//// is). One node, made before x is filled in (so its reverse runs after every reader of x): its value the Jacobian
//// term; its reverse the product's reverse, then Stan's reverse of the exp and log terms, adding into y.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stochastic_column_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/cov_matrix_constrain_declared.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

//// (the value of multiply_lower_tri_self_transpose(L), chunk by chunk over the K K elements of x in column-major
////  order: element (a, b), a >= b, the sum over k = 0 to b of L(a, k) L(b, k), written into (a, b) and (b, a); every
////  adjoint of x zero. L's elements above the diagonal are never read)
inline void lower_triangle_times_its_transpose_by_chunks(double* L,
                                                         double* x_values,
                                                         double* x_adjoints,
                                                         const long K,
                                                         const long elements_of_a_chunk) {

      //// (cut ML1: Stan's own product, rev/fun/multiply_lower_tri_self_transpose.hpp, res = tril(L) tril(L)', chunk by
      ////  chunk over the columns of x, on views of the stores: x's columns [c, c + m) = tril(L) L[c : c + m, :]'. L's
      ////  elements above the diagonal, read by no one, are first made 0 in its store, so tril(L)'s rows are L's rows;
      ////  the element-by-element sums that walked L K apart are gone)
      Eigen::Map<Eigen::Matrix<double, -1, -1>> L_of_the_store(L, K, K);
      for (long c = 1; c < K; c++) {
            for (long r = 0; r < c; r++) L_of_the_store(r, c) = 0.0;
      }
      Eigen::Map<Eigen::Matrix<double, -1, -1>> x(x_values, K, K);
      Eigen::Map<Eigen::Matrix<double, -1, -1>> x_adjoint(x_adjoints, K, K);
      const long columns_of_a_chunk = std::max(1L, elements_of_a_chunk / std::max(1L, K));
      for (long c = 0; c < K; c += columns_of_a_chunk) {
            const long m = std::min(K - c, columns_of_a_chunk);
            x.middleCols(c, m).noalias()
                = L_of_the_store.triangularView<Eigen::Lower>() * L_of_the_store.middleRows(c, m).transpose();
            x_adjoint.middleCols(c, m).setZero();
      }

}
//// (its reverse, Stan's arena_L.adj() += ((res.adj().transpose() + res.adj()) L_lower) lower part: L's adjoint (a, k),
////  a >= k, the sum over b = k to K - 1 of (x_adj(b, a) + x_adj(a, b)) L(b, k), chunk by chunk over L's K K elements in
////  column-major order; written into L_adjoints, the first adjoint L's elements take; the elements above the diagonal
////  are left as they are)
inline void reverse_of_a_lower_triangle_times_its_transpose_by_chunks(const double* L,
                                                                      const double* x_adjoints,
                                                                      double* L_adjoints,
                                                                      const long K,
                                                                      const long elements_of_a_chunk) {

      //// (cut ML2: Stan's own reverse, ((res.adj' + res.adj) tril(L)).triangularView<Lower>(), chunk by chunk over
      ////  L's columns. S = res.adj' + res.adj is made once, in place in x's own adjoint store (from
      ////  numbers_of_the_evaluation; every node adding into it ran before this one in the reverse, and none reads it
      ////  after), so no K x K temporary. Then L_adjoints' columns [c, c + m) = S(:, c:) L(c:, c : c + m), one product a
      ////  chunk reading S once a chunk: L's rows above c are 0 in those columns (the forward made them 0), as stock's
      ////  triangular product skips them. The block's elements above the diagonal are written and read by no caller,
      ////  each of which reads the lower part only)
      Eigen::Map<Eigen::Matrix<double, -1, -1>> S(const_cast<double*>(x_adjoints), K, K);
      for (long j = 0; j < K; j++) {
            S(j, j) += S(j, j);
            for (long i = j + 1; i < K; i++) {
                  const double s = S(j, i) + S(i, j);
                  S(i, j) = s;
                  S(j, i) = s;
            }
      }
      const Eigen::Map<const Eigen::Matrix<double, -1, -1>> L_of_the_store(L, K, K);
      Eigen::Map<Eigen::Matrix<double, -1, -1>> L_adjoint(L_adjoints, K, K);
      const long columns_of_a_chunk = std::max(1L, elements_of_a_chunk / std::max(1L, K));
      for (long c = 0; c < K; c += columns_of_a_chunk) {
            const long m = std::min(K - c, columns_of_a_chunk);
            L_adjoint.middleCols(c, m).noalias() = S.rightCols(K - c) * L_of_the_store.block(c, c, K - c, m);
      }

}

template <bool Jacobian>
class node_of_a_cov_matrix_constrain_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks y_;
      const double* L_;
      double* L_adjoints_;
      const double* x_adjoints_;
      const long K_;
      const long free_values_;
      const long rows_of_a_chunk_;
      const long elements_of_a_chunk_;

      node_of_a_cov_matrix_constrain_run_by_chunks(const double value,
                                                   const operand_run_by_chunks& y,
                                                   const double* L,
                                                   double* L_adjoints,
                                                   const double* x_adjoints,
                                                   const long K,
                                                   const long free_values,
                                                   const long rows_of_a_chunk,
                                                   const long elements_of_a_chunk)
          : stan::math::vari(value),
            y_(y),
            L_(L),
            L_adjoints_(L_adjoints),
            x_adjoints_(x_adjoints),
            K_(K),
            free_values_(free_values),
            rows_of_a_chunk_(rows_of_a_chunk),
            elements_of_a_chunk_(elements_of_a_chunk) {}

      //// (the product's reverse first, as Stan's tape runs it; then, the last free value first, chunk by chunk from
      ////  the last chunk: the log terms' reverse, L(k, k).adj += (lp.adj (K - k + 1)) / L(k, k), and exp's,
      ////  y.adj += L(k, k).adj L(k, k); this node's adjoint is lp's)
      void chain() final {

            const double lp_adj = this->adj_;
            reverse_of_a_lower_triangle_times_its_transpose_by_chunks(L_, x_adjoints_, L_adjoints_, K_,
                                                                      elements_of_a_chunk_);
            //// (cut BC8, UV1's form: a stride-1 block read of vars takes its adds' place once, and in place of the zeroing
            ////  of the whole read at its first add, each chunk asks the engine whether its rows are first written, so the
            ////  one write of each free value p assigns then, else adds; every other kind keeps add_to_the_adjoint)
            double* y_adds = nullptr;
            bool the_chunks_decide = false;
            if (y_.is_a_column && y_.has_vars && y_.of_operand == nullptr && y_.replayed_operation < 0 && y_.reads_the_block
                && y_.stride == 1) {
                  y_adds = y_.block_gradient;
                  the_chunks_decide = y_.gradient_zeroed_where_first_written == false;
            }
            auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
            long m = K_ - 1;
            long j = K_ - 1;
            const long last_start = ((free_values_ - 1) / rows_of_a_chunk_) * rows_of_a_chunk_;
            for (long s = last_start; s >= 0; s -= rows_of_a_chunk_) {
                  const long e = std::min(free_values_, s + rows_of_a_chunk_);
                  const bool assigned = the_chunks_decide
                                        && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, y_adds + s, e - s);
                  for (long p = e - 1; p >= s; p--) {
                        const long at = j * K_ + m;
                        if (j < m) {
                              if (y_adds != nullptr) {
                                    if (assigned) y_adds[p] = L_adjoints_[at]; else y_adds[p] += L_adjoints_[at];
                              } else {
                                    y_.add_to_the_adjoint(p, L_adjoints_[at]);
                              }
                        } else {
                              double L_adj = L_adjoints_[at];
                              if constexpr (Jacobian) {
                                    L_adj += (lp_adj * static_cast<double>(K_ - m + 1)) / L_[at];
                              }
                              if (y_adds != nullptr) {
                                    if (assigned) y_adds[p] = L_adj * L_[at]; else y_adds[p] += L_adj * L_[at];
                              } else {
                                    y_.add_to_the_adjoint(p, L_adj * L_[at]);
                              }
                        }
                        if (j > 0) {
                              j--;
                        } else {
                              m--;
                              j = m;
                        }
                  }
            }
            //// (cut BC8: every chunk's rows now zeroed where first written or assigned, so the flag is set once here)
            if (the_chunks_decide) y_.gradient_zeroed_where_first_written = true;

      }

};

//// (the node made, and added into lp when Jacobian, outside the loops of the forward: GCC -O3 otherwise hoists the
////  stack's thread_local address over those loops, which ld cannot relax in an executable, as
////  make_the_node_of_a_unit_vector_constrain in functions/unit_vector_constrain.hpp)
template <bool Jacobian>
__attribute__((noinline)) void make_the_node_of_a_cov_matrix_constrain(const double jacobian,
                                                                        const operand_run_by_chunks& y_o,
                                                                        const double* L,
                                                                        double* L_adjoints,
                                                                        const double* x_adjoints,
                                                                        const long K,
                                                                        const long free_values,
                                                                        const long rows_of_a_chunk,
                                                                        const long elements_of_a_chunk,
                                                                        stan::math::var* lp) {

      stan::math::var term(new node_of_a_cov_matrix_constrain_run_by_chunks<Jacobian>(
          jacobian, y_o, L, L_adjoints, x_adjoints, K, free_values, rows_of_a_chunk, elements_of_a_chunk));
      if constexpr (Jacobian) {
            *lp += term;
      }

}

template <typename T>
bool cov_matrix_runs_by_chunks(const T& y,
                               const long K) {

      const long elements_of_x = K * K;
      return K >= 1 && static_cast<long>(y.size()) == (K * (K + 1)) / 2 && runs_by_chunks(elements_of_x)
             && ::nico::auto_chunking::rows_are_cut(elements_of_x) && rows_are_read_by_chunks(y);

}

template <bool Jacobian, typename T, typename X>
void cov_matrix_constrain_by_chunks(const T& y,
                                    const long K,
                                    stan::math::var* lp,
                                    X& x) {

      namespace ac = ::nico::auto_chunking;
      const long free_values = static_cast<long>(y.size());
      const long elements_of_x = K * K;
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(free_values, bytes_of_a_row_of<T>() + 8);
      const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(elements_of_x, 32);
      operand_run_by_chunks y_o = operand_of(y, free_values, 1);
      double* const L = ac::numbers_of_the_evaluation(elements_of_x);
      double* const L_adjoints = ac::numbers_of_the_evaluation(elements_of_x);
      double* const x_values = ac::numbers_of_the_evaluation(elements_of_x);
      double* const x_adjoints = ac::numbers_of_the_evaluation(elements_of_x);
      //// (Stan's forward loop, row m by row, column j = 0 to m in each, chunk by chunk over the free values; the
      ////  Jacobian, K log(2) and then (K - k + 1) log(L(k, k)) in k's order, summed into one number)
      double jacobian = Jacobian ? static_cast<double>(K) * stan::math::LOG_TWO : 0.0;
      long m = 0;
      long j = 0;
      for (long s = 0; s < free_values; s += rows_of_a_chunk) {
            const long e = std::min(free_values, s + rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, e - s);
            for (long p = s; p < e; p++) {
                  const double v = y_o.value(p);
                  const long at = j * K + m;
                  if (j < m) {
                        L[at] = v;
                        j++;
                  } else {
                        L[at] = std::exp(v);
                        if constexpr (Jacobian) {
                              jacobian += static_cast<double>(K - m + 1) * std::log(L[at]);
                        }
                        m++;
                        j = 0;
                  }
            }
      }
      //// (x = multiply_lower_tri_self_transpose(L), chunk by chunk over x's K K elements)
      lower_triangle_times_its_transpose_by_chunks(L, x_values, x_adjoints, K, elements_of_a_chunk);
      make_the_node_of_a_cov_matrix_constrain<Jacobian>(jacobian, y_o, L, L_adjoints, x_adjoints, K, free_values,
                                                        rows_of_a_chunk, elements_of_a_chunk, lp);
      //// (x holds no element of its own: handles onto the engine's operations over x_values and x_adjoints)
      hold_a_matrix_over_two_stores_of_the_evaluation(x, x_values, x_adjoints, K, K);

}

template <bool Jacobian, typename T>
auto cov_matrix_constrain_returned_by_chunks(const T& y,
                                             const long K,
                                             stan::math::var* lp) {

      ::nico::auto_chunking::var_matrix x;
      cov_matrix_constrain_by_chunks<Jacobian>(y, K, lp, x);
      return x;

}

}  // namespace chunked_functions
}  // namespace nico
