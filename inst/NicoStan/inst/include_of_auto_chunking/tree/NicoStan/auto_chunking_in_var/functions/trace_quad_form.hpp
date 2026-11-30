#pragma once
//// trace_quad_form(A, B) = trace(B^T A B) of a K x K matrix A and a K x M matrix B (vars, a var_value or numbers, any
//// mix), chunk by chunk over the columns of B (agent 102, 25 Nov; his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562: one store for the evaluation, carved from the workspace made once, reused by every block).
//// Forward: Stan's own body of stan/math/prim/fun/trace_quad_form.hpp, B.cwiseProduct(A * B).sum(), on each block of
//// columns of B: W = A B_blk (Eigen's own product, written in place into one block of the store), value += sum of
//// B_blk .* W. The sum over the blocks is the sum over the whole of B.
//// Reverse: stock's own partials, stan/math/rev/fun/trace_quad_form.hpp (trace_quad_form_vari chainA / chainB, and
//// the reverse_pass_callback of the var_value overload): A.adj += adj B B^T and B.adj += adj (A + A^T) B, A first;
//// B B^T is the sum over the blocks of B_blk B_blk^T (written in place into A's adjoint block of the store), and the
//// columns of (A + A^T) B are (A + A^T) B_blk. No partial of our own.
//// Store (numbers_of_the_evaluation, taken once per evaluation): A's and B's values (read in place for a var_value or
//// numbers; copied once only for a plain matrix of vars, whose nodes the operand holds), A + A^T, A's adjoint sum, and
//// one working block of K x (columns of a block). No K x M product is kept. Nothing bigger than min(50, chunk_size) is
//// made outside it.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/solve_of_a_column_through_a_factor_held_once.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stochastic_column_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/trace_quad_form_declared.hpp>
#include <stan/math/prim/err/check_square.hpp>
#include <stan/math/prim/err/check_multiplicable.hpp>
#include <algorithm>
#include <type_traits>

namespace nico {
namespace chunked_functions {

//// (what the four trace forms of agent 102 share: the maps onto blocks of the store, the operand test, zeros and adds
////  chunk by chunk)
namespace trace_forms_by_blocks {

using block_t = Eigen::Map<Eigen::Matrix<double, -1, -1>>;
using const_block_t = Eigen::Map<const Eigen::Matrix<double, -1, -1>>;

//// (an operand read in place: a var_value, numbers, or a plain matrix / column of vars that holds its own vars (not
////  held by the engine in columns or rows), free_values_are_read_by_chunks of functions/stochastic_column_constrain.hpp;
////  a row of vars is left to the stop)
template <typename T>
inline bool is_read_in_place(const T& x) {

      namespace ac = ::nico::auto_chunking;
      using D = std::decay_t<T>;
      if constexpr (!is_a_matrix_operand_read_by_chunks<T>::value) {
            return false;
      } else if constexpr (std::is_same<D, ac::var_matrix>::value || std::is_same<D, ac::var_vector>::value) {
            if (free_values_are_read_by_chunks(x)) return true;
            //// (cut TQ2, 3010afb6's design: a matrix the engine holds in columns or rows, not GP-tagged, the engine's own
            ////  test aov_is_held_var_eigen (operations_piece_11.hpp :39-49) on the storage's flags; matrix_operand_of
            ////  reads it line by line, values_held_once below stops by name when it could not)
            if constexpr (std::is_same<D, ac::var_matrix>::value) {
                  const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(x);
                  return !ac::is_gp_tagged_storage(st) && (st.nico_in_columns() || st.nico_in_rows());
            } else {
                  return false;
            }
      } else if constexpr (stan::is_eigen<D>::value && stan::is_var<stan::value_type_t<D>>::value) {
            return false;
      } else {
            return true;
      }

}
//// (the operand's n values, column-major, as one contiguous piece: a var_value's own values and numbers read in place
////  (or the store's copy matrix_operand_of made for numbers not in one piece); for a plain matrix of vars, its nodes
////  are filled into the store and their values copied into one more block of the store, chunk by chunk)
template <typename T>
inline const double* values_held_once(matrix_operand_run_by_chunks& o,
                                      const T& x,
                                      const long n,
                                      const long r) {

      //// (cut TQ2: a matrix the engine holds in columns or rows that matrix_operand_of could not read line by line is
      ////  never read by .coeff() into its elements during sampling: the named stop, as
      ////  a_held_matrix_read_as_its_own_operand's (multi_normal_cholesky_lpdf.hpp :94-97))
      if constexpr (std::is_same<std::decay_t<T>, ::nico::auto_chunking::var_matrix>::value) {
            if (o.held_in_columns_or_rows == false) {
                  const auto& st = reinterpret_cast<const ::nico::auto_chunking::var_matrix_storage&>(x);
                  if (st.nico_in_columns() || st.nico_in_rows()) {
                        stop_if_stans_whole_body_would_run("a held matrix of a trace form, not read line by line", n);
                  }
            }
      }
      for (long s = 0; s < n; s += r) {
            fill_the_elements_of(o, x, s, std::min(n - s, r));
      }
      if (o.nodes == nullptr) return o.values;
      double* const v = ::nico::auto_chunking::numbers_of_the_evaluation(std::max(1L, n));
      for (long s = 0; s < n; s += r) {
            const long e = std::min(n, s + r);
            for (long k = s; k < e; k++) v[k] = o.value(k);
      }
      return v;

}
//// (n numbers of the store set to 0, chunk by chunk)
inline void zeros_by_chunks(double* x,
                            const long n,
                            const long r) {

      for (long s = 0; s < n; s += r) {
            const long e = std::min(n, s + r);
            for (long k = s; k < e; k++) x[k] = 0.0;
      }

}
//// (f times the n numbers d added into the operand's adjoints, chunk by chunk, from element `first`)
inline void add_into_the_adjoints(const matrix_operand_run_by_chunks& o,
                                  const long first,
                                  const double* d,
                                  const double f,
                                  const long n,
                                  const long r) {

      for (long s = 0; s < n; s += r) {
            const long e = std::min(n, s + r);
            for (long k = s; k < e; k++) o.add_to_the_adjoint(first + k, f * d[k]);
      }

}
//// (S = A + A^T of a K x K block, chunk by chunk over its K K elements)
inline void sum_with_its_transpose(const double* A,
                                   double* S,
                                   const long K,
                                   const long r) {

      const long n = K * K;
      //// (cut DIV6: k % K and k / K stepped with k instead of two integer divisions an element)
      long row_of_k = 0;
      long column_of_k = 0;
      for (long s = 0; s < n; s += r) {
            const long e = std::min(n, s + r);
            for (long k = s; k < e; k++) {
                  S[k] = A[k] + A[row_of_k * K + column_of_k];
                  if (++row_of_k == K) {
                        row_of_k = 0;
                        column_of_k++;
                  }
            }
      }

}
//// (the columns of a block of the calculator's chunk length over the elements: whole columns of `rows`, at least one)
inline long columns_of_a_block(const long r,
                               const long rows) {

      return std::max(1L, r / std::max(1L, rows));

}

}  // namespace trace_forms_by_blocks

class node_of_trace_quad_form_run_by_chunks final : public stan::math::vari {

public:
      matrix_operand_run_by_chunks a_;
      matrix_operand_run_by_chunks b_;
      const double* A_;
      const double* B_;
      double* A_adjoint_;
      double* S_;
      double* work_;
      const long K_;
      const long M_;
      const long columns_;
      const long r_;

      node_of_trace_quad_form_run_by_chunks(const double value,
                                            const matrix_operand_run_by_chunks& a,
                                            const matrix_operand_run_by_chunks& b,
                                            const double* A,
                                            const double* B,
                                            double* A_adjoint,
                                            double* S,
                                            double* work,
                                            const long K,
                                            const long M,
                                            const long columns,
                                            const long r)
          : stan::math::vari(value),
            a_(a),
            b_(b),
            A_(A),
            B_(B),
            A_adjoint_(A_adjoint),
            S_(S),
            work_(work),
            K_(K),
            M_(M),
            columns_(columns),
            r_(r) {}

      void chain() final {

            namespace tb = trace_forms_by_blocks;
            const double adj = this->adj_;
            const tb::const_block_t B(B_, K_, M_);
            //// (stock: A.adj() += adjC * Bd * Bd.transpose(), block by block of B's columns)
            if (a_.has_vars) {
                  tb::block_t A_adjoint(A_adjoint_, K_, K_);
                  tb::zeros_by_chunks(A_adjoint_, K_ * K_, r_);
                  for (long c0 = 0; c0 < M_; c0 += columns_) {
                        const long m = std::min(M_ - c0, columns_);
                        A_adjoint.noalias() += adj * B.middleCols(c0, m) * B.middleCols(c0, m).transpose();
                  }
                  tb::add_into_the_adjoints(a_, 0, A_adjoint_, 1.0, K_ * K_, r_);
            }
            //// (stock: B.adj() += adjC * (Ad + Ad.transpose()) * Bd, block by block of B's columns)
            if (b_.has_vars) {
                  tb::sum_with_its_transpose(A_, S_, K_, r_);
                  const tb::const_block_t S(S_, K_, K_);
                  for (long c0 = 0; c0 < M_; c0 += columns_) {
                        const long m = std::min(M_ - c0, columns_);
                        tb::block_t W(work_, K_, m);
                        W.noalias() = adj * S * B.middleCols(c0, m);
                        tb::add_into_the_adjoints(b_, c0 * K_, work_, 1.0, K_ * m, r_);
                  }
            }

      }

};

template <typename TA, typename TB>
inline bool trace_quad_form_runs_by_chunks(const TA& A,
                                           const TB& B) {

      return runs_by_chunks(static_cast<long>(A.size() + B.size())) && trace_forms_by_blocks::is_read_in_place(A)
             && trace_forms_by_blocks::is_read_in_place(B);

}

template <typename Result, typename TA, typename TB>
inline Result trace_quad_form_by_chunks(const TA& A,
                                        const TB& B) {

      namespace ac = ::nico::auto_chunking;
      namespace tb = trace_forms_by_blocks;
      stan::math::check_square("trace_quad_form", "A", A);
      stan::math::check_multiplicable("trace_quad_form", "A", A, "B", B);
      const long K = static_cast<long>(A.rows());
      const long M = static_cast<long>(B.cols());
      const long r = rows_of_a_chunk_by_the_calculator(K * K + K * M, bytes_of_a_row_of<TA>() + bytes_of_a_row_of<TB>());
      const long columns = tb::columns_of_a_block(r, K);
      matrix_operand_run_by_chunks a_o = matrix_operand_of(A);
      matrix_operand_run_by_chunks b_o = matrix_operand_of(B);
      const double* const A_values = tb::values_held_once(a_o, A, K * K, r);
      const double* const B_values = tb::values_held_once(b_o, B, K * M, r);
      double* const work = ac::numbers_of_the_evaluation(std::max(1L, K * columns));
      const tb::const_block_t A_v(A_values, K, K);
      const tb::const_block_t B_v(B_values, K, M);
      //// (Stan's own B.cwiseProduct(A * B).sum(), block by block of B's columns)
      double value = 0.0;
      for (long c0 = 0; c0 < M; c0 += columns) {
            const long m = std::min(M - c0, columns);
            tb::block_t W(work, K, m);
            W.noalias() = A_v * B_v.middleCols(c0, m);
            value += B_v.middleCols(c0, m).cwiseProduct(W).sum();
      }
      if constexpr (stan::is_constant_all<TA, TB>::value) {
            return value;
      } else {
            double* const A_adjoint = a_o.has_vars ? ac::numbers_of_the_evaluation(std::max(1L, K * K)) : nullptr;
            double* const S = b_o.has_vars ? ac::numbers_of_the_evaluation(std::max(1L, K * K)) : nullptr;
            return stan::math::var(new node_of_trace_quad_form_run_by_chunks(value, a_o, b_o, A_values, B_values,
                                                                             A_adjoint, S, work, K, M, columns, r));
      }

}

//// ---- trace_quad_form(A, b) of a column b of K new vars of a chunk's nested tape, A's K x K values held once in the
//// store (moved here from agent 097's ldlt_and_quad_form_of_a_block_held_once.hpp by agent 103, 25 Nov, #2's dedupe;
//// #3 read 097's maths as PASS). Stan's own body of stan/math/rev/fun/trace_quad_form.hpp:117-150 for a column b:
//// res = (b^T A b).trace(); reverse A.adj += res.adj b b^T (into the numbers given, or nowhere when A is data);
//// b.adj += res.adj (A + A^T) b. work: 2 K numbers given by the caller (b's values and (A + A^T) b).
class node_of_trace_quad_form_of_values_held_once final : public stan::math::vari {

public:
      const double* a_values_;
      double* a_adjoints_;
      const stan::math::var* b_vars_;
      const long K_;
      double* work_;

      node_of_trace_quad_form_of_values_held_once(const double value,
                                                  const double* a_values,
                                                  double* a_adjoints,
                                                  const stan::math::var* b_vars,
                                                  const long K,
                                                  double* work)
          : stan::math::vari(value),
            a_values_(a_values),
            a_adjoints_(a_adjoints),
            b_vars_(b_vars),
            K_(K),
            work_(work) {}

      void chain() final {

            using const_block_t = Eigen::Map<const Eigen::Matrix<double, -1, -1>>;
            using column_t = Eigen::Map<Eigen::Matrix<double, -1, 1>>;
            const_block_t A(a_values_, K_, K_);
            column_t b(work_, K_);
            column_t t(work_ + K_, K_);
            for (long k = 0; k < K_; k++) work_[k] = b_vars_[k].val();
            if (a_adjoints_ != nullptr) {
                  Eigen::Map<Eigen::Matrix<double, -1, -1>>(a_adjoints_, K_, K_).noalias() += (adj_ * b) * b.transpose();
            }
            t.noalias() = A * b;
            t.noalias() += A.transpose() * b;
            for (long k = 0; k < K_; k++) b_vars_[k].vi_->adj_ += adj_ * t[k];

      }

};

inline stan::math::var trace_quad_form_of_values_held_once(const double* a_values,
                                                           double* a_adjoints,
                                                           const stan::math::var* b_vars,
                                                           const long K,
                                                           double* work) {

      using const_block_t = Eigen::Map<const Eigen::Matrix<double, -1, -1>>;
      using column_t = Eigen::Map<Eigen::Matrix<double, -1, 1>>;
      column_t b(work, K);
      column_t t(work + K, K);
      for (long k = 0; k < K; k++) work[k] = b_vars[k].val();
      t.noalias() = const_block_t(a_values, K, K) * b;
      const double value = b.dot(t);
      return stan::math::var(new node_of_trace_quad_form_of_values_held_once(value, a_values, a_adjoints, b_vars, K, work));

}

//// ---- The same when b is numbers where the caller already holds them (element k at b_values[k b_stride]) and, when b
//// has vars, the place its adjoints go (the same layout): never new vars of b (as trace_inv_quad_form_ldlt.hpp's
//// _of_numbers form). Stan's own body as above, in stock's order: res = b^T A b; reverse A.adj += res.adj b b^T and
//// b.adj = res.adj (A + A^T) b (b is read by this call alone, so its adjoint is that, written where the caller reads
//// it). b_values must stay as they are until the reverse, which reads them again as the vars form reads b's vars.
class node_of_trace_quad_form_of_values_held_once_of_numbers final : public stan::math::vari {

public:
      const double* a_values_;
      double* a_adjoints_;
      const double* b_values_;
      double* b_adjoints_;
      const long b_stride_;
      const long K_;
      double* work_;

      node_of_trace_quad_form_of_values_held_once_of_numbers(const double value,
                                                             const double* a_values,
                                                             double* a_adjoints,
                                                             const double* b_values,
                                                             double* b_adjoints,
                                                             const long b_stride,
                                                             const long K,
                                                             double* work)
          : stan::math::vari(value),
            a_values_(a_values),
            a_adjoints_(a_adjoints),
            b_values_(b_values),
            b_adjoints_(b_adjoints),
            b_stride_(b_stride),
            K_(K),
            work_(work) {}

      void chain() final {

            using const_block_t = Eigen::Map<const Eigen::Matrix<double, -1, -1>>;
            using column_t = Eigen::Map<Eigen::Matrix<double, -1, 1>>;
            const_block_t A(a_values_, K_, K_);
            column_t b(work_, K_);
            column_t t(work_ + K_, K_);
            for (long k = 0; k < K_; k++) work_[k] = b_values_[k * b_stride_];
            if (a_adjoints_ != nullptr) {
                  Eigen::Map<Eigen::Matrix<double, -1, -1>>(a_adjoints_, K_, K_).noalias() += (adj_ * b) * b.transpose();
            }
            if (b_adjoints_ != nullptr) {
                  t.noalias() = A * b;
                  t.noalias() += A.transpose() * b;
                  for (long k = 0; k < K_; k++) b_adjoints_[k * b_stride_] = adj_ * t[k];
            }

      }

};

inline stan::math::var trace_quad_form_of_values_held_once_of_numbers(const double* a_values,
                                                                      double* a_adjoints,
                                                                      const double* b_values,
                                                                      double* b_adjoints,
                                                                      const long b_stride,
                                                                      const long K,
                                                                      double* work) {

      using const_block_t = Eigen::Map<const Eigen::Matrix<double, -1, -1>>;
      using column_t = Eigen::Map<Eigen::Matrix<double, -1, 1>>;
      column_t b(work, K);
      column_t t(work + K, K);
      for (long k = 0; k < K; k++) work[k] = b_values[k * b_stride];
      t.noalias() = const_block_t(a_values, K, K) * b;
      const double value = b.dot(t);
      return stan::math::var(new node_of_trace_quad_form_of_values_held_once_of_numbers(value, a_values, a_adjoints,
                                                                                        b_values, b_adjoints, b_stride,
                                                                                        K, work));

}

}  // namespace chunked_functions
}  // namespace nico
