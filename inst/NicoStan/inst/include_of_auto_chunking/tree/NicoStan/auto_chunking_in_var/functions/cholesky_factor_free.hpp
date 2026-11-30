#pragma once
//// cholesky_factor_free of an M x N Cholesky factor y (M >= N) into its (N (N + 1)) / 2 + (M - N) N free values x,
//// chunk by chunk (the one design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of
//// stan/math/prim/constraint/cholesky_factor_free.hpp (lines 25-49), as Stan's autodiff runs it on a matrix of vars:
//// check_cholesky_factor(y); row m < N gives its m elements below the diagonal as they are and log(y(m, m)), row
//// m >= N its N elements as they are, in that order (x(pos) for row m, column j: pos = (m (m + 1)) / 2 + j for m < N,
//// (N (N + 1)) / 2 + (m - N) N + j for m >= N). Its reverse: y(m, j).adj += x(pos).adj, times 1 / y(m, m) on the
//// diagonal (stan/math/rev/fun/log.hpp). Run chunk by chunk over y's M N elements in column-major order (the matrix
//// operand's own order, matrix_operand_of / fill_the_elements_of), each element written to its place in x; Stan's
//// checks taken on each chunk (above the diagonal zero, the diagonal positive, a nan failing both); only when one
//// fails, Stan's own check_cholesky_factor on the whole y throws Stan's own message. x's values and adjoints sit in
//// the store of the evaluation made once (numbers_of_the_evaluation); x is a handle onto those two stores
//// (hold_an_arena_column_with_adjoints, as functions/elementwise_constrain_run_by_chunks.hpp returns its x). One node,
//// made before x is returned (so its reverse runs after every reader of x); its value 0, its reverse chunk by chunk.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/cholesky_factor_free_declared.hpp>
#include <stan/math/prim/err/check_cholesky_factor.hpp>
#include <stan/math/prim/err/check_less_or_equal.hpp>
#include <stan/math/prim/err/check_positive.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

//// (the place in x of y's element (m, j), j <= m and j < N; Stan's pos, cholesky_factor_free.hpp 36-47)
inline long place_in_x_of_a_cholesky_factor_element(const long m,
                                                    const long j,
                                                    const long N) {

      return m < N ? (m * (m + 1)) / 2 + j : (N * (N + 1)) / 2 + (m - N) * N + j;

}

class node_of_a_cholesky_factor_free_run_by_chunks final : public stan::math::vari {

public:
      matrix_operand_run_by_chunks y_;
      const double* x_adjoints_;
      const long M_;
      const long N_;
      const long elements_of_a_chunk_;

      node_of_a_cholesky_factor_free_run_by_chunks(const matrix_operand_run_by_chunks& y,
                                                   const double* x_adjoints,
                                                   const long M,
                                                   const long N,
                                                   const long elements_of_a_chunk)
          : stan::math::vari(0.0),
            y_(y),
            x_adjoints_(x_adjoints),
            M_(M),
            N_(N),
            elements_of_a_chunk_(elements_of_a_chunk) {}

      //// (Stan's reverse, chunk by chunk over y's M N elements from the last chunk: the copy's adjoint as it is, the
      ////  log's adjoint over y(m, m))
      void chain() final {

            const long elements = M_ * N_;
            const long last_start = ((elements - 1) / elements_of_a_chunk_) * elements_of_a_chunk_;
            //// (cut DIV5: m = q % M_ and j = q / M_ stepped down with q from the last element, instead of two integer
            ////  divisions an element; stepped before the continue)
            long m_next = M_ - 1;
            long j_next = N_ - 1;
            for (long s = last_start; s >= 0; s -= elements_of_a_chunk_) {
                  const long e = std::min(elements, s + elements_of_a_chunk_);
                  for (long q = e - 1; q >= s; q--) {
                        const long m = m_next;
                        const long j = j_next;
                        if (--m_next < 0) {
                              m_next = M_ - 1;
                              j_next--;
                        }
                        if (j > m) continue;
                        const double x_adj = x_adjoints_[place_in_x_of_a_cholesky_factor_element(m, j, N_)];
                        y_.add_to_the_adjoint(q, j == m ? x_adj / y_.value(q) : x_adj);
                  }
            }

      }

};

//// (the node made outside the loops of the forward: GCC -O3 otherwise hoists the stack's thread_local address over
////  those loops, which ld cannot relax in an executable, as make_the_node_of_a_unit_vector_constrain in
////  functions/unit_vector_constrain.hpp)
__attribute__((noinline)) inline void make_the_node_of_a_cholesky_factor_free(const matrix_operand_run_by_chunks& y_o,
                                                                              const double* x_adjoints,
                                                                              const long M,
                                                                              const long N,
                                                                              const long elements_of_a_chunk) {

      new node_of_a_cholesky_factor_free_run_by_chunks(y_o, x_adjoints, M, N, elements_of_a_chunk);

}

template <typename T>
bool cholesky_factor_free_runs_by_chunks(const T& y) {

      const long elements = static_cast<long>(y.size());
      if constexpr (is_a_matrix_operand_read_by_chunks<T>::value) {
            return runs_by_chunks(elements) && ::nico::auto_chunking::rows_are_cut(elements);
      } else {
            return false;
      }

}

template <typename T>
auto cholesky_factor_free_by_chunks(const T& y) {

      namespace ac = ::nico::auto_chunking;
      static constexpr const char* function = "cholesky_factor_free";
      const long M = static_cast<long>(y.rows());
      const long N = static_cast<long>(y.cols());
      //// (Stan's check_cholesky_factor, its two size checks first, as stock: N <= M, N > 0)
      stan::math::check_less_or_equal(function, "columns and rows of Cholesky factor", y.cols(), y.rows());
      stan::math::check_positive(function, "columns of Cholesky factor", y.cols());
      const long elements = M * N;
      const long free_values = (N * (N + 1)) / 2 + (M - N) * N;
      const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(elements, bytes_of_a_row_of<T>() + 16);
      matrix_operand_run_by_chunks y_o = matrix_operand_of(y);
      double* const x_values = ac::numbers_of_the_evaluation(free_values);
      double* const x_adjoints = ac::numbers_of_the_evaluation(free_values);
      bool every_element_checks = true;
      //// (cut DIV5: m = q % M and j = q / M stepped with q instead of two integer divisions an element; stepped
      ////  before the continue)
      long m_next = 0;
      long j_next = 0;
      for (long s = 0; s < elements; s += elements_of_a_chunk) {
            const long e = std::min(elements, s + elements_of_a_chunk);
            fill_the_elements_of(y_o, y, s, e - s);
            for (long q = s; q < e; q++) {
                  const long m = m_next;
                  const long j = j_next;
                  if (++m_next == M) {
                        m_next = 0;
                        j_next++;
                  }
                  const double v = y_o.value(q);
                  if (j > m) {
                        //// (Stan's check_lower_triangular: every element above the diagonal 0)
                        if (!(v == 0.0)) every_element_checks = false;
                        continue;
                  }
                  const long pos = place_in_x_of_a_cholesky_factor_element(m, j, N);
                  if (j == m) {
                        //// (Stan's check_positive of the diagonal, then x(pos) = log(y(m, m)))
                        if (!(v > 0.0)) every_element_checks = false;
                        x_values[pos] = std::log(v);
                  } else {
                        x_values[pos] = v;
                  }
                  x_adjoints[pos] = 0.0;
            }
      }
      if (!every_element_checks) {
            //// (an element fails: Stan's own check on the whole y throws Stan's message)
            stan::math::check_cholesky_factor(function, "y", y);
      }
      make_the_node_of_a_cholesky_factor_free(y_o, x_adjoints, M, N, elements_of_a_chunk);
      //// (x holds no rows of its own: a handle onto the engine's operation over x_values and x_adjoints)
      ac::var_vector x;
      ac::storage_of(x).nico_hold(ac::hold_an_arena_column_with_adjoints(x_values, x_adjoints, free_values, 1),
                                  free_values);
      return x;

}

}  // namespace chunked_functions
}  // namespace nico
