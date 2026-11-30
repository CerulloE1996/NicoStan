#pragma once
//// transpose(m), chunk by chunk: Stan's own maths of stan/math/prim/fun/transpose.hpp (m.transpose(): the result is
//// C x R, its element (r, c), at r + c C in column-major order, is m(c, r), at c + r R), run by
//// functions/rearrangement_run_by_chunks.hpp. A column's transpose is a row with the same elements in the same order,
//// and a row's a column.
#include <NicoStan/auto_chunking_in_var/functions/rearrangement_run_by_chunks.hpp>
#include <cstdlib>
#include <new>

namespace nico {
namespace chunked_functions {

struct index_of_transpose {

      operand_of_a_rearrangement o;
      long rows_of_m;
      long cols_of_m;
      //// (cut D4: r = k % cols_of_m and c = k / cols_of_m stepped with k instead of two integer divisions an element;
      ////  rearrangement_by_chunks calls this once for every k = 0..n-1 in order, rearrangement_run_by_chunks.hpp:298-302)
      mutable long r = 0;
      mutable long c = 0;
      __attribute__((always_inline)) inline const operand_of_a_rearrangement& operator()(const long k,
                                                                                          long& j) const {

            (void)k;
            j = c + r * rows_of_m;
            if (++r == cols_of_m) {
                  r = 0;
                  c++;
            }
            return o;

      }

};
//// (cut RR1: stock transpose's own copy of an element as PR1's unary Of: its value x itself, its partial 1)
struct identity_run_by_chunks {

      static inline double value(const double x) { return x; }
      static inline double partial(const double x,
                                   const double value) {

            (void)x;
            (void)value;
            return 1.0;

      }

};
template <typename R, typename X>
R transpose_by_chunks(const X& m) {

      bool read = false;
      const long rows = static_cast<long>(m.rows());
      const long cols = static_cast<long>(m.cols());
      const index_of_transpose index_of{operand_of_a_rearrangement_of(m, read), rows, cols};
      //// (cut TR1: over a read of the nuisance block or a var_value's values and adjoints (RA1's test,
      ////  rearrangement_run_by_chunks.hpp), element k = (r, c) of the cols x rows result is m's element j = c + r rows
      ////  (:24-25): the forward copies the values at j stride, and the node's transposed mode adds each adjoint into
      ////  adjoints + j stride, k up, so the places are not kept; every other operand, and vars in place (RV1), keep
      ////  rearrangement_by_chunks)
      const operand_of_a_rearrangement& o = index_of.o;
      if (!o.is_a_scalar && o.vars == nullptr && o.adjoints != nullptr && o.has_vars) {
            namespace ac = ::nico::auto_chunking;
            const long n = rows * cols;
            const long elements_of_the_copy = rows_of_a_chunk_by_the_calculator(n, 24);
            double* const values_of_the_copy = ac::numbers_of_the_evaluation(n);
            double* const adjoints_of_the_copy = ac::numbers_of_the_evaluation(n);
            const double* const values_of_the_block = o.values;
            const long stride = o.stride;
            for (long s = 0; s < n; s += elements_of_the_copy) {
                  const long e = std::min(n, s + elements_of_the_copy);
                  long r = s % cols;
                  long c = s / cols;
                  for (long k = s; k < e; k++) {
                        values_of_the_copy[k] = values_of_the_block[(c + r * rows) * stride];
                        adjoints_of_the_copy[k] = 0.0;
                        if (++r == cols) {
                              r = 0;
                              c++;
                        }
                  }
            }
            (void)(new node_of_a_rearrangement_run_by_chunks(o.adjoints, stride, adjoints_of_the_copy, n,
                                                             elements_of_the_copy, cols, rows));
            return result_held_over_the_two_stores<R>(values_of_the_copy, adjoints_of_the_copy, cols, rows);
      }
      //// (cut RR1: with NICO_ELEMENTWISE_RESULT_AS_A_RECORD set, a matrix of vars read in place (o.vars, RV1). In m's own
      ////  axes m is rows x cols and the result cols x rows, held line by line on its shorter side. Each line is PR1's
      ////  unary record of the identity over a strided read of m's node pointers, kept once, in m's order, in the store
      ////  of the evaluation (stock's own copy, 8 B an element; o.vars may be a caller's buffer, gone at the reverse);
      ////  each add reaches the node at m's own index. No values, adjoints or places of n; the default below is
      ////  unchanged)
      if constexpr (std::is_same<std::decay_t<R>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
            static const bool records = std::getenv("NICO_ELEMENTWISE_RESULT_AS_A_RECORD") != nullptr;
            //// (held by the shorter side, and only when that side is under min(49, chunk_size): the records, two a line,
            ////  and the engine's operations, one a line, are then a small number that never grows with N)
            if (records && !o.is_a_scalar && o.vars != nullptr && o.has_vars && rows > 0 && cols > 0
                && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(std::min(rows, cols))) {
                  namespace ac = ::nico::auto_chunking;
                  const long n = rows * cols;
                  static_assert(sizeof(stan::math::var_value<double>) == sizeof(double), "one node's pointer, one number");
                  stan::math::var_value<double>* const kept
                      = reinterpret_cast<stan::math::var_value<double>*>(ac::numbers_of_the_evaluation(n));
                  const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(n, 8);
                  for (long s = 0; s < n; s += elements_of_a_chunk) {
                        const long e = std::min(n, s + elements_of_a_chunk);
                        for (long k = s; k < e; k++) {
                              ::new (static_cast<void*>(&kept[k])) stan::math::var_value<double>(o.vars[k * o.stride].vi_);
                        }
                  }
                  const long numbers_of_a_record = static_cast<long>((sizeof(operand_run_by_chunks) + sizeof(double) - 1)
                                                                     / sizeof(double));
                  //// (rows <= cols: the result's rows columns, column j m's row j, element i at kept + j + i rows;
                  ////  rows > cols: its cols rows, row i m's column i, element j at kept + i rows + j, contiguous)
                  const bool in_columns = rows <= cols;
                  const long lines = in_columns ? rows : cols;
                  const long length = in_columns ? cols : rows;
                  const long step_of_a_line = in_columns ? 1 : rows;
                  const long stride_in_a_line = in_columns ? rows : 1;
                  R result;
                  auto& result_st = reinterpret_cast<Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(result);
                  if (in_columns) {
                        result_st.nico_wait(cols, rows);
                  } else {
                        result_st.nico_wait_in_rows(cols, rows);
                  }
                  for (long l = 0; l < lines; l++) {
                        operand_run_by_chunks* const records
                            = reinterpret_cast<operand_run_by_chunks*>(ac::numbers_of_the_evaluation(2 * numbers_of_a_record));
                        operand_run_by_chunks read;
                        read.is_a_column = true;
                        read.has_vars = true;
                        read.vars = kept + l * step_of_a_line;
                        read.stride = stride_in_a_line;
                        read.rows_of_the_operand = length;
                        ::new (static_cast<void*>(records)) operand_run_by_chunks(read);
                        operand_run_by_chunks line;
                        line.is_a_column = true;
                        line.has_vars = true;
                        line.of_operand = records;
                        line.value_of = &identity_run_by_chunks::value;
                        line.partial_of = &identity_run_by_chunks::partial;
                        line.rows_of_the_operand = length;
                        ::new (static_cast<void*>(records + 1)) operand_run_by_chunks(line);
                        const std::uintptr_t h = hold_an_elementwise_of_an_operand(records + 1, length);
                        ac::a_vector_holds_the_operation(h);
                        if (in_columns) {
                              result_st.nico_hold_the_column(l, h);
                        } else {
                              result_st.nico_hold_the_row(l, h);
                        }
                  }
                  return result;
            }
      }
      return rearrangement_by_chunks<R>(cols, rows, index_of.o.has_vars, index_of);

}

}  // namespace chunked_functions
}  // namespace nico
