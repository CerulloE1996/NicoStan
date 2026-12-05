#pragma once
//// cholesky_factor_constrain of (N (N + 1)) / 2 + (M - N) N free values y into an M x N Cholesky factor x (M >= N),
//// chunk by chunk (the one design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of
//// stan/math/prim/constraint/cholesky_factor_constrain.hpp (its body for a column of vars), in its order: row m < N
//// takes its m free values below the diagonal as they are and exp of the next on the diagonal, zeros above; each row
//// m >= N takes N free values; the Jacobian term is the sum of the free values on the diagonal. Its reverse is that of
//// stan/math/rev/constraint/cholesky_factor_constrain.hpp: x's adjoint as it is, times x's value on the diagonal
//// (exp's partial), plus lp's adjoint on the diagonal. Run chunk by chunk over the free values in Stan's order (row
//// by row), the row and the column carried from chunk to chunk. x's values and adjoints sit in the store of the
//// evaluation made once (numbers_of_the_evaluation); x is the caller's matrix, filled in by reference with handles
//// onto those two stores (hold_a_matrix_over_two_stores_of_the_evaluation, functions/stochastic_column_constrain.hpp,
//// agent 14's, used as it is). One node, made before x is filled in (so its reverse runs after every reader of x).
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stochastic_column_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/cholesky_factor_constrain_declared.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <bool Jacobian>
class node_of_a_cholesky_factor_constrain_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks y_;
      const double* x_values_;
      const double* x_adjoints_;
      const long M_;
      const long N_;
      const long free_values_;
      const long rows_of_a_chunk_;

      node_of_a_cholesky_factor_constrain_run_by_chunks(const double value,
                                                        const operand_run_by_chunks& y,
                                                        const double* x_values,
                                                        const double* x_adjoints,
                                                        const long M,
                                                        const long N,
                                                        const long free_values,
                                                        const long rows_of_a_chunk)
          : stan::math::vari(value),
            y_(y),
            x_values_(x_values),
            x_adjoints_(x_adjoints),
            M_(M),
            N_(N),
            free_values_(free_values),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      //// (Stan's reverse, the last free value first, chunk by chunk from the last chunk; the row m and column j of each
      ////  free value carried back from chunk to chunk; this node's adjoint is lp's)
      void chain() final {

            const double lp_adj = this->adj_;
            //// (cut BC6, UV1's form: a stride-1 block read of vars takes its adds' place once, and in place of the zeroing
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
            long m = M_ - 1;
            long j = N_ - 1;
            const long last_start = ((free_values_ - 1) / rows_of_a_chunk_) * rows_of_a_chunk_;
            for (long s = last_start; s >= 0L; s -= rows_of_a_chunk_) {
                  const long e = std::min(free_values_, s + rows_of_a_chunk_);
                  const bool assigned = the_chunks_decide
                                        && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, y_adds + s, e - s);
                  if (y_adds != nullptr) {
                        if (assigned) {
                              for (long p = e - 1L; p >= s; p -= 1L) {
                                    const long at = j * M_ + m;
                                    if (m < N_ && j == m) {
                                          double y_adj = x_adjoints_[at] * x_values_[at];
                                          if constexpr (Jacobian) {
                                                y_adj += lp_adj;
                                          }
                                          y_adds[p] = y_adj;
                                    } else {
                                          y_adds[p] = x_adjoints_[at];
                                    }
                                    if (j > 0L) {
                                          j -= 1L;
                                    } else {
                                          m -= 1L;
                                          j = std::min(m, N_ - 1L);
                                    }
                              }
                        } else {
                              for (long p = e - 1L; p >= s; p -= 1L) {
                                    const long at = j * M_ + m;
                                    if (m < N_ && j == m) {
                                          double y_adj = x_adjoints_[at] * x_values_[at];
                                          if constexpr (Jacobian) {
                                                y_adj += lp_adj;
                                          }
                                          y_adds[p] += y_adj;
                                    } else {
                                          y_adds[p] += x_adjoints_[at];
                                    }
                                    if (j > 0L) {
                                          j -= 1L;
                                    } else {
                                          m -= 1L;
                                          j = std::min(m, N_ - 1L);
                                    }
                              }
                        }
                  } else {
                        for (long p = e - 1L; p >= s; p -= 1L) {
                              const long at = j * M_ + m;
                              if (m < N_ && j == m) {
                                    double y_adj = x_adjoints_[at] * x_values_[at];
                                    if constexpr (Jacobian) {
                                          y_adj += lp_adj;
                                    }
                                    y_.add_to_the_adjoint(p, y_adj);
                              } else {
                                    y_.add_to_the_adjoint(p, x_adjoints_[at]);
                              }
                              if (j > 0L) {
                                    j -= 1L;
                              } else {
                                    m -= 1L;
                                    j = std::min(m, N_ - 1L);
                              }
                        }
                  }
            }
            //// (cut BC6: every chunk's rows now zeroed where first written or assigned, so the flag is set once here)
            if (the_chunks_decide) y_.gradient_zeroed_where_first_written = true;

      }

};

//// (the node made, and added into lp when Jacobian, outside the loops of the forward: GCC -O3 otherwise hoists the
////  stack's thread_local address over those loops, which ld cannot relax in an executable, as
////  make_the_node_of_a_unit_vector_constrain in functions/unit_vector_constrain.hpp)
template <bool Jacobian>
__attribute__((noinline)) void make_the_node_of_a_cholesky_factor_constrain(const double jacobian,
                                                                             const operand_run_by_chunks& y_o,
                                                                             const double* x_values,
                                                                             const double* x_adjoints,
                                                                             const long M,
                                                                             const long N,
                                                                             const long free_values,
                                                                             const long rows_of_a_chunk,
                                                                             stan::math::var* lp) {

      stan::math::var term(new node_of_a_cholesky_factor_constrain_run_by_chunks<Jacobian>(
          jacobian, y_o, x_values, x_adjoints, M, N, free_values, rows_of_a_chunk));
      if constexpr (Jacobian) {
            *lp += term;
      }

}

template <typename T>
bool cholesky_factor_runs_by_chunks(const T& y,
                                    const long M,
                                    const long N) {

      const long elements_of_x = M * N;
      return M >= N && N >= 1 && static_cast<long>(y.size()) == (N * (N + 1)) / 2 + (M - N) * N
             && runs_by_chunks(elements_of_x) && ::nico::auto_chunking::rows_are_cut(elements_of_x)
             && rows_are_read_by_chunks(y);

}

template <bool Jacobian, typename T, typename X>
void cholesky_factor_constrain_by_chunks(const T& y,
                                         const long M,
                                         const long N,
                                         stan::math::var* lp,
                                         X& x) {

      namespace ac = ::nico::auto_chunking;
      const long free_values = static_cast<long>(y.size());
      const long elements_of_x = M * N;
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(free_values, bytes_of_a_row_of<T>() + 16);
      const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(elements_of_x, 16);
      operand_run_by_chunks y_o = operand_of(y, free_values, 1);
      double* const x_values = ac::numbers_of_the_evaluation(elements_of_x);
      double* const x_adjoints = ac::numbers_of_the_evaluation(elements_of_x);
      //// (x's zeros above the diagonal, and every adjoint zero, chunk by chunk over x's M N elements)
      for (long s = 0L; s < elements_of_x; s += elements_of_a_chunk) {
            const long c = std::min(elements_of_x - s, elements_of_a_chunk);
            Eigen::Map<Eigen::Array<double, -1, 1>>(x_values + s, c).setZero();
            Eigen::Map<Eigen::Array<double, -1, 1>>(x_adjoints + s, c).setZero();
      }
      double jacobian = 0.0;
      long m = 0L;
      long j = 0L;
      for (long s = 0L; s < free_values; s += rows_of_a_chunk) {
            const long e = std::min(free_values, s + rows_of_a_chunk);
            const long c = e - s;
            fill_the_rows_of(y_o, y, s, c);
            if constexpr (stan::is_stan_scalar<std::decay_t<T>>::value == false) {
                  const auto y_of_the_chunk = values_of_the_chunk(y_o, y, s, c);
                  for (long p = s; p < e; p += 1L) {
                        const double v = y_of_the_chunk[p - s];
                        const long at = j * M + m;
                        if (m < N && j == m) {
                              x_values[at] = std::exp(v);
                              if constexpr (Jacobian) {
                                    jacobian += v;
                              }
                        } else {
                              x_values[at] = v;
                        }
                        if (j < std::min(m, N - 1L)) {
                              j += 1L;
                        } else {
                              m += 1L;
                              j = 0L;
                        }
                  }
            } else {
                  for (long p = s; p < e; p += 1L) {
                        const double v = y_o.value(p);
                        const long at = j * M + m;
                        if (m < N && j == m) {
                              x_values[at] = std::exp(v);
                              if constexpr (Jacobian) {
                                    jacobian += v;
                              }
                        } else {
                              x_values[at] = v;
                        }
                        if (j < std::min(m, N - 1L)) {
                              j += 1L;
                        } else {
                              m += 1L;
                              j = 0L;
                        }
                  }
            }
      }
      make_the_node_of_a_cholesky_factor_constrain<Jacobian>(jacobian, y_o, x_values, x_adjoints, M, N, free_values,
                                                             rows_of_a_chunk, lp);
      //// (x holds no element of its own: handles onto the engine's operations over x_values and x_adjoints)
      hold_a_matrix_over_two_stores_of_the_evaluation(x, x_values, x_adjoints, M, N);

}

template <bool Jacobian, typename T>
auto cholesky_factor_constrain_returned_by_chunks(const T& y,
                                                  const long M,
                                                  const long N,
                                                  stan::math::var* lp) {

      ::nico::auto_chunking::var_matrix x;
      cholesky_factor_constrain_by_chunks<Jacobian>(y, M, N, lp, x);
      return x;

}

}  // namespace chunked_functions
}  // namespace nico
