#pragma once
//// unit_vector_constrain of K free values y into a unit vector x = y / |y| of K rows, chunk by chunk (the one design,
//// his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of
//// stan/math/rev/constraint/unit_vector_constrain.hpp. The forward is two passes over the chunks: the sum of squares
//// (Eigen's squaredNorm on each chunk's values; r = its square root, stock's arena_y_val.norm()), then x = y / r on
//// each row. Its reverse is stock's y.adj() += x.adj() / r - y ((y . x.adj()) / r^3), as two passes over the chunks:
//// the dot product, then each row. The lp form's term, stock's lp -= 0.5 dot_self(y), is this node's value when
//// Jacobian; its partial reaches y as dot_self's reverse does, (2 (-0.5 lp.adj)) y, added before the constrain term
//// in each row (stock's dot_self node is made later, so its reverse runs first). x's values and x's adjoints sit in
//// the store of the evaluation made once (numbers_of_the_evaluation); x is returned as a vector the engine holds over
//// those two stores, so a function run by chunks reads x's values and adds into x's adjoints row by row with no var
//// per row. One node, made before x is returned (so its reverse runs after every reader of x).
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/unit_vector_constrain_declared.hpp>
#include <stan/math/prim/err/check_positive_finite.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <bool Jacobian>
class node_of_a_unit_vector_constrain_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks y_;
      const double* x_adjoints_;
      const double r_;
      const long K_;
      const long rows_of_a_chunk_;

      node_of_a_unit_vector_constrain_run_by_chunks(const double value,
                                                    const operand_run_by_chunks& y,
                                                    const double* x_adjoints,
                                                    const double r,
                                                    const long K,
                                                    const long rows_of_a_chunk)
          : stan::math::vari(value),
            y_(y),
            x_adjoints_(x_adjoints),
            r_(r),
            K_(K),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      //// (stock's reverse, chunk by chunk: first (y_val * x.adj()).sum(), then each row; this node's adjoint is lp's)
      void chain() final {

            const double lp_adj = this->adj_;
            //// (cut CO1, PR1's and QF1's pattern: y's values and the place of its adds taken once, in value()'s and
            ////  add_to_the_adjoint's own order (a function of an operand: none; a replay: replay_values, replay_adjoints;
            ////  a block read at stride 1: block_values, block_gradient zeroed where first written once, with its flag; a
            ////  column of numbers: numbers); nullptr keeps value() and add_to_the_adjoint, their tests, an element)
            const double* y_values = nullptr;
            double* y_adds = nullptr;
            //// (cut UV1: true when the block read's rows are zeroed where first written by the chunks of the second
            ////  loop below, one engine call a chunk; set in the block branch alone, so the replay keeps its adds)
            bool the_chunks_decide = false;
            if (y_.is_a_column && y_.of_operand == nullptr) {
                  if (y_.replayed_operation >= 0) {
                        y_values = y_.replay_values;
                        if (y_.has_vars) y_adds = y_.replay_adjoints;
                  } else if (y_.reads_the_block && y_.stride == 1) {
                        y_values = y_.block_values;
                        if (y_.has_vars) {
                              //// (cut UV1: in place of the zeroing of the whole read here when its flag was not yet set,
                              ////  each chunk's call in the second loop zeroes its rows where first written, or records
                              ////  them for this node to assign)
                              the_chunks_decide = y_.gradient_zeroed_where_first_written == false;
                              y_adds = y_.block_gradient;
                        }
                  } else if (!y_.reads_the_block && y_.vars == nullptr && !y_.has_vars) {
                        y_values = y_.numbers;
                  }
            }
            double dot = 0.0;
            if (y_values != nullptr) {
                  for (long s = 0L; s < K_; s += rows_of_a_chunk_) {
                        const long c = std::min(K_ - s, rows_of_a_chunk_);
                        Eigen::Map<const Eigen::Array<double, -1, 1>> y_arr(y_values + s, c);
                        Eigen::Map<const Eigen::Array<double, -1, 1>> a_arr(x_adjoints_ + s, c);
                        dot += (y_arr * a_arr).sum();
                  }
            } else {
                  for (long s = 0L; s < K_; s += rows_of_a_chunk_) {
                        const long e = std::min(K_, s + rows_of_a_chunk_);
                        for (long i = s; i < e; i += 1L) {
                              dot += y_.value(i) * x_adjoints_[i];
                        }
                  }
            }
            const double inv_r = 1.0 / r_;
            const double dot_over_r_cubed = dot / (r_ * r_ * r_);
            const double dot_self_adj = -0.5 * lp_adj;
            const double y_coeff = (Jacobian ? (2.0 * dot_self_adj) : 0.0) - dot_over_r_cubed;
            auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
            for (long s = 0; s < K_; s += rows_of_a_chunk_) {
                  const long e = std::min(K_, s + rows_of_a_chunk_);
                  //// (cut UV1: rows first written are assigned by the first write of each row, then added into as before;
                  ////  0 + A is A, so (0 + A) + B is the same double)
                  const long c = e - s;
                  const bool assigned = the_chunks_decide
                                        && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, y_adds + s, c);
                  if (y_values != nullptr && y_adds != nullptr) {
                        Eigen::Map<const Eigen::Array<double, -1, 1>> y_arr(y_values + s, c);
                        Eigen::Map<const Eigen::Array<double, -1, 1>> a_arr(x_adjoints_ + s, c);
                        Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(y_adds + s, c);
                        if (assigned) {
                              g_arr = a_arr * inv_r + y_arr * y_coeff;
                        } else {
                              g_arr += a_arr * inv_r + y_arr * y_coeff;
                        }
                  } else if (y_adds != nullptr) {
                        if (assigned) {
                              for (long i = s; i < e; i += 1L) {
                                    y_adds[i] = x_adjoints_[i] * inv_r + y_.value(i) * y_coeff;
                              }
                        } else {
                              for (long i = s; i < e; i += 1L) {
                                    y_adds[i] += x_adjoints_[i] * inv_r + y_.value(i) * y_coeff;
                              }
                        }
                  } else {
                        for (long i = s; i < e; i += 1L) {
                              const double y_i = y_values != nullptr ? y_values[i] : y_.value(i);
                              y_.add_to_the_adjoint(i, x_adjoints_[i] * inv_r + y_i * y_coeff);
                        }
                  }
            }
            //// (cut UV1: every chunk's rows now zeroed where first written or assigned, so the flag is set once here)
            if (the_chunks_decide) y_.gradient_zeroed_where_first_written = true;

      }

};

//// (the node made, and added into lp when Jacobian, outside the loops of the forward: GCC -O3 otherwise hoists the
////  stack's thread_local address over those loops as "lea x@gottpoff(%rip)", which ld cannot relax in an executable,
////  "TLS transition from R_X86_64_GOTTPOFF to R_X86_64_TPOFF32 ... bad value")
template <bool Jacobian>
__attribute__((noinline)) void make_the_node_of_a_unit_vector_constrain(const double jacobian,
                                                                         const operand_run_by_chunks& y_o,
                                                                         const double* x_adjoints,
                                                                         const double r,
                                                                         const long K,
                                                                         const long rows_of_a_chunk,
                                                                         stan::math::var* lp) {

      stan::math::var term(new node_of_a_unit_vector_constrain_run_by_chunks<Jacobian>(
          jacobian, y_o, x_adjoints, r, K, rows_of_a_chunk));
      if constexpr (Jacobian) {
            *lp += term;
      }

}

template <typename T>
bool unit_vector_runs_by_chunks(const T& y) {

      const long K = static_cast<long>(y.size());
      return K > 0 && runs_by_chunks(K) && ::nico::auto_chunking::rows_are_cut(K) && rows_are_read_by_chunks(y);

}

template <bool Jacobian, typename T>
stan::plain_type_t<T> unit_vector_constrain_by_chunks(const T& y,
                                                      stan::math::var* lp) {

      namespace ac = ::nico::auto_chunking;
      const long K = static_cast<long>(y.size());
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(K, bytes_of_a_row_of<T>() + 16);
      operand_run_by_chunks y_o = operand_of(y, K, 1);
      double* const x_values = ac::numbers_of_the_evaluation(K);
      double* const x_adjoints = ac::numbers_of_the_evaluation(K);
      //// (the first pass, chunk by chunk: the sum of squares, Eigen's squaredNorm on the chunk's values)
      double sum_of_squares = 0.0;
      for (long s = 0; s < K; s += rows_of_a_chunk) {
            const long c = std::min(K - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, c);
            const auto v = values_of_the_chunk(y_o, y, s, c);
            sum_of_squares += v.matrix().squaredNorm();
      }
      //// (stock's own check of the norm, check_positive_finite("unit_vector_constrain", "norm", SN), as prim's body
      ////  and the deserializer's read run it; it runs only when the norm failed, and throws)
      if (!(sum_of_squares > 0.0) || !std::isfinite(sum_of_squares)) {
            stan::math::check_positive_finite("unit_vector_constrain", "norm", sum_of_squares);
      }
      const double r = std::sqrt(sum_of_squares);
      //// (the second pass, chunk by chunk: stock's res = arena_y_val / r, row by row)
      const double inv_r = 1.0 / r;
      for (long s = 0L; s < K; s += rows_of_a_chunk) {
            const long e = std::min(K, s + rows_of_a_chunk);
            const long c = e - s;
            fill_the_rows_of(y_o, y, s, c);
            if constexpr (stan::is_stan_scalar<std::decay_t<T>>::value == false) {
                  const auto y_arr = values_of_the_chunk(y_o, y, s, c);
                  Eigen::Map<Eigen::Array<double, -1, 1>>(x_values + s, c) = y_arr * inv_r;
                  Eigen::Map<Eigen::Array<double, -1, 1>>(x_adjoints + s, c).setZero();
            } else {
                  for (long i = s; i < e; i += 1L) {
                        x_values[i] = y_o.value(i) * inv_r;
                        x_adjoints[i] = 0.0;
                  }
            }
      }
      const double jacobian = Jacobian ? -0.5 * sum_of_squares : 0.0;
      make_the_node_of_a_unit_vector_constrain<Jacobian>(jacobian, y_o, x_adjoints, r, K, rows_of_a_chunk, lp);
      //// (x holds no rows of its own: a handle onto the engine's operation over x_values and x_adjoints)
      stan::plain_type_t<T> x;
      ac::storage_of(x).nico_hold(ac::hold_an_arena_column_with_adjoints(x_values, x_adjoints, K, 1), K);
      return x;

}

}  // namespace chunked_functions
}  // namespace nico
