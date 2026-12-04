#pragma once
//// sum of a column of vars (or a std::vector of vars), chunk by chunk (the one design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/rev/fun/sum.hpp (the value arena_m.val().sum(),
//// its reverse arena_m.adj() += vi.adj(), so the partial of every row is 1), here one node. The forward runs chunk by
//// chunk over the rows (the calculator's chunk length, chunk_size_of), adding each chunk's sum of values to the value
//// and writing each row's partial 1 in the store of the evaluation made once; the one node's reverse adds the
//// adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made. (No chunked sum
//// existed before: the installed tree of 24 Nov has only the old route of a fixed width of 32.)
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD17: streaming vari node for sum(v_held) over a pure-numbers held column DAG, Task 20b: 3 scalar fields on
////  Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_sum final : public stan::math::vari {

public:
      const long v_place_;
      const long R_;
      const long rows_of_a_chunk_;

      node_of_streamed_sum(const double value,
                           const long v_place,
                           const long R,
                           const long rows_of_a_chunk)
          : stan::math::vari(value),
            v_place_(v_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            stream_pure_numbers_held_reverse(v_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long, const long m, const double* const, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         adjs[k] = seed;
                                                   }
                                             });

      }

};

template <typename T_v>
stan::math::var sum_by_chunks(const T_v& v) {

      //// (if v holds the engine's deferred scalar-repeat op (of_rep_vector / of_rep_row_vector / of_rep_array), let
      ////  the engine's own fused chunked sum take it so zero N-sized replay buffers are carved)
      long rep_op_idx = -1;
      {
            namespace ac = ::nico::auto_chunking;
            if constexpr (std::is_same<std::decay_t<T_v>, Eigen::Matrix<stan::math::var, -1, 1>>::value) {
                  const auto& st = ac::storage_of(const_cast<std::decay_t<T_v>&>(v));
                  if (st.nico_holds_an_operation()) rep_op_idx = static_cast<long>(st.nico_operation()) - 1;
            } else if constexpr (std::is_same<std::decay_t<T_v>, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
                  const auto& st = reinterpret_cast<const Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>&>(v);
                  if (st.nico_holds_an_operation()) rep_op_idx = static_cast<long>(st.nico_operation()) - 1;
            } else if constexpr (std::is_same<std::decay_t<T_v>, std::vector<stan::math::var>>::value) {
                  if (ac::is_a_held_op_array(v)) rep_op_idx = static_cast<long>(ac::operation_of_a_held_array(v)) - 1;
            }
            if (rep_op_idx >= 0) {
                  const int op_name = ac::state_of_this_thread().pool[rep_op_idx].name;
                  if ((op_name == static_cast<int>(::nico::chunked_var::call::of_rep_vector)
                       || op_name == static_cast<int>(::nico::chunked_var::call::of_rep_row_vector)
                       || op_name == static_cast<int>(::nico::chunked_var::call::of_rep_array))
                      && ::nico::chunked_var::every_call_is_taken<stan::math::var, ::nico::chunked_var::call::of_sum>(v)) {
                        return ::nico::chunked_var::every_call_taken<stan::math::var, ::nico::chunked_var::call::of_sum, false>([](const auto& nico_a) { return stan::math::sum(nico_a); }, v);
                  }
            }
      }
      const long R = static_cast<long>(v.size());
      //// (cut SD17: Task 20b O(chunk_size) streaming path for sum(v_held) over a pure-numbers held column DAG)
      if constexpr (!stan::is_constant_all<T_v>::value && !stan::is_stan_scalar<std::decay_t<T_v>>::value) {
            long held_place = -1;
            if (R > 0 && can_stream_pure_numbers_held_operand(v, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  double value = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long, const long m, const double* const vals) {
                                                             value += Eigen::Map<const Eigen::Array<double, -1, 1>>(vals, m).sum();
                                                       })) {
                        return stan::math::var(new node_of_streamed_sum(value, held_place, R, stream_chunk));
                  }
            }
            //// (cut SU_HELD1 + SU_HELD1b: any other non-leaf held engine operation that SD17 could not stream as pure
            ////  numbers delegates to the engine's chunked closing instead of operand_of(v, R, 1) which allocates 6*N
            ////  replay buffers in numbers_of_the_evaluation; a read of the nuisance block counts as a leaf only when its
            ////  values lie inside the real block itself, as EF_HELD1b / EFP_HELD1)
            if (rep_op_idx >= 0) {
                  namespace ac = ::nico::auto_chunking;
                  const ac::operation& op = ac::state_of_this_thread().pool[rep_op_idx];
                  const auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
                  const bool reads_the_real_block
                      = op.reads_the_nuisance_block && op.nuisance_values != nullptr && op.nuisance_gradient != nullptr
                        && block != nullptr && block->values != nullptr && block->size > 0
                        && op.nuisance_values >= block->values && op.nuisance_values < block->values + block->size;
                  if (!reads_the_real_block
                      && !is_a_read_of_the_parameters(op)
                      && op.forward != &forward_of_an_elementwise_of_an_operand
                      && ::nico::chunked_var::every_call_is_taken<stan::math::var, ::nico::chunked_var::call::of_sum>(v)) {
                        return ::nico::chunked_var::every_call_taken<stan::math::var, ::nico::chunked_var::call::of_sum, false>([](const auto& nico_a) { return stan::math::sum(nico_a); }, v);
                  }
            }
      }
      // const long rows_of_a_chunk = ::nico::auto_chunking::chunk_size_of(R);
      //// (agent 088, 25 Nov: the one calculator's own call, as every chunked file takes it: chunk_size_of(R), or R
      ////  when that is 0; restored for Autochunking #3's row rev/fun/sum and wired again in stan/math/rev/fun/sum.hpp)
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_v>());
      //// (the one operand: v, a column of vars; its stores in the store of the evaluation)
      //// (#3 26 Nov 09:3x: the partial of every row is 1, taken in the reverse as the factor alone (kind 1), as stock's
      ////  callback arena_m.adj() += vi.adj(); no partials stored, written or read)
      operand_run_by_chunks v_o = operand_of(v, R, 1);
      //// (cut SU1: a column read from the block at stride 1 takes Stan's partial 1 into the block's gradient in the
      ////  forward, chunk by chunk, its multiple the factor, so at adjoint 1 the node's reverse returns at once)
      if (v_o.can_take_its_partials_in_the_forward(1)) {
            v_o.multiple_of_the_partials_in_the_gradient = v_o.factor_of_the_partials;
      }
      double value = 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(v_o, v, s, c);
            //// (Stan's own body on the chunk: the sum of its values)
            const auto x = values_of_the_chunk(v_o, v, s, c);
            value += x.sum();
            if (v_o.multiple_of_the_partials_in_the_gradient != 0.0) {
                  v_o.add_the_partials_of_the_rows(s, c, v_o.factor_of_the_partials);
            }
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(value, &v_o, R, rows_of_a_chunk));

}

//// (agent 088, 25 Nov: sum of a var_value matrix, chunk by chunk: Stan's own body of stan/math/rev/fun/sum.hpp for
////  var_value (the value sum(x.val()), its reverse x.adj().array() += vi.adj()) on x's own values and adjoints where
////  they are, nothing copied; its node adds the adjoint to every element chunk by chunk in stock's order)
//// (repeats: the number of times the elements are summed, 1 for a matrix of its own elements; a matrix whose every
////  line is one and the same held column (rep_matrix's result) is that column repeated, so stock's sum takes each of
////  its elements once a line: the reverse adds the adjoint into each place once a line, every add made, no count)
class node_of_the_sum_of_a_var_matrix_run_by_chunks final : public stan::math::vari {

public:
      double* adjoints_;
      const long elements_;
      const long elements_of_a_chunk_;
      const long repeats_;
      //// (cut SU2, EF1's form: the adjoints may lie in the nuisance block's gradient, which the forward no longer
      ////  zeroes whole; each chunk's rows are zeroed where first written by the engine's call in the reverse, or
      ////  recorded for this node to assign)
      const bool zeroed_where_first_written_in_the_reverse_;

      node_of_the_sum_of_a_var_matrix_run_by_chunks(const double value,
                                                    double* adjoints,
                                                    const long elements,
                                                    const long elements_of_a_chunk,
                                                    const long repeats,
                                                    const bool zeroed_where_first_written_in_the_reverse)
          : stan::math::vari(value),
            adjoints_(adjoints),
            elements_(elements),
            elements_of_a_chunk_(elements_of_a_chunk),
            repeats_(repeats),
            zeroed_where_first_written_in_the_reverse_(zeroed_where_first_written_in_the_reverse) {}

      void chain() final {

            const double a = this->adj_;
            auto* const block = zeroed_where_first_written_in_the_reverse_
                                    ? stan::math::internal::nicostan_nuisance_block_of_this_chain()
                                    : nullptr;
            for (long r = 0; r < repeats_; r++) {
                  for (long s = 0; s < elements_; s += elements_of_a_chunk_) {
                        const long e = std::min(elements_, s + elements_of_a_chunk_);
                        //// (cut SU2: the first repeat's chunk assigns a when the engine says its rows are first written
                        ////  by this assignment; otherwise they were zeroed where first written, and a is added, as stock's
                        ////  x_arena.adj() += vi.adj())
                        if (r == 0 && zeroed_where_first_written_in_the_reverse_
                            && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, adjoints_ + s, e - s)) {
                              for (long i = s; i < e; i++) adjoints_[i] = a;
                        } else {
                              for (long i = s; i < e; i++) adjoints_[i] += a;
                        }
                  }
            }

      }

};
//// (the node of the sum of diag_matrix's held columns: its reverse goes over each column chunk by chunk and adds the
////  adjoint into every element's vari, as stock's x_arena.adj() += vi.adj() over the k x k elements: row j's into v(j),
////  and each zero row's, one add a row, into a local double that is added into the one zero vari's adj_ once a chunk,
////  so the k^2 - k adds of the zero are made in a register and not one after another in memory; the operations by
////  their place in the pool, never a reference into it)
class node_of_the_sum_of_the_columns_of_a_diagonal_run_by_chunks final : public stan::math::vari {

public:
      const long first_operation_;
      const long lines_;
      const long length_;
      const long rows_of_a_chunk_;

      node_of_the_sum_of_the_columns_of_a_diagonal_run_by_chunks(const double value,
                                                                 const long first_operation,
                                                                 const long lines,
                                                                 const long length,
                                                                 const long rows_of_a_chunk)
          : stan::math::vari(value),
            first_operation_(first_operation),
            lines_(lines),
            length_(length),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            const double a = this->adj_;
            for (long l = 0; l < lines_; l++) {
                  const ac::operation& op = ac::state_of_this_thread().pool[first_operation_ + l];
                  stan::math::vari* const on_the_diagonal = op.operands[0].vars[0].vi_;
                  stan::math::vari* const zero = op.operands[1].vars[0].vi_;
                  const long j = op.operands[0].leading;
                  for (long s = 0; s < length_; s += rows_of_a_chunk_) {
                        const long c = std::min(length_ - s, rows_of_a_chunk_);
                        double to_the_zero = 0.0;
                        for (long i = 0; i < c; i++) {
                              if (s + i == j) {
                                    on_the_diagonal->adj_ += a;
                              } else {
                                    to_the_zero += a;
                              }
                        }
                        zero->adj_ += to_the_zero;
                  }
            }

      }

};
template <typename T>
stan::math::var sum_of_a_var_matrix_by_chunks(const T& x) {

      const long R = static_cast<long>(x.size());
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, 16);
      const double* const values = x.vi_->val_.data();
      double value = 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            //// (Stan's own body on the chunk: the sum of its values)
            value += Eigen::Map<const Eigen::Array<double, -1, 1>>(values + s, c).sum();
      }
      return stan::math::var(
          new node_of_the_sum_of_a_var_matrix_run_by_chunks(value, x.vi_->adj_.data(), R, rows_of_a_chunk, 1L, false));

}
//// (a matrix of vars the engine holds in columns or rows, not GP-tagged (the engine's own test, aov_is_held_var_eigen,
////  operations_piece_11.hpp:29-44), e.g. a gp covariance's result held over two stores. Read once through
////  matrix_operand_of, i.e. read_a_matrix_held_in_columns_or_rows, never made whole: Stan's own sum of its values chunk
////  by chunk, and the var_value's node above over its adjoints store (stock's reverse, every element's adjoint += the
////  result's). True with the sum in result; false, with nothing made, for any other matrix; a held matrix the reader
////  cannot read stops by name)
template <typename T>
inline bool sum_of_a_held_matrix_by_chunks(const T& x,
                                           stan::math::var& result) {

      if (!::nico::chunked_var::aov_is_held_var_eigen(x)) return false;
      const long R = static_cast<long>(x.size());
      //// (a held matrix that is ONE block of vars, every line a read of the parameters (diag_matrix's result, ...):
      ////  read where it is, as stock's sum of a matrix of vars (rev/fun/sum.hpp: the value sum(x_arena.val()), the
      ////  reverse x_arena.adj() += vi.adj()), through sum_by_chunks over the block, its node adding the adjoint into
      ////  every var; no store of R values and R adjoints and no node that gives them back, as loop 2 of
      ////  read_a_matrix_held_in_columns_or_rows makes)
      if constexpr (std::is_same<std::decay_t<T>, ::nico::auto_chunking::var_matrix>::value) {
            const stan::math::var* const first = a_held_matrix_as_one_block_of_vars(x);
            if (first != nullptr) {
                  result = sum_by_chunks(Eigen::Map<const Eigen::Matrix<stan::math::var, -1, 1>>(first, R));
                  return true;
            }
      }
      //// (a held matrix whose every line is ONE AND THE SAME held column, an arena column with adjoints at stride 1
      ////  (rep_matrix's result: N handles onto v's one operation): stock's sum takes each of the column's L elements
      ////  once a line, N x L adds, and its reverse gives each of the N x L varis the adjoint, N x L adds. Here the
      ////  column's chunked sum is taken once a line (every add made, no count) and the one node adds the adjoint into
      ////  the column's L gradient places once a line, chunk by chunk; no store of N x L values and adjoints and no node
      ////  that gives them back, as loop 2 of read_a_matrix_held_in_columns_or_rows makes)
      if constexpr (std::is_same<std::decay_t<T>, ::nico::auto_chunking::var_matrix>::value) {
            namespace ac = ::nico::auto_chunking;
            const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(x);
            const bool in_columns = st.nico_in_columns();
            const bool in_rows = st.nico_in_rows();
            if ((in_columns || in_rows) && !ac::is_gp_tagged_storage(st)) {
                  const long lines = in_columns ? static_cast<long>(x.cols()) : static_cast<long>(x.rows());
                  const long length = in_columns ? static_cast<long>(x.rows()) : static_cast<long>(x.cols());
                  const std::uintptr_t h0 = lines > 1 ? (in_columns ? st.nico_operation_of_the_column(0) : st.nico_operation_of_the_row(0)) : 0;
                  bool the_same_line = lines > 1 && h0 != 0;
                  for (long l = 1; l < lines && the_same_line; l++) {
                        const std::uintptr_t h = in_columns ? st.nico_operation_of_the_column(l) : st.nico_operation_of_the_row(l);
                        the_same_line = h == h0;
                  }
                  if (the_same_line) {
                        const ac::operation& op = ac::state_of_this_thread().pool[static_cast<long>(h0) - 1];
                        if (op.n_operands == 0 && op.reads_the_nuisance_block && op.rows == nullptr
                            && op.nuisance_values != nullptr && op.nuisance_gradient != nullptr
                            && op.forward == &ac::forward_of_a_nuisance_column && op.R == length
                            && op.replay == &ac::replay_of_arena_column_with_adjoints && op.nuisance_stride == 1) {
                              ac::operation_is_shared(h0);
                              const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(length, 16);
                              double value = 0.0;
                              for (long l = 0; l < lines; l++) {
                                    for (long s = 0; s < length; s += rows_of_a_chunk) {
                                          const long c = std::min(length - s, rows_of_a_chunk);
                                          //// (Stan's own body on the chunk: the sum of its values, once a line)
                                          value += Eigen::Map<const Eigen::Array<double, -1, 1>>(op.nuisance_values + s, c).sum();
                                    }
                              }
                              //// (cut SU2: the rows zeroed where first written in the node's reverse, chunk by chunk)
                              result = stan::math::var(new node_of_the_sum_of_a_var_matrix_run_by_chunks(value,
                                                                                                          op.nuisance_gradient,
                                                                                                          length,
                                                                                                          rows_of_a_chunk,
                                                                                                          lines,
                                                                                                          true));
                              return true;
                        }
                  }
            }
      }
      //// (a held matrix whose every column is one operation of a column of a diagonal (diag_matrix's result: v(j) at
      ////  row j and the one zero elsewhere, hold_a_column_of_a_diagonal, operations_piece_02.hpp), their operations
      ////  one after another: stock's sum over the k x k elements, rev/fun/sum.hpp (the value sum(x_arena.val()), the
      ////  reverse x_arena.adj() += vi.adj()), each column read chunk by chunk into one chunk of room, the value summed
      ////  over every element and the one node adding the adjoint into every element's vari, k x k adds each way as
      ////  stock, every add made; no k x k store)
      if constexpr (std::is_same<std::decay_t<T>, ::nico::auto_chunking::var_matrix>::value) {
            namespace ac = ::nico::auto_chunking;
            const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(x);
            if (st.nico_in_columns() && !ac::is_gp_tagged_storage(st) && x.cols() > 0) {
                  const long lines = static_cast<long>(x.cols());
                  const long length = static_cast<long>(x.rows());
                  const std::uintptr_t h0 = st.nico_operation_of_the_column(0);
                  bool columns_of_a_diagonal = h0 != 0;
                  for (long l = 0; l < lines && columns_of_a_diagonal; l++) {
                        const std::uintptr_t h = st.nico_operation_of_the_column(l);
                        columns_of_a_diagonal = h == h0 + static_cast<std::uintptr_t>(l)
                                                && ac::state_of_this_thread().pool[static_cast<long>(h) - 1].replay_at_rows
                                                       == &ac::replay_of_a_column_of_a_diagonal_at_rows;
                  }
                  if (columns_of_a_diagonal) {
                        const long first_operation = static_cast<long>(h0) - 1;
                        const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(length, 16);
                        //// (one chunk of the column's values, v(j) at row j and the zero elsewhere, then Stan's own body
                        ////  on the chunk: its sum, Eigen's .sum(), as sum_of_a_var_matrix_by_chunks takes it)
                        double* const values = ac::numbers_kept_for_a_read(std::min(length, rows_of_a_chunk));
                        double value = 0.0;
                        for (long l = 0; l < lines; l++) {
                              const ac::operation& op = ac::state_of_this_thread().pool[first_operation + l];
                              const double on_the_diagonal = op.operands[0].vars[0].vi_->val_;
                              const double zero = op.operands[1].vars[0].vi_->val_;
                              const long j = op.operands[0].leading;
                              for (long s = 0; s < length; s += rows_of_a_chunk) {
                                    const long c = std::min(length - s, rows_of_a_chunk);
                                    for (long i = 0; i < c; i++) values[i] = s + i == j ? on_the_diagonal : zero;
                                    value += Eigen::Map<const Eigen::Array<double, -1, 1>>(values, c).sum();
                              }
                        }
                        result = stan::math::var(new node_of_the_sum_of_the_columns_of_a_diagonal_run_by_chunks(value,
                                                                                                               first_operation,
                                                                                                               lines,
                                                                                                               length,
                                                                                                               rows_of_a_chunk));
                        return true;
                  }
            }
      }
      //// (cut FIX-6b: a held matrix whose lines are not one contiguous arena store and whose line count stays below
      ////  min(50, chunk_size) sums each held line through sum_by_chunks, avoiding the 2 * R * C store materialization
      ////  of matrix_operand_of; contiguous one-store matrices keep the zero-copy single-node path below)
      if constexpr (std::is_same<std::decay_t<T>, ::nico::auto_chunking::var_matrix>::value) {
            namespace ac = ::nico::auto_chunking;
            const double* values_of_the_store = nullptr;
            double* adjoints_of_the_store = nullptr;
            if (a_held_matrix_as_one_store_of_arena_columns(x, values_of_the_store, adjoints_of_the_store) == false) {
                  const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(x);
                  if ((st.nico_in_columns() || st.nico_in_rows()) && ac::is_gp_tagged_storage(st) == false) {
                        const bool in_columns = st.nico_in_columns();
                        const long lines = in_columns ? static_cast<long>(x.cols()) : static_cast<long>(x.rows());
                        const long length = in_columns ? static_cast<long>(x.rows()) : static_cast<long>(x.cols());
                        if (lines > 0 && length > 0 && ac::rows_are_cut(lines) == false) {
                              bool all_lines_have_handles = true;
                              for (long l = 0; l < lines && all_lines_have_handles; l++) {
                                    const std::uintptr_t h
                                        = in_columns ? st.nico_operation_of_the_column(l) : st.nico_operation_of_the_row(l);
                                    if (h == 0) all_lines_have_handles = false;
                              }
                              if (all_lines_have_handles) {
                                    stan::math::var total(0.0);
                                    for (long l = 0; l < lines; l++) {
                                          const std::uintptr_t h
                                              = in_columns ? st.nico_operation_of_the_column(l) : st.nico_operation_of_the_row(l);
                                          ac::operation_is_shared(h);
                                          ac::var_vector line;
                                          ac::storage_of(line).nico_hold(h, length);
                                          total += stan::math::sum(line);
                                    }
                                    result = total;
                                    return true;
                              }
                        }
                  }
            }
      }
      const matrix_operand_run_by_chunks held = matrix_operand_of(x);
      if (!held.held_in_columns_or_rows) {
            if constexpr (std::is_same<std::decay_t<T>, ::nico::auto_chunking::var_matrix>::value) {
                  namespace ac = ::nico::auto_chunking;
                  const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(x);
                  if ((st.nico_in_columns() || st.nico_in_rows()) && !ac::is_gp_tagged_storage(st)) {
                        const bool in_columns = st.nico_in_columns();
                        const long lines = in_columns ? static_cast<long>(x.cols()) : static_cast<long>(x.rows());
                        const long length = in_columns ? static_cast<long>(x.rows()) : static_cast<long>(x.cols());
                        bool all_lines_have_handles = (lines > 0 && length > 0);
                        for (long l = 0; l < lines && all_lines_have_handles; l++) {
                              const std::uintptr_t h
                                  = in_columns ? st.nico_operation_of_the_column(l) : st.nico_operation_of_the_row(l);
                              if (h == 0) all_lines_have_handles = false;
                        }
                        if (all_lines_have_handles) {
                              stan::math::var total(0.0);
                              for (long l = 0; l < lines; l++) {
                                    const std::uintptr_t h = in_columns ? st.nico_operation_of_the_column(l)
                                                                        : st.nico_operation_of_the_row(l);
                                    ac::operation_is_shared(h);
                                    ac::var_vector line;
                                    ac::storage_of(line).nico_hold(h, length);
                                    total += stan::math::sum(line);
                              }
                              result = total;
                              return true;
                        }
                  }
            }
            //// (cut SD2: the stop names the matrix's state, so the log says which test failed: p, a plain matrix of
            ////  vars; c, r, held in columns or rows. A string literal chosen, nothing made)
            const char* name_of_the_stop = "sum of a held matrix (p0)";
            if constexpr (std::is_same<std::decay_t<T>, ::nico::auto_chunking::var_matrix>::value) {
                  const auto& st = reinterpret_cast<const ::nico::auto_chunking::var_matrix_storage&>(x);
                  if (st.nico_in_columns()) {
                        name_of_the_stop = "sum of a held matrix (p1 c1)";
                  } else if (st.nico_in_rows()) {
                        name_of_the_stop = "sum of a held matrix (p1 r1)";
                  } else {
                        name_of_the_stop = "sum of a held matrix (p1 c0 r0)";
                  }
            }
            stop_if_stans_whole_body_would_run(name_of_the_stop, R);
            return false;
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, 16);
      double value = 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            //// (Stan's own body on the chunk: the sum of its values)
            value += Eigen::Map<const Eigen::Array<double, -1, 1>>(held.values + s, c).sum();
      }
      //// (cut SU2: adjoints read where the nuisance block keeps its gradient are zeroed where first written, or
      ////  recorded and assigned, chunk by chunk in the node's reverse; a span outside the block is left as it is and added
      ////  into)
      result = stan::math::var(new node_of_the_sum_of_a_var_matrix_run_by_chunks(value, held.adjoints, R, rows_of_a_chunk, 1L, true));
      return true;

}

}  // namespace chunked_functions
}  // namespace nico
