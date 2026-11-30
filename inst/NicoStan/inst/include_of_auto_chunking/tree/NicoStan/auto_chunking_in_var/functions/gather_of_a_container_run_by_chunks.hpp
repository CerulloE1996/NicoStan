#pragma once
//// A gather of one source into a result, chunk by chunk (the one design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): element k of the result is element index(k) of the source x, as Stan's own
//// bodies of rep_vector, rep_row_vector, rep_matrix, rep_array (Constant / replicate / std::vector(n, x)), reverse
//// (reverse_copy / x.reverse()), row (m.row(i - 1)), segment (v.segment(i - 1, n)), promote_scalar (cast) and
//// promote_elements (element by element) make it: each element of Stan's result is the source's var itself, so its
//// reverse is the source's adjoint += the result's adjoint, element by element. Each function's own file gives its
//// map (declarations_of_open_rows_batch_0.hpp) and its entry; this file runs it over the elements chunk by chunk at
//// the chunk size of the one calculator (rows_of_a_chunk_by_the_calculator, chunk_size_of). The result's values and
//// adjoints, and the source's nodes (one a row, for a plain container of vars), sit in the store of the evaluation
//// made once (numbers_of_the_evaluation); the result is the caller's, filled in by reference with handles onto the
//// two stores (hold_an_arena_column_with_adjoints; a row the engine's transpose of such a column; a matrix
//// hold_a_matrix_over_two_stores_of_the_evaluation; a std::vector the engine's held_array_of such a column), so the
//// next function reads it chunk by chunk with no var per element. One node, made before the result is filled in
//// (so its reverse runs after every reader of the result); none when the source has no vars. Nothing about a model.
//// (Not here: a std::vector of std::vectors or of vectors (rep_array(x, m, n), rep_array(x, k, m, n), rep_array(v, n)):
////  its outer array of m handles is itself a container made during sampling; it needs a held array of arrays first)
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stochastic_column_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_0.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <algorithm>
#include <type_traits>

namespace nico {
namespace chunked_functions {

//// (the size boundary: only a container of at most 48 elements, fewer than min(49, chunk_size),
////  may be made whole, so a route of batch 0 runs at n >= min(49, chunk_size), the helper's runs_by_chunks
////  test with >= in place of its >; an evaluation runs and no chunk runs, as there)
inline bool runs_by_chunks_at_or_above_min_of_50_and_chunk_size(const long n) {

      namespace ac = ::nico::auto_chunking;
      return ac::chunking_is_on() && ac::evaluation_runs() && !ac::inside_a_chunk()
             && n >= std::min(49L, ac::chunk_size_of_the_model());

}

//// (a source is read by chunks: a column of vars as rows_are_read_by_chunks says (a read of the nuisance block, of
////  the parameters, or its own vars); a row or matrix of vars that holds its own vars (not held by the engine); a
////  std::vector of vars of its own, or one the engine holds as a read of the nuisance block or of the parameters;
////  numbers, a var or a var_value always)
template <typename T>
inline bool source_of_a_gather_is_read_by_chunks(const T& x) {

      namespace ac = ::nico::auto_chunking;
      using D = std::decay_t<T>;
      using V = stan::math::var_value<double>;
      if constexpr (std::is_same<D, Eigen::Matrix<V, -1, 1>>::value) {
            //// (#3 26 Nov: rows_are_read_by_chunks now also admits a held operation with its own replay_at_rows, for
            ////  the functions' operands; the gather's source_reads_the_operation reads only a nuisance read or a read
            ////  of the parameters, so a gather keeps exactly its former test)
            if (!rows_are_read_by_chunks(x)) return false;
            const auto& s = ac::storage_of(const_cast<D&>(x));
            if (s.nico_is_a_nuisance() || !s.nico_holds_an_operation()) return true;
            const ac::operation& op = ac::state_of_this_thread().pool[static_cast<long>(s.nico_operation()) - 1];
            return (op.reads_the_nuisance_block && op.nuisance_values != nullptr && op.nuisance_gradient != nullptr)
                   || is_a_read_of_the_parameters(op);
      } else if constexpr (std::is_same<D, Eigen::Matrix<V, 1, -1>>::value) {
            const auto& st = reinterpret_cast<const Eigen::DenseStorage<V, -1, 1, -1, Eigen::RowMajor>&>(x);
            return !st.nico_waits() && !st.nico_holds_an_operation() && !st.nico_is_a_nuisance_row();
      } else if constexpr (std::is_same<D, Eigen::Matrix<V, -1, -1>>::value) {
            const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(x);
            return !st.nico_in_columns() && !st.nico_in_rows() && !ac::is_gp_tagged_storage(st);
      } else if constexpr (std::is_same<D, std::vector<V>>::value) {
            if (!ac::is_a_held_array(x)) return true;
            if (ac::is_a_nuisance_array(x)) {
                  return (ac::nuisance_position_of_array(x) & (std::size_t{1} << 60)) == 0;
            }
            if (ac::is_a_held_op_array(x)) {
                  const ac::operation& op
                      = ac::state_of_this_thread().pool[static_cast<long>(ac::operation_of_a_held_array(x)) - 1];
                  return (op.reads_the_nuisance_block && op.nuisance_values != nullptr && op.nuisance_gradient != nullptr)
                         || is_a_read_of_the_parameters(op);
            }
            return false;
      } else {
            return true;
      }

}
//// (an operation that reads the nuisance block, or a read of the parameters, as the source's rows: read where they are)
inline void source_reads_the_operation(operand_run_by_chunks& o,
                                       const ::nico::auto_chunking::operation& op) {

      if (is_a_read_of_the_parameters(op)) {
            o.vars = op.operands[0].vars;
            o.stride = op.operands[0].stride;
      } else {
            //// (cut BC1: a direct write into the block's gradient, bound inside an open loop chunk: piece_07 stops before
            ////  a reverse seeded at a slot)
            if (::nico::made_once_per_chain::this_thread_has_a_chain()
                && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                  ::nico::auto_chunking::off_tls_aux().c09_block_column_in_the_open_chunk = true;
            }
            o.reads_the_block = true;
            o.block_values = op.nuisance_values;
            o.block_gradient = op.nuisance_gradient;
            o.stride = op.nuisance_stride;
            //// (its rows, so the reverse zeroes the block's gradient where first written before it adds, as the
            ////  helper's operand_of does since the nuisance-read fix of 25 Nov)
            o.rows_of_the_read = op.R;
      }

}
//// (the source as the gather reads it: a number, a var, numbers read in place, a var_value's values and adjoints in
////  place, a read of the nuisance block or of the parameters where it is, or its own vars' nodes in the store of the
////  evaluation, one a row (filled chunk by chunk by fill_the_nodes_of_a_source))
template <typename T>
inline operand_run_by_chunks source_of_a_gather(const T& x,
                                                const long size) {

      namespace ac = ::nico::auto_chunking;
      using D = std::decay_t<T>;
      using V = stan::math::var_value<double>;
      operand_run_by_chunks o;
      if constexpr (stan::is_stan_scalar<D>::value) {
            o.number = number_of(x);
            if constexpr (stan::is_var<D>::value) {
                  o.has_vars = true;
                  o.node = x.vi_;
            }
            return o;
      } else if constexpr (stan::is_var_matrix<D>::value) {
            //// (cut BC1: its adjoints written in place; one made before the open loop chunk is outer and not in the
            ////  chunk's reads, so it is flagged as a column of the block is)
            if (::nico::made_once_per_chain::this_thread_has_a_chain()
                && (ac::c09_chunk_active_of_this_chain() & 1) != 0 && stan::math::ChainableStack::instance_ != nullptr
                && !stan::math::ChainableStack::instance_->memalloc_.c09_in_window(ac::off_tls_aux().c09_mem_cp, static_cast<const void*>(x.vi_->adj_.data()))) {
                  ac::off_tls_aux().c09_block_column_in_the_open_chunk = true;
            }
            o.is_a_column = true;
            o.has_vars = true;
            o.reads_the_block = true;
            o.block_values = x.vi_->val_.data();
            o.block_gradient = x.vi_->adj_.data();
            o.stride = 1;
            return o;
      } else if constexpr (std::is_arithmetic<stan::scalar_type_t<D>>::value) {
            o.is_a_column = true;
            o.numbers = const_cast<double*>(x.data());
            return o;
      } else {
            o.is_a_column = true;
            o.has_vars = true;
            if constexpr (std::is_same<D, Eigen::Matrix<V, -1, 1>>::value) {
                  const auto& s = ac::storage_of(const_cast<D&>(x));
                  if (s.nico_is_a_nuisance()) {
                        //// (cut BC1: a column of the block, bound inside an open loop chunk)
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (ac::c09_chunk_active_of_this_chain() & 1) != 0) {
                              ac::off_tls_aux().c09_block_column_in_the_open_chunk = true;
                        }
                        auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
                        o.reads_the_block = true;
                        o.block_values = block->values + s.nico_nuisance_position();
                        o.block_gradient = block->gradient + s.nico_nuisance_position();
                        o.rows_of_the_read = size;
                        return o;
                  }
                  if (s.nico_holds_an_operation()) {
                        source_reads_the_operation(
                            o, ac::state_of_this_thread().pool[static_cast<long>(s.nico_operation()) - 1]);
                        return o;
                  }
            } else if constexpr (std::is_same<D, std::vector<V>>::value) {
                  if (ac::is_a_nuisance_array(x)) {
                        //// (cut BC1: an array of the block, bound inside an open loop chunk)
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (ac::c09_chunk_active_of_this_chain() & 1) != 0) {
                              ac::off_tls_aux().c09_block_column_in_the_open_chunk = true;
                        }
                        auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
                        const std::size_t position = ac::nuisance_position_of_array(x);
                        o.reads_the_block = true;
                        o.block_values = block->values + position;
                        o.block_gradient = block->gradient + position;
                        o.rows_of_the_read = size;
                        return o;
                  }
                  if (ac::is_a_held_op_array(x)) {
                        source_reads_the_operation(
                            o, ac::state_of_this_thread().pool[static_cast<long>(ac::operation_of_a_held_array(x)) - 1]);
                        return o;
                  }
            }
            static_assert(sizeof(stan::math::vari*) == sizeof(double), "a node's pointer fits in one number");
            o.nodes = reinterpret_cast<stan::math::vari**>(ac::numbers_of_the_evaluation(size));
            return o;
      }

}
//// (the source's own vars' nodes into its store, chunk by chunk; nothing for any other source)
template <typename T>
inline void fill_the_nodes_of_a_source(operand_run_by_chunks& o,
                                       const T& x,
                                       const long size) {

      using D = std::decay_t<T>;
      //// (cut PV6: the gather route's twin of fill_the_rows_of's PV2, so a source read element by element (value(i))
      ////  takes one test: a replay, replay_values; a block read at stride 1, block_values; a column of numbers, numbers)
      if (o.plain_values == nullptr && o.is_a_column && o.of_operand == nullptr) {
            if (o.replayed_operation >= 0) {
                  o.plain_values = o.replay_values;
            } else if (o.reads_the_block && o.stride == 1) {
                  o.plain_values = o.block_values;
            } else if (!o.reads_the_block && o.vars == nullptr && !o.has_vars) {
                  o.plain_values = o.numbers;
            }
      }
      if constexpr (!stan::is_stan_scalar<D>::value && !stan::is_var_matrix<D>::value
                    && stan::is_var<stan::scalar_type_t<D>>::value) {
            if (o.nodes == nullptr) return;
            const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(size, 16);
            const auto* const first = x.data();
            for (long s = 0; s < size; s += rows_of_a_chunk) {
                  const long e = std::min(size, s + rows_of_a_chunk);
                  for (long i = s; i < e; i++) o.nodes[i] = first[i].vi_;
            }
      }

}
//// (the caller's result, filled in by reference with handles onto the two stores, its element k at k in
////  column-major order: a column held over them; a row the engine's transpose of such a column, as the engine's own
////  routes give row results (functions/from_var_value.hpp); a matrix held column by column or row by row
////  (hold_a_matrix_over_two_stores_of_the_evaluation, agent 14's, used as it is); a std::vector the engine's
////  held_array_of such a column, as to_array_1d of a held vector gives it)
template <typename R>
inline void hold_the_result_over_two_stores(R& result,
                                            const double* values,
                                            double* adjoints,
                                            const long rows,
                                            const long cols) {

      namespace ac = ::nico::auto_chunking;
      using D = std::decay_t<R>;
      using V = stan::math::var_value<double>;
      const long n = rows * cols;
      if constexpr (std::is_same<D, ac::var_vector>::value) {
            ac::storage_of(result).nico_hold(ac::hold_an_arena_column_with_adjoints(values, adjoints, n, 1), n);
      } else if constexpr (std::is_same<D, ac::var_matrix>::value) {
            hold_a_matrix_over_two_stores_of_the_evaluation(result, values, adjoints, rows, cols);
      } else if constexpr (std::is_same<D, std::vector<V>>::value) {
            ac::var_vector column;
            ac::storage_of(column).nico_hold(ac::hold_an_arena_column_with_adjoints(values, adjoints, n, 1), n);
            result = ac::held_array_of(column);
      } else {
            static_assert(D::RowsAtCompileTime == 1, "a row vector of vars");
            ac::var_vector column;
            ac::storage_of(column).nico_hold(ac::hold_an_arena_column_with_adjoints(values, adjoints, n, 1), n);
            result = stan::math::transpose(column);
      }

}

//// The one node of a gather: its reverse, chunk by chunk in the forward's order, adds each result element's adjoint
//// into its source element's adjoint (a var's: the sum of the chunk's adjoints, once a chunk)
template <typename I>
class node_of_a_gather_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks x_;
      const double* result_adjoints_;
      const long n_;
      const long rows_of_a_chunk_;
      const I index_;

      node_of_a_gather_run_by_chunks(const operand_run_by_chunks& x,
                                     const double* result_adjoints,
                                     const long n,
                                     const long rows_of_a_chunk,
                                     const I& index)
          : stan::math::vari(0.0),
            x_(x),
            result_adjoints_(result_adjoints),
            n_(n),
            rows_of_a_chunk_(rows_of_a_chunk),
            index_(index) {}

      void chain() final {

            if (!x_.is_a_column) {
                  double sum = 0.0;
                  for (long s = 0; s < n_; s += rows_of_a_chunk_) {
                        const long len = std::min(n_ - s, rows_of_a_chunk_);
                        sum += Eigen::Map<const Eigen::Array<double, -1, 1>>(result_adjoints_ + s, len).sum();
                  }
                  x_.node->adj_ += sum;
                  return;
            }
            //// (the kind of the operand tested once a call, not once an element: a column of the source's own nodes adds
            ////  straight into them; a replicated column's row kept running, one division a chunk, not one an element
            ////  (k % rows); the same chunks, and every add in the same order, k going up)
            const bool a_column_of_its_own_nodes = x_.of_operand == nullptr && x_.replayed_operation < 0
                                                   && !x_.reads_the_block && x_.vars == nullptr && x_.nodes != nullptr;
            //// (cut GA1, #3's design: the place of the adds of a replay (replay_adjoints) or of a block read at stride 1
            ////  (block_gradient, zeroed where first written once, with its flag, as add_to_the_adjoint does at its first
            ////  add), taken once in add_to_the_adjoint's own order; nullptr keeps add_to_the_adjoint an element)
            double* adds_of_the_source = nullptr;
            if (x_.of_operand == nullptr && x_.replayed_operation >= 0) {
                  adds_of_the_source = x_.replay_adjoints;
            } else if (x_.of_operand == nullptr && x_.reads_the_block && x_.stride == 1) {
                  if (!x_.gradient_zeroed_where_first_written) {
                        x_.zero_the_gradient_of_the_rows_where_first_written(0, x_.rows_of_the_read);
                        x_.gradient_zeroed_where_first_written = true;
                  }
                  adds_of_the_source = x_.block_gradient;
            }
            if constexpr (std::is_same<I, index_of_a_replicated_column>::value) {
                  const long rows = index_.rows;
                  if (rows > 0) {
                        for (long s = 0; s < n_; s += rows_of_a_chunk_) {
                              const long e = std::min(n_, s + rows_of_a_chunk_);
                              long r = s % rows;
                              if (a_column_of_its_own_nodes) {
                                    stan::math::vari* const* const nodes = x_.nodes;
                                    for (long k = s; k < e; k++) {
                                          nodes[r]->adj_ += result_adjoints_[k];
                                          if (++r == rows) r = 0;
                                    }
                              } else if (adds_of_the_source != nullptr) {
                                    for (long k = s; k < e; k++) {
                                          adds_of_the_source[r] += result_adjoints_[k];
                                          if (++r == rows) r = 0;
                                    }
                              } else {
                                    for (long k = s; k < e; k++) {
                                          x_.add_to_the_adjoint(r, result_adjoints_[k]);
                                          if (++r == rows) r = 0;
                                    }
                              }
                        }
                        return;
                  }
            }
            //// (cut DIV8: a replicated row (rep_matrix(row, n), n x C, element k = i + j n the row's j,
            ////  declarations_of_open_rows_batch_0.hpp:103-107): j kept running with i, one division a chunk, not one an
            ////  element (k / n), as the column above; the same chunks, and every add in the same order, k going up)
            if constexpr (std::is_same<I, index_of_a_replicated_row>::value) {
                  const long length = index_.n;
                  if (length > 0) {
                        for (long s = 0; s < n_; s += rows_of_a_chunk_) {
                              const long e = std::min(n_, s + rows_of_a_chunk_);
                              long i = s % length;
                              long j = s / length;
                              if (a_column_of_its_own_nodes) {
                                    stan::math::vari* const* const nodes = x_.nodes;
                                    for (long k = s; k < e; k++) {
                                          nodes[j]->adj_ += result_adjoints_[k];
                                          if (++i == length) {
                                                i = 0;
                                                j++;
                                          }
                                    }
                              } else if (adds_of_the_source != nullptr) {
                                    for (long k = s; k < e; k++) {
                                          adds_of_the_source[j] += result_adjoints_[k];
                                          if (++i == length) {
                                                i = 0;
                                                j++;
                                          }
                                    }
                              } else {
                                    for (long k = s; k < e; k++) {
                                          x_.add_to_the_adjoint(j, result_adjoints_[k]);
                                          if (++i == length) {
                                                i = 0;
                                                j++;
                                          }
                                    }
                              }
                        }
                        return;
                  }
            }
            if (a_column_of_its_own_nodes) {
                  stan::math::vari* const* const nodes = x_.nodes;
                  for (long s = 0; s < n_; s += rows_of_a_chunk_) {
                        const long e = std::min(n_, s + rows_of_a_chunk_);
                        for (long k = s; k < e; k++) nodes[index_(k)]->adj_ += result_adjoints_[k];
                  }
                  return;
            }
            if (adds_of_the_source != nullptr) {
                  for (long s = 0; s < n_; s += rows_of_a_chunk_) {
                        const long e = std::min(n_, s + rows_of_a_chunk_);
                        for (long k = s; k < e; k++) adds_of_the_source[index_(k)] += result_adjoints_[k];
                  }
                  return;
            }
            for (long s = 0; s < n_; s += rows_of_a_chunk_) {
                  const long e = std::min(n_, s + rows_of_a_chunk_);
                  for (long k = s; k < e; k++) x_.add_to_the_adjoint(index_(k), result_adjoints_[k]);
            }

      }

};

template <typename T>
inline bool gather_runs_by_chunks(const T& x,
                                  const long n) {

      if constexpr (is_a_source_of_a_gather<T>::value) {
            const long size = elements_of_an_operand(x);
            return n > 0 && runs_by_chunks_at_or_above_min_of_50_and_chunk_size(std::max(n, size))
                   && source_of_a_gather_is_read_by_chunks(x);
      } else {
            return false;
      }

}

//// (the values of the gather into the result's store, chunk by chunk, its adjoints zeroed; the node when the source
////  has vars)
template <typename T, typename I>
inline void gather_into_two_stores(double* values,
                                   double* adjoints,
                                   const T& x,
                                   const long n,
                                   const I& index) {

      const long size = elements_of_an_operand(x);
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(n, 16);
      operand_run_by_chunks x_o = source_of_a_gather(x, size);
      fill_the_nodes_of_a_source(x_o, x, size);
      //// (as the node's reverse: a column of the source's own nodes read straight from them, and a replicated column's
      ////  row kept running, one division a chunk; the same chunks and the same values)
      const bool a_column_of_its_own_nodes = x_o.is_a_column && x_o.has_vars && x_o.of_operand == nullptr
                                             && x_o.replayed_operation < 0 && !x_o.reads_the_block
                                             && x_o.vars == nullptr && x_o.nodes != nullptr;
      bool done = false;
      if constexpr (std::is_same<I, index_of_a_replicated_column>::value) {
            const long rows = index.rows;
            if (rows > 0) {
                  for (long s = 0; s < n; s += rows_of_a_chunk) {
                        const long e = std::min(n, s + rows_of_a_chunk);
                        long r = s % rows;
                        if (a_column_of_its_own_nodes) {
                              stan::math::vari* const* const nodes = x_o.nodes;
                              for (long k = s; k < e; k++) {
                                    values[k] = nodes[r]->val_;
                                    adjoints[k] = 0.0;
                                    if (++r == rows) r = 0;
                              }
                        } else {
                              for (long k = s; k < e; k++) {
                                    values[k] = x_o.value(r);
                                    adjoints[k] = 0.0;
                                    if (++r == rows) r = 0;
                              }
                        }
                  }
                  done = true;
            }
      }
      //// (cut DIV8: a replicated row's j kept running with i, one division a chunk, as the node's reverse; the same
      ////  chunks and the same values)
      if constexpr (std::is_same<I, index_of_a_replicated_row>::value) {
            const long length = index.n;
            if (length > 0) {
                  for (long s = 0; s < n; s += rows_of_a_chunk) {
                        const long e = std::min(n, s + rows_of_a_chunk);
                        long i = s % length;
                        long j = s / length;
                        if (a_column_of_its_own_nodes) {
                              stan::math::vari* const* const nodes = x_o.nodes;
                              for (long k = s; k < e; k++) {
                                    values[k] = nodes[j]->val_;
                                    adjoints[k] = 0.0;
                                    if (++i == length) {
                                          i = 0;
                                          j++;
                                    }
                              }
                        } else {
                              for (long k = s; k < e; k++) {
                                    values[k] = x_o.value(j);
                                    adjoints[k] = 0.0;
                                    if (++i == length) {
                                          i = 0;
                                          j++;
                                    }
                              }
                        }
                  }
                  done = true;
            }
      }
      if (!done && a_column_of_its_own_nodes) {
            stan::math::vari* const* const nodes = x_o.nodes;
            for (long s = 0; s < n; s += rows_of_a_chunk) {
                  const long e = std::min(n, s + rows_of_a_chunk);
                  for (long k = s; k < e; k++) {
                        values[k] = nodes[index(k)]->val_;
                        adjoints[k] = 0.0;
                  }
            }
            done = true;
      }
      for (long s = 0; !done && s < n; s += rows_of_a_chunk) {
            const long e = std::min(n, s + rows_of_a_chunk);
            for (long k = s; k < e; k++) {
                  values[k] = x_o.value(index(k));
                  adjoints[k] = 0.0;
            }
      }
      if (x_o.has_vars) {
            (void)(new node_of_a_gather_run_by_chunks<I>(x_o, adjoints, n, rows_of_a_chunk, index));
      }

}

//// (cut GV1: a gather whose result is an Eigen column, row or matrix of parameters, from one parameter or a plain
////  Eigen container of parameters, can keep the source's own nodes, as stock's row, segment, Constant and replicate
////  copy their node pointers)
template <typename R, typename T>
struct gather_keeps_the_sources_own_vars
    : std::bool_constant<(std::is_same<std::decay_t<R>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                          || std::is_same<std::decay_t<R>, Eigen::Matrix<stan::math::var, 1, -1>>::value
                          || std::is_same<std::decay_t<R>, Eigen::Matrix<stan::math::var, -1, -1>>::value)
                         && (std::is_same<std::decay_t<T>, stan::math::var>::value
                             || (stan::is_eigen<std::decay_t<T>>::value
                                 && std::is_same<stan::value_type_t<std::decay_t<T>>, stan::math::var>::value
                                 && std::is_same<std::decay_t<T>, stan::plain_type_t<std::decay_t<T>>>::value))> {};

template <typename R, typename T, typename I>
inline void gather_by_chunks(R& result,
                             const T& x,
                             const long rows,
                             const long cols,
                             const I& index) {

      namespace ac = ::nico::auto_chunking;
      const long n = rows * cols;
      //// (cut GV1, RV1's pattern on the gather route: for a source of its own nodes (one parameter, or a plain
      ////  container of parameters that is neither a read of the nuisance block nor a held operation, the sources
      ////  source_of_a_gather gives its o.nodes path), stock's own body copies the source's node pointers (x.row(i),
      ////  x.segment(i, n), Constant(n, x), the replicated column or row), with no node and no reverse. So the result
      ////  keeps them: element k the source's element index(k), the replicated column and row stepped once a chunk as
      ////  GA1's walk does, in a store of n, read as functions/diag_matrix.hpp:95-120 reads v's. No values, adjoints,
      ////  node or reverse of our own; every other source keeps the route below)
      if constexpr (gather_keeps_the_sources_own_vars<R, T>::value) {
            bool own_vars = true;
            if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, -1, 1>>::value) {
                  const auto& s = ac::storage_of(const_cast<std::decay_t<T>&>(x));
                  own_vars = !s.nico_is_a_nuisance() && !s.nico_holds_an_operation();
            }
            if (own_vars && n > 0) {
                  static_assert(sizeof(stan::math::var) == sizeof(double), "a stan::math::var is one node's pointer");
                  stan::math::var* const v = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(n));
                  //// (the bytes of one element: the result's node pointer and the source's, 8 each)
                  const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(n, 16);
                  for (long s = 0; s < n; s += elements_of_a_chunk) {
                        const long e = std::min(n, s + elements_of_a_chunk);
                        if constexpr (std::is_same<std::decay_t<T>, stan::math::var>::value) {
                              (void)index;
                              for (long k = s; k < e; k++) new (&v[k]) stan::math::var(x);
                        } else {
                              const stan::math::var* const first = x.data();
                              if constexpr (std::is_same<I, index_of_a_replicated_column>::value) {
                                    const long length = index.rows;
                                    long r = s % length;
                                    for (long k = s; k < e; k++) {
                                          new (&v[k]) stan::math::var(first[r]);
                                          if (++r == length) r = 0;
                                    }
                              } else if constexpr (std::is_same<I, index_of_a_replicated_row>::value) {
                                    const long length = index.n;
                                    long i = s % length;
                                    long j = s / length;
                                    for (long k = s; k < e; k++) {
                                          new (&v[k]) stan::math::var(first[j]);
                                          if (++i == length) {
                                                i = 0;
                                                j++;
                                          }
                                    }
                              } else {
                                    for (long k = s; k < e; k++) new (&v[k]) stan::math::var(first[index(k)]);
                              }
                        }
                  }
                  if constexpr (std::decay_t<R>::ColsAtCompileTime == 1 || std::decay_t<R>::RowsAtCompileTime == 1) {
                        ac::view_of_the_parameters(result, v, n);
                  } else {
                        ac::read_of_the_parameters(result, v, rows, cols);
                  }
                  return;
            }
      }
      //// (cut GV2b, 3010afb6's one route: a column result from a column source the engine holds, a read of the
      ////  nuisance block or an operation that runs at listed rows (replay_at_rows), is the engine's own gather by an
      ////  index (operations_piece_06.hpp:607-838, its of_an_index operation gathered_column :456-494): its index the
      ////  n places index(k) + 1, counted from 1 as Stan's, in one carve of the store of the evaluation, viewed and never
      ////  copied. Its readers run the source only at the rows they ask for, so no store of n values or adjoints and no
      ////  node of ours; the result holds that operation as the engine's CSE does (piece_06 :812-815). Any other source
      ////  or result keeps the two stores below)
      if constexpr (std::is_same<std::decay_t<R>, ac::var_vector>::value && std::is_same<std::decay_t<T>, ac::var_vector>::value) {
            const auto& s = ac::storage_of(const_cast<ac::var_vector&>(x));
            const bool runs_at_listed_rows
                = s.nico_is_a_nuisance()
                  || (s.nico_holds_an_operation()
                      && ac::state_of_this_thread().pool[static_cast<long>(s.nico_operation()) - 1].replay_at_rows != nullptr);
            if (n > 0 && runs_at_listed_rows && ac::state_of_this_thread().inside == 0 && ac::chunking_is_on()
                && ac::evaluation_runs()) {
                  static_assert(2 * sizeof(int) == sizeof(double), "two places of the index fit in one number");
                  int* const places = reinterpret_cast<int*>(ac::numbers_of_the_evaluation((n + 1) / 2));
                  const long places_of_a_chunk = rows_of_a_chunk_by_the_calculator(n, static_cast<long>(sizeof(int)));
                  for (long b = 0; b < n; b += places_of_a_chunk) {
                        const long e = std::min(n, b + places_of_a_chunk);
                        for (long k = b; k < e; k++) places[k] = static_cast<int>(index(k) + 1);
                  }
                  const ac::var_vector gathered
                      = ac::gather_by_an_index(x, ac::int_span_for_index{places, static_cast<std::size_t>(n), true});
                  const auto& g = ac::storage_of(const_cast<ac::var_vector&>(gathered));
                  if (g.nico_holds_an_operation()) {
                        const std::uintptr_t number = g.nico_operation();
                        ac::operation_is_shared(number);
                        ac::storage_of(result).nico_hold(number, n);
                        return;
                  }
                  ac::never_run_unchunked("gather of a held column that the engine did not hold", n);
            }
      }
      double* const values = ac::numbers_of_the_evaluation(n);
      double* const adjoints = ac::numbers_of_the_evaluation(n);
      gather_into_two_stores(values, adjoints, x, n, index);
      hold_the_result_over_two_stores(result, values, adjoints, rows, cols);

}

}  // namespace chunked_functions
}  // namespace nico
