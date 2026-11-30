#pragma once

//// -------------------------------------------------------------------------------------------------------------
//// Auto-chunking's connection to stan::math. A column vector of var of R rows, R at least the model's chunk
//// size, made by a function that works row by row, is held as that function and its operands: none of its R
//// vars exists. A function that sums rows (a density, sum) of such a call is closed through the copy of
//// nico_reduce_sum_static, on reduce_sum_static's pieces; one row read is the closing of that row. Inside a
//// piece every function is Stan's own (or nico's own), on the piece's rows only, and every buffer of the piece
//// is on the piece's own tape. No held vector is ever made whole: a reader with no route here (e.g. a function
//// whose rows depend on other rows, whose route is the copy of nico_map_rect) gets no elements and is counted.
////
//// The first header of every auto-chunking build (-include): the storage is specialised before any column vector
//// of var exists, and the entry points the hooks call are declared before any Stan header.
//// -------------------------------------------------------------------------------------------------------------

#include <NicoStan/auto_chunking_in_var/connection_storage.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <ostream>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>
#include <stdexcept>
#if defined(__linux__)
#include <pthread.h>
#endif

#include <NicoStan/auto_chunking_in_var/entry_points_of_the_connection.hpp>

#include <stan/math/prim/meta.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/sum.hpp>
#include <stan/math/rev/functor/partials_propagator.hpp>
#include <stan/math/prim/err/check_size_match.hpp>
#include <stan/math/prim/fun/to_ref.hpp>

namespace nico {
namespace chunked_var {

using stan::math::var;
using var_vector = Eigen::Matrix<var, -1, 1>;
using var_vector_storage = Eigen::DenseStorage<var, -1, -1, 1, var_vector::Options>;
static_assert(sizeof(var_vector) == sizeof(var_vector_storage), "a column vector of var is its storage only");

inline var_vector_storage& storage_of(var_vector& v) {

      return reinterpret_cast<var_vector_storage&>(v);

}
inline const var_vector_storage& storage_of(const var_vector& v) {

      return reinterpret_cast<const var_vector_storage&>(v);

}
using var_matrix = Eigen::Matrix<var, -1, -1>;
using var_matrix_storage = Eigen::DenseStorage<var, -1, -1, -1,
                                               var_matrix::Options>;
static_assert(sizeof(var_matrix) == sizeof(var_matrix_storage), "a matrix of var is its storage only");
using var_row_vector = Eigen::Matrix<var, 1, -1>;
using var_row_vector_storage = Eigen::DenseStorage<var, -1, 1, -1,
                                                   var_row_vector::Options>;
static_assert(sizeof(var_row_vector) == sizeof(var_row_vector_storage),
              "a row vector of var is its storage only");

inline var_matrix_storage& storage_of(var_matrix& m) {

      return reinterpret_cast<var_matrix_storage&>(m);

}
inline const var_matrix_storage& storage_of(const var_matrix& m) {

      return reinterpret_cast<const var_matrix_storage&>(m);

}
inline var_row_vector_storage& storage_of(var_row_vector& v) {

      return reinterpret_cast<var_row_vector_storage&>(v);

}
inline const var_row_vector_storage& storage_of(const var_row_vector& v) {

      return reinterpret_cast<const var_row_vector_storage&>(v);

}

////
//// ---- N and N_chunks are given (nothing is decided here); the counts of the closings and of the reads -------
////
inline int N_of_the_model = 0;
inline int N_chunks_of_the_model = 1;
inline thread_local double number_chunked = 0;
//// reads whose route is not written yet (a held vector read raw, a made vector of R rows the tape does not own)
inline thread_local double number_without_a_route = 0;
//// operands that are expressions of var (an index, a transpose, ...): their vars copied to the arena whole
inline thread_local double number_copied_whole = 0;

//// the model's chunk size, ceiling(N / N_chunks)
inline Eigen::Index chunk_size_of_the_model() {

      return (static_cast<Eigen::Index>(N_of_the_model) + N_chunks_of_the_model - 1) / N_chunks_of_the_model;

}
//// a container of R rows is cut when R is at least the model's chunk size; N_chunks = 1 cuts nothing
inline bool is_cut(Eigen::Index R) {

      return N_chunks_of_the_model > 1 && N_of_the_model > 0 && R > 1 && R >= chunk_size_of_the_model();

}
//// its chunk size, ceiling(R / N_chunks): the pieces are then reduce_sum_static's
inline int chunk_size_of(Eigen::Index R) {

      return static_cast<int>((R + N_chunks_of_the_model - 1) / N_chunks_of_the_model);

}

////
//// ---- The piece being run: inside it every function is Stan's own, on the piece's rows -----------------------
////
inline thread_local int depth_of_the_pieces = 0;
inline thread_local unsigned long long number_of_the_piece = 0;

struct piece_scope {

      piece_scope() { ++depth_of_the_pieces; ++number_of_the_piece; }
      ~piece_scope() { --depth_of_the_pieces; ++number_of_the_piece; }
      piece_scope(const piece_scope&) = delete;
      piece_scope& operator=(const piece_scope&) = delete;

};
inline bool inside_a_piece() {

      return depth_of_the_pieces > 0;

}
//// a held container's rows made outside a piece (a writer's, a gather's, a view's few values): every function
//// inside is Stan's own, as in a piece; the piece's number is kept, so rows made in a piece are its own still
struct making_the_rows_scope {

      making_the_rows_scope() { ++depth_of_the_pieces; }
      ~making_the_rows_scope() { --depth_of_the_pieces; }
      making_the_rows_scope(const making_the_rows_scope&) = delete;
      making_the_rows_scope& operator=(const making_the_rows_scope&) = delete;

};
//// a walk of a held container's values only (rank, sort_indices, max, min), one piece at a time: each piece
//// of the walk its own number, so that the numbers a state made in it are read again by its other readers in
//// that piece
inline thread_local int depth_of_the_walks_of_numbers = 0;
inline thread_local unsigned long long number_of_the_walk = 0;

struct walk_of_numbers_scope {

      walk_of_numbers_scope() { ++depth_of_the_walks_of_numbers; ++number_of_the_walk; }
      ~walk_of_numbers_scope() { --depth_of_the_walks_of_numbers; ++number_of_the_walk; }
      walk_of_numbers_scope(const walk_of_numbers_scope&) = delete;
      walk_of_numbers_scope& operator=(const walk_of_numbers_scope&) = delete;

};
//// the depth of the current tape (0: the main tape; one more inside each nest)
inline std::size_t depth_of_the_tape() {

      return stan::math::ChainableStack::instance_->nested_var_stack_sizes_.size();

}
//// how many times the tape at each depth (0 to 63) has been recovered on this thread: a nest at its end, or the
//// whole tape; counted by a small object registered with that tape, which the recovery deletes
inline constexpr std::size_t depths_of_the_tape_counted = 64;
inline thread_local unsigned long long recoveries_of_the_tape_at[depths_of_the_tape_counted] = {};

//// whether the tape at each depth is watched now (by one watch, until it is recovered)
inline thread_local bool watched_at[depths_of_the_tape_counted] = {};

struct watch_of_the_tape : public stan::math::chainable_alloc {

      const std::size_t depth_;

      explicit watch_of_the_tape(std::size_t depth) : depth_(depth) {}
      ~watch_of_the_tape() {

            ++recoveries_of_the_tape_at[depth_];
            watched_at[depth_] = false;

      }

};
//// the tape at depth watched: one watch counts its recovery for every reader made on it
inline void watch_the_tape_at(std::size_t depth) {

      if (watched_at[depth]) return;
      watched_at[depth] = true;
      new watch_of_the_tape(depth);

}

////
//// ---- The outer vars a closing's piece reads: copies on the piece's own tape, as reduce_sum's deep copies ----
////
//// an outer var and its copy on the piece's tape
struct leaf_binding {

      stan::math::vari* outer;
      stan::math::vari* local;

};
//// the slot of a shared outer var and its copy on the piece's tape
struct shared_binding {

      std::size_t slot;
      stan::math::vari* local;

};
struct bindings_of_the_closing {

      //// the rows cut, read by the current piece (chunk-sized; the capacity is kept from piece to piece)
      std::vector<leaf_binding> cut_;
      //// the shared vars, the same in every piece (one slot each), their copies in the current piece, and the
      //// sum of their copies' adjoints over the pieces
      std::vector<stan::math::vari*> shared_outer_;
      std::vector<shared_binding> shared_of_the_piece_;
      std::vector<double> accumulated_;
      //// the depth of the piece's own tape: a read in a nest inside the piece gets a copy of its own, not bound
      //// (the nest's tape is recovered at its end, before the piece is swept)
      std::size_t depth_ = 0;

};
//// the bindings of the closing whose piece runs now on this thread (none: an outer var is read as it is)
inline thread_local bindings_of_the_closing* bindings_of_the_piece = nullptr;

//// a copy of an outer var on the current tape, a leaf of it (deep_copy_vars's own copy)
inline var copy_on_the_piece(const var& outer) {

      return var(new stan::math::vari(outer.val(), false));

}
//// n outer vars from first as a piece reads them: inside a closing's piece, copies on the piece's tape, each
//// bound to its outer var; else the vars themselves
inline Eigen::Map<const var_vector> outer_rows_of_the_piece(const var* first,
                                                            Eigen::Index n) {

      bindings_of_the_closing* b = bindings_of_the_piece;
      if (b == nullptr) return Eigen::Map<const var_vector>(first, n);
      const bool bound = depth_of_the_tape() == b->depth_;
      var* copies = stan::math::ChainableStack::instance_->memalloc_.alloc_array<var>(n);
      for (Eigen::Index i = 0; i < n; ++i) {
            copies[i] = copy_on_the_piece(first[i]);
            if (bound) b->cut_.push_back({first[i].vi_, copies[i].vi_});
      }
      return Eigen::Map<const var_vector>(copies, n);

}
//// rows [begin, begin + n) of every column of an outer matrix of C columns (column-major from first, its columns
//// stride apart) as a piece reads them, in one block of n * C, local index (r - begin) + c * n
inline Eigen::Map<const var_vector> outer_block_of_the_piece(const var* first,
                                                             Eigen::Index stride,
                                                             Eigen::Index begin,
                                                             Eigen::Index n,
                                                             Eigen::Index C) {

      if (C == 1) return outer_rows_of_the_piece(first + begin, n);
      var* block = stan::math::ChainableStack::instance_->memalloc_.alloc_array<var>(n * C);
      for (Eigen::Index c = 0; c < C; ++c) {
            Eigen::Map<const var_vector> column = outer_rows_of_the_piece(first + begin + c * stride, n);
            std::copy(column.data(), column.data() + n, block + c * n);
      }
      return Eigen::Map<const var_vector>(block, n * C);

}
//// the outer vars vars[idx[0]], ..., vars[idx[n - 1]] as a piece reads them, written into out (a row gathered
//// by several pieces gets each piece's part, scaled: their sum is the row's adjoint)
inline void outer_rows_at_of_the_piece(const var* vars,
                                       const int* idx,
                                       Eigen::Index n,
                                       var* out) {

      bindings_of_the_closing* b = bindings_of_the_piece;
      if (b == nullptr) {
            for (Eigen::Index i = 0; i < n; ++i) out[i] = vars[idx[i]];
            return;
      }
      const bool bound = depth_of_the_tape() == b->depth_;
      for (Eigen::Index i = 0; i < n; ++i) {
            out[i] = copy_on_the_piece(vars[idx[i]]);
            if (bound) b->cut_.push_back({vars[idx[i]].vi_, out[i].vi_});
      }

}
//// a shared outer var as a piece reads it: inside a closing's piece, a copy on the piece's tape, whose adjoint
//// is summed over the pieces and scaled once after them all (reduce_sum's shared arguments); else itself
inline var outer_var_of_the_piece(const var& outer) {

      bindings_of_the_closing* b = bindings_of_the_piece;
      if (b == nullptr) return outer;
      if (depth_of_the_tape() != b->depth_) return copy_on_the_piece(outer);
      std::size_t slot = 0;
      while (slot < b->shared_outer_.size() && b->shared_outer_[slot] != outer.vi_) ++slot;
      if (slot == b->shared_outer_.size()) {
            b->shared_outer_.push_back(outer.vi_);
            b->accumulated_.push_back(0.0);
      }
      var local = copy_on_the_piece(outer);
      b->shared_of_the_piece_.push_back({slot, local.vi_});
      return local;

}

//// n shared outer vars from first as a piece reads them, written into out: inside a closing's piece, copies on
//// the piece's tape whose adjoints are summed over the pieces and scaled once (one slot each, found once per
//// block: the block keeps its slots in order from piece to piece); else the vars themselves
inline void outer_vars_of_the_piece(const var* first,
                                    Eigen::Index n,
                                    var* out) {

      bindings_of_the_closing* b = bindings_of_the_piece;
      if (b == nullptr) {
            std::copy(first, first + n, out);
            return;
      }
      if (depth_of_the_tape() != b->depth_) {
            for (Eigen::Index i = 0; i < n; ++i) out[i] = copy_on_the_piece(first[i]);
            return;
      }
      if (n <= 0) return;
      std::size_t slot = 0;
      while (slot < b->shared_outer_.size() && b->shared_outer_[slot] != first[0].vi_) ++slot;
      bool in_order = slot + static_cast<std::size_t>(n) <= b->shared_outer_.size();
      for (Eigen::Index i = 1; in_order && i < n; ++i) in_order = b->shared_outer_[slot + i] == first[i].vi_;
      if (!in_order) {
            slot = b->shared_outer_.size();
            for (Eigen::Index i = 0; i < n; ++i) {
                  b->shared_outer_.push_back(first[i].vi_);
                  b->accumulated_.push_back(0.0);
            }
      }
      for (Eigen::Index i = 0; i < n; ++i) {
            out[i] = copy_on_the_piece(first[i]);
            b->shared_of_the_piece_.push_back({slot + static_cast<std::size_t>(i), out[i].vi_});
      }

}

////
//// ---- A held vector: its rows made on the current tape, once per piece (shared by the piece's readers) ------
////
struct chunked_state : public stan::math::chainable_alloc {

      const Eigen::Index rows_;
      //// (a matrix's columns: a piece is its rows of every column, local index (r - begin) + c * n)
      const Eigen::Index cols_;

      explicit chunked_state(Eigen::Index rows) : rows_(rows), cols_(1) {}
      chunked_state(Eigen::Index rows,
                    Eigen::Index cols) : rows_(rows), cols_(cols) {}

      //// rows [begin, begin + n) of every column as vars on the current tape, in a buffer of that tape: a piece
      //// (or a nest) inside the piece makes its own, and the buffer of the piece outside it is never written
      //// again; the last rows made are read again only on the same tape, not recovered since (never by a nest
      //// beside it)
      Eigen::Map<const var_vector> rows_in(Eigen::Index begin,
                                           Eigen::Index n) {

            if (vars_ != nullptr) return outer_block_of_the_piece(vars_, rows_, begin, n, cols_);
            auto* const instance = stan::math::ChainableStack::instance_;
            const std::size_t depth = instance->nested_var_stack_sizes_.size();
            const void* stack = instance;
            const Eigen::Index count = n * cols_;
            if (depth >= depths_of_the_tape_counted) {
                  var* made = instance->memalloc_.alloc_array<var>(count);
                  making_the_rows_scope making;
                  make_rows(begin, n, made);
                  made_ = nullptr;
                  return Eigen::Map<const var_vector>(made, count);
            }
            if (made_ == nullptr || made_on_ != stack || made_in_ != number_of_the_piece || made_depth_ != depth
                || made_after_ != recoveries_of_the_tape_at[depth] || made_begin_ != begin || made_n_ != n) {
                  var* made = nullptr;
                  const bool this_piece = table_is_of_this_piece(stack, depth);
                  const range_made* within = this_piece ? range_holding(begin, n) : nullptr;
                  if (within != nullptr) {
                        //// (rows made already in one range of the piece: read where they lie)
                        if (cols_ == 1) {
                              made_ = within->first + (begin - within->begin);
                        } else {
                              made = instance->memalloc_.alloc_array<var>(count);
                              const var* from = within->first + (begin - within->begin);
                              for (Eigen::Index c = 0; c < cols_; ++c) {
                                    std::copy(from + c * within->n, from + c * within->n + n, made + c * n);
                              }
                              made_ = made;
                        }
                  } else if (this_piece && (number_in_the_table_ > 0 || overlaps_a_range(begin, n))) {
                        //// (rows of the piece made already: read through the table, the others made by index)
                        made = instance->memalloc_.alloc_array<var>(count);
                        int* rows = instance->memalloc_.alloc_array<int>(n);
                        for (Eigen::Index i = 0; i < n; ++i) rows[i] = static_cast<int>(begin + i);
                        making_the_rows_scope making;
                        rows_at(rows, n, made);
                        made_ = made;
                  } else {
                        made = instance->memalloc_.alloc_array<var>(count);
                        {
                              making_the_rows_scope making;
                              make_rows(begin, n, made);
                        }
                        put_in_the_table(stack, depth, begin, n, made);
                        made_ = made;
                  }
                  watch_the_tape_at(depth);
                  made_on_ = stack;
                  made_in_ = number_of_the_piece;
                  made_depth_ = depth;
                  made_after_ = recoveries_of_the_tape_at[depth];
                  made_begin_ = begin;
                  made_n_ = n;
            }
            return Eigen::Map<const var_vector>(made_, count);

      }
      //// the rows idx[0], ..., idx[n - 1] (from 0) of every column as vars on the current tape, written into out
      //// (n * cols_ of them, local index i + c * n); a row read again on the same tape, in the same piece, by
      //// any reader and in any call, is the vars made the first time (each row of a held container is made once
      //// in a piece; a parameter's vars are read where they lie)
      void rows_at(const int* idx,
                   Eigen::Index n,
                   var* out) {

            auto* const instance = stan::math::ChainableStack::instance_;
            const std::size_t depth = instance->nested_var_stack_sizes_.size();
            if (vars_ != nullptr || n <= 0 || depth >= depths_of_the_tape_counted) {
                  make_rows_at(idx, n, out);
                  return;
            }
            const void* stack = instance;
            start_the_table_of_this_piece(stack, depth);
            room_in_the_table_for(n);
            //// (the rows not made yet, each once: a row asked twice in the call is made once)
            auto& memory = instance->memalloc_;
            int* missing = memory.alloc_array<int>(n);
            Eigen::Index m = 0;
            for (Eigen::Index i = 0; i < n; ++i) {
                  if (range_of(idx[i]) != nullptr) continue;
                  row_made& entry = entry_of(idx[i]);
                  if (entry.stamp != stamp_) {
                        entry.row = idx[i];
                        entry.stamp = stamp_;
                        entry.first = nullptr;
                        missing[m++] = idx[i];
                        ++number_in_the_table_;
                  }
            }
            if (m > 0) {
                  var* made = memory.alloc_array<var>(m * cols_);
                  make_rows_at(missing, m, made);
                  for (Eigen::Index j = 0; j < m; ++j) {
                        row_made& entry = entry_of(missing[j]);
                        entry.first = made + j;
                        entry.stride = m;
                  }
            }
            for (Eigen::Index i = 0; i < n; ++i) {
                  const var* first;
                  Eigen::Index stride;
                  if (const range_made* range = range_of(idx[i])) {
                        first = range->first + (idx[i] - range->begin);
                        stride = range->n;
                  } else {
                        const row_made& entry = entry_of(idx[i]);
                        if (entry.first == nullptr) {
                              throw std::logic_error("a row of a held container read while it is being made");
                        }
                        first = entry.first;
                        stride = entry.stride;
                  }
                  for (Eigen::Index c = 0; c < cols_; ++c) out[i + c * n] = first[c * stride];
            }

      }
      //// the values k, ..., k + n - 1 by the state's own column-major index (k = r + c * rows_), written into
      //// out: each run within one column is that column's rows (a state has rows_ >= 1: it is made only for a
      //// container of rows to cut, or as a view of at least one of its values)
      void values_in(Eigen::Index k,
                     Eigen::Index n,
                     var* out) {

            if (n <= 0) return;
            if (cols_ == 1) {
                  Eigen::Map<const var_vector> block = rows_in(k, n);
                  std::copy(block.data(), block.data() + n, out);
                  return;
            }
            Eigen::Index first = k;
            Eigen::Index left = n;
            while (left > 0) {
                  const Eigen::Index c = first / rows_;
                  const Eigen::Index r = first - c * rows_;
                  const Eigen::Index m = std::min(left, rows_ - r);
                  Eigen::Map<const var_vector> block = rows_in(r, m);
                  std::copy(block.data() + c * m, block.data() + (c + 1) * m, out);
                  first += m;
                  left -= m;
                  out += m;
            }

      }
      //// the values idx[0], ..., idx[n - 1] by the state's own column-major index, written into out (each index
      //// below rows_ * cols_: checked by the indexing function before any value is read)
      void values_at(const int* idx,
                     Eigen::Index n,
                     var* out) {

            making_the_rows_scope making;
            if (cols_ == 1) {
                  rows_at(idx, n, out);
                  return;
            }
            make_values_at(idx, n, out);

      }
      //// rows [begin, begin + n) of every column as numbers (local index i + c * n), in a buffer of the current
      //// tape: a parameter's values read where they lie; in a walk of numbers, the last rows made read again in
      //// the same piece of the walk, on the same tape, not recovered since
      const double* numbers_of_rows(Eigen::Index begin,
                                    Eigen::Index n) {

            auto* const instance = stan::math::ChainableStack::instance_;
            const Eigen::Index count = n * cols_;
            if (vars_ != nullptr) {
                  double* read = instance->memalloc_.alloc_array<double>(count);
                  for (Eigen::Index c = 0; c < cols_; ++c) {
                        for (Eigen::Index i = 0; i < n; ++i) read[i + c * n] = vars_[begin + i + c * rows_].val();
                  }
                  return read;
            }
            const std::size_t depth = instance->nested_var_stack_sizes_.size();
            const bool kept = depth_of_the_walks_of_numbers > 0 && depth < depths_of_the_tape_counted;
            if (kept && numbers_ != nullptr && numbers_in_ == number_of_the_walk && numbers_on_ == instance
                && numbers_depth_ == depth && numbers_after_ == recoveries_of_the_tape_at[depth]
                && numbers_begin_ == begin && numbers_n_ == n) {
                  return numbers_;
            }
            const double* result = nullptr;
            const bool this_piece = kept && cols_ == 1 && numbers_are_of_this_piece(instance, depth);
            const number_range* within = this_piece ? numbers_range_holding(begin, n) : nullptr;
            if (within != nullptr) {
                  //// (rows made already in one range of the piece of the walk: read where they lie)
                  result = within->first + (begin - within->begin);
            } else if (this_piece && (numbers_in_the_table_ > 0 || overlaps_a_numbers_range(begin, n))) {
                  //// (rows of the piece made already: read through the table, the others made by index)
                  double* made = instance->memalloc_.alloc_array<double>(count);
                  int* rows = instance->memalloc_.alloc_array<int>(n);
                  for (Eigen::Index i = 0; i < n; ++i) rows[i] = static_cast<int>(begin + i);
                  making_the_rows_scope making;
                  numbers_of_rows_at(rows, n, made);
                  result = made;
            } else {
                  double* made = instance->memalloc_.alloc_array<double>(count);
                  {
                        making_the_rows_scope making;
                        make_numbers(begin, n, made);
                  }
                  if (kept && cols_ == 1) put_in_the_numbers(instance, depth, begin, n, made);
                  result = made;
            }
            if (kept) {
                  watch_the_tape_at(depth);
                  numbers_ = result;
                  numbers_in_ = number_of_the_walk;
                  numbers_on_ = instance;
                  numbers_depth_ = depth;
                  numbers_after_ = recoveries_of_the_tape_at[depth];
                  numbers_begin_ = begin;
                  numbers_n_ = n;
            }
            return result;

      }
      //// the values k, ..., k + n - 1 by the state's own column-major index as numbers, written into out (each
      //// run within one column that column's rows, as values_in reads them)
      void numbers_in(Eigen::Index k,
                      Eigen::Index n,
                      double* out) {

            if (n <= 0) return;
            if (cols_ == 1) {
                  const double* rows = numbers_of_rows(k, n);
                  std::copy(rows, rows + n, out);
                  return;
            }
            Eigen::Index first = k;
            Eigen::Index left = n;
            while (left > 0) {
                  const Eigen::Index c = first / rows_;
                  const Eigen::Index r = first - c * rows_;
                  const Eigen::Index m = std::min(left, rows_ - r);
                  const double* rows = numbers_of_rows(r, m);
                  std::copy(rows + c * m, rows + (c + 1) * m, out);
                  first += m;
                  left -= m;
                  out += m;
            }

      }
      //// the values idx[0], ..., idx[n - 1] by the state's own column-major index as numbers, written into out
      void numbers_at(const int* idx,
                      Eigen::Index n,
                      double* out) {

            if (n <= 0) return;
            if (vars_ != nullptr) {
                  for (Eigen::Index i = 0; i < n; ++i) out[i] = vars_[idx[i]].val();
                  return;
            }
            making_the_rows_scope making;
            if (cols_ == 1) {
                  numbers_of_rows_at(idx, n, out);
                  return;
            }
            make_numbers_at(idx, n, out);

      }
      //// the vars of a parameter vector (they exist already), or nullptr
      const var* vars_of_a_parameter() const { return vars_; }
      //// the state whose values these are, in the same column-major order (a view's source, else itself)
      virtual chunked_state* source_of_the_values() { return this; }

 protected:

      const var* vars_ = nullptr;
      virtual void make_rows(Eigen::Index begin,
                             Eigen::Index n,
                             var* out) = 0;
      virtual void make_rows_at(const int* idx,
                                Eigen::Index n,
                                var* out) = 0;
      //// the values idx[0], ..., idx[n - 1] by the state's own column-major index, of a state of several
      //// columns, written into out: every column of the rows asked made, as rows_at makes them, and the values
      //// asked kept (a state whose values can be read one by one makes only those)
      virtual void make_values_at(const int* idx,
                                  Eigen::Index n,
                                  var* out) {

            int* rows = stan::math::ChainableStack::instance_->memalloc_.alloc_array<int>(n);
            for (Eigen::Index i = 0; i < n; ++i) rows[i] = idx[i] % static_cast<int>(rows_);
            var* every_column = stan::math::ChainableStack::instance_->memalloc_.alloc_array<var>(n * cols_);
            rows_at(rows, n, every_column);
            for (Eigen::Index i = 0; i < n; ++i) out[i] = every_column[i + (idx[i] / rows_) * n];

      }
      //// rows [begin, begin + n) of every column as numbers (local index i + c * n): by default the values of
      //// the vars rows_in makes (a state that can make its numbers with no var makes them so)
      virtual void make_numbers(Eigen::Index begin,
                                Eigen::Index n,
                                double* out) {

            Eigen::Map<const var_vector> rows = rows_in(begin, n);
            for (Eigen::Index i = 0; i < n * cols_; ++i) out[i] = rows.coeff(i).val();

      }
      //// the values idx[0], ..., idx[n - 1] by the state's own column-major index as numbers: by default the
      //// values of the vars values_at makes
      virtual void make_numbers_at(const int* idx,
                                   Eigen::Index n,
                                   double* out) {

            var* read = stan::math::ChainableStack::instance_->memalloc_.alloc_array<var>(n);
            values_at(idx, n, read);
            for (Eigen::Index i = 0; i < n; ++i) out[i] = read[i].val();

      }

 private:

      //// (the rows made on this tape in this piece by index, by row: where the value of its first column is, and
      //// the step to the next column's; an entry of an earlier piece has an earlier stamp; at most half the
      //// table is used, its room kept from piece to piece)
      struct row_made {

            int row;
            std::uint32_t stamp;
            const var* first;
            Eigen::Index stride;

      };
      //// (the rows made on this tape in this piece by range: the first row, how many, and where the value of the
      //// first row's first column is, the columns n apart)
      struct range_made {

            Eigen::Index begin;
            Eigen::Index n;
            const var* first;

      };
      static constexpr int ranges_kept = 4;
      std::vector<row_made> table_;
      Eigen::Index size_of_the_table_ = 0;
      Eigen::Index number_in_the_table_ = 0;
      std::uint32_t stamp_ = 0;
      range_made ranges_[ranges_kept];
      int number_of_ranges_ = 0;
      const void* gathered_on_ = nullptr;
      unsigned long long gathered_in_ = 0;
      std::size_t gathered_depth_ = 0;
      unsigned long long gathered_after_ = 0;

      bool table_is_of_this_piece(const void* stack,
                                  std::size_t depth) const {

            return gathered_on_ == stack && gathered_in_ == number_of_the_piece && gathered_depth_ == depth
                   && gathered_after_ == recoveries_of_the_tape_at[depth];

      }
      //// (a new piece, tape or depth: an empty table)
      void start_the_table_of_this_piece(const void* stack,
                                         std::size_t depth) {

            if (table_is_of_this_piece(stack, depth)) return;
            watch_the_tape_at(depth);
            gathered_on_ = stack;
            gathered_in_ = number_of_the_piece;
            gathered_depth_ = depth;
            gathered_after_ = recoveries_of_the_tape_at[depth];
            number_in_the_table_ = 0;
            number_of_ranges_ = 0;
            if (++stamp_ == 0) {
                  for (row_made& entry : table_) entry.stamp = 0;
                  stamp_ = 1;
            }

      }
      //// the range of the piece row r was made in, or none
      const range_made* range_of(int r) const {

            for (int j = 0; j < number_of_ranges_; ++j) {
                  if (r >= ranges_[j].begin && r < ranges_[j].begin + ranges_[j].n) return &ranges_[j];
            }
            return nullptr;

      }
      //// the range of the piece rows [begin, begin + n) were all made in, or none
      const range_made* range_holding(Eigen::Index begin,
                                      Eigen::Index n) const {

            for (int j = 0; j < number_of_ranges_; ++j) {
                  const range_made& range = ranges_[j];
                  if (begin >= range.begin && begin + n <= range.begin + range.n) return &range;
            }
            return nullptr;

      }
      bool overlaps_a_range(Eigen::Index begin,
                            Eigen::Index n) const {

            for (int j = 0; j < number_of_ranges_; ++j) {
                  if (begin < ranges_[j].begin + ranges_[j].n && ranges_[j].begin < begin + n) return true;
            }
            return false;

      }
      //// the entry of row r: its own, or the empty one where it goes
      row_made& entry_of(int r) {

            const Eigen::Index mask = size_of_the_table_ - 1;
            Eigen::Index k = static_cast<Eigen::Index>((static_cast<std::uint64_t>(static_cast<std::uint32_t>(r))
                                                        * 0x9E3779B97F4A7C15ULL) >> 32) & mask;
            while (table_[k].stamp == stamp_ && table_[k].row != r) k = (k + 1) & mask;
            return table_[k];

      }
      //// room for n more rows, the table at most half full: a larger table, the rows of the piece in it again
      void room_in_the_table_for(Eigen::Index n) {

            const Eigen::Index needed = 2 * (number_in_the_table_ + n);
            if (needed <= size_of_the_table_) return;
            Eigen::Index size = 4;
            while (size < needed) size *= 2;
            std::vector<row_made> before(static_cast<std::size_t>(size), row_made{0, 0, nullptr, 0});
            before.swap(table_);
            size_of_the_table_ = size;
            for (const row_made& entry : before) {
                  if (entry.stamp == stamp_) entry_of(entry.row) = entry;
            }

      }
      //// rows [begin, begin + n) made by range, put in the table of the piece
      void put_in_the_table(const void* stack,
                            std::size_t depth,
                            Eigen::Index begin,
                            Eigen::Index n,
                            const var* made) {

            start_the_table_of_this_piece(stack, depth);
            if (number_of_ranges_ < ranges_kept) {
                  ranges_[number_of_ranges_++] = range_made{begin, n, made};
                  return;
            }
            room_in_the_table_for(n);
            for (Eigen::Index i = 0; i < n; ++i) {
                  if (range_of(static_cast<int>(begin + i)) != nullptr) continue;
                  row_made& entry = entry_of(static_cast<int>(begin + i));
                  if (entry.stamp == stamp_) continue;
                  entry.row = static_cast<int>(begin + i);
                  entry.stamp = stamp_;
                  entry.first = made + i;
                  entry.stride = n;
                  ++number_in_the_table_;
            }

      }

      //// (the numbers made in this piece of a walk of numbers, of a state of one column, by row: its value; an
      //// entry of an earlier piece has an earlier stamp; at most half the table is used, its room kept from
      //// piece to piece; and by range: the first row, how many, and where the first row's value is)
      struct number_made {

            int row;
            std::uint32_t stamp;
            bool made;
            double value;

      };
      struct number_range {

            Eigen::Index begin;
            Eigen::Index n;
            const double* first;

      };
      std::vector<number_made> numbers_table_;
      Eigen::Index size_of_the_numbers_table_ = 0;
      Eigen::Index numbers_in_the_table_ = 0;
      std::uint32_t numbers_stamp_ = 0;
      number_range numbers_ranges_[ranges_kept];
      int number_of_numbers_ranges_ = 0;
      const void* numbered_on_ = nullptr;
      unsigned long long numbered_in_ = 0;
      unsigned long long numbered_piece_ = 0;
      std::size_t numbered_depth_ = 0;
      unsigned long long numbered_after_ = 0;

      bool numbers_are_of_this_piece(const void* stack,
                                     std::size_t depth) const {

            return numbered_on_ == stack && numbered_in_ == number_of_the_walk
                   && numbered_piece_ == number_of_the_piece && numbered_depth_ == depth
                   && numbered_after_ == recoveries_of_the_tape_at[depth];

      }
      //// (a new piece of a walk, tape or depth: an empty table)
      void start_the_numbers_of_this_piece(const void* stack,
                                           std::size_t depth) {

            if (numbers_are_of_this_piece(stack, depth)) return;
            watch_the_tape_at(depth);
            numbered_on_ = stack;
            numbered_in_ = number_of_the_walk;
            numbered_piece_ = number_of_the_piece;
            numbered_depth_ = depth;
            numbered_after_ = recoveries_of_the_tape_at[depth];
            numbers_in_the_table_ = 0;
            number_of_numbers_ranges_ = 0;
            if (++numbers_stamp_ == 0) {
                  for (number_made& entry : numbers_table_) entry.stamp = 0;
                  numbers_stamp_ = 1;
            }

      }
      //// the range of the piece row r's number was made in, or none
      const number_range* numbers_range_of(int r) const {

            for (int j = 0; j < number_of_numbers_ranges_; ++j) {
                  const number_range& range = numbers_ranges_[j];
                  if (r >= range.begin && r < range.begin + range.n) return &range;
            }
            return nullptr;

      }
      //// the range of the piece rows [begin, begin + n)'s numbers were all made in, or none
      const number_range* numbers_range_holding(Eigen::Index begin,
                                                Eigen::Index n) const {

            for (int j = 0; j < number_of_numbers_ranges_; ++j) {
                  const number_range& range = numbers_ranges_[j];
                  if (begin >= range.begin && begin + n <= range.begin + range.n) return &range;
            }
            return nullptr;

      }
      bool overlaps_a_numbers_range(Eigen::Index begin,
                                    Eigen::Index n) const {

            for (int j = 0; j < number_of_numbers_ranges_; ++j) {
                  const number_range& range = numbers_ranges_[j];
                  if (begin < range.begin + range.n && range.begin < begin + n) return true;
            }
            return false;

      }
      //// the entry of row r's number: its own, or the empty one where it goes
      number_made& number_entry_of(int r) {

            const Eigen::Index mask = size_of_the_numbers_table_ - 1;
            Eigen::Index k = static_cast<Eigen::Index>((static_cast<std::uint64_t>(static_cast<std::uint32_t>(r))
                                                        * 0x9E3779B97F4A7C15ULL) >> 32) & mask;
            while (numbers_table_[k].stamp == numbers_stamp_ && numbers_table_[k].row != r) k = (k + 1) & mask;
            return numbers_table_[k];

      }
      //// room for n more numbers, the table at most half full: a larger table, the numbers of the piece in it
      //// again
      void room_in_the_numbers_for(Eigen::Index n) {

            const Eigen::Index needed = 2 * (numbers_in_the_table_ + n);
            if (needed <= size_of_the_numbers_table_) return;
            Eigen::Index size = 4;
            while (size < needed) size *= 2;
            std::vector<number_made> before(static_cast<std::size_t>(size), number_made{0, 0, false, 0.0});
            before.swap(numbers_table_);
            size_of_the_numbers_table_ = size;
            for (const number_made& entry : before) {
                  if (entry.stamp == numbers_stamp_) number_entry_of(entry.row) = entry;
            }

      }
      //// the numbers of rows [begin, begin + n) made by range, put in the table of the piece of the walk
      void put_in_the_numbers(const void* stack,
                              std::size_t depth,
                              Eigen::Index begin,
                              Eigen::Index n,
                              const double* made) {

            start_the_numbers_of_this_piece(stack, depth);
            if (number_of_numbers_ranges_ < ranges_kept) {
                  numbers_ranges_[number_of_numbers_ranges_++] = number_range{begin, n, made};
                  return;
            }
            room_in_the_numbers_for(n);
            for (Eigen::Index i = 0; i < n; ++i) {
                  if (numbers_range_of(static_cast<int>(begin + i)) != nullptr) continue;
                  number_made& entry = number_entry_of(static_cast<int>(begin + i));
                  if (entry.stamp == numbers_stamp_) continue;
                  entry.row = static_cast<int>(begin + i);
                  entry.stamp = numbers_stamp_;
                  entry.made = true;
                  entry.value = made[i];
                  ++numbers_in_the_table_;
            }

      }
      //// the numbers of rows idx[0], ..., idx[n - 1] of a state of one column, written into out: in a walk of
      //// numbers, a row read again in the same piece of the walk, on the same tape, by any reader, is the number
      //// made the first time (each row made once in a piece of the walk)
      void numbers_of_rows_at(const int* idx,
                              Eigen::Index n,
                              double* out) {

            auto* const instance = stan::math::ChainableStack::instance_;
            const std::size_t depth = instance->nested_var_stack_sizes_.size();
            if (depth_of_the_walks_of_numbers == 0 || depth >= depths_of_the_tape_counted) {
                  make_numbers_at(idx, n, out);
                  return;
            }
            const void* stack = instance;
            start_the_numbers_of_this_piece(stack, depth);
            room_in_the_numbers_for(n);
            //// (the rows not made yet, each once: a row asked twice in the call is made once)
            auto& memory = instance->memalloc_;
            int* missing = memory.alloc_array<int>(n);
            Eigen::Index m = 0;
            for (Eigen::Index i = 0; i < n; ++i) {
                  if (numbers_range_of(idx[i]) != nullptr) continue;
                  number_made& entry = number_entry_of(idx[i]);
                  if (entry.stamp != numbers_stamp_) {
                        entry.row = idx[i];
                        entry.stamp = numbers_stamp_;
                        entry.made = false;
                        missing[m++] = idx[i];
                        ++numbers_in_the_table_;
                  }
            }
            if (m > 0) {
                  double* made = memory.alloc_array<double>(m);
                  make_numbers_at(missing, m, made);
                  for (Eigen::Index j = 0; j < m; ++j) {
                        number_made& entry = number_entry_of(missing[j]);
                        entry.made = true;
                        entry.value = made[j];
                  }
            }
            for (Eigen::Index i = 0; i < n; ++i) {
                  if (const number_range* range = numbers_range_of(idx[i])) {
                        out[i] = range->first[idx[i] - range->begin];
                  } else {
                        const number_made& entry = number_entry_of(idx[i]);
                        if (!entry.made) {
                              throw std::logic_error("a number of a held container read while it is being made");
                        }
                        out[i] = entry.value;
                  }
            }

      }

      //// (the last rows made: on the tape of their piece, gone with it)
      const var* made_ = nullptr;
      const void* made_on_ = nullptr;
      unsigned long long made_in_ = 0;
      std::size_t made_depth_ = 0;
      unsigned long long made_after_ = 0;
      Eigen::Index made_begin_ = -1;
      Eigen::Index made_n_ = -1;
      //// (the last numbers made in a walk of numbers, and where: the piece of the walk, the tape and its depth)
      const double* numbers_ = nullptr;
      unsigned long long numbers_in_ = 0;
      const void* numbers_on_ = nullptr;
      std::size_t numbers_depth_ = 0;
      unsigned long long numbers_after_ = 0;
      Eigen::Index numbers_begin_ = -1;
      Eigen::Index numbers_n_ = -1;

};

//// a parameter vector of R rows read by the deserializer: its vars are the gradient's own, alive for the call
struct leaf_state final : public chunked_state {

      leaf_state(const var* first,
                 Eigen::Index rows) : chunked_state(rows) {

            vars_ = first;

      }
      leaf_state(const var* first,
                 Eigen::Index rows,
                 Eigen::Index cols) : chunked_state(rows, cols) {

            vars_ = first;

      }
      void make_rows_at(const int* idx,
                        Eigen::Index n,
                        var* out) override {

            for (Eigen::Index c = 0; c < cols_; ++c) {
                  outer_rows_at_of_the_piece(vars_ + c * rows_, idx, n, out + c * n);
            }

      }

 protected:

      void make_rows(Eigen::Index begin,
                     Eigen::Index n,
                     var* out) override {

            for (Eigen::Index c = 0; c < cols_; ++c) {
                  std::copy(vars_ + begin + c * rows_, vars_ + begin + c * rows_ + n, out + c * n);
            }

      }

};

//// a held container read in another shape of the same values, column-major order kept (or the first rows * cols
//// of them): rows [b, b + n) of the rows x cols view are, for each column c, the source's values b + c * rows to
//// b + c * rows + n - 1; O(1) in size, no index map; a parameter's vars are the view's vars, read where they lie
struct reshaped_state final : public chunked_state {

      chunked_state* source_;

      reshaped_state(chunked_state* source,
                     Eigen::Index rows,
                     Eigen::Index cols) : chunked_state(rows, cols), source_(source) {

            vars_ = source->vars_of_a_parameter();

      }
      chunked_state* source_of_the_values() override { return source_; }
      void make_rows_at(const int* idx,
                        Eigen::Index n,
                        var* out) override {

            int* shifted = stan::math::ChainableStack::instance_->memalloc_.alloc_array<int>(n);
            for (Eigen::Index c = 0; c < cols_; ++c) {
                  for (Eigen::Index i = 0; i < n; ++i) shifted[i] = idx[i] + static_cast<int>(c * rows_);
                  source_->values_at(shifted, n, out + c * n);
            }

      }
      void make_numbers(Eigen::Index begin,
                        Eigen::Index n,
                        double* out) override {

            for (Eigen::Index c = 0; c < cols_; ++c) source_->numbers_in(begin + c * rows_, n, out + c * n);

      }
      void make_numbers_at(const int* idx,
                           Eigen::Index n,
                           double* out) override {

            source_->numbers_at(idx, n, out);

      }

 protected:

      void make_rows(Eigen::Index begin,
                     Eigen::Index n,
                     var* out) override {

            for (Eigen::Index c = 0; c < cols_; ++c) source_->values_in(begin + c * rows_, n, out + c * n);

      }

};

//// a held container read at its values first, first + stride, ..., first + (rows - 1) * stride, by its own
//// column-major order (a vector's segment: stride 1; a matrix's row: stride its rows); O(1) in size, no index
//// map; a parameter's vars are the view's vars when the stride is 1
struct strided_state final : public chunked_state {

      chunked_state* source_;
      const Eigen::Index first_;
      const Eigen::Index stride_;

      strided_state(chunked_state* source,
                    Eigen::Index first,
                    Eigen::Index stride,
                    Eigen::Index rows) : chunked_state(rows), source_(source), first_(first), stride_(stride) {

            const var* vars = source->vars_of_a_parameter();
            if (vars != nullptr && stride == 1) vars_ = vars + first;

      }
      void make_rows_at(const int* idx,
                        Eigen::Index n,
                        var* out) override {

            int* at = stan::math::ChainableStack::instance_->memalloc_.alloc_array<int>(n);
            for (Eigen::Index i = 0; i < n; ++i) at[i] = static_cast<int>(first_ + idx[i] * stride_);
            source_->values_at(at, n, out);

      }
      void make_numbers(Eigen::Index begin,
                        Eigen::Index n,
                        double* out) override {

            if (stride_ == 1) {
                  source_->numbers_in(first_ + begin, n, out);
                  return;
            }
            int* at = stan::math::ChainableStack::instance_->memalloc_.alloc_array<int>(n);
            for (Eigen::Index i = 0; i < n; ++i) at[i] = static_cast<int>(first_ + (begin + i) * stride_);
            source_->numbers_at(at, n, out);

      }
      void make_numbers_at(const int* idx,
                           Eigen::Index n,
                           double* out) override {

            int* at = stan::math::ChainableStack::instance_->memalloc_.alloc_array<int>(n);
            for (Eigen::Index i = 0; i < n; ++i) at[i] = static_cast<int>(first_ + idx[i] * stride_);
            source_->numbers_at(at, n, out);

      }

 protected:

      void make_rows(Eigen::Index begin,
                     Eigen::Index n,
                     var* out) override {

            if (stride_ == 1) {
                  source_->values_in(first_ + begin, n, out);
                  return;
            }
            int* at = stan::math::ChainableStack::instance_->memalloc_.alloc_array<int>(n);
            for (Eigen::Index i = 0; i < n; ++i) at[i] = static_cast<int>(first_ + (begin + i) * stride_);
            source_->values_at(at, n, out);

      }

};

//// a held container read at its values idx[0], ..., idx[rows - 1], by its own column-major order (Stan's
//// multi-index): the indices once on the arena, as integers
struct gathered_state final : public chunked_state {

      chunked_state* source_;
      const int* idx_;

      gathered_state(chunked_state* source,
                     const int* idx,
                     Eigen::Index rows) : chunked_state(rows), source_(source), idx_(idx) {}
      void make_rows_at(const int* idx,
                        Eigen::Index n,
                        var* out) override {

            int* at = stan::math::ChainableStack::instance_->memalloc_.alloc_array<int>(n);
            for (Eigen::Index i = 0; i < n; ++i) at[i] = idx_[idx[i]];
            source_->values_at(at, n, out);

      }
      void make_numbers(Eigen::Index begin,
                        Eigen::Index n,
                        double* out) override {

            source_->numbers_at(idx_ + begin, n, out);

      }
      void make_numbers_at(const int* idx,
                           Eigen::Index n,
                           double* out) override {

            int* at = stan::math::ChainableStack::instance_->memalloc_.alloc_array<int>(n);
            for (Eigen::Index i = 0; i < n; ++i) at[i] = idx_[idx[i]];
            source_->numbers_at(at, n, out);

      }

 protected:

      void make_rows(Eigen::Index begin,
                     Eigen::Index n,
                     var* out) override {

            source_->values_at(idx_ + begin, n, out);

      }

};

//// rows first_row, ..., first_row + rows - 1 of columns first_col, ..., first_col + cols - 1 of a held matrix
//// of R rows (or of its columns columns[0], ..., columns[cols - 1], from 0, when columns is not nullptr), by its
//// source's column-major order: a view, O(1) in size (O(cols) with a list of columns)
struct block_state final : public chunked_state {

      chunked_state* source_;
      const Eigen::Index first_row_;
      const Eigen::Index R_;
      const Eigen::Index first_col_;
      const int* columns_;

      block_state(chunked_state* source,
                  Eigen::Index first_row,
                  Eigen::Index R,
                  Eigen::Index rows,
                  Eigen::Index cols,
                  Eigen::Index first_col,
                  const int* columns) : chunked_state(rows, cols), source_(source), first_row_(first_row), R_(R),
                                        first_col_(first_col), columns_(columns) {}

      Eigen::Index first_of_the_column(Eigen::Index c) const {

            return first_row_ + (columns_ != nullptr ? columns_[c] : first_col_ + c) * R_;

      }
      void make_rows_at(const int* idx,
                        Eigen::Index n,
                        var* out) override {

            int* at = stan::math::ChainableStack::instance_->memalloc_.alloc_array<int>(n);
            for (Eigen::Index c = 0; c < cols_; ++c) {
                  const Eigen::Index first = first_of_the_column(c);
                  for (Eigen::Index i = 0; i < n; ++i) at[i] = static_cast<int>(first + idx[i]);
                  source_->values_at(at, n, out + c * n);
            }

      }
      void make_values_at(const int* idx,
                          Eigen::Index n,
                          var* out) override {

            int* at = stan::math::ChainableStack::instance_->memalloc_.alloc_array<int>(n);
            for (Eigen::Index i = 0; i < n; ++i) {
                  const Eigen::Index c = idx[i] / rows_;
                  at[i] = static_cast<int>(first_of_the_column(c) + (idx[i] - c * rows_));
            }
            source_->values_at(at, n, out);

      }
      void make_numbers(Eigen::Index begin,
                        Eigen::Index n,
                        double* out) override {

            for (Eigen::Index c = 0; c < cols_; ++c) {
                  source_->numbers_in(first_of_the_column(c) + begin, n, out + c * n);
            }

      }
      void make_numbers_at(const int* idx,
                           Eigen::Index n,
                           double* out) override {

            int* at = stan::math::ChainableStack::instance_->memalloc_.alloc_array<int>(n);
            for (Eigen::Index i = 0; i < n; ++i) {
                  const Eigen::Index c = idx[i] / rows_;
                  at[i] = static_cast<int>(first_of_the_column(c) + (idx[i] - c * rows_));
            }
            source_->numbers_at(at, n, out);

      }

 protected:

      void make_rows(Eigen::Index begin,
                     Eigen::Index n,
                     var* out) override {

            for (Eigen::Index c = 0; c < cols_; ++c) {
                  source_->values_in(first_of_the_column(c) + begin, n, out + c * n);
            }

      }

};

////
//// ---- The operands of a held call: what one piece reads of each, in buffers of the piece's own tape ----------
////
//// a var vector (or array) of the call's rows: held (its state), or made (its vars borrowed: the arena's own)
struct var_rows {

      chunked_state* state;
      const var* vars;

      Eigen::Map<const var_vector> piece(Eigen::Index begin,
                                         Eigen::Index n) const {

            if (state != nullptr) return state->rows_in(begin, n);
            return outer_rows_of_the_piece(vars + begin, n);

      }
      Eigen::Map<const var_vector> piece_at(const int* idx,
                                            Eigen::Index n) const {

            var* gathered = stan::math::ChainableStack::instance_->memalloc_.alloc_array<var>(n);
            if (state != nullptr) {
                  state->rows_at(idx, n, gathered);
            } else {
                  outer_rows_at_of_the_piece(vars, idx, n, gathered);
            }
            return Eigen::Map<const var_vector>(gathered, n);

      }

};

//// a data vector (or array of reals) of the call's rows, its values in one block: borrowed, never copied
struct data_rows {

      const double* values;

      Eigen::Map<const Eigen::Matrix<double, -1, 1>> piece(Eigen::Index begin,
                                              Eigen::Index n) const {

            return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(values + begin, n);

      }
      Eigen::Map<const Eigen::Matrix<double, -1, 1>> piece_at(const int* idx,
                                                 Eigen::Index n) const {

            double* gathered = stan::math::ChainableStack::instance_->memalloc_.alloc_array<double>(n);
            for (Eigen::Index i = 0; i < n; ++i) gathered[i] = values[idx[i]];
            return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(gathered, n);

      }

};

//// a data expression of the call's rows (Eigen's own, not yet evaluated): kept as the expression, and each
//// piece evaluates its own values of it, in column-major order for a matrix (a plain vector, whatever the
//// expression: a call inside a piece is then never of a new expression type)
template <typename X>
struct data_expression_rows {

      X expression;
      //// (its values, column-major, on the arena, when what it reads is gone before the reverse pass)
      const double* copied = nullptr;

      auto piece(Eigen::Index begin,
                 Eigen::Index n) const {

            if constexpr (X::ColsAtCompileTime == 1 || X::RowsAtCompileTime == 1) {
                  using plain = std::decay_t<decltype(expression.segment(begin, n).eval())>;
                  if (copied != nullptr) return plain(Eigen::Map<const plain>(copied + begin, n));
                  return expression.segment(begin, n).eval();
            } else {
                  using plain = std::decay_t<decltype(expression.reshaped().segment(begin, n).eval())>;
                  if (copied != nullptr) return plain(Eigen::Map<const plain>(copied + begin, n));
                  return expression.reshaped().segment(begin, n).eval();
            }

      }
      Eigen::Map<const Eigen::Matrix<double, -1, 1>> piece_at(const int* idx,
                                                 Eigen::Index n) const {

            double* gathered = stan::math::ChainableStack::instance_->memalloc_.alloc_array<double>(n);
            if (copied != nullptr) {
                  for (Eigen::Index i = 0; i < n; ++i) gathered[i] = copied[idx[i]];
                  return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(gathered, n);
            }
            for (Eigen::Index i = 0; i < n; ++i) {
                  if constexpr (X::ColsAtCompileTime == 1 || X::RowsAtCompileTime == 1) {
                        gathered[i] = expression.coeff(idx[i]);
                  } else {
                        gathered[i] = expression.reshaped().coeff(idx[i]);
                  }
            }
            return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(gathered, n);

      }

};

//// an integer array of the call's rows, borrowed (Stan's integer containers are arrays: the piece's rows are an
//// array of the piece's call, gone with it)
struct int_rows {

      const int* values;
      mutable std::vector<int> of_the_piece;

      const std::vector<int>& piece(Eigen::Index begin,
                                    Eigen::Index n) const {

            of_the_piece.assign(values + begin, values + begin + n);
            return of_the_piece;

      }
      const std::vector<int>& piece_at(const int* idx,
                                       Eigen::Index n) const {

            of_the_piece.resize(n);
            for (Eigen::Index i = 0; i < n; ++i) of_the_piece[i] = values[idx[i]];
            return of_the_piece;

      }

};

//// a var matrix of the call's rows (R x C), cut by rows (a product's left operand): held (a state of R x C), or
//// made (its vars borrowed, column-major, its columns stride apart); each piece the n x C block of its rows
struct var_matrix_rows {

      chunked_state* state;
      const var* vars;
      Eigen::Index stride;
      Eigen::Index C;

      Eigen::Map<const var_matrix> piece(Eigen::Index begin,
                                         Eigen::Index n) const {

            if (state != nullptr) return Eigen::Map<const var_matrix>(state->rows_in(begin, n).data(), n, C);
            return Eigen::Map<const var_matrix>(outer_block_of_the_piece(vars, stride, begin, n, C).data(), n, C);

      }
      Eigen::Map<const var_matrix> piece_at(const int* idx,
                                            Eigen::Index n) const {

            var* gathered = stan::math::ChainableStack::instance_->memalloc_.alloc_array<var>(n * C);
            if (state != nullptr) {
                  state->rows_at(idx, n, gathered);
            } else {
                  for (Eigen::Index c = 0; c < C; ++c) {
                        outer_rows_at_of_the_piece(vars + c * stride, idx, n, gathered + c * n);
                  }
            }
            return Eigen::Map<const var_matrix>(gathered, n, C);

      }

};

//// a data matrix of the call's rows, cut by rows, borrowed where it lies (its own row and column strides)
struct data_matrix_rows {

      const double* values;
      Eigen::Index C;
      Eigen::Index row_stride;
      Eigen::Index col_stride;

      using block = Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::Stride<-1, -1>>;

      block piece(Eigen::Index begin,
                  Eigen::Index n) const {

            return block(values + begin * row_stride,
                         n,
                         C,
                         Eigen::Stride<-1, -1>(col_stride, row_stride));

      }
      //// (the rows gathered into the arena, column-major, given as a map of a plain matrix: the one container
      //// Stan's own functions take as the arena's and read where it lies, with no second copy)
      Eigen::Map<Eigen::Matrix<double, -1, -1>> piece_at(const int* idx,
                                           Eigen::Index n) const {

            double* gathered = stan::math::ChainableStack::instance_->memalloc_.alloc_array<double>(n * C);
            for (Eigen::Index c = 0; c < C; ++c) {
                  for (Eigen::Index i = 0; i < n; ++i) {
                        gathered[i + c * n] = values[idx[i] * row_stride + c * col_stride];
                  }
            }
            return Eigen::Map<Eigen::Matrix<double, -1, -1>>(gathered, n, C);

      }

};

//// (the held state of a container of var, defined below)
template <typename X>
inline chunked_state* held_state_of(const X& x);

//// an Eigen operand of fixed size (it does not grow with N), the same for every piece: data kept as its values
//// (small), a var as its vars, shared, each piece's copies on its tape (reduce_sum's shared arguments)
template <typename X>
struct whole_container {

      using plain = stan::plain_type_t<X>;
      plain value;

      plain piece(Eigen::Index,
                  Eigen::Index) const {

            if constexpr (stan::is_var<stan::scalar_type_t<X>>::value) {
                  plain copies(value.rows(), value.cols());
                  //// (a held value: made through its state, on the piece's tape)
                  chunked_state* state = held_state_of(value);
                  if (state != nullptr) {
                        state->values_in(0, value.size(), copies.data());
                        return copies;
                  }
                  outer_vars_of_the_piece(value.data(), value.size(), copies.data());
                  return copies;
            } else {
                  return value;
            }

      }
      plain piece_at(const int*,
                     Eigen::Index) const {

            return piece(0, 0);

      }

};

//// (defined below) the values of column c of a held matrix of R rows: the column's own state when it is one
//// whole, else a view the tape owns
inline chunked_state* nico_column_of_a_held_matrix(chunked_state* s,
                                                   Eigen::Index R,
                                                   Eigen::Index c);

//// true for one whole column of a matrix of var (Stan's m[:, j])
template <typename X>
struct is_column_of_a_var_matrix : std::false_type {};
template <>
struct is_column_of_a_var_matrix<Eigen::Block<var_matrix, -1, 1, true>> : std::true_type {};
template <>
struct is_column_of_a_var_matrix<Eigen::Block<const var_matrix, -1, 1, true>> : std::true_type {};
template <typename X>
struct is_transpose_of_a_var_vector : std::false_type {};
template <typename V>
struct is_transpose_of_a_var_vector<Eigen::Transpose<V>>
    : std::integral_constant<bool,
                             std::is_same<std::decay_t<V>, var_vector>::value
                                 || std::is_same<std::decay_t<V>, var_row_vector>::value> {};

//// the held state of a column vector, row vector or matrix of var, or of a column of a held matrix (nullptr:
//// made, or another type)
template <typename X>
inline chunked_state* held_state_of(const X& x) {

      if constexpr (std::is_same<X, var_vector>::value || std::is_same<X, var_row_vector>::value
                    || std::is_same<X, var_matrix>::value) {
            return storage_of(x).nico_deferred();
      } else if constexpr (is_column_of_a_var_matrix<X>::value) {
            const var_matrix& m = x.nestedExpression();
            chunked_state* s = storage_of(m).nico_deferred();
            if (s == nullptr) return nullptr;
            //// (the column's own constructor asked the held matrix for its elements once, counted as a read with
            //// no route; this is its route, so that count is taken back)
            number_without_a_route -= 1;
            return nico_column_of_a_held_matrix(s, m.rows(), x.startCol());
      } else if constexpr (is_transpose_of_a_var_vector<X>::value) {
            //// (a transposed vector: the same values, in the same order)
            return storage_of(x.nestedExpression()).nico_deferred();
      } else {
            return nullptr;
      }

}

//// one element of an array as a piece reads it: its vars copies on the piece's tape, each bound to its outer var
//// (an element belongs to one piece only); data as it is
template <typename E>
inline E element_of_the_piece(const E& e) {

      if constexpr (!stan::is_var<stan::scalar_type_t<E>>::value) {
            return e;
      } else if constexpr (stan::is_var<E>::value) {
            return outer_rows_of_the_piece(&e, 1)(0);
      } else if constexpr (stan::is_std_vector<E>::value) {
            E out;
            out.reserve(e.size());
            for (const auto& one : e) out.push_back(element_of_the_piece(one));
            return out;
      } else {
            E out(e.rows(), e.cols());
            if (chunked_state* s = held_state_of(e)) {
                  s->values_in(0, e.size(), out.data());
            } else {
                  Eigen::Map<const var_vector> copies = outer_rows_of_the_piece(e.data(), e.size());
                  std::copy(copies.data(), copies.data() + e.size(), out.data());
            }
            return out;
      }

}

//// an array of the call's rows whose elements are containers of fixed size, cut by its elements (each element
//// whole): the piece's array is kept from piece to piece and its elements assigned again
template <typename E>
struct array_rows {

      const E* elements;
      mutable std::vector<E> of_the_piece;
      //// (the array's own copy when it is gone before the gradient: the same vars, a held element still held)
      std::vector<E> copied;

      const std::vector<E>& piece(Eigen::Index begin,
                                  Eigen::Index n) const {

            const E* from = copied.empty() ? elements : copied.data();
            of_the_piece.resize(n);
            for (Eigen::Index i = 0; i < n; ++i) of_the_piece[i] = element_of_the_piece(from[begin + i]);
            return of_the_piece;

      }
      const std::vector<E>& piece_at(const int* idx,
                                     Eigen::Index n) const {

            const E* from = copied.empty() ? elements : copied.data();
            of_the_piece.resize(n);
            for (Eigen::Index i = 0; i < n; ++i) of_the_piece[i] = element_of_the_piece(from[idx[i]]);
            return of_the_piece;

      }

};

//// an operand of a type whose route is not written yet (a var_value of a matrix, a tuple): a call with one is
//// never taken over (its rows are -2), so its pieces are never read
template <typename X>
struct no_route {

      const X* operand;

      const X& piece(Eigen::Index,
                     Eigen::Index) const {

            number_without_a_route += 1;
            return *operand;

      }
      const X& piece_at(const int*,
                        Eigen::Index) const {

            return piece(0, 0);

      }

};

//// a scalar operand, the same for every piece (a var: shared, its copy on each piece's tape)
template <typename T>
struct whole {

      T value;

      T piece(Eigen::Index,
              Eigen::Index) const {

            if constexpr (stan::is_var<T>::value) {
                  return outer_var_of_the_piece(value);
            } else {
                  return value;
            }

      }
      T piece_at(const int*,
                 Eigen::Index) const {

            return piece(0, 0);

      }

};

//// true when the container's values are one block (an array of scalars, or Eigen's with its elements next to
//// each other)
template <typename X, typename = void>
struct values_in_one_block : std::false_type {};
template <typename X>
struct values_in_one_block<X, std::enable_if_t<stan::is_std_vector<X>::value
                                               && stan::is_stan_scalar<stan::value_type_t<X>>::value>>
    : std::true_type {};
//// (an Eigen vector of inner stride 1, a plain matrix, or a Map of one with no stride: never a block of several
//// columns of a larger matrix, whose columns are apart)
template <typename X>
struct is_map_with_no_stride : std::false_type {};
template <typename P, int O>
struct is_map_with_no_stride<Eigen::Map<P, O, Eigen::Stride<0, 0>>> : std::true_type {};
template <typename X>
struct values_in_one_block<X, std::enable_if_t<stan::is_eigen<X>::value
                                               && (X::Flags & Eigen::DirectAccessBit) != 0
                                               && X::InnerStrideAtCompileTime == 1
                                               && (X::ColsAtCompileTime == 1 || X::RowsAtCompileTime == 1
                                                   || std::is_same<X, typename X::PlainObject>::value
                                                   || is_map_with_no_stride<X>::value)>> : std::true_type {};

//// the stack of this thread, [low, high) (both null when it is not known)
struct stack_of_the_thread {

      const char* low = nullptr;
      const char* high = nullptr;

      stack_of_the_thread() {

#if defined(__linux__)
            pthread_attr_t attributes;
            if (pthread_getattr_np(pthread_self(), &attributes) != 0) return;
            void* address = nullptr;
            std::size_t size = 0;
            if (pthread_attr_getstack(&attributes, &address, &size) == 0) {
                  low = static_cast<const char*>(address);
                  high = low + size;
            }
            pthread_attr_destroy(&attributes);
#endif

      }

};

//// true when p is on the stack of this thread, or the stack is not known
inline bool on_the_stack_of_the_thread(const void* p) {

      static thread_local const stack_of_the_thread stack;
      if (stack.low == nullptr) return true;
      const char* at = static_cast<const char*>(p);
      return at >= stack.low && at < stack.high;

}

template <typename X>
struct is_eigen_map : std::false_type {};
template <typename P, int O, typename S>
struct is_eigen_map<Eigen::Map<P, O, S>> : std::true_type {};
template <typename X>
struct is_eigen_nullary : std::false_type {};
template <typename F, typename P>
struct is_eigen_nullary<Eigen::CwiseNullaryOp<F, P>> : std::true_type {};
template <typename X, typename = void>
struct has_a_nested_expression : std::false_type {};
template <typename X>
struct has_a_nested_expression<X, std::void_t<decltype(std::declval<const X&>().nestedExpression())>>
    : std::true_type {};
template <typename X, typename = void>
struct has_two_operands : std::false_type {};
template <typename X>
struct has_two_operands<X, std::void_t<decltype(std::declval<const X&>().lhs()),
                                       decltype(std::declval<const X&>().rhs())>> : std::true_type {};

//// true when the values a data container (or expression) reads stay where they are until the gradient is done:
//// the arena's (never an array's, whose storage is used again as it grows and shrinks), a map (the model's
//// data), or a container not on this thread's stack (a member of the model); a local or a temporary of the log
//// density is on its stack, and gone before the reverse pass
template <typename X>
inline bool lives_through_the_gradient(const X& x) {

      if constexpr (stan::is_std_vector<X>::value) {
            if (stan::math::ChainableStack::instance_->memalloc_.in_stack(x.data())) return false;
            return !on_the_stack_of_the_thread(&x);
      } else if constexpr (!stan::is_eigen<X>::value) {
            return false;
      } else if constexpr (is_eigen_map<X>::value || is_eigen_nullary<X>::value) {
            return true;
      } else if constexpr (std::is_same<X, typename X::PlainObject>::value) {
            return !on_the_stack_of_the_thread(&x);
      } else if constexpr (has_a_nested_expression<X>::value) {
            return lives_through_the_gradient(x.nestedExpression());
      } else if constexpr (has_two_operands<X>::value) {
            return lives_through_the_gradient(x.lhs()) && lives_through_the_gradient(x.rhs());
      } else if constexpr ((X::Flags & Eigen::DirectAccessBit) != 0) {
            //// (another view of values, as Stan's arena matrix: kept when the arena holds them)
            return stan::math::ChainableStack::instance_->memalloc_.in_stack(x.data());
      } else {
            return false;
      }

}

//// the values of a data container (or expression), column-major, copied to the arena
template <typename T,
          typename X>
inline const T* values_copied_to_the_arena(const X& x) {

      T* copies = stan::math::ChainableStack::instance_->memalloc_.alloc_array<T>(x.size());
      if constexpr (stan::is_std_vector<X>::value) {
            std::copy(x.begin(), x.end(), copies);
      } else {
            Eigen::Map<Eigen::Matrix<T, -1, -1>>(copies, x.rows(), x.cols()) = x;
      }
      number_copied_whole += 1;
      return copies;

}

//// the vars of a made vector, borrowed when the arena owns them (until the reverse pass is done); vars owned by
//// anything else (a local array) are copied to the arena, as Stan's own functions copy their operands' vars, so
//// that the reverse pass reads them after their owner is gone
template <typename X>
inline const var* vars_to_borrow(const X& x) {

      const var* first = nullptr;
      if constexpr (!values_in_one_block<X>::value && stan::is_eigen<X>::value) {
            //// an expression of var: its vars evaluated once into the arena, column-major, as Stan's own
            //// functions take their operands (no var is made)
            using plain = Eigen::Matrix<var, X::RowsAtCompileTime, X::ColsAtCompileTime>;
            var* copies = stan::math::ChainableStack::instance_->memalloc_.alloc_array<var>(x.size());
            Eigen::Map<plain>(copies, x.rows(), x.cols()) = x;
            number_copied_whole += 1;
            return copies;
      }
      if constexpr (values_in_one_block<X>::value) first = x.data();
      //// (no values: nothing is read)
      if (x.size() == 0) return first;
      if (first == nullptr) {
            number_without_a_route += 1;
            return first;
      }
      //// (a std::vector's are copied wherever they lie: its storage is reused as it grows and shrinks, as Stan's
      //// accumulator reuses its buffer after each sum of it)
      if (stan::is_std_vector<X>::value || !stan::math::ChainableStack::instance_->memalloc_.in_stack(first)) {
            const std::size_t n = static_cast<std::size_t>(x.size());
            var* copies = stan::math::ChainableStack::instance_->memalloc_.alloc_array<var>(n);
            std::copy(first, first + n, copies);
            return copies;
      }
      return first;

}

//// what one operand of a call that works value by value is to its pieces: a container of any shape is cut by its
//// values in column-major order (each piece a column of its values, as every such function takes them)
template <typename T>
inline auto hold_matrix_rows(T&& x);

template <typename T>
inline auto hold(const T& x) {

      using X = std::decay_t<T>;
      if constexpr (is_whole_operand<X>::value) {
            return whole_container<typename X::type>{x.x};
      } else if constexpr (is_rows_operand<X>::value) {
            return hold_matrix_rows(x.x);
      } else if constexpr (stan::is_stan_scalar<X>::value) {
            return whole<X>{x};
      } else if constexpr (stan::is_std_vector<X>::value && !stan::is_stan_scalar<stan::value_type_t<X>>::value) {
            //// (each element's values lie in its own storage, gone with the array when the array is a local or a
            //// temporary of the log density: such an array is copied, as its pieces read it in the reverse pass)
            if (x.empty() || lives_through_the_gradient(x)) {
                  return array_rows<stan::value_type_t<X>>{x.data(), {}, {}};
            }
            number_copied_whole += 1;
            return array_rows<stan::value_type_t<X>>{nullptr, {}, x};
      } else if constexpr ((stan::is_eigen<X>::value || stan::is_std_vector<X>::value)
                           && stan::is_var<stan::scalar_type_t<X>>::value) {
            if (chunked_state* s = held_state_of(x)) {
                  return var_rows{nico_reshaped(s, static_cast<Eigen::Index>(x.size()), 1), nullptr};
            }
            return var_rows{nullptr, vars_to_borrow(x)};
      } else if constexpr ((stan::is_eigen<X>::value || stan::is_std_vector<X>::value)
                           && std::is_integral<stan::value_type_t<X>>::value && values_in_one_block<X>::value) {
            //// (a call's pieces read its data again after the log density returns, in the reverse pass: a local
            //// or a temporary of the log density, gone by then, is copied to the arena)
            return int_rows{lives_through_the_gradient(x) ? x.data() : values_copied_to_the_arena<int>(x)};
      } else if constexpr (values_in_one_block<X>::value && std::is_same<stan::value_type_t<X>, double>::value) {
            return data_rows{lives_through_the_gradient(x) ? x.data() : values_copied_to_the_arena<double>(x)};
      } else if constexpr (stan::is_eigen<X>::value && std::is_same<stan::value_type_t<X>, double>::value) {
            if constexpr (std::is_copy_constructible<X>::value) {
                  return data_expression_rows<X>{x,
                                                 lives_through_the_gradient(x)
                                                     ? nullptr
                                                     : values_copied_to_the_arena<double>(x)};
            } else {
                  //// (an expression that owns what it reads and cannot be copied, as Stan's Holder: its values
                  //// once on the arena, column-major, as Stan's multiply does)
                  using plain = Eigen::Matrix<double, X::RowsAtCompileTime, X::ColsAtCompileTime>;
                  const stan::arena_t<plain> values = x;
                  return data_rows{values.data()};
            }
      } else {
            return no_route<X>{&x};
      }

}

//// a data matrix expression of the call's rows (Eigen's own, not yet evaluated), cut by rows: each piece its
//// rows of the expression, evaluated (a plain matrix, whatever the expression)
template <typename X>
struct data_matrix_expression_rows {

      X expression;
      //// (its values, column-major, on the arena, when what it reads is gone before the reverse pass)
      const double* copied = nullptr;

      auto piece(Eigen::Index begin,
                 Eigen::Index n) const {

            using plain = std::decay_t<decltype(expression.middleRows(begin, n).eval())>;
            if (copied != nullptr) {
                  return plain(Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>>(
                      copied + begin, n, expression.cols(), Eigen::OuterStride<>(expression.rows())));
            }
            return expression.middleRows(begin, n).eval();

      }
      Eigen::Map<const Eigen::Matrix<double, -1, -1>> piece_at(const int* idx,
                                                 Eigen::Index n) const {

            const Eigen::Index C = expression.cols();
            const Eigen::Index R = expression.rows();
            double* gathered = stan::math::ChainableStack::instance_->memalloc_.alloc_array<double>(n * C);
            for (Eigen::Index c = 0; c < C; ++c) {
                  for (Eigen::Index i = 0; i < n; ++i) {
                        gathered[i + c * n] = copied != nullptr ? copied[idx[i] + c * R]
                                                                : expression.coeff(idx[i], c);
                  }
            }
            return Eigen::Map<const Eigen::Matrix<double, -1, -1>>(gathered, n, C);

      }

};

//// true when a matrix operand can be cut by its rows here: data of any kind, or var held, or var whose columns
//// each lie in one block, column-major (a matrix, a Map or a block of one)
template <typename X>
inline constexpr bool rows_can_be_cut_v = !stan::is_var<stan::scalar_type_t<X>>::value
                                          || ((X::Flags & Eigen::DirectAccessBit) != 0
                                              && X::InnerStrideAtCompileTime == 1 && !X::IsRowMajor);

//// what a matrix operand cut by its rows is to its pieces (a product's left operand)
template <typename T>
inline auto hold_matrix_rows(T&& x) {

      using X = std::decay_t<T>;
      if constexpr (stan::is_var<stan::scalar_type_t<X>>::value) {
            chunked_state* s = held_state_of(x);
            if (s != nullptr) return var_matrix_rows{nico_reshaped(s, x.rows(), x.cols()), nullptr, 0, x.cols()};
            //// (the vars borrowed where they lie when the arena owns them, until the reverse pass is done; vars
            //// owned by anything else, or not one block of columns, copied to the arena column by column)
            const var* first = nullptr;
            Eigen::Index stride = 0;
            if constexpr (rows_can_be_cut_v<X>) {
                  first = x.data();
                  stride = x.outerStride();
            }
            if (first == nullptr || !stan::math::ChainableStack::instance_->memalloc_.in_stack(first)) {
                  var* copies = stan::math::ChainableStack::instance_->memalloc_.alloc_array<var>(x.size());
                  Eigen::Map<var_matrix>(copies, x.rows(), x.cols()) = x;
                  first = copies;
                  stride = x.rows();
            }
            return var_matrix_rows{nullptr, first, stride, x.cols()};
      } else if constexpr ((X::Flags & Eigen::DirectAccessBit) != 0) {
            //// (a local or a temporary of the log density, gone before the reverse pass: copied to the arena)
            if (!lives_through_the_gradient(x)) {
                  return data_matrix_rows{values_copied_to_the_arena<double>(x), x.cols(), 1, x.rows()};
            }
            return data_matrix_rows{x.data(),
                                    x.cols(),
                                    X::IsRowMajor ? x.outerStride() : x.innerStride(),
                                    X::IsRowMajor ? x.innerStride() : x.outerStride()};
      } else if constexpr (std::is_copy_constructible<X>::value || !std::is_lvalue_reference<T>::value) {
            //// (an expression that owns what it reads, as Stan's Holder does, cannot be copied: it is moved in)
            const double* copied = lives_through_the_gradient(x) ? nullptr
                                                                 : values_copied_to_the_arena<double>(x);
            return data_matrix_expression_rows<X>{std::forward<T>(x), copied};
      } else {
            //// (one that can be neither copied nor moved: its values once on the arena, as Stan's multiply does)
            const stan::arena_t<Eigen::Matrix<double, -1, -1>> values = x;
            return data_matrix_rows{values.data(), values.cols(), values.innerStride(), values.outerStride()};
      }

}

//// a map of a plain container (no stride), the one container Stan's own arena_matrix borrows without a copy: it
//// takes one to be the arena's or the model's data, which outlive the reverse pass
template <typename X>
struct is_map_of_a_plain : std::false_type {};
template <typename P>
struct is_map_of_a_plain<Eigen::Map<P>> : std::is_same<P, stan::plain_type_t<P>> {};
template <typename X>
struct is_transpose_of_a_map_of_a_plain : std::false_type {};
template <typename P>
struct is_transpose_of_a_map_of_a_plain<Eigen::Transpose<P>> : is_map_of_a_plain<std::decay_t<P>> {};

//// the values of a data container, the arena's: borrowed when the arena owns them or when it is a map of a plain
//// container (as Stan borrows one); anything else (a temporary of the statement, an expression of one, a local)
//// copied to the arena once, column-major, as Stan's own functions copy their data operands, so that the pieces
//// of a deferred call read them after their owner is gone
template <typename T, typename X>
inline const T* values_of_the_arena(const X& x) {

      if constexpr (values_in_one_block<X>::value && std::is_same<stan::value_type_t<X>, T>::value) {
            if (lives_through_the_gradient(x)) return x.data();
      }
      if constexpr (is_map_of_a_plain<X>::value) {
            if constexpr (std::is_same<typename X::Scalar, T>::value) return x.data();
      }
      T* copies = stan::math::ChainableStack::instance_->memalloc_.alloc_array<T>(x.size());
      if constexpr (stan::is_std_vector<X>::value) {
            std::copy(x.begin(), x.end(), copies);
      } else {
            Eigen::Map<Eigen::Matrix<T, -1, -1>>(copies, x.rows(), x.cols()) = x;
      }
      return copies;

}

//// what one operand of a deferred call is to its pieces: as hold, with the call's data the arena's (a deferred
//// call's pieces run after its statement, whose temporaries are gone by then)
template <typename T>
inline auto hold_to_defer(const T& x) {

      using X = std::decay_t<T>;
      if constexpr ((stan::is_eigen<X>::value || stan::is_std_vector<X>::value)
                    && std::is_same<stan::value_type_t<X>, double>::value) {
            return data_rows{values_of_the_arena<double>(x)};
      } else if constexpr ((stan::is_eigen<X>::value || stan::is_std_vector<X>::value)
                           && std::is_integral<stan::value_type_t<X>>::value && values_in_one_block<X>::value) {
            return int_rows{values_of_the_arena<int>(x)};
      } else {
            return hold(x);
      }

}

//// the same for a matrix operand cut by its rows (a product's left operand)
template <typename T>
inline auto hold_matrix_rows_to_defer(T&& x) {

      using X = std::decay_t<T>;
      if constexpr (stan::is_var<stan::scalar_type_t<X>>::value) {
            return hold_matrix_rows(std::forward<T>(x));
      } else {
            const double* values = values_of_the_arena<double>(x);
            if constexpr (values_in_one_block<X>::value) {
                  if (values == x.data()) return hold_matrix_rows(std::forward<T>(x));
            }
            return data_matrix_rows{values, x.cols(), 1, x.rows()};
      }

}

////
//// ---- The numbers of a held call's operands: a walk of the values only reads them with no var made ----------
////
//// one piece of an operand as numbers (data as the call reads it, a var's values), and its rows by index; false
//// for an operand whose numbers are not read so (its call then makes its vars, and their values are read)
template <typename Op>
struct numbers_of_the_operand : std::false_type {};
template <>
struct numbers_of_the_operand<var_rows> : std::true_type {

      static Eigen::Map<const Eigen::Matrix<double, -1, 1>> piece(const var_rows& op,
                                                     Eigen::Index begin,
                                                     Eigen::Index n) {

            double* out = stan::math::ChainableStack::instance_->memalloc_.alloc_array<double>(n);
            if (op.state != nullptr) {
                  op.state->numbers_in(begin, n, out);
            } else {
                  for (Eigen::Index i = 0; i < n; ++i) out[i] = op.vars[begin + i].val();
            }
            return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(out, n);

      }
      static Eigen::Map<const Eigen::Matrix<double, -1, 1>> piece_at(const var_rows& op,
                                                        const int* idx,
                                                        Eigen::Index n) {

            double* out = stan::math::ChainableStack::instance_->memalloc_.alloc_array<double>(n);
            if (op.state != nullptr) {
                  op.state->numbers_at(idx, n, out);
            } else {
                  for (Eigen::Index i = 0; i < n; ++i) out[i] = op.vars[idx[i]].val();
            }
            return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(out, n);

      }

};
template <>
struct numbers_of_the_operand<var_matrix_rows> : std::true_type {

      static Eigen::Map<const Eigen::Matrix<double, -1, -1>> piece(const var_matrix_rows& op,
                                                     Eigen::Index begin,
                                                     Eigen::Index n) {

            if (op.state != nullptr) {
                  return Eigen::Map<const Eigen::Matrix<double, -1, -1>>(op.state->numbers_of_rows(begin, n), n, op.C);
            }
            double* out = stan::math::ChainableStack::instance_->memalloc_.alloc_array<double>(n * op.C);
            for (Eigen::Index c = 0; c < op.C; ++c) {
                  const var* column = op.vars + c * op.stride;
                  for (Eigen::Index i = 0; i < n; ++i) out[i + c * n] = column[begin + i].val();
            }
            return Eigen::Map<const Eigen::Matrix<double, -1, -1>>(out, n, op.C);

      }
      static Eigen::Map<const Eigen::Matrix<double, -1, -1>> piece_at(const var_matrix_rows& op,
                                                        const int* idx,
                                                        Eigen::Index n) {

            auto& memory = stan::math::ChainableStack::instance_->memalloc_;
            double* out = memory.alloc_array<double>(n * op.C);
            if (op.state != nullptr) {
                  int* at = memory.alloc_array<int>(n);
                  for (Eigen::Index c = 0; c < op.C; ++c) {
                        const int shift = static_cast<int>(c * op.state->rows_);
                        for (Eigen::Index i = 0; i < n; ++i) at[i] = idx[i] + shift;
                        op.state->numbers_at(at, n, out + c * n);
                  }
            } else {
                  for (Eigen::Index c = 0; c < op.C; ++c) {
                        const var* column = op.vars + c * op.stride;
                        for (Eigen::Index i = 0; i < n; ++i) out[i + c * n] = column[idx[i]].val();
                  }
            }
            return Eigen::Map<const Eigen::Matrix<double, -1, -1>>(out, n, op.C);

      }

};
//// data: its pieces as the call reads them
struct numbers_of_data : std::true_type {

      template <typename Op>
      static decltype(auto) piece(const Op& op,
                                  Eigen::Index begin,
                                  Eigen::Index n) {

            return op.piece(begin, n);

      }
      template <typename Op>
      static decltype(auto) piece_at(const Op& op,
                                     const int* idx,
                                     Eigen::Index n) {

            return op.piece_at(idx, n);

      }

};
template <>
struct numbers_of_the_operand<data_rows> : numbers_of_data {};
template <typename X>
struct numbers_of_the_operand<data_expression_rows<X>> : numbers_of_data {};
template <>
struct numbers_of_the_operand<int_rows> : numbers_of_data {};
template <>
struct numbers_of_the_operand<data_matrix_rows> : numbers_of_data {};
template <typename X>
struct numbers_of_the_operand<data_matrix_expression_rows<X>> : numbers_of_data {};
//// a scalar, the same for every piece: a var's value
template <typename T>
struct numbers_of_the_operand<whole<T>> : std::true_type {

      static double piece(const whole<T>& op,
                          Eigen::Index,
                          Eigen::Index) {

            if constexpr (stan::is_var<T>::value) {
                  return op.value.val();
            } else {
                  return static_cast<double>(op.value);
            }

      }
      static double piece_at(const whole<T>& op,
                             const int*,
                             Eigen::Index) {

            return piece(op, 0, 0);

      }

};
//// a container of fixed size, the same for every piece: its values (a held one's through its state)
template <typename X>
struct numbers_of_the_operand<whole_container<X>> : std::true_type {

      using value_type = typename whole_container<X>::plain;
      using plain = Eigen::Matrix<double, value_type::RowsAtCompileTime, value_type::ColsAtCompileTime>;

      static plain piece(const whole_container<X>& op,
                         Eigen::Index,
                         Eigen::Index) {

            if constexpr (stan::is_var<stan::scalar_type_t<X>>::value) {
                  plain out(op.value.rows(), op.value.cols());
                  if (chunked_state* state = held_state_of(op.value)) {
                        state->numbers_in(0, op.value.size(), out.data());
                  } else {
                        const Eigen::Index count = op.value.size();
                        for (Eigen::Index i = 0; i < count; ++i) out.data()[i] = op.value.data()[i].val();
                  }
                  return out;
            } else {
                  return op.value;
            }

      }
      static plain piece_at(const whole_container<X>& op,
                            const int*,
                            Eigen::Index) {

            return piece(op, 0, 0);

      }

};
template <typename Op>
inline decltype(auto) numbers_piece(const Op& op,
                                    Eigen::Index begin,
                                    Eigen::Index n) {

      return numbers_of_the_operand<Op>::piece(op, begin, n);

}
template <typename Op>
inline decltype(auto) numbers_piece_at(const Op& op,
                                       const int* idx,
                                       Eigen::Index n) {

      return numbers_of_the_operand<Op>::piece_at(op, idx, n);

}

//// a held call's function F with the same function N of its operands' numbers (Eigen's own arithmetic, or Stan's
//// function of a number, as Stan's functions compute the values of their vars)
template <typename F,
          typename N>
struct with_the_numbers {

      F f;
      N n;

      template <typename... A>
      auto operator()(const A&... a) const { return f(a...); }
      template <typename... A>
      auto numbers(const A&... a) const -> decltype(std::declval<const N&>()(a...)) { return n(a...); }

};
template <typename F,
          typename N>
inline with_the_numbers<F, N> with_numbers(const F& f,
                                           const N& n) {

      return {f, n};

}

//// true when F has its function of the operands' numbers, for the numbers of a piece and of rows by index
template <typename F, typename Pieces, typename = void>
struct numbers_of_f : std::false_type {};
template <typename F,
          typename... P>
struct numbers_of_f<F,
                    std::tuple<P...>,
                    std::void_t<decltype(std::declval<const F&>().numbers(std::declval<P>()...))>>
    : std::true_type {};
template <bool every_operand, typename F, typename... Ops>
struct numbers_of_the_call_of : std::false_type {};
template <typename Op>
using numbers_piece_t = decltype(numbers_piece(std::declval<const Op&>(), 0, 0));
template <typename Op>
using numbers_piece_at_t = decltype(numbers_piece_at(std::declval<const Op&>(), nullptr, 0));
template <typename F,
          typename... Ops>
struct numbers_of_the_call_of<true, F, Ops...>
    : std::integral_constant<bool,
                             numbers_of_f<F, std::tuple<numbers_piece_t<Ops>...>>::value
                                 && numbers_of_f<F, std::tuple<numbers_piece_at_t<Ops>...>>::value> {};
template <typename F, typename... Ops>
inline constexpr bool numbers_of_the_call_v
    = numbers_of_the_call_of<(numbers_of_the_operand<Ops>::value && ...), F, Ops...>::value;

//// the numbers of a piece's result of n rows written into out (as write_vars writes its vars)
template <typename T>
inline void write_numbers(const T& result,
                          Eigen::Index n,
                          double* out) {

      if constexpr (stan::is_eigen_matrix_dynamic<T>::value) {
            Eigen::Map<Eigen::Matrix<double, -1, -1>>(out, n, result.cols()) = result;
      } else if constexpr (stan::is_eigen_row_vector<T>::value) {
            Eigen::Map<Eigen::Matrix<double, 1, -1>>(out, n) = result;
      } else {
            Eigen::Map<Eigen::Matrix<double, -1, 1>>(out, n) = result;
      }

}

//// a piece's numbers of one operand written into out
template <typename P>
inline void write_numbers_of_the_values(const P& values,
                                        Eigen::Index n,
                                        double* out) {

      for (Eigen::Index i = 0; i < n; ++i) out[i] = static_cast<double>(values.coeff(i));

}

//// the vars of a piece's result of n rows written into out (a column vector, a row vector of n values, an n x C
//// matrix in column-major order, an expression of one of them, or an array)
template <typename T>
inline void write_vars(const T& result,
                       Eigen::Index n,
                       var* out) {

      if constexpr (stan::is_std_vector<T>::value && stan::is_stan_scalar<stan::value_type_t<T>>::value) {
            std::copy(result.begin(), result.end(), out);
      } else if constexpr (stan::is_std_vector<T>::value) {
            //// (an array of containers: each element's values in order, the element after the one before)
            Eigen::Index k = 0;
            for (const auto& one : result) {
                  const auto& element = stan::math::to_ref(one);
                  for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(element.size()); ++i) {
                        out[k++] = element.coeff(i);
                  }
            }
      } else if constexpr (stan::is_eigen_matrix_dynamic<T>::value) {
            Eigen::Map<var_matrix>(out, n, result.cols()) = result;
      } else if constexpr (stan::is_eigen_row_vector<T>::value) {
            Eigen::Map<var_row_vector>(out, n) = result;
      } else {
            Eigen::Map<var_vector>(out, n) = result;
      }

}

////
//// ---- A held call: the same function, called on the rows of one piece ----------------------------------------
////
template <typename F, typename... Ops>
struct rowwise_state final : public chunked_state {

      F f_;
      std::tuple<Ops...> ops_;

      rowwise_state(Eigen::Index rows,
                    const F& f,
                    Ops&&... ops) : chunked_state(rows), f_(f), ops_(std::move(ops)...) {}
      rowwise_state(Eigen::Index rows,
                    Eigen::Index cols,
                    const F& f,
                    Ops&&... ops) : chunked_state(rows, cols), f_(f), ops_(std::move(ops)...) {}

      void make_rows_at(const int* idx,
                        Eigen::Index n,
                        var* out) override {

            std::apply([&](auto&... op) { write_vars(f_(op.piece_at(idx, n)...), n, out); }, ops_);

      }
      void make_numbers_at(const int* idx,
                           Eigen::Index n,
                           double* out) override {

            if constexpr (numbers_of_the_call_v<F, Ops...>) {
                  if (cols_ == 1) {
                        std::apply([&](auto&... op) {

                              write_numbers(f_.numbers(numbers_piece_at(op, idx, n)...), n, out);

                        }, ops_);
                        return;
                  }
            }
            chunked_state::make_numbers_at(idx, n, out);

      }

 protected:

      void make_rows(Eigen::Index begin,
                     Eigen::Index n,
                     var* out) override {

            std::apply([&](auto&... op) { write_vars(f_(op.piece(begin, n)...), n, out); }, ops_);

      }
      void make_numbers(Eigen::Index begin,
                        Eigen::Index n,
                        double* out) override {

            if constexpr (numbers_of_the_call_v<F, Ops...>) {
                  std::apply([&](auto&... op) {

                        write_numbers(f_.numbers(numbers_piece(op, begin, n)...), n, out);

                  }, ops_);
            } else {
                  chunked_state::make_numbers(begin, n, out);
            }

      }

};

//// a piece's values of one operand as vars, written into out (data as constant vars, as Stan's cast to var makes
//// them)
template <typename P>
inline void write_values_as_vars(const P& values,
                                 Eigen::Index n,
                                 var* out) {

      if constexpr (stan::is_var<stan::value_type_t<P>>::value) {
            for (Eigen::Index i = 0; i < n; ++i) out[i] = values.coeff(i);
      } else {
            for (Eigen::Index i = 0; i < n; ++i) out[i] = var(values.coeff(i));
      }

}

//// two column vectors one after the other (append_row): rows [0, rows_of_a) are A's, the others B's; each piece
//// reads its own part of each
template <typename OpA, typename OpB>
struct stacked_state final : public chunked_state {

      OpA a_;
      OpB b_;
      const Eigen::Index rows_of_a_;

      stacked_state(Eigen::Index rows_of_a,
                    Eigen::Index rows_of_b,
                    OpA&& a,
                    OpB&& b) : chunked_state(rows_of_a + rows_of_b), a_(std::move(a)), b_(std::move(b)),
                               rows_of_a_(rows_of_a) {}
      void make_rows_at(const int* idx,
                        Eigen::Index n,
                        var* out) override {

            int* of_a = stan::math::ChainableStack::instance_->memalloc_.alloc_array<int>(n);
            int* of_b = stan::math::ChainableStack::instance_->memalloc_.alloc_array<int>(n);
            Eigen::Index n_a = 0;
            Eigen::Index n_b = 0;
            for (Eigen::Index i = 0; i < n; ++i) {
                  if (idx[i] < rows_of_a_) {
                        of_a[n_a++] = idx[i];
                  } else {
                        of_b[n_b++] = static_cast<int>(idx[i] - rows_of_a_);
                  }
            }
            var* from_a = stan::math::ChainableStack::instance_->memalloc_.alloc_array<var>(n_a);
            var* from_b = stan::math::ChainableStack::instance_->memalloc_.alloc_array<var>(n_b);
            if (n_a > 0) write_values_as_vars(a_.piece_at(of_a, n_a), n_a, from_a);
            if (n_b > 0) write_values_as_vars(b_.piece_at(of_b, n_b), n_b, from_b);
            n_a = 0;
            n_b = 0;
            for (Eigen::Index i = 0; i < n; ++i) out[i] = idx[i] < rows_of_a_ ? from_a[n_a++] : from_b[n_b++];

      }
      void make_numbers_at(const int* idx,
                           Eigen::Index n,
                           double* out) override {

            if constexpr (numbers_of_the_operand<OpA>::value && numbers_of_the_operand<OpB>::value) {
                  auto& memory = stan::math::ChainableStack::instance_->memalloc_;
                  int* of_a = memory.alloc_array<int>(n);
                  int* of_b = memory.alloc_array<int>(n);
                  Eigen::Index n_a = 0;
                  Eigen::Index n_b = 0;
                  for (Eigen::Index i = 0; i < n; ++i) {
                        if (idx[i] < rows_of_a_) {
                              of_a[n_a++] = idx[i];
                        } else {
                              of_b[n_b++] = static_cast<int>(idx[i] - rows_of_a_);
                        }
                  }
                  double* from_a = memory.alloc_array<double>(n_a);
                  double* from_b = memory.alloc_array<double>(n_b);
                  if (n_a > 0) write_numbers_of_the_values(numbers_piece_at(a_, of_a, n_a), n_a, from_a);
                  if (n_b > 0) write_numbers_of_the_values(numbers_piece_at(b_, of_b, n_b), n_b, from_b);
                  n_a = 0;
                  n_b = 0;
                  for (Eigen::Index i = 0; i < n; ++i) {
                        out[i] = idx[i] < rows_of_a_ ? from_a[n_a++] : from_b[n_b++];
                  }
                  return;
            }
            chunked_state::make_numbers_at(idx, n, out);

      }

 protected:

      void make_rows(Eigen::Index begin,
                     Eigen::Index n,
                     var* out) override {

            const Eigen::Index end = begin + n;
            const Eigen::Index end_of_a = std::min(end, rows_of_a_);
            if (begin < end_of_a) write_values_as_vars(a_.piece(begin, end_of_a - begin), end_of_a - begin, out);
            const Eigen::Index begin_of_b = std::max(begin, rows_of_a_);
            if (begin_of_b < end) {
                  write_values_as_vars(b_.piece(begin_of_b - rows_of_a_, end - begin_of_b),
                                       end - begin_of_b,
                                       out + (begin_of_b - begin));
            }

      }
      void make_numbers(Eigen::Index begin,
                        Eigen::Index n,
                        double* out) override {

            if constexpr (numbers_of_the_operand<OpA>::value && numbers_of_the_operand<OpB>::value) {
                  const Eigen::Index end = begin + n;
                  const Eigen::Index end_of_a = std::min(end, rows_of_a_);
                  if (begin < end_of_a) {
                        write_numbers_of_the_values(numbers_piece(a_, begin, end_of_a - begin),
                                                    end_of_a - begin,
                                                    out);
                  }
                  const Eigen::Index begin_of_b = std::max(begin, rows_of_a_);
                  if (begin_of_b < end) {
                        write_numbers_of_the_values(numbers_piece(b_, begin_of_b - rows_of_a_, end - begin_of_b),
                                                    end - begin_of_b,
                                                    out + (begin_of_b - begin));
                  }
                  return;
            }
            chunked_state::make_numbers(begin, n, out);

      }

};

////
//// ---- A closing: the value of one piece of a sum of rows -----------------------------------------------------
////
//// where an early return outside the support sits in its function's own order: the pass over the rows it is in
//// (each check or loop over the rows is one pass, numbered in the order the function runs them), its row (from 0
//// among the rows the function was given; 0 for a check of every row at once) and its place among the returns
//// of that pass; and whether its node holds the partials its pass wrote for the rows before it, each row's own
//// as a call on its piece gives them (a sum over the rows, no partial changed after the pass), and no other
struct place_of_the_return {

      int pass;
      Eigen::Index row;
      int site;
      bool after_the_partials_of_the_rows_before_it;

};
//// true when a comes first in the function's own order
inline bool comes_first(const place_of_the_return& a,
                        const place_of_the_return& b) {

      return std::tie(a.pass, a.row, a.site) < std::tie(b.pass, b.row, b.site);

}

struct closing_state : public stan::math::chainable_alloc {

      //// (set when a piece returned the call's constant through the call's own early return: the whole call
      //// returns the first of them in the function's own order, as the call on every row at once does; built:
      //// as a node of the call's operands, the call's own build of its constant; place_ has its row among the
      //// call's rows, and begin_of_its_piece_ is the first row of its piece)
      bool returned_its_constant_ = false;
      bool built_ = false;
      double constant_ = 0;
      place_of_the_return place_{0, 0, 0, false};
      Eigen::Index begin_of_its_piece_ = 0;
      bool every_piece_has_run_ = false;
      //// the outer vars its pieces read, each bound to its copy on the piece's tape
      bindings_of_the_closing bindings_;
      bool adds_in_the_forward_pass_ = false;

      virtual var value_of_the_piece(Eigen::Index begin,
                                     Eigen::Index n,
                                     std::ostream* msgs) = 0;
      //// a node of the piece's operands with every partial zero
      virtual var zero_node_of_the_piece(Eigen::Index begin,
                                         Eigen::Index n) = 0;

};

//// the node of what the last call returned through its own early return outside its support (a constant, or
//// built), the depth of its tape and its place, on this thread: the overlaid functions return it through
//// nico_return_outside_the_support
inline thread_local const stan::math::vari* constant_returned = nullptr;
inline thread_local std::size_t depth_of_the_constant_returned = 0;
inline thread_local bool constant_returned_was_built = false;
inline thread_local place_of_the_return place_of_the_constant_returned{0, 0, 0, false};

//// (a value: the plain constant; a var: built, e.g. ops_partials.build(LOG_ZERO))
template <typename R, typename V>
inline R nico_return_outside_the_support(V&& value,
                                         const place_of_the_return& place) {

      R result(std::forward<V>(value));
      if constexpr (stan::is_var<R>::value) {
            constant_returned = result.vi_;
            depth_of_the_constant_returned = depth_of_the_tape();
            constant_returned_was_built = stan::is_var<std::decay_t<V>>::value;
            place_of_the_constant_returned = place;
      }
      return result;

}

//// (the closing of rows first to first + R - 1 of its operands: first is 0, or the row of a row read)
template <typename F, typename... Ops>
struct rowwise_closing final : public closing_state {

      F f_;
      std::tuple<Ops...> ops_;
      Eigen::Index first_;

      rowwise_closing(const F& f,
                      Eigen::Index first,
                      Ops&&... ops) : f_(f), ops_(std::move(ops)...), first_(first) {}

      var value_of_the_piece(Eigen::Index begin,
                             Eigen::Index n,
                             std::ostream*) override {

            return std::apply([&](auto&... op) { return var(f_(op.piece(first_ + begin, n)...)); }, ops_);

      }
      var zero_node_of_the_piece(Eigen::Index begin,
                                 Eigen::Index n) override {

            return std::apply([&](auto&... op) {

                  return var(stan::math::make_partials_propagator(op.piece(first_ + begin, n)...).build(0.0));

            }, ops_);

      }

};

////
//// ---- What the copy of nico_reduce_sum_static is given: the rows (a counter, no container) and the closing ---
////
struct rows_counter {

      using value_type = int;
      int first = 0;
      int count = 0;

      rows_counter() = default;
      rows_counter(int first_row,
                   int n_rows) : first(first_row), count(n_rows) {}
      void reserve(std::size_t) {}
      void emplace_back(int row) {

            if (count == 0) first = row;
            ++count;

      }
      void clear() { count = 0; }
      std::size_t size() const { return static_cast<std::size_t>(count); }
      bool empty() const { return count == 0; }
      int operator[](std::size_t i) const { return first + static_cast<int>(i); }

};

//// a closing's bindings are the current ones while its piece is called; each piece starts with none of its own
//// (a piece of the forward pass is never swept, and leaves its own behind)
struct bindings_scope {

      bindings_of_the_closing* before_;

      explicit bindings_scope(bindings_of_the_closing& b) : before_(bindings_of_the_piece) {

            b.cut_.clear();
            b.shared_of_the_piece_.clear();
            b.depth_ = depth_of_the_tape();
            bindings_of_the_piece = &b;

      }
      ~bindings_scope() { bindings_of_the_piece = before_; }
      bindings_scope(const bindings_scope&) = delete;
      bindings_scope& operator=(const bindings_scope&) = delete;

};

//// the copy's ReduceFunction: the closing's value of rows start to end (inclusive), inside the piece
struct closing_of_the_piece {

      //// before the first piece of the reverse pass: no sum and no copy is left from a pass that did not finish
      static void before_every_piece(std::uintptr_t closing) {

            bindings_of_the_closing& b = reinterpret_cast<closing_state*>(closing)->bindings_;
            b.cut_.clear();
            b.shared_of_the_piece_.clear();
            std::fill(b.accumulated_.begin(), b.accumulated_.end(), 0.0);

      }
      //// after the actual-seeded reverse sweep, before recovery: copy the piece's adjoints without rescaling
      static void after_the_piece(double,
                                  std::uintptr_t closing) {

            bindings_of_the_closing& b = reinterpret_cast<closing_state*>(closing)->bindings_;
            for (const leaf_binding& one : b.cut_) one.outer->adj_ += one.local->adj_;
            for (const shared_binding& one : b.shared_of_the_piece_) b.accumulated_[one.slot] += one.local->adj_;
            b.cut_.clear();
            b.shared_of_the_piece_.clear();

      }
      //// after every reverse piece: publish the already-seeded sum of each shared var's adjoints
      static void after_every_piece(double,
                                    std::uintptr_t closing) {

            bindings_of_the_closing& b = reinterpret_cast<closing_state*>(closing)->bindings_;
            for (std::size_t slot = 0; slot < b.shared_outer_.size(); ++slot) {
                  b.shared_outer_[slot]->adj_ += b.accumulated_[slot];
                  b.accumulated_[slot] = 0;
            }

      }

      template <typename Terms>
      double value(const Terms& terms,
                   std::size_t start,
                   std::size_t end,
                   std::ostream* msgs,
                   std::uintptr_t closing) const {

            return (*this)(terms, start, end, msgs, closing).val();

      }

      template <typename Terms>
      var operator()(const Terms&,
                     std::size_t start,
                     std::size_t end,
                     std::ostream* msgs,
                     std::uintptr_t closing) const {

            piece_scope scope;
            closing_state* c = reinterpret_cast<closing_state*>(closing);
            const Eigen::Index begin = static_cast<Eigen::Index>(start);
            const Eigen::Index n = static_cast<Eigen::Index>(end - start + 1);
            //// (the call returned its constant: a plain constant's pieces add nothing in the reverse pass; a
            //// built one's give the actual adjoint times the partials of the call's own node: zero, or, after
            //// the partials of the rows before it, those of the pieces up to its own, which run again as they
            //// ran, and zero for the pieces after it)
            if (c->every_piece_has_run_ && c->returned_its_constant_) {
                  if (!c->built_) return var(0.0);
                  if (!c->place_.after_the_partials_of_the_rows_before_it || begin > c->begin_of_its_piece_) {
                        return c->zero_node_of_the_piece(begin, n);
                  }
            }
            constant_returned = nullptr;
            var value = c->value_of_the_piece(begin, n, msgs);
            //// (marked in the forward pass only; a node of a nest recovered inside the piece can have the
            //// address of the piece's value, and the depth tells them apart; the first in the function's own
            //// order is kept, whatever order the pieces run in)
            if (!c->every_piece_has_run_ && value.vi_ == constant_returned
                && depth_of_the_constant_returned == depth_of_the_tape()) {
                  place_of_the_return place = place_of_the_constant_returned;
                  place.row += begin;
                  if (!c->returned_its_constant_ || comes_first(place, c->place_)) {
                        c->returned_its_constant_ = true;
                        c->built_ = constant_returned_was_built;
                        c->constant_ = value.val();
                        c->place_ = place;
                        c->begin_of_its_piece_ = begin;
                  }
            }
            return value;

      }

};

}  // namespace chunked_var
}  // namespace nico

namespace stan {

template <>
struct scalar_type<nico::chunked_var::rows_counter, void> {

      using type = int;

};

}  // namespace stan

#include <NicoStan/auto_chunking_in_var/nico_reduce_sum.hpp>

namespace nico {
namespace chunked_var {

////
//// ---- The rows of a call: every non-scalar operand has the same R rows (-1: none; -2: anything else) ---------
////
//// (an Eigen container's rows are its values in column-major order, R * C of a matrix, the columns of a row
//// vector: each piece reads them as a column of values, which every function that works value by value takes
//// as it takes the container; an array's rows are its elements, of an array of containers each element whole)
template <typename T>
inline Eigen::Index rows_of_the_operand(const T& x) {

      using X = std::decay_t<T>;
      if constexpr (stan::is_stan_scalar<X>::value || is_whole_operand<X>::value) {
            return -1;
      } else if constexpr (is_rows_operand<X>::value) {
            return static_cast<Eigen::Index>(x.x.rows());
      } else if constexpr (stan::is_eigen<X>::value) {
            return static_cast<Eigen::Index>(x.size());
      } else if constexpr (stan::is_std_vector<X>::value) {
            return static_cast<Eigen::Index>(x.size());
      } else {
            return -2;
      }

}
//// (every function that works row by row takes operands of one length only; a call cut here with operands of two
//// lengths throws the size error such a function throws, before any row is computed)
template <typename... Args>
inline Eigen::Index rows_of_the_call(const Args&... args) {

      Eigen::Index R = -1;
      Eigen::Index another_length = -1;
      bool others = false;
      auto one = [&](Eigen::Index r) {

            if (r == -2) {
                  others = true;
            } else if (r >= 0) {
                  if (R == -1) {
                        R = r;
                  } else if (r != R) {
                        another_length = std::min(r, R);
                        R = std::max(r, R);
                  }
            }

      };
      (one(rows_of_the_operand(args)), ...);
      if (others) return -2;
      if (another_length >= 0 && is_cut(R)) {
            stan::math::check_size_match("auto-chunking",
                                         "rows of an operand",
                                         another_length,
                                         "rows of the call",
                                         R);
      }
      return R;

}

//// the number of values of an operand (1 for a scalar)
template <typename T>
inline Eigen::Index size_of_the_operand(const T& x) {

      if constexpr (stan::is_stan_scalar<std::decay_t<T>>::value || is_whole_operand<std::decay_t<T>>::value) {
            return 1;
      } else if constexpr (is_rows_operand<std::decay_t<T>>::value) {
            return static_cast<Eigen::Index>(x.x.rows());
      } else {
            return static_cast<Eigen::Index>(x.size());
      }

}

template <typename... Args>
inline bool nico_takes_over(const Args&... args) {

      if (inside_a_piece() || N_chunks_of_the_model <= 1) return false;
      const Eigen::Index R = rows_of_the_call(args...);
      if (R == -2) {
            //// (operands of another shape: their route is not written yet; counted when one has rows to cut)
            bool large = false;
            ((large = large || is_cut(size_of_the_operand(args))), ...);
            if (large) number_without_a_route += 1;
            return false;
      }
      return R > 0 && is_cut(R);

}

template <typename F, typename... Args>
inline var_vector nico_defer_rowwise(const F& f,
                                     const Args&... args) {

      const Eigen::Index R = rows_of_the_call(args...);
      auto* state = new rowwise_state<F, decltype(hold_to_defer(args))...>(R, f, hold_to_defer(args)...);
      var_vector held;
      storage_of(held).nico_defer(state, R);
      return held;

}

//// the same, as the call's own container (column vector, row vector, or a rows x cols matrix of the call's
//// rows * cols values)
template <typename Plain, typename F, typename... Args>
inline Plain nico_defer_rowwise_as(Eigen::Index rows,
                                   Eigen::Index cols,
                                   const F& f,
                                   const Args&... args) {

      const Eigen::Index R = rows_of_the_call(args...);
      stan::math::check_size_match("auto-chunking", "values of the result", rows * cols, "rows of the call", R);
      auto* state = new rowwise_state<F, decltype(hold_to_defer(args))...>(R, f, hold_to_defer(args)...);
      Plain held;
      if constexpr (std::is_same<Plain, var_matrix>::value) {
            storage_of(held).nico_defer(state, rows, cols);
      } else {
            storage_of(held).nico_defer(state, R);
      }
      return held;

}

//// a nico_ function of NicoSIMD on all the values of x, with its own kernel of one chunk K: K::value of the
//// operand's values, then one reverse callback adding K::derivative of the result's adjoints to the
//// operand's; only the operand's and the result's vars are kept (the values in buffers of the thread)
inline double* buffer_of_the_kernels(const int slot,
                                     const std::size_t n) {

      thread_local std::vector<double> buffers[4];
      if (buffers[slot].size() < n) buffers[slot].resize(n);
      return buffers[slot].data();

}

template <typename K, typename X>
inline Eigen::Matrix<stan::math::var_value<double>, std::decay_t<X>::RowsAtCompileTime,
                     std::decay_t<X>::ColsAtCompileTime> nico_kernel_of(const X& x) {

      using Plain = Eigen::Matrix<var, std::decay_t<X>::RowsAtCompileTime, std::decay_t<X>::ColsAtCompileTime>;
      const stan::arena_t<Plain> operand = x;
      const int n = static_cast<int>(operand.size());
      double* values = buffer_of_the_kernels(0, n);
      double* results = buffer_of_the_kernels(1, n);
      for (int k = 0; k < n; ++k) values[k] = operand.coeff(k).val();
      K::value(values, results, n);
      stan::arena_t<Plain> result(operand.rows(), operand.cols());
      for (int k = 0; k < n; ++k) result.coeffRef(k) = var(results[k]);
      stan::math::reverse_pass_callback([operand, result]() {

            const int n = static_cast<int>(operand.size());
            double* values = buffer_of_the_kernels(0, n);
            double* results = buffer_of_the_kernels(1, n);
            double* adjoints = buffer_of_the_kernels(2, n);
            double* derivative = buffer_of_the_kernels(3, n);
            for (int k = 0; k < n; ++k) {
                  values[k] = operand.coeff(k).val();
                  results[k] = result.coeff(k).val();
                  adjoints[k] = result.coeff(k).adj();
            }
            K::derivative(values, results, adjoints, derivative, n);
            for (int k = 0; k < n; ++k) operand.coeff(k).adj() += derivative[k];

      });
      return Plain(result);

}

//// true when A * B has A's rows to cut and B does not grow with N (B whole, shared by every piece); a product
//// whose rows to cut are anywhere else has its own route, not written yet (counted)
template <typename TA,
          typename TB>
inline bool nico_takes_over_product(const TA& A,
                                    const TB& B) {

      if (inside_a_piece() || N_chunks_of_the_model <= 1) return false;
      if constexpr (!stan::is_eigen<TA>::value || !stan::is_eigen<TB>::value) {
            return false;
      } else {
            //// (B whole: data of any size, shared by every piece; vars only when neither their rows nor their
            //// columns grow with N, K x K)
            const bool B_whole = !stan::is_var<stan::scalar_type_t<std::decay_t<TB>>>::value
                                 || (!is_cut(B.rows()) && !is_cut(B.cols()));
            const bool cut_by_its_rows = is_cut(A.rows()) && B_whole;
            if (cut_by_its_rows && rows_can_be_cut_v<std::decay_t<TA>> && held_state_of(B) == nullptr) {
                  return true;
            }
            //// (data of any size is whole; vars of fewer rows and columns than a chunk, K x K, and a
            //// product of fewer values than a chunk are one piece)
            const bool A_var = stan::is_var<stan::scalar_type_t<std::decay_t<TA>>>::value;
            const bool B_var = stan::is_var<stan::scalar_type_t<std::decay_t<TB>>>::value;
            if ((A_var && (is_cut(A.rows()) || is_cut(A.cols())))
                || (B_var && (is_cut(B.rows()) || is_cut(B.cols()))) || is_cut(A.rows() * B.cols())) {
                  number_without_a_route += 1;
            }
            return false;
      }

}

//// A * B held, as Plain (a column vector when B is one, else a matrix): each piece is its rows of A times B,
//// Stan's own multiply on the piece's tape
template <typename Plain,
          typename TA,
          typename TB>
inline Plain nico_defer_product_as(TA&& A,
                                   const TB& B) {

      //// (Stan's multiply, found from its operands' own namespace when the product is made: every product held
      //// has a var operand, whose namespace is stan::math)
      auto product = with_numbers([](const auto& A_rows,
                                     const auto& B_whole) { return multiply(A_rows, B_whole); },
                                  [](const auto& A_rows,
                                     const auto& B_whole) { return (A_rows * B_whole).eval(); });
      using left = decltype(hold_matrix_rows_to_defer(std::forward<TA>(A)));
      using right = whole_container<std::decay_t<TB>>;
      const Eigen::Index R = A.rows();
      const Eigen::Index M = B.cols();
      left rows_of_a = hold_matrix_rows_to_defer(std::forward<TA>(A));
      auto* state = new rowwise_state<decltype(product), left, right>(R,
                                                                      M,
                                                                      product,
                                                                      std::move(rows_of_a),
                                                                      right{B});
      Plain held;
      if constexpr (std::is_same<Plain, var_matrix>::value) {
            storage_of(held).nico_defer(state, R, M);
      } else {
            storage_of(held).nico_defer(state, R);
      }
      return held;

}

template <typename F, typename... Args>
inline var nico_close_rowwise(const F& f,
                              const Args&... args) {

      const Eigen::Index R = rows_of_the_call(args...);
      closing_state* closing = new rowwise_closing<F, decltype(hold(args))...>(f, 0, hold(args)...);
      number_chunked += 1;
      const std::uintptr_t the_closing = reinterpret_cast<std::uintptr_t>(closing);
      using copy_of_nico_reduce_sum_static
          = stan::math::internal::nico::reduce_sum_impl<closing_of_the_piece,
                                                                 void,
                                                                 var,
                                                                 rows_counter,
                                                                 std::uintptr_t>;
      var sum = copy_of_nico_reduce_sum_static()(rows_counter(0, static_cast<int>(R)),
                                                 false,
                                                 chunk_size_of(R),
                                                 nullptr,
                                                 std::uintptr_t(the_closing));
      //// (every piece has run, so every check of every row has run first, as in the call on every row at once)
      closing->every_piece_has_run_ = true;
      //// (the call's constant, returned as the call's own early return at its place, so that a closing around it
      //// returns it too: its value is the constant, never the sum of the pieces, which a piece without the row
      //// outside the support can make NaN; built: one node of that value gives its actual adjoint to the sum's
      //// node, whose reverse pass gives each piece's operands that adjoint times the partials of the call's own)
      if (closing->returned_its_constant_) {
            const double constant = closing->constant_;
            if (closing->built_) {
                  //// (the callback is moved into its node: the node keeps it by value, on the tape)
                  auto adjoint_to_the_sum = [sum](auto& vi) mutable {

                        sum.adj() += vi.adj();

                  };
                  return nico_return_outside_the_support<var>(
                      stan::math::make_callback_var(constant, std::move(adjoint_to_the_sum)),
                      closing->place_);
            }
            return nico_return_outside_the_support<var>(constant,
                                                        closing->place_);
      }
      constant_returned = nullptr;
      return sum;

}

template <typename T>
inline var nico_row_of(const T& x,
                       Eigen::Index i) {

      auto one_row = [](const auto& x_) { return stan::math::sum(x_); };
      closing_state* closing = new rowwise_closing<decltype(one_row), decltype(hold(x))>(one_row, i, hold(x));
      closing->adds_in_the_forward_pass_ = false;
      number_chunked += 1;
      const std::uintptr_t the_closing = reinterpret_cast<std::uintptr_t>(closing);
      using copy_of_nico_reduce_sum_static
          = stan::math::internal::nico::reduce_sum_impl<closing_of_the_piece,
                                                                 void,
                                                                 var,
                                                                 rows_counter,
                                                                 std::uintptr_t>;
      var row = copy_of_nico_reduce_sum_static()(rows_counter(0, 1),
                                                 false,
                                                 1,
                                                 nullptr,
                                                 std::uintptr_t(the_closing));
      closing->every_piece_has_run_ = true;
      constant_returned = nullptr;
      return row;

}

////
//// ---- Stan's indexing of a held container: views of its values, or the few values read, never the whole -----
////
template <typename T>
inline bool nico_is_held(const T& x) {

      return held_state_of(x) != nullptr;

}

template <typename V>
inline V nico_segment_of(const V& v,
                         Eigen::Index first,
                         Eigen::Index n) {

      chunked_state* s = held_state_of(v);
      if (s == nullptr) return V(v.segment(first, n));
      chunked_state* source = s->source_of_the_values();
      V out;
      if (is_cut(n)) {
            storage_of(out).nico_defer(new strided_state(source, first, 1, n), n);
            return out;
      }
      out.resize(n);
      source->values_in(first, n, out.data());
      return out;

}

//// Stan's to_vector or to_row_vector of a held container: all its values in column-major order, a view when
//// their number is cut, else those values made
template <typename Plain,
          typename T>
inline Plain nico_values_as(const T& x) {

      const Eigen::Index n = static_cast<Eigen::Index>(x.size());
      chunked_state* source = held_state_of(x)->source_of_the_values();
      Plain out;
      if (is_cut(n)) {
            storage_of(out).nico_defer(new strided_state(source, 0, 1, n), n);
            return out;
      }
      out.resize(n);
      source->values_in(0, n, out.data());
      return out;

}

//// the values of a held container at its column-major positions at[0], ..., at[rows * cols - 1] (on the arena),
//// as a container of rows x cols: a view when their number is cut, else those values made
template <typename Plain>
inline Plain values_of_a_held_container_at(chunked_state* source,
                                           const int* at,
                                           Eigen::Index rows,
                                           Eigen::Index cols) {

      const Eigen::Index n = rows * cols;
      Plain out;
      if (is_cut(n)) {
            chunked_state* view = new gathered_state(source, at, n);
            if constexpr (std::is_same<Plain, var_matrix>::value) {
                  storage_of(out).nico_defer(view, rows, cols);
            } else {
                  storage_of(out).nico_defer(view, n);
            }
            return out;
      }
      out.resize(rows, cols);
      source->values_at(at, n, out.data());
      return out;

}

template <typename V>
inline V nico_gathered_of(const V& v,
                          const std::vector<int>& ns) {

      const Eigen::Index n = static_cast<Eigen::Index>(ns.size());
      chunked_state* s = held_state_of(v);
      if (s == nullptr) {
            V out(n);
            for (Eigen::Index i = 0; i < n; ++i) out.coeffRef(i) = v.coeff(ns[i] - 1);
            return out;
      }
      int* at = stan::math::ChainableStack::instance_->memalloc_.alloc_array<int>(n);
      for (Eigen::Index i = 0; i < n; ++i) at[i] = ns[i] - 1;
      constexpr bool column = V::ColsAtCompileTime == 1;
      return values_of_a_held_container_at<V>(s->source_of_the_values(), at, column ? n : 1, column ? 1 : n);

}

template <typename M>
inline var_vector nico_matrix_column_of(const M& x,
                                        Eigen::Index j) {

      chunked_state* s = held_state_of(x);
      if (s == nullptr) return var_vector(x.col(j));
      const Eigen::Index R = x.rows();
      //// the column's own state (a matrix held by columns), else a view of its R values: one column's rows made
      chunked_state* column = nico_column_of_a_held_matrix(s->source_of_the_values(), R, j);
      var_vector out;
      if (is_cut(R)) {
            storage_of(out).nico_defer(column, R);
            return out;
      }
      out.resize(R);
      column->values_in(0, R, out.data());
      return out;

}

template <typename M>
inline var_vector nico_matrix_column_at(const M& x,
                                        const std::vector<int>& ns,
                                        Eigen::Index j) {

      const Eigen::Index n = static_cast<Eigen::Index>(ns.size());
      chunked_state* s = held_state_of(x);
      if (s == nullptr) {
            var_vector out(n);
            for (Eigen::Index i = 0; i < n; ++i) out.coeffRef(i) = x.coeff(ns[i] - 1, j);
            return out;
      }
      const Eigen::Index R = x.rows();
      chunked_state* column = nico_column_of_a_held_matrix(s->source_of_the_values(), R, j);
      int* at = stan::math::ChainableStack::instance_->memalloc_.alloc_array<int>(n);
      for (Eigen::Index i = 0; i < n; ++i) at[i] = ns[i] - 1;
      return values_of_a_held_container_at<var_vector>(column, at, n, 1);

}

template <typename M>
inline var_matrix nico_matrix_rows_at(const M& x,
                                      const std::vector<int>& ns) {

      const Eigen::Index n = static_cast<Eigen::Index>(ns.size());
      const Eigen::Index C = x.cols();
      chunked_state* s = held_state_of(x);
      if (s == nullptr) {
            var_matrix out(n, C);
            for (Eigen::Index c = 0; c < C; ++c) {
                  for (Eigen::Index i = 0; i < n; ++i) out.coeffRef(i, c) = x.coeff(ns[i] - 1, c);
            }
            return out;
      }
      const Eigen::Index R = x.rows();
      int* at = stan::math::ChainableStack::instance_->memalloc_.alloc_array<int>(n * C);
      for (Eigen::Index c = 0; c < C; ++c) {
            for (Eigen::Index i = 0; i < n; ++i) at[i + c * n] = static_cast<int>(ns[i] - 1 + c * R);
      }
      return values_of_a_held_container_at<var_matrix>(s->source_of_the_values(), at, n, C);

}

template <typename M>
inline var_matrix nico_matrix_block_of(const M& x,
                                       Eigen::Index r,
                                       Eigen::Index rows,
                                       Eigen::Index c,
                                       Eigen::Index cols,
                                       const std::vector<int>* columns) {

      const Eigen::Index K = columns != nullptr ? static_cast<Eigen::Index>(columns->size()) : cols;
      chunked_state* s = held_state_of(x);
      var_matrix out;
      if (s == nullptr) {
            out.resize(rows, K);
            for (Eigen::Index k = 0; k < K; ++k) {
                  const Eigen::Index column = columns != nullptr ? (*columns)[k] - 1 : c + k;
                  for (Eigen::Index i = 0; i < rows; ++i) out.coeffRef(i, k) = x.coeff(r + i, column);
            }
            return out;
      }
      int* at = nullptr;
      if (columns != nullptr) {
            at = stan::math::ChainableStack::instance_->memalloc_.alloc_array<int>(K);
            for (Eigen::Index k = 0; k < K; ++k) at[k] = (*columns)[k] - 1;
      }
      chunked_state* view = new block_state(s->source_of_the_values(), r, x.rows(), rows, K, c, at);
      if (is_cut(rows)) {
            storage_of(out).nico_defer(view, rows, K);
            return out;
      }
      out.resize(rows, K);
      view->values_in(0, rows * K, out.data());
      return out;

}

template <typename Plain,
          typename M>
inline Plain nico_matrix_values_at(const M& x,
                                   const std::vector<int>* row_ns,
                                   Eigen::Index row,
                                   const std::vector<int>& col_ns) {

      const Eigen::Index rows = row_ns != nullptr ? static_cast<Eigen::Index>(row_ns->size()) : 1;
      const Eigen::Index cols = static_cast<Eigen::Index>(col_ns.size());
      chunked_state* s = held_state_of(x);
      if (s == nullptr) {
            Plain out;
            out.resize(rows, cols);
            for (Eigen::Index k = 0; k < cols; ++k) {
                  for (Eigen::Index i = 0; i < rows; ++i) {
                        out.coeffRef(i, k) = x.coeff(row_ns != nullptr ? (*row_ns)[i] - 1 : row, col_ns[k] - 1);
                  }
            }
            return out;
      }
      const Eigen::Index R = x.rows();
      int* at = stan::math::ChainableStack::instance_->memalloc_.alloc_array<int>(rows * cols);
      for (Eigen::Index k = 0; k < cols; ++k) {
            for (Eigen::Index i = 0; i < rows; ++i) {
                  at[i + k * rows] = static_cast<int>((row_ns != nullptr ? (*row_ns)[i] - 1 : row)
                                                      + (col_ns[k] - 1) * R);
            }
      }
      return values_of_a_held_container_at<Plain>(s->source_of_the_values(), at, rows, cols);

}

template <typename M>
inline var_vector nico_matrix_diagonal_of(const M& x) {

      const Eigen::Index K = std::min(x.rows(), x.cols());
      chunked_state* s = held_state_of(x);
      if (s == nullptr) {
            var_vector out(K);
            for (Eigen::Index i = 0; i < K; ++i) out.coeffRef(i) = x.coeff(i, i);
            return out;
      }
      const Eigen::Index R = x.rows();
      int* at = stan::math::ChainableStack::instance_->memalloc_.alloc_array<int>(K);
      for (Eigen::Index i = 0; i < K; ++i) at[i] = static_cast<int>(i + i * R);
      return values_of_a_held_container_at<var_vector>(s->source_of_the_values(), at, K, 1);

}

template <typename M>
inline var_row_vector nico_matrix_row_of(const M& x,
                                         Eigen::Index i) {

      chunked_state* s = held_state_of(x);
      if (s == nullptr) return var_row_vector(x.row(i));
      const Eigen::Index R = x.rows();
      const Eigen::Index C = x.cols();
      chunked_state* source = s->source_of_the_values();
      var_row_vector out;
      if (is_cut(C)) {
            storage_of(out).nico_defer(new strided_state(source, i, R, C), C);
            return out;
      }
      int* at = stan::math::ChainableStack::instance_->memalloc_.alloc_array<int>(C);
      for (Eigen::Index c = 0; c < C; ++c) at[c] = static_cast<int>(i + c * R);
      out.resize(C);
      source->values_at(at, C, out.data());
      return out;

}

template <typename TA,
          typename TB>
inline bool nico_takes_over_stacking(const TA& A,
                                     const TB& B) {

      if (inside_a_piece() || N_chunks_of_the_model <= 1) return false;
      return held_state_of(A) != nullptr || held_state_of(B) != nullptr || is_cut(A.rows() + B.rows());

}

template <typename TA,
          typename TB>
inline var_vector nico_defer_stacked(const TA& A,
                                     const TB& B) {

      const Eigen::Index rows_of_a = A.rows();
      const Eigen::Index rows_of_b = B.rows();
      using held_a = decltype(hold_to_defer(A));
      using held_b = decltype(hold_to_defer(B));
      auto* state = new stacked_state<held_a, held_b>(rows_of_a,
                                                      rows_of_b,
                                                      hold_to_defer(A),
                                                      hold_to_defer(B));
      var_vector held;
      storage_of(held).nico_defer(state, rows_of_a + rows_of_b);
      return held;

}

inline var_vector nico_hold_read(const var* first,
                                 Eigen::Index R) {

      var_vector held;
      storage_of(held).nico_defer(new leaf_state(first, R), R);
      return held;

}

////
//// ---- A held vector read raw: nothing is made whole ----------------------------------------------------------
////
//// a parameter's vars exist and are given as they are; no other held vector has vars to give, so a reader that
//// asks for them is a reader whose route is not written yet (counted)
inline const var* nico_vars_of_a_held_vector(chunked_state* s) {

      if (const var* first = s->vars_of_a_parameter()) return first;
      number_without_a_route += 1;
      return nullptr;

}
//// a held vector is never written into raw: a writer's route is the indexed assignment's (counted)
inline var* nico_vars_to_write_of_a_held_vector(chunked_state*) {

      number_without_a_route += 1;
      return nullptr;

}
//// the same values in another shape (or the first rows * cols of them): the state itself in its own shape, else
//// a view the tape owns, always of the first state of those values (a view of a view is a view of its source)
inline chunked_state* nico_reshaped(chunked_state* s,
                                    Eigen::Index rows,
                                    Eigen::Index cols) {

      chunked_state* source = s->source_of_the_values();
      if (source->rows_ == rows && source->cols_ == cols) return source;
      return new reshaped_state(source, rows, cols);

}


////
//// ---- A held vector written into rows of a column of a matrix (or of a vector); a column of a held matrix read
////
//// a matrix's (or a vector's) own element buffer, taken over when a held vector is first written into part of it
//// (no var copied): the tape frees it with the rest
struct elements_of_the_tape final : public stan::math::chainable_alloc {

      var* elements_;
      std::size_t size_;

      elements_of_the_tape(var* elements,
                           std::size_t size) : elements_(elements), size_(size) {}
      ~elements_of_the_tape() {

            Eigen::internal::conditional_aligned_delete_auto<var, true>(elements_, size_);

      }

};

//// rows [begin, end) of one column: their values from a held state (from its column-major index first), or vars
//// that exist (from the run's first row)
struct run_of_a_column {

      Eigen::Index begin;
      Eigen::Index end;
      chunked_state* state;
      Eigen::Index first;
      const var* vars;

};

//// the same run, of its rows [lo, hi) only
inline run_of_a_column clipped(run_of_a_column run,
                               Eigen::Index lo,
                               Eigen::Index hi) {

      const Eigen::Index begin = std::max(run.begin, lo);
      const Eigen::Index shift = begin - run.begin;
      run.first += shift;
      if (run.vars != nullptr) run.vars += shift;
      run.begin = begin;
      run.end = std::min(run.end, hi);
      return run;

}

//// a matrix (or a vector) whose columns are runs of rows, each from a held state or from vars that exist: the
//// runs (a few per column, one more per write) are the tape's, never written again
struct columns_state final : public chunked_state {

      const run_of_a_column* runs_;
      //// the runs of column c are runs_[start_[c]], ..., runs_[start_[c + 1] - 1], their rows in order
      const Eigen::Index* start_;

      columns_state(Eigen::Index rows,
                    Eigen::Index cols,
                    const run_of_a_column* runs,
                    const Eigen::Index* start) : chunked_state(rows, cols), runs_(runs), start_(start) {}

      void make_rows_at(const int* idx,
                        Eigen::Index n,
                        var* out) override {

            auto& memory = stan::math::ChainableStack::instance_->memalloc_;
            int* local = memory.alloc_array<int>(n);
            Eigen::Index* where = memory.alloc_array<Eigen::Index>(n);
            var* got = memory.alloc_array<var>(n);
            for (Eigen::Index c = 0; c < cols_; ++c) {
                  for (Eigen::Index r = start_[c]; r < start_[c + 1]; ++r) {
                        const run_of_a_column& run = runs_[r];
                        Eigen::Index m = 0;
                        for (Eigen::Index i = 0; i < n; ++i) {
                              if (idx[i] < run.begin || idx[i] >= run.end) continue;
                              local[m] = static_cast<int>(idx[i] - run.begin);
                              where[m] = i;
                              ++m;
                        }
                        if (m == 0) continue;
                        if (run.state != nullptr) {
                              for (Eigen::Index j = 0; j < m; ++j) local[j] += static_cast<int>(run.first);
                              run.state->values_at(local, m, got);
                        } else {
                              outer_rows_at_of_the_piece(run.vars, local, m, got);
                        }
                        for (Eigen::Index j = 0; j < m; ++j) out[where[j] + c * n] = got[j];
                  }
            }

      }
      void make_values_at(const int* idx,
                          Eigen::Index n,
                          var* out) override {

            auto& memory = stan::math::ChainableStack::instance_->memalloc_;
            const Eigen::Index T = start_[cols_];
            //// (the run of each value: the last of its column's runs holding its row, as make_rows_at writes the
            //// runs in order, each over the ones before it; a row in no run is not written, as there)
            Eigen::Index* run_of = memory.alloc_array<Eigen::Index>(n);
            Eigen::Index* count = memory.alloc_array<Eigen::Index>(T + 1);
            std::fill(count, count + T + 1, Eigen::Index(0));
            for (Eigen::Index i = 0; i < n; ++i) {
                  const Eigen::Index c = idx[i] / rows_;
                  const Eigen::Index row = idx[i] - c * rows_;
                  Eigen::Index r = start_[c + 1] - 1;
                  while (r >= start_[c] && (row < runs_[r].begin || row >= runs_[r].end)) --r;
                  run_of[i] = r >= start_[c] ? r : -1;
                  if (run_of[i] >= 0) ++count[r + 1];
            }
            //// (the values grouped by run, in order of the values within each run)
            for (Eigen::Index r = 0; r < T; ++r) count[r + 1] += count[r];
            Eigen::Index* where = memory.alloc_array<Eigen::Index>(n);
            Eigen::Index* next = memory.alloc_array<Eigen::Index>(T);
            std::copy(count, count + T, next);
            for (Eigen::Index i = 0; i < n; ++i) {
                  if (run_of[i] >= 0) where[next[run_of[i]]++] = i;
            }
            int* local = memory.alloc_array<int>(n);
            var* got = memory.alloc_array<var>(n);
            for (Eigen::Index r = 0; r < T; ++r) {
                  const Eigen::Index m = count[r + 1] - count[r];
                  if (m == 0) continue;
                  const run_of_a_column& run = runs_[r];
                  const Eigen::Index* of_the_run = where + count[r];
                  for (Eigen::Index j = 0; j < m; ++j) {
                        const Eigen::Index i = of_the_run[j];
                        local[j] = static_cast<int>(idx[i] - (idx[i] / rows_) * rows_ - run.begin);
                  }
                  if (run.state != nullptr) {
                        for (Eigen::Index j = 0; j < m; ++j) local[j] += static_cast<int>(run.first);
                        run.state->values_at(local, m, got);
                  } else {
                        outer_rows_at_of_the_piece(run.vars, local, m, got);
                  }
                  for (Eigen::Index j = 0; j < m; ++j) out[of_the_run[j]] = got[j];
            }

      }
      void make_numbers(Eigen::Index begin,
                        Eigen::Index n,
                        double* out) override {

            for (Eigen::Index c = 0; c < cols_; ++c) {
                  for (Eigen::Index r = start_[c]; r < start_[c + 1]; ++r) {
                        const run_of_a_column& run = runs_[r];
                        const Eigen::Index lo = std::max(begin, run.begin);
                        const Eigen::Index hi = std::min(begin + n, run.end);
                        if (lo >= hi) continue;
                        double* to = out + c * n + (lo - begin);
                        if (run.state != nullptr) {
                              run.state->numbers_in(run.first + (lo - run.begin), hi - lo, to);
                        } else {
                              const var* from = run.vars + (lo - run.begin);
                              for (Eigen::Index i = 0; i < hi - lo; ++i) to[i] = from[i].val();
                        }
                  }
            }

      }
      void make_numbers_at(const int* idx,
                           Eigen::Index n,
                           double* out) override {

            //// (as make_values_at: each value from the last run of its column holding its row)
            auto& memory = stan::math::ChainableStack::instance_->memalloc_;
            const Eigen::Index T = start_[cols_];
            Eigen::Index* run_of = memory.alloc_array<Eigen::Index>(n);
            Eigen::Index* count = memory.alloc_array<Eigen::Index>(T + 1);
            std::fill(count, count + T + 1, Eigen::Index(0));
            for (Eigen::Index i = 0; i < n; ++i) {
                  const Eigen::Index c = idx[i] / rows_;
                  const Eigen::Index row = idx[i] - c * rows_;
                  Eigen::Index r = start_[c + 1] - 1;
                  while (r >= start_[c] && (row < runs_[r].begin || row >= runs_[r].end)) --r;
                  run_of[i] = r >= start_[c] ? r : -1;
                  if (run_of[i] >= 0) ++count[r + 1];
            }
            for (Eigen::Index r = 0; r < T; ++r) count[r + 1] += count[r];
            Eigen::Index* where = memory.alloc_array<Eigen::Index>(n);
            Eigen::Index* next = memory.alloc_array<Eigen::Index>(T);
            std::copy(count, count + T, next);
            for (Eigen::Index i = 0; i < n; ++i) {
                  if (run_of[i] >= 0) where[next[run_of[i]]++] = i;
            }
            int* local = memory.alloc_array<int>(n);
            double* got = memory.alloc_array<double>(n);
            for (Eigen::Index r = 0; r < T; ++r) {
                  const Eigen::Index m = count[r + 1] - count[r];
                  if (m == 0) continue;
                  const run_of_a_column& run = runs_[r];
                  const Eigen::Index* of_the_run = where + count[r];
                  for (Eigen::Index j = 0; j < m; ++j) {
                        const Eigen::Index i = of_the_run[j];
                        local[j] = static_cast<int>(idx[i] - (idx[i] / rows_) * rows_ - run.begin);
                  }
                  if (run.state != nullptr) {
                        for (Eigen::Index j = 0; j < m; ++j) local[j] += static_cast<int>(run.first);
                        run.state->numbers_at(local, m, got);
                  } else {
                        for (Eigen::Index j = 0; j < m; ++j) got[j] = run.vars[local[j]].val();
                  }
                  for (Eigen::Index j = 0; j < m; ++j) out[of_the_run[j]] = got[j];
            }

      }

 protected:

      void make_rows(Eigen::Index begin,
                     Eigen::Index n,
                     var* out) override {

            for (Eigen::Index c = 0; c < cols_; ++c) {
                  for (Eigen::Index r = start_[c]; r < start_[c + 1]; ++r) {
                        const run_of_a_column& run = runs_[r];
                        const Eigen::Index lo = std::max(begin, run.begin);
                        const Eigen::Index hi = std::min(begin + n, run.end);
                        if (lo >= hi) continue;
                        var* to = out + c * n + (lo - begin);
                        if (run.state != nullptr) {
                              run.state->values_in(run.first + (lo - run.begin), hi - lo, to);
                        } else {
                              Eigen::Map<const var_vector> read
                                  = outer_rows_of_the_piece(run.vars + (lo - run.begin), hi - lo);
                              std::copy(read.data(), read.data() + (hi - lo), to);
                        }
                  }
            }

      }

};

//// the runs of column c of a matrix of R rows as it is now, added to out: its own runs when it is held by
//// columns, else one run of its held state, else one run of its vars
inline void runs_of_the_column(chunked_state* s,
                               const var* elements,
                               Eigen::Index R,
                               Eigen::Index c,
                               std::vector<run_of_a_column>& out) {

      if (s == nullptr) {
            out.push_back({0, R, nullptr, 0, elements + c * R});
      } else if (const columns_state* by_columns = dynamic_cast<const columns_state*>(s)) {
            for (Eigen::Index r = by_columns->start_[c]; r < by_columns->start_[c + 1]; ++r) {
                  out.push_back(by_columns->runs_[r]);
            }
      } else {
            out.push_back({0, R, s, c * R, nullptr});
      }

}

//// a list made on the tape (the runs of a state, or where each column's runs start)
template <typename E>
inline const E* on_the_tape(const std::vector<E>& list) {

      E* out = stan::math::ChainableStack::instance_->memalloc_.alloc_array<E>(list.size());
      std::copy(list.begin(), list.end(), out);
      return out;

}

inline chunked_state* nico_column_of_a_held_matrix(chunked_state* s,
                                                   Eigen::Index R,
                                                   Eigen::Index c) {

      std::vector<run_of_a_column> runs;
      runs_of_the_column(s, nullptr, R, c, runs);
      const run_of_a_column& one = runs[0];
      if (runs.size() == 1 && one.state != nullptr && one.first == 0 && one.state->rows_ == R
          && one.state->cols_ == 1) {
            return one.state;
      }
      const std::vector<Eigen::Index> start = {0, static_cast<Eigen::Index>(runs.size())};
      return new columns_state(R, 1, on_the_tape(runs), on_the_tape(start));

}

//// the vars of a container that is not held, on the tape (data as new vars, as Stan's own cast makes them)
template <typename X>
inline const var* vars_on_the_tape_of(const X& x) {

      const Eigen::Index R = x.rows();
      const Eigen::Index C = x.cols();
      var* out = stan::math::ChainableStack::instance_->memalloc_.alloc_array<var>(R * C);
      for (Eigen::Index c = 0; c < C; ++c) {
            for (Eigen::Index r = 0; r < R; ++r) out[r + c * R] = x.coeff(r, c);
      }
      return out;

}

//// two matrices (or row vectors) one above the other (append_row): each column is the runs of A's column, then
//// those of B's, B's rows after A's; nothing is made whole
template <typename TA,
          typename TB>
inline var_matrix nico_stacked_matrix_of(const TA& A,
                                         const TB& B) {

      const Eigen::Index rows_of_a = A.rows();
      const Eigen::Index rows_of_b = B.rows();
      const Eigen::Index C = A.cols();
      chunked_state* a = held_state_of(A);
      chunked_state* b = held_state_of(B);
      const var* vars_of_a = a == nullptr ? vars_on_the_tape_of(A) : nullptr;
      const var* vars_of_b = b == nullptr ? vars_on_the_tape_of(B) : nullptr;
      std::vector<run_of_a_column> runs;
      std::vector<Eigen::Index> start = {0};
      for (Eigen::Index c = 0; c < C; ++c) {
            runs_of_the_column(a, vars_of_a, rows_of_a, c, runs);
            const std::size_t first_of_b = runs.size();
            runs_of_the_column(b, vars_of_b, rows_of_b, c, runs);
            for (std::size_t r = first_of_b; r < runs.size(); ++r) {
                  runs[r].begin += rows_of_a;
                  runs[r].end += rows_of_a;
            }
            start.push_back(static_cast<Eigen::Index>(runs.size()));
      }
      const Eigen::Index R = rows_of_a + rows_of_b;
      var_matrix held;
      storage_of(held).nico_defer(new columns_state(R, C, on_the_tape(runs), on_the_tape(start)), R, C);
      return held;

}

////
//// ---- A * B with B's columns to cut and A whole: by its values, each piece its columns of B times A ----------
////
//// true for an operand whose values can be read in its own column-major order (see below), a map of one too
template <typename X>
struct is_map_of_a_var_container : std::false_type {};
template <typename P>
struct is_map_of_a_var_container<Eigen::Map<P, 0, Eigen::Stride<0, 0>>>
    : std::integral_constant<bool,
                             std::is_same<std::decay_t<P>, var_vector>::value
                                 || std::is_same<std::decay_t<P>, var_row_vector>::value
                                 || std::is_same<std::decay_t<P>, var_matrix>::value> {};
template <typename X>
inline constexpr bool values_by_columns_v = std::is_same<X, var_vector>::value
                                            || std::is_same<X, var_row_vector>::value
                                            || std::is_same<X, var_matrix>::value
                                            || is_transpose_of_a_var_vector<X>::value
                                            || is_map_of_a_var_container<X>::value;

//// the values of a container of var in its own column-major order, as one state's: a held container's (its
//// source's, or the vector's that it transposes), else its vars as they are (borrowed on the tape)
template <typename X>
inline chunked_state* column_major_values_of(const X& x) {

      if constexpr (!values_by_columns_v<std::decay_t<X>>) {
            return nullptr;
      } else {
            if (chunked_state* s = held_state_of(x)) return s->source_of_the_values();
            return new leaf_state(vars_to_borrow(x), static_cast<Eigen::Index>(x.size()));
      }

}

//// columns [c, c + m) of a K x C container whose values are those of state s in column-major order, into out:
//// one run of a state of one column, else the runs of each column
inline void values_of_the_columns(chunked_state* s,
                                  Eigen::Index K,
                                  Eigen::Index c,
                                  Eigen::Index m,
                                  var* out) {

      if (s->cols_ == 1) {
            s->values_in(c * K, m * K, out);
            return;
      }
      for (Eigen::Index j = 0; j < m; ++j) {
            nico_column_of_a_held_matrix(s, K, c + j)->values_in(0, K, out + j * K);
      }

}

//// A * B (R x C) by its values in column-major order: the values of a piece are those of its columns; A (R x K)
//// is whole, B's columns are read from B's own values; Stan's own multiply on the current tape, on blocks of
//// columns whose values (of B and of the product) are fewer than the model's chunk size (never taken over)
template <typename OpA>
struct columns_of_a_product_state final : public chunked_state {

      OpA a_;
      chunked_state* b_;
      const Eigen::Index R_;
      const Eigen::Index K_;

      columns_of_a_product_state(Eigen::Index R,
                                 Eigen::Index K,
                                 Eigen::Index C,
                                 OpA&& a,
                                 chunked_state* b) : chunked_state(R * C), a_(std::move(a)), b_(b), R_(R),
                                                     K_(K) {}

      void make_rows_at(const int* idx,
                        Eigen::Index n,
                        var* out) override {

            //// (the values asked for in the order of their columns: each column made once)
            auto& memory = stan::math::ChainableStack::instance_->memalloc_;
            int* order = memory.alloc_array<int>(n);
            for (Eigen::Index i = 0; i < n; ++i) order[i] = static_cast<int>(i);
            std::stable_sort(order, order + n, [&](int i, int j) { return idx[i] / R_ < idx[j] / R_; });
            var* column = memory.alloc_array<var>(R_);
            Eigen::Index i = 0;
            while (i < n) {
                  const Eigen::Index c = idx[order[i]] / R_;
                  columns_of_the_product(c, 1, column);
                  for (; i < n && idx[order[i]] / R_ == c; ++i) out[order[i]] = column[idx[order[i]] - c * R_];
            }

      }

 protected:

      void make_rows(Eigen::Index begin,
                     Eigen::Index n,
                     var* out) override {

            if (n <= 0) return;
            const Eigen::Index first = begin / R_;
            const Eigen::Index m = (begin + n - 1) / R_ - first + 1;
            var* columns = stan::math::ChainableStack::instance_->memalloc_.alloc_array<var>(m * R_);
            columns_of_the_product(first, m, columns);
            std::copy(columns + (begin - first * R_), columns + (begin - first * R_) + n, out);

      }

 private:

      //// columns [c, c + m) of A * B, column-major, into out
      void columns_of_the_product(Eigen::Index c,
                                  Eigen::Index m,
                                  var* out) {

            const auto A = a_.piece(0, R_);
            const Eigen::Index block
                = std::max<Eigen::Index>(1, (chunk_size_of_the_model() - 1) / std::max(R_, K_));
            for (Eigen::Index j = 0; j < m; j += block) {
                  const Eigen::Index w = std::min(block, m - j);
                  var_matrix columns_of_b(K_, w);
                  values_of_the_columns(b_, K_, c + j, w, columns_of_b.data());
                  //// (Stan's multiply, found from its operands' own namespace when the product is made)
                  const var_matrix product = multiply(A, columns_of_b);
                  std::copy(product.data(), product.data() + R_ * w, out + j * R_);
            }

      }

};

//// true when A * B has B's columns to cut, or B is held or cut (the product of any size), with A whole (neither
//// its rows nor its columns grow with N) and B's values readable in its own column-major order
template <typename TA,
          typename TB>
inline bool nico_takes_over_product_by_columns(const TA& A,
                                               const TB& B) {

      if (inside_a_piece() || N_chunks_of_the_model <= 1) return false;
      if constexpr (!stan::is_eigen<std::decay_t<TA>>::value || !values_by_columns_v<std::decay_t<TB>>) {
            return false;
      } else {
            return !is_cut(A.rows()) && !is_cut(A.cols())
                   && (is_cut(A.rows() * B.cols()) || is_cut(static_cast<Eigen::Index>(B.size()))
                       || held_state_of(B) != nullptr);
      }

}

//// A * B as Plain (a matrix, or a row vector when A has one row): held by its values when they are cut, else
//// those values made on the current tape (one piece), as a small view of a held container is made
template <typename Plain,
          typename TA,
          typename TB>
inline Plain nico_defer_product_by_columns_as(const TA& A,
                                              const TB& B) {

      using left = whole_container<std::decay_t<TA>>;
      const Eigen::Index R = A.rows();
      const Eigen::Index K = A.cols();
      const Eigen::Index C = B.cols();
      auto* state = new columns_of_a_product_state<left>(R, K, C, left{A}, column_major_values_of(B));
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

////
//// ---- A vector repeated (rep_matrix) ------------------------------------------------------------------------
////
//// a vector of R values repeated as each column of an R x C matrix, or a row vector of C values repeated as each
//// of its R rows (Stan's rep_matrix), by the matrix's column-major order: value r + c * R is the source's value
//// r, or c; O(1) in size
struct repeated_state final : public chunked_state {

      chunked_state* source_;
      const Eigen::Index R_;
      const bool each_row_is_the_source_;

      repeated_state(chunked_state* source,
                     Eigen::Index R,
                     Eigen::Index C,
                     bool each_row_is_the_source) : chunked_state(R * C), source_(source), R_(R),
                                                    each_row_is_the_source_(each_row_is_the_source) {}
      void make_rows_at(const int* idx,
                        Eigen::Index n,
                        var* out) override {

            int* at = stan::math::ChainableStack::instance_->memalloc_.alloc_array<int>(n);
            const int R = static_cast<int>(R_);
            for (Eigen::Index i = 0; i < n; ++i) at[i] = each_row_is_the_source_ ? idx[i] / R : idx[i] % R;
            source_->values_at(at, n, out);

      }
      void make_numbers(Eigen::Index begin,
                        Eigen::Index n,
                        double* out) override {

            if (n <= 0) return;
            if (each_row_is_the_source_) {
                  const Eigen::Index first = begin / R_;
                  const Eigen::Index m = (begin + n - 1) / R_ - first + 1;
                  double* line = stan::math::ChainableStack::instance_->memalloc_.alloc_array<double>(m);
                  source_->numbers_in(first, m, line);
                  for (Eigen::Index i = 0; i < n; ++i) out[i] = line[(begin + i) / R_ - first];
                  return;
            }
            Eigen::Index k = begin;
            Eigen::Index left = n;
            while (left > 0) {
                  const Eigen::Index r = k % R_;
                  const Eigen::Index m = std::min(left, R_ - r);
                  source_->numbers_in(r, m, out);
                  k += m;
                  left -= m;
                  out += m;
            }

      }
      void make_numbers_at(const int* idx,
                           Eigen::Index n,
                           double* out) override {

            int* at = stan::math::ChainableStack::instance_->memalloc_.alloc_array<int>(n);
            const int R = static_cast<int>(R_);
            for (Eigen::Index i = 0; i < n; ++i) at[i] = each_row_is_the_source_ ? idx[i] / R : idx[i] % R;
            source_->numbers_at(at, n, out);

      }

 protected:

      void make_rows(Eigen::Index begin,
                     Eigen::Index n,
                     var* out) override {

            if (n <= 0) return;
            //// (each row the source: the source's values of the columns asked for, once, one per column)
            if (each_row_is_the_source_) {
                  const Eigen::Index first = begin / R_;
                  const Eigen::Index m = (begin + n - 1) / R_ - first + 1;
                  var* line = stan::math::ChainableStack::instance_->memalloc_.alloc_array<var>(m);
                  source_->values_in(first, m, line);
                  for (Eigen::Index i = 0; i < n; ++i) out[i] = line[(begin + i) / R_ - first];
                  return;
            }
            //// (each column the source: the rows asked for of each column, one run each)
            Eigen::Index k = begin;
            Eigen::Index left = n;
            while (left > 0) {
                  const Eigen::Index r = k % R_;
                  const Eigen::Index m = std::min(left, R_ - r);
                  source_->values_in(r, m, out);
                  k += m;
                  left -= m;
                  out += m;
            }

      }

};

//// Stan's rep_matrix of a vector (R values, n columns) or of a row vector (C values, n rows): held by its values
//// when the vector is held or they are cut, else Stan's own
template <typename V>
inline var_matrix nico_repeated_matrix_of(const V& x,
                                          int n) {

      constexpr bool each_row_is_the_source = std::decay_t<V>::RowsAtCompileTime == 1;
      const Eigen::Index L = static_cast<Eigen::Index>(x.size());
      const Eigen::Index R = each_row_is_the_source ? n : L;
      const Eigen::Index C = each_row_is_the_source ? L : n;
      chunked_state* s = held_state_of(x);
      if (s == nullptr && (inside_a_piece() || N_chunks_of_the_model <= 1 || !is_cut(R * C))) {
            if (each_row_is_the_source) return var_matrix(x.replicate(n, 1));
            return var_matrix(x.replicate(1, n));
      }
      if (R * C == 0) return var_matrix(R, C);
      chunked_state* source = s != nullptr ? s->source_of_the_values() : new leaf_state(vars_to_borrow(x), L);
      auto* state = new repeated_state(source, R, C, each_row_is_the_source);
      var_matrix out;
      if (!is_cut(R * C)) {
            out.resize(R, C);
            state->values_in(0, R * C, out.data());
            return out;
      }
      storage_of(out).nico_defer(state, R, C);
      return out;

}

////
//// ---- A product cut inside (A's columns, B's rows): each of its values a sum of N terms, closed --------------
////
//// true when A * B has its inner values cut (A's columns, B's rows) and fewer values than a chunk (K x C): each
//// value is the dot product of a row of A and a column of B, closed through the copy of nico_reduce_sum_static
template <typename TA,
          typename TB>
inline bool nico_takes_over_product_by_its_inner_values(const TA& A,
                                                        const TB& B) {

      if (inside_a_piece() || N_chunks_of_the_model <= 1) return false;
      if constexpr (!stan::is_eigen<TA>::value || !stan::is_eigen<TB>::value) {
            return false;
      } else {
            return is_cut(A.cols()) && !is_cut(A.rows() * B.cols());
      }

}

//// the transpose of a container of vars whose values are in one block (a plain one or a map of one)
template <typename T>
struct is_transpose_of_var_values : std::false_type {};
template <typename P>
struct is_transpose_of_var_values<Eigen::Transpose<P>>
    : std::integral_constant<bool, stan::is_var<stan::scalar_type_t<std::decay_t<P>>>::value
                                   && values_in_one_block<std::decay_t<P>>::value> {};

//// a container's values as a state, in its own column-major order: a held container's state, else a leaf of
//// its vars as one column of values (borrowed, or an expression's evaluated once into the arena, as Stan's own
//// functions take it), so that a view reads only the values it is asked for
template <typename M>
inline chunked_state* values_as_a_state(const M& m) {

      if (chunked_state* s = held_state_of(m)) return s->source_of_the_values();
      return new leaf_state(vars_to_borrow(m), static_cast<Eigen::Index>(m.size()));

}

//// n values of a state, first, first + stride, ..., as a held column vector: a view, nothing made
inline var_vector nico_line_of_the_values(chunked_state* source,
                                          Eigen::Index first,
                                          Eigen::Index stride,
                                          Eigen::Index n) {

      var_vector out;
      storage_of(out).nico_defer(new strided_state(source, first, stride, n), n);
      return out;

}

//// row k of A (K x N), its N values in order, given to g: vars as a view of A's values (of the container it is
//// the transpose of, column k there), data in a run of the arena (A's values by rows, copied once unless the
//// arena owns them: a closing's reverse pass reads its pieces again after the statement); source and values:
//// A's, made at the first row
template <typename TA,
          typename G>
inline void nico_with_row_of_the_left(const TA& A,
                                      chunked_state*& source,
                                      const double*& values,
                                      Eigen::Index k,
                                      const G& g) {

      using X = std::decay_t<TA>;
      const Eigen::Index K = A.rows();
      const Eigen::Index N = A.cols();
      if constexpr (is_map_of_a_plain<X>::value) {
            //// (borrowed, as Stan borrows a map: row k is every K-th value from k)
            g(Eigen::Map<const Eigen::Matrix<double, -1, 1>, 0, Eigen::InnerStride<>>(A.data() + k,
                                                                         N,
                                                                         Eigen::InnerStride<>(K)));
      } else if constexpr (is_transpose_of_a_map_of_a_plain<X>::value) {
            //// (column k of the map it is the transpose of, borrowed)
            g(Eigen::Map<const Eigen::Matrix<double, -1, 1>>(A.nestedExpression().data() + k * N, N));
      } else if constexpr (!stan::is_var<stan::scalar_type_t<X>>::value) {
            if (values == nullptr) values = values_of_the_arena<double>(A.transpose());
            g(Eigen::Map<const Eigen::Matrix<double, -1, 1>>(values + k * N, N));
      } else if constexpr (is_transpose_of_var_values<X>::value) {
            if (source == nullptr) source = values_as_a_state(A.nestedExpression());
            g(nico_line_of_the_values(source, k * N, 1, N));
      } else {
            if (source == nullptr) source = values_as_a_state(A);
            g(nico_line_of_the_values(source, k, K, N));
      }

}

//// column c of B (N x C), its N values in order, given to g: vars as a view of B's values (of the container it
//// is the transpose of, row c there), data in a run of the arena (B's values, copied once unless the arena owns
//// them); source and values: B's, made at the first column
template <typename TB,
          typename G>
inline void nico_with_column_of_the_right(const TB& B,
                                          chunked_state*& source,
                                          const double*& values,
                                          Eigen::Index c,
                                          const G& g) {

      using X = std::decay_t<TB>;
      const Eigen::Index N = B.rows();
      const Eigen::Index C = B.cols();
      if constexpr (is_transpose_of_a_map_of_a_plain<X>::value) {
            //// (row c of the map it is the transpose of, borrowed: every C-th value from c)
            g(Eigen::Map<const Eigen::Matrix<double, -1, 1>, 0, Eigen::InnerStride<>>(B.nestedExpression().data() + c,
                                                                         N,
                                                                         Eigen::InnerStride<>(C)));
      } else if constexpr (!stan::is_var<stan::scalar_type_t<X>>::value) {
            //// (a map of a plain container borrowed, as values_of_the_arena borrows one)
            if (values == nullptr) values = values_of_the_arena<double>(B);
            g(Eigen::Map<const Eigen::Matrix<double, -1, 1>>(values + c * N, N));
      } else if constexpr (is_transpose_of_var_values<X>::value) {
            if (source == nullptr) source = values_as_a_state(B.nestedExpression());
            g(nico_line_of_the_values(source, c, C, N));
      } else {
            if (source == nullptr) source = values_as_a_state(B);
            g(nico_line_of_the_values(source, c * N, 1, N));
      }

}

//// A * B as Plain, each of its K x C values the dot product of row k of A and column c of B, a sum of N terms
//// closed on reduce_sum_static's pieces (Stan's own dot_product on each piece's values): nothing of N is made
template <typename Plain,
          typename TA,
          typename TB>
inline Plain nico_product_by_its_inner_values_as(const TA& A,
                                                 const TB& B) {

      const Eigen::Index K = A.rows();
      const Eigen::Index C = B.cols();
      //// (Stan's dot_product, found from its operands' own namespace when a piece runs: every value has a var
      //// operand, whose namespace is stan::math)
      auto dot = [](const auto& a,
                    const auto& b) { return dot_product(a, b); };
      chunked_state* source_of_a = nullptr;
      chunked_state* source_of_b = nullptr;
      const double* values_of_a = nullptr;
      const double* values_of_b = nullptr;
      Plain out(K, C);
      for (Eigen::Index c = 0; c < C; ++c) {
            for (Eigen::Index k = 0; k < K; ++k) {
                  nico_with_row_of_the_left(A, source_of_a, values_of_a, k, [&](const auto& row_of_a) {

                        nico_with_column_of_the_right(B,
                                                      source_of_b,
                                                      values_of_b,
                                                      c,
                                                      [&](const auto& column_of_b) {

                              out(k, c) = nico_close_rowwise(dot, row_of_a, column_of_b);

                        });

                  });
            }
      }
      return out;

}

//// rows [a, a + n) of column c of a matrix (or of a vector, c = 0) of R x C values written from a held vector of
//// state v (its values from 0), or from vars that exist (from, on the arena): the container is held by columns
//// from then on, its other values as they were (an ordinary container's own buffer taken over, no var copied)
template <typename M>
inline void nico_write_into_the_column(M& x,
                                       Eigen::Index c,
                                       Eigen::Index a,
                                       Eigen::Index n,
                                       chunked_state* v,
                                       const var* from,
                                       bool through_a_view) {

      const Eigen::Index R = x.rows();
      const Eigen::Index C = x.cols();
      if (n <= 0) return;
      chunked_state* s = storage_of(x).nico_deferred();
      const var* elements = nullptr;
      if (s == nullptr) {
            var* taken = storage_of(x).nico_take_elements();
            new elements_of_the_tape(taken, static_cast<std::size_t>(R * C));
            elements = taken;
      } else if (through_a_view) {
            //// (the column's or the segment's own constructor asked the held container for its elements once,
            //// counted as a read with no route; this is its route, so that count is taken back)
            number_without_a_route -= 1;
      }
      std::vector<run_of_a_column> runs;
      std::vector<Eigen::Index> start;
      for (Eigen::Index k = 0; k < C; ++k) {
            start.push_back(static_cast<Eigen::Index>(runs.size()));
            if (k != c) {
                  runs_of_the_column(s, elements, R, k, runs);
                  continue;
            }
            std::vector<run_of_a_column> before;
            runs_of_the_column(s, elements, R, k, before);
            for (const run_of_a_column& run : before) {
                  if (run.begin < a) runs.push_back(clipped(run, run.begin, a));
            }
            runs.push_back({a, a + n, v, 0, from});
            for (const run_of_a_column& run : before) {
                  if (run.end > a + n) runs.push_back(clipped(run, a + n, run.end));
            }
      }
      start.push_back(static_cast<Eigen::Index>(runs.size()));
      chunked_state* by_columns = new columns_state(R, C, on_the_tape(runs), on_the_tape(start));
      if constexpr (std::is_same<M, var_matrix>::value) {
            storage_of(x).nico_defer(by_columns, R, C);
      } else {
            storage_of(x).nico_defer(by_columns, R);
      }

}

//// the values of a column of R rows after Stan's x[idx] = y (or m[idx, j] = y): row r is value from_[r] of y
//// (the last n with idx[n] = r + 1, as Stan assigns them one after another), or, when from_[r] is -1, its value
//// before; y's values from its held state, or from its vars (on the arena)
struct scattered_state final : public chunked_state {

      chunked_state* before_;
      chunked_state* y_;
      const var* y_vars_;
      const int* from_;

      scattered_state(Eigen::Index R,
                      chunked_state* before,
                      chunked_state* y,
                      const var* y_vars,
                      const int* from) : chunked_state(R), before_(before), y_(y), y_vars_(y_vars), from_(from) {}

      void make_rows_at(const int* idx,
                        Eigen::Index n,
                        var* out) override {

            values_of_the_rows(idx, n, out);

      }
      void make_numbers(Eigen::Index begin,
                        Eigen::Index n,
                        double* out) override {

            int* rows = stan::math::ChainableStack::instance_->memalloc_.alloc_array<int>(n);
            for (Eigen::Index i = 0; i < n; ++i) rows[i] = static_cast<int>(begin + i);
            numbers_of_the_rows(rows, n, out);

      }
      void make_numbers_at(const int* idx,
                           Eigen::Index n,
                           double* out) override {

            numbers_of_the_rows(idx, n, out);

      }
      //// (as values_of_the_rows, their numbers)
      void numbers_of_the_rows(const int* rows,
                               Eigen::Index n,
                               double* out) {

            auto& arena = stan::math::ChainableStack::instance_->memalloc_;
            int* at_before = arena.alloc_array<int>(n);
            int* at_y = arena.alloc_array<int>(n);
            int* where_before = arena.alloc_array<int>(n);
            int* where_y = arena.alloc_array<int>(n);
            Eigen::Index n_before = 0;
            Eigen::Index n_y = 0;
            for (Eigen::Index i = 0; i < n; ++i) {
                  const int k = from_[rows[i]];
                  if (k < 0) {
                        at_before[n_before] = rows[i];
                        where_before[n_before++] = static_cast<int>(i);
                  } else {
                        at_y[n_y] = k;
                        where_y[n_y++] = static_cast<int>(i);
                  }
            }
            double* read = arena.alloc_array<double>(std::max(n_before, n_y));
            if (n_before > 0) {
                  before_->numbers_at(at_before, n_before, read);
                  for (Eigen::Index q = 0; q < n_before; ++q) out[where_before[q]] = read[q];
            }
            if (n_y > 0) {
                  if (y_ != nullptr) {
                        y_->numbers_at(at_y, n_y, read);
                  } else {
                        for (Eigen::Index q = 0; q < n_y; ++q) read[q] = y_vars_[at_y[q]].val();
                  }
                  for (Eigen::Index q = 0; q < n_y; ++q) out[where_y[q]] = read[q];
            }

      }

 protected:

      void make_rows(Eigen::Index begin,
                     Eigen::Index n,
                     var* out) override {

            int* rows = stan::math::ChainableStack::instance_->memalloc_.alloc_array<int>(n);
            for (Eigen::Index i = 0; i < n; ++i) rows[i] = static_cast<int>(begin + i);
            values_of_the_rows(rows, n, out);

      }

 private:

      void values_of_the_rows(const int* rows,
                              Eigen::Index n,
                              var* out) {

            auto& arena = stan::math::ChainableStack::instance_->memalloc_;
            int* at_before = arena.alloc_array<int>(n);
            int* at_y = arena.alloc_array<int>(n);
            int* where_before = arena.alloc_array<int>(n);
            int* where_y = arena.alloc_array<int>(n);
            Eigen::Index n_before = 0;
            Eigen::Index n_y = 0;
            for (Eigen::Index i = 0; i < n; ++i) {
                  const int k = from_[rows[i]];
                  if (k < 0) {
                        at_before[n_before] = rows[i];
                        where_before[n_before++] = static_cast<int>(i);
                  } else {
                        at_y[n_y] = k;
                        where_y[n_y++] = static_cast<int>(i);
                  }
            }
            var* read = arena.alloc_array<var>(std::max(n_before, n_y));
            if (n_before > 0) {
                  before_->values_at(at_before, n_before, read);
                  for (Eigen::Index q = 0; q < n_before; ++q) out[where_before[q]] = read[q];
            }
            if (n_y > 0) {
                  if (y_ != nullptr) {
                        y_->values_at(at_y, n_y, read);
                  } else {
                        outer_rows_at_of_the_piece(y_vars_, at_y, n_y, read);
                  }
                  for (Eigen::Index q = 0; q < n_y; ++q) out[where_y[q]] = read[q];
            }

      }

};

//// Stan's x[idx] = y for a column vector x, or m[idx, j] = y for column c of a matrix (idx from 1, already
//// checked), when x or y is held: column c is then its values before with y's written over them, by index, a
//// held state of its own (the index once on the arena, R integers); Stan's own loop otherwise
template <typename M,
          typename Y>
inline void nico_scatter_into_the_column(M& x,
                                         Eigen::Index c,
                                         const std::vector<int>& ns,
                                         const Y& y) {

      //// (no rows written: Stan's own loop writes nothing)
      if (ns.empty()) return;
      const Eigen::Index R = x.rows();
      chunked_state* s = storage_of(x).nico_deferred();
      if constexpr (!stan::is_var<stan::value_type_t<Y>>::value) {
            //// (data written into a held column: its values as vars first, as Stan's own loop makes them)
            if (s != nullptr) {
                  const var_vector y_vars = y.template cast<var>();
                  nico_scatter_into_the_column(x, c, ns, y_vars);
                  return;
            }
      }
      chunked_state* v = held_state_of(y);
      if (s == nullptr && v == nullptr) {
            for (std::size_t n = 0; n < ns.size(); ++n) x.coeffRef(ns[n] - 1 + c * R) = y.coeff(n);
            return;
      }
      std::vector<run_of_a_column> runs;
      chunked_state* source = s == nullptr ? nullptr : s->source_of_the_values();
      runs_of_the_column(source, s == nullptr ? x.data() : nullptr, R, c, runs);
      const std::vector<Eigen::Index> start = {0, static_cast<Eigen::Index>(runs.size())};
      chunked_state* before = new columns_state(R, 1, on_the_tape(runs), on_the_tape(start));
      int* from = stan::math::ChainableStack::instance_->memalloc_.alloc_array<int>(R);
      std::fill(from, from + R, -1);
      for (std::size_t n = 0; n < ns.size(); ++n) from[ns[n] - 1] = static_cast<int>(n);
      //// (data never reaches here: it is written as vars above, or by Stan's own loop)
      const var* y_vars = nullptr;
      if constexpr (stan::is_var<stan::value_type_t<Y>>::value) {
            if (v == nullptr) y_vars = vars_to_borrow(y);
      }
      chunked_state* column = new scattered_state(R, before, v, y_vars, from);
      nico_write_into_the_column(x, c, 0, R, column, nullptr, false);

}

//// Stan's x[i] = y, m[i, j] = y, m[i, idx] = y and m[i] = y (from 0, already checked): element (rows[k],
//// cols[k]) of the container (a vector or row vector: its values as one column) written from value k of y (a
//// scalar: the same value for every k), in Stan's order (a later write of the same element stays); when it is
//// held, each column's runs are split once around its written rows (a run of one row from one var on the
//// arena: no index of R rows, no state per element); else Stan's own loop, y's values read through its state
template <typename M,
          typename Y>
inline void nico_write_into_the_elements(M& x,
                                         const std::vector<Eigen::Index>& rows,
                                         const std::vector<Eigen::Index>& cols,
                                         const Y& y) {

      const Eigen::Index n = static_cast<Eigen::Index>(rows.size());
      const bool one_column = M::RowsAtCompileTime == 1 || M::ColsAtCompileTime == 1;
      const Eigen::Index R = one_column ? x.size() : x.rows();
      const Eigen::Index C = one_column ? 1 : x.cols();
      var* values = stan::math::ChainableStack::instance_->memalloc_.alloc_array<var>(n);
      if constexpr (stan::is_stan_scalar<Y>::value) {
            const var one = y;
            std::fill(values, values + n, one);
      } else if constexpr (stan::is_var<stan::value_type_t<Y>>::value) {
            if (chunked_state* t = held_state_of(y)) {
                  t->values_in(0, n, values);
            } else {
                  for (Eigen::Index k = 0; k < n; ++k) values[k] = y.coeff(k);
            }
      } else {
            for (Eigen::Index k = 0; k < n; ++k) values[k] = y.coeff(k);
      }
      chunked_state* s = storage_of(x).nico_deferred();
      if (s == nullptr) {
            for (Eigen::Index k = 0; k < n; ++k) x.coeffRef(rows[k] + cols[k] * R) = values[k];
            return;
      }
      //// (each column's written rows in order, the last write of a row kept)
      std::vector<std::vector<std::pair<Eigen::Index, const var*>>> written(C);
      for (Eigen::Index k = 0; k < n; ++k) written[cols[k]].push_back({rows[k], values + k});
      std::vector<run_of_a_column> runs;
      std::vector<Eigen::Index> start;
      for (Eigen::Index c = 0; c < C; ++c) {
            start.push_back(static_cast<Eigen::Index>(runs.size()));
            std::vector<run_of_a_column> before;
            runs_of_the_column(s, nullptr, R, c, before);
            if (written[c].empty()) {
                  runs.insert(runs.end(), before.begin(), before.end());
                  continue;
            }
            std::vector<std::pair<Eigen::Index, const var*>>& at = written[c];
            std::stable_sort(at.begin(),
                             at.end(),
                             [](const auto& a, const auto& b) { return a.first < b.first; });
            std::vector<std::pair<Eigen::Index, const var*>> last;
            for (const auto& w : at) {
                  if (!last.empty() && last.back().first == w.first) {
                        last.back() = w;
                  } else {
                        last.push_back(w);
                  }
            }
            std::size_t q = 0;
            for (const run_of_a_column& run : before) {
                  Eigen::Index from = run.begin;
                  for (; q < last.size() && last[q].first < run.end; ++q) {
                        if (last[q].first > from) runs.push_back(clipped(run, from, last[q].first));
                        runs.push_back({last[q].first, last[q].first + 1, nullptr, 0, last[q].second});
                        from = last[q].first + 1;
                  }
                  if (from < run.end) runs.push_back(clipped(run, from, run.end));
            }
      }
      start.push_back(static_cast<Eigen::Index>(runs.size()));
      chunked_state* by_columns = new columns_state(R, C, on_the_tape(runs), on_the_tape(start));
      if constexpr (std::is_same<M, var_matrix>::value) {
            storage_of(x).nico_defer(by_columns, R, C);
      } else {
            storage_of(x).nico_defer(by_columns, R);
      }

}

}  // namespace chunked_var
}  // namespace nico

////
//// ---- A column vector, row vector or matrix of var assigned from another: a held one is shared, never read ---
////
namespace Eigen {
namespace internal {

template <typename Weak>
struct Assignment<nico::chunked_var::var_vector,
                  nico::chunked_var::var_vector,
                  assign_op<stan::math::var, stan::math::var>,
                  Dense2Dense,
                  Weak> {

      static void run(nico::chunked_var::var_vector& dst,
                      const nico::chunked_var::var_vector& src,
                      const assign_op<stan::math::var, stan::math::var>& func) {

            //// (its state is never written after it is made: the two vectors share it)
            if (nico::chunked_var::chunked_state* s = nico::chunked_var::storage_of(src).nico_deferred()) {
                  nico::chunked_var::storage_of(dst).nico_defer(s, src.rows());
                  return;
            }
            //// (a held vector written whole by an ordinary one is that ordinary vector's elements from then on)
            nico::chunked_var::storage_of(dst).nico_undefer();
            call_dense_assignment_loop(dst, src, func);

      }

};

//// a matrix assigned from a held matrix: the two share the state
template <typename Weak>
struct Assignment<nico::chunked_var::var_matrix,
                  nico::chunked_var::var_matrix,
                  assign_op<stan::math::var, stan::math::var>,
                  Dense2Dense,
                  Weak> {

      static void run(nico::chunked_var::var_matrix& dst,
                      const nico::chunked_var::var_matrix& src,
                      const assign_op<stan::math::var, stan::math::var>& func) {

            if (nico::chunked_var::chunked_state* s = nico::chunked_var::storage_of(src).nico_deferred()) {
                  nico::chunked_var::storage_of(dst).nico_defer(s, src.rows(), src.cols());
                  return;
            }
            nico::chunked_var::storage_of(dst).nico_undefer();
            call_dense_assignment_loop(dst, src, func);

      }

};

//// a matrix assigned from a held column vector (Stan's to_matrix: y = x; y.resize(m, n)): R x 1, the same state
template <typename Weak>
struct Assignment<nico::chunked_var::var_matrix,
                  nico::chunked_var::var_vector,
                  assign_op<stan::math::var, stan::math::var>,
                  Dense2Dense,
                  Weak> {

      static void run(nico::chunked_var::var_matrix& dst,
                      const nico::chunked_var::var_vector& src,
                      const assign_op<stan::math::var, stan::math::var>& func) {

            if (nico::chunked_var::chunked_state* s = nico::chunked_var::storage_of(src).nico_deferred()) {
                  nico::chunked_var::storage_of(dst).nico_defer(s, src.rows(), 1);
                  return;
            }
            nico::chunked_var::storage_of(dst).nico_undefer();
            call_dense_assignment_loop(dst, src, func);

      }

};

//// a column vector assigned from a held matrix of one column: the same state
template <typename Weak>
struct Assignment<nico::chunked_var::var_vector,
                  nico::chunked_var::var_matrix,
                  assign_op<stan::math::var, stan::math::var>,
                  Dense2Dense,
                  Weak> {

      static void run(nico::chunked_var::var_vector& dst,
                      const nico::chunked_var::var_matrix& src,
                      const assign_op<stan::math::var, stan::math::var>& func) {

            nico::chunked_var::chunked_state* s = nico::chunked_var::storage_of(src).nico_deferred();
            if (s != nullptr && src.cols() == 1) {
                  nico::chunked_var::storage_of(dst).nico_defer(s, src.rows());
                  return;
            }
            nico::chunked_var::storage_of(dst).nico_undefer();
            call_dense_assignment_loop(dst, src, func);

      }

};

//// a matrix assigned from a held row vector (1 x R), a row vector from a held matrix of one row, a row vector
//// from a held column vector transposed and back: the same values in the same order, the same state
template <typename Weak>
struct Assignment<nico::chunked_var::var_matrix,
                  nico::chunked_var::var_row_vector,
                  assign_op<stan::math::var, stan::math::var>,
                  Dense2Dense,
                  Weak> {

      static void run(nico::chunked_var::var_matrix& dst,
                      const nico::chunked_var::var_row_vector& src,
                      const assign_op<stan::math::var, stan::math::var>& func) {

            if (nico::chunked_var::chunked_state* s = nico::chunked_var::storage_of(src).nico_deferred()) {
                  nico::chunked_var::storage_of(dst).nico_defer(s, 1, src.cols());
                  return;
            }
            nico::chunked_var::storage_of(dst).nico_undefer();
            call_dense_assignment_loop(dst, src, func);

      }

};
template <typename Weak>
struct Assignment<nico::chunked_var::var_row_vector,
                  nico::chunked_var::var_matrix,
                  assign_op<stan::math::var, stan::math::var>,
                  Dense2Dense,
                  Weak> {

      static void run(nico::chunked_var::var_row_vector& dst,
                      const nico::chunked_var::var_matrix& src,
                      const assign_op<stan::math::var, stan::math::var>& func) {

            nico::chunked_var::chunked_state* s = nico::chunked_var::storage_of(src).nico_deferred();
            if (s != nullptr && src.rows() == 1) {
                  nico::chunked_var::storage_of(dst).nico_defer(s, src.cols());
                  return;
            }
            nico::chunked_var::storage_of(dst).nico_undefer();
            call_dense_assignment_loop(dst, src, func);

      }

};
template <typename Weak>
struct Assignment<nico::chunked_var::var_row_vector,
                  Transpose<const nico::chunked_var::var_vector>,
                  assign_op<stan::math::var, stan::math::var>,
                  Dense2Dense,
                  Weak> {

      static void run(nico::chunked_var::var_row_vector& dst,
                      const Transpose<const nico::chunked_var::var_vector>& src,
                      const assign_op<stan::math::var, stan::math::var>& func) {

            const nico::chunked_var::var_vector& v = src.nestedExpression();
            if (nico::chunked_var::chunked_state* s = nico::chunked_var::storage_of(v).nico_deferred()) {
                  nico::chunked_var::storage_of(dst).nico_defer(s, v.rows());
                  return;
            }
            nico::chunked_var::storage_of(dst).nico_undefer();
            call_dense_assignment_loop(dst, src, func);

      }

};
template <typename Weak>
struct Assignment<nico::chunked_var::var_vector,
                  Transpose<const nico::chunked_var::var_row_vector>,
                  assign_op<stan::math::var, stan::math::var>,
                  Dense2Dense,
                  Weak> {

      static void run(nico::chunked_var::var_vector& dst,
                      const Transpose<const nico::chunked_var::var_row_vector>& src,
                      const assign_op<stan::math::var, stan::math::var>& func) {

            const nico::chunked_var::var_row_vector& v = src.nestedExpression();
            if (nico::chunked_var::chunked_state* s = nico::chunked_var::storage_of(v).nico_deferred()) {
                  nico::chunked_var::storage_of(dst).nico_defer(s, v.cols());
                  return;
            }
            nico::chunked_var::storage_of(dst).nico_undefer();
            call_dense_assignment_loop(dst, src, func);

      }

};

//// a row vector assigned from a held row vector: the two share the state
template <typename Weak>
struct Assignment<nico::chunked_var::var_row_vector,
                  nico::chunked_var::var_row_vector,
                  assign_op<stan::math::var, stan::math::var>,
                  Dense2Dense,
                  Weak> {

      static void run(nico::chunked_var::var_row_vector& dst,
                      const nico::chunked_var::var_row_vector& src,
                      const assign_op<stan::math::var, stan::math::var>& func) {

            if (nico::chunked_var::chunked_state* s = nico::chunked_var::storage_of(src).nico_deferred()) {
                  nico::chunked_var::storage_of(dst).nico_defer(s, src.cols());
                  return;
            }
            nico::chunked_var::storage_of(dst).nico_undefer();
            call_dense_assignment_loop(dst, src, func);

      }

};


//// a held vector (or an ordinary one, into a held matrix) written into one whole column of a matrix: m[:, j] = v
template <typename Weak>
struct Assignment<Block<nico::chunked_var::var_matrix, -1, 1, true>,
                  nico::chunked_var::var_vector,
                  assign_op<stan::math::var, stan::math::var>,
                  Dense2Dense,
                  Weak> {

      static void run(Block<nico::chunked_var::var_matrix, -1, 1, true>& dst,
                      const nico::chunked_var::var_vector& src,
                      const assign_op<stan::math::var, stan::math::var>& func) {

            nico::chunked_var::var_matrix& m = dst.nestedExpression();
            nico::chunked_var::chunked_state* v = nico::chunked_var::storage_of(src).nico_deferred();
            if (v == nullptr && nico::chunked_var::storage_of(m).nico_deferred() == nullptr) {
                  call_dense_assignment_loop(dst, src, func);
                  return;
            }
            const stan::math::var* from = v == nullptr ? nico::chunked_var::vars_to_borrow(src) : nullptr;
            nico::chunked_var::nico_write_into_the_column(m, dst.startCol(), dst.startRow(), dst.rows(), v, from,
                                                          true);

      }

};

//// the same, into rows of one column: m[a:b, j] = v (a segment's own Block, the type Eigen assigns into)
template <typename Weak>
struct Assignment<Block<Block<nico::chunked_var::var_matrix, -1, 1, true>, -1, 1, false>,
                  nico::chunked_var::var_vector,
                  assign_op<stan::math::var, stan::math::var>,
                  Dense2Dense,
                  Weak> {

      static void run(Block<Block<nico::chunked_var::var_matrix, -1, 1, true>, -1, 1, false>& dst,
                      const nico::chunked_var::var_vector& src,
                      const assign_op<stan::math::var, stan::math::var>& func) {

            Block<nico::chunked_var::var_matrix, -1, 1, true>& column = dst.nestedExpression();
            nico::chunked_var::var_matrix& m = column.nestedExpression();
            nico::chunked_var::chunked_state* v = nico::chunked_var::storage_of(src).nico_deferred();
            if (v == nullptr && nico::chunked_var::storage_of(m).nico_deferred() == nullptr) {
                  call_dense_assignment_loop(dst, src, func);
                  return;
            }
            const stan::math::var* from = v == nullptr ? nico::chunked_var::vars_to_borrow(src) : nullptr;
            nico::chunked_var::nico_write_into_the_column(m,
                                                          column.startCol(),
                                                          column.startRow() + dst.startRow(),
                                                          dst.rows(),
                                                          v,
                                                          from,
                                                          true);

      }

};

//// the same, into rows of a vector: x[a:b] = v (also x[:b], x[a:]; a segment's own Block)
template <typename Weak>
struct Assignment<Block<nico::chunked_var::var_vector, -1, 1, false>,
                  nico::chunked_var::var_vector,
                  assign_op<stan::math::var, stan::math::var>,
                  Dense2Dense,
                  Weak> {

      static void run(Block<nico::chunked_var::var_vector, -1, 1, false>& dst,
                      const nico::chunked_var::var_vector& src,
                      const assign_op<stan::math::var, stan::math::var>& func) {

            nico::chunked_var::var_vector& x = dst.nestedExpression();
            nico::chunked_var::chunked_state* v = nico::chunked_var::storage_of(src).nico_deferred();
            if (v == nullptr && nico::chunked_var::storage_of(x).nico_deferred() == nullptr) {
                  call_dense_assignment_loop(dst, src, func);
                  return;
            }
            const stan::math::var* from = v == nullptr ? nico::chunked_var::vars_to_borrow(src) : nullptr;
            nico::chunked_var::nico_write_into_the_column(x, 0, dst.startRow(), dst.rows(), v, from, true);

      }

};

//// a column of a held matrix read into a vector, v = m[:, j]: the column's own state when it is one whole, else
//// a view of it (no var made)
template <typename Weak>
struct Assignment<nico::chunked_var::var_vector,
                  Block<nico::chunked_var::var_matrix, -1, 1, true>,
                  assign_op<stan::math::var, stan::math::var>,
                  Dense2Dense,
                  Weak> {

      static void run(nico::chunked_var::var_vector& dst,
                      const Block<nico::chunked_var::var_matrix, -1, 1, true>& src,
                      const assign_op<stan::math::var, stan::math::var>& func) {

            if (nico::chunked_var::chunked_state* s = nico::chunked_var::held_state_of(src)) {
                  nico::chunked_var::storage_of(dst).nico_defer(s, src.rows());
                  return;
            }
            nico::chunked_var::storage_of(dst).nico_undefer();
            call_dense_assignment_loop(dst, src, func);

      }

};
template <typename Weak>
struct Assignment<nico::chunked_var::var_vector,
                  Block<const nico::chunked_var::var_matrix, -1, 1, true>,
                  assign_op<stan::math::var, stan::math::var>,
                  Dense2Dense,
                  Weak> {

      static void run(nico::chunked_var::var_vector& dst,
                      const Block<const nico::chunked_var::var_matrix, -1, 1, true>& src,
                      const assign_op<stan::math::var, stan::math::var>& func) {

            if (nico::chunked_var::chunked_state* s = nico::chunked_var::held_state_of(src)) {
                  nico::chunked_var::storage_of(dst).nico_defer(s, src.rows());
                  return;
            }
            nico::chunked_var::storage_of(dst).nico_undefer();
            call_dense_assignment_loop(dst, src, func);

      }

};

}  // namespace internal
}  // namespace Eigen

////
//// ---- The settings and the counts, for R (.C) ----------------------------------------------------------------
////
extern "C" {

__attribute__((visibility("default"), weak)) void nico_chunked_var_set(int* N,
                                                                       int* N_chunks) {

      nico::chunked_var::N_of_the_model = *N;
      nico::chunked_var::N_chunks_of_the_model = *N_chunks;

}
__attribute__((visibility("default"), weak)) void nico_auto_chunking_reset_counts() {

      nico::chunked_var::number_chunked = 0;
      nico::chunked_var::number_without_a_route = 0;
      nico::chunked_var::number_copied_whole = 0;

}
__attribute__((visibility("default"), weak)) void nico_auto_chunking_counts(double* chunked,
                                                                            double* without_a_route) {

      *chunked = nico::chunked_var::number_chunked;
      *without_a_route = nico::chunked_var::number_without_a_route;

}
__attribute__((visibility("default"), weak)) void nico_auto_chunking_copied_whole(double* copied_whole) {

      *copied_whole = nico::chunked_var::number_copied_whole;

}

}

#include <NicoStan/auto_chunking_in_var/reductions_of_the_connection.hpp>
