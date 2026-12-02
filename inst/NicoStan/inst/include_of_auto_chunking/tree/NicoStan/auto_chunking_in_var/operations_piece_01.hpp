#pragma once
//// ---- Binding an argument: what it is, where its values and adjoints are ------------------------------------------
////
template <typename T, typename = void>
struct has_direct_access : std::false_type {};
template <typename T>
struct has_direct_access<T, std::enable_if_t<stan::is_eigen<T>::value>>
    : std::integral_constant<bool, (Eigen::internal::traits<T>::Flags & Eigen::DirectAccessBit) != 0
                                       && T::InnerStrideAtCompileTime == 1> {};

//// a held operation that reads the nuisance block binds the block's values and gradient where they are
constexpr std::uintptr_t gp_matrix_tag_bit = std::uintptr_t{1} << 50;
inline bool is_gp_tagged_storage(const var_matrix_storage& s) {

      return s.nico_in_columns()
             && (s.nico_operation_of_the_column(0) & gp_matrix_tag_bit) != 0;

}
//// ---- The nuisance block's gradient zeroed where it is first written in a gradient -------------------------------
inline void zero_the_nuisance_gradient_first_written(const double* const first,
                                                     const long span) {

      //// (cut FWP1-FW: every writer through this wrapper adds onto its rows, so they are zeroed where first written)
      (void)stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<false>(stan::math::internal::nicostan_nuisance_block,
                                                                                    first,
                                                                                    span);

}
inline void zero_the_rest_of_the_nuisance_gradient(stan::math::internal::nicostan_nuisance_block_t* const block) {

      stan::math::internal::nicostan_zero_the_rest_of_the_nuisance_gradient(block);

}
//// (a read a kernel binds with the block's gradient as its adjoints: kept to be zeroed chunk by chunk in the reverse;
////  a full list: the read zeroed whole now)
inline void a_read_bound_to_the_nuisance_gradient(double* const first,
                                                  const long rows,
                                                  const long stride) {

      stan::math::internal::nicostan_nuisance_block_t* const block = stan::math::internal::nicostan_nuisance_block;
      if (block == nullptr || !block->zeroed_lazily || block->zeroed_everything || rows <= 0) {
            return;
      }
      for (int k = 0; k < block->pending_count; k++) {
            if (block->pending_first[k] == first && block->pending_rows[k] == rows && block->pending_stride[k] == stride) {
                  return;
            }
      }
      if (block->pending_count == 25) {
            zero_the_nuisance_gradient_first_written(first, (rows - 1) * stride + 1);
            return;
      }
      block->pending_first[block->pending_count] = first;
      block->pending_rows[block->pending_count] = rows;
      block->pending_stride[block->pending_count] = stride;
      block->pending_count++;

}
//// (cut CLM1: the one gate and the one place the record's run is set, called BEFORE a chunk steps the rows [begin, end)
////  of the block: with a step set and no flag raised, the rows open the run or extend it at its end, and the chunk
////  steps them (true); any other shape (a second run) raises both flags, so this call's run is given back by the bridge,
////  the sampler makes every value itself (the chunk's kinetic sum is never read), and the next call steps nothing
////  (false). Nothing is stepped before this gate, so no value is ever stepped twice)
inline bool the_rows_may_be_stepped_inside_a_chunk(stan::math::internal::nicostan_nuisance_block_t* const block,
                                                   const int begin,
                                                   const int end) {

      if (block == nullptr || block->chunk_local_leapfrog_step == nullptr || block->the_step_failed_in_the_previous_call
          || block->a_stepped_row_was_written_again || end <= begin) {
            return false;
      }
      if (block->first_value_stepped_inside_the_chunks == block->end_of_the_values_stepped_inside_the_chunks) {
            block->first_value_stepped_inside_the_chunks = begin;
            block->end_of_the_values_stepped_inside_the_chunks = end;
            return true;
      }
      if (block->end_of_the_values_stepped_inside_the_chunks == begin) {
            block->end_of_the_values_stepped_inside_the_chunks = end;
            return true;
      }
      if (block->first_value_stepped_inside_the_chunks == end) {
            block->first_value_stepped_inside_the_chunks = begin;
            return true;
      }
      block->a_stepped_row_was_written_again = true;
      block->the_step_failed_in_the_previous_call = true;
      return false;

}
inline void note_if_stepped_slice_overlaps(stan::math::internal::nicostan_nuisance_block_t* const block,
                                           const double* const first,
                                           const long span) {

      if (block == nullptr || block->chunk_local_leapfrog_step == nullptr || first == nullptr || span <= 0
          || block->a_stepped_row_was_written_again) {
            return;
      }
      const int stepped_begin = block->first_value_stepped_inside_the_chunks;
      const int stepped_end = block->end_of_the_values_stepped_inside_the_chunks;
      if (stepped_end <= stepped_begin) {
            return;
      }
      if (first < block->gradient || first >= block->gradient + block->size) {
            return;
      }
      const long offset = static_cast<long>(first - block->gradient);
      const long slice_end = offset + span;
      if (offset < static_cast<long>(stepped_end) && slice_end > static_cast<long>(stepped_begin)) {
            block->a_stepped_row_was_written_again = true;
      }

}
//// (before the reverse of a closing chunk: bound reads zeroed where first written, and any overlap with stepped elements noted)
inline void zero_the_bound_reads_of_a_chunk(const long R,
                                            const long b,
                                            const long n) {

      stan::math::internal::nicostan_nuisance_block_t* const block = stan::math::internal::nicostan_nuisance_block;
      if (block == nullptr) {
            return;
      }
      if (block->zeroed_everything) {
            if (block->end_of_the_values_stepped_inside_the_chunks > block->first_value_stepped_inside_the_chunks) {
                  block->a_stepped_row_was_written_again = true;
            }
            return;
      }
      if (block->zeroed_lazily == false) {
            return;
      }
      (void)R;
      (void)b;
      (void)n;
      for (int k = 0; k < block->pending_count; k++) {
            const long span = (block->pending_rows[k] - 1) * block->pending_stride[k] + 1;
            note_if_stepped_slice_overlaps(block, block->pending_first[k], span);
            zero_the_nuisance_gradient_first_written(block->pending_first[k], span);
      }

}
inline void zero_the_bound_reads_of_a_chunk_slice(const long R,
                                                  const long b,
                                                  const long n,
                                                  const bool straight_slice) {

      if (straight_slice == false) {
            zero_the_bound_reads_of_a_chunk(R, b, n);
            return;
      }
      stan::math::internal::nicostan_nuisance_block_t* const block = stan::math::internal::nicostan_nuisance_block;
      if (block == nullptr) {
            return;
      }
      if (block->zeroed_everything) {
            if (block->end_of_the_values_stepped_inside_the_chunks > block->first_value_stepped_inside_the_chunks) {
                  block->a_stepped_row_was_written_again = true;
            }
            return;
      }
      if (block->zeroed_lazily == false) {
            return;
      }
      for (int k = 0; k < block->pending_count; k++) {
            if (block->pending_rows[k] == R && block->pending_stride[k] == 1 && b >= 0 && n > 0 && b + n <= R) {
                  note_if_stepped_slice_overlaps(block, block->pending_first[k] + b, n);
                  zero_the_nuisance_gradient_first_written(block->pending_first[k] + b, n);
            } else {
                  const long span = (block->pending_rows[k] - 1) * block->pending_stride[k] + 1;
                  note_if_stepped_slice_overlaps(block, block->pending_first[k], span);
                  zero_the_nuisance_gradient_first_written(block->pending_first[k], span);
            }
      }

}
inline void step_the_bound_nuisance_chunk(const long R,
                                          const long b,
                                          const long n) {

      stan::math::internal::nicostan_nuisance_block_t* const block = stan::math::internal::nicostan_nuisance_block;
      if (block == nullptr || block->chunk_local_leapfrog_step == nullptr
          || block->the_step_failed_in_the_previous_call || block->a_stepped_row_was_written_again
          || block->zeroed_lazily == false || block->zeroed_everything
          || block->pending_count != 1 || block->pending_stride[0] != 1 || block->pending_rows[0] != R
          || b < 0 || n <= 0 || b + n > R) {
            return;
      }
      if (block->pending_first[0] < block->gradient || block->pending_first[0] >= block->gradient + block->size) {
            return;
      }
      const long position = static_cast<long>(block->pending_first[0] - block->gradient);
      if (position + R > static_cast<long>(block->size)) {
            return;
      }
      int first = static_cast<int>(position + b);
      int end = static_cast<int>(position + b + n);
      const int main_first = block->first_value_read_on_the_main_tape;
      const int main_end = block->end_of_the_values_read_on_the_main_tape;
      if (main_first < main_end && main_first < end && main_end > first) {
            if (main_first <= first && main_end < end) {
                  first = main_end;
            } else if (main_first > first && main_end >= end) {
                  end = main_first;
            } else {
                  return;
            }
      }
      if (the_rows_may_be_stepped_inside_a_chunk(block, first, end)) {
            ::nicostan_chunk_local_leapfrog_step_t* const step = block->chunk_local_leapfrog_step;
            step->fn_make_the_step_of_the_values_first_to_end(step->NicoStan_pass_over_the_values, first, end);
      }

}
inline void bind_a_read_of_the_nuisance_block(operand& o) {

      if (o.kind != held_operation || o.operation < 0) return;
      const operation& held = state_of_this_thread().pool[o.operation];
      if (!held.reads_the_nuisance_block) return;
      o.kind = cut_numbers_with_adjoints;
      o.numbers = held.nuisance_values;
      a_read_bound_to_the_nuisance_gradient(held.nuisance_gradient, held.R, held.nuisance_stride);
      o.adjoints = held.nuisance_gradient;
      o.leading = o.rows;
      o.stride = held.nuisance_stride;

}

//// An array of vars that holds an operation (to_array_1d of a held vector): the pointer of its elements is the
//// operation's number, its lowest bit set, as a held vector's, and its size the operation's rows; it has no
//// element and no buffer. An operation reads it where it is; every other reader makes it whole first (the
//// members of std::vector of var below).
class held_array : public std::vector<stan::math::var> {

public:

      held_array(const std::uintptr_t number,
                 const long rows) noexcept {

            const std::uintptr_t first = (number << 3) | 1;
            const std::uintptr_t bytes = static_cast<std::uintptr_t>(rows) * sizeof(stan::math::var);
            this->_M_impl._M_start = reinterpret_cast<stan::math::var*>(first);
            this->_M_impl._M_finish = reinterpret_cast<stan::math::var*>(first + bytes);
            this->_M_impl._M_end_of_storage = this->_M_impl._M_finish;

      }
      held_array(const std::size_t position,
                 const long rows,
                 const bool) noexcept {

            const std::uintptr_t first = (static_cast<std::uintptr_t>(position) << 3) | 5;
            const std::uintptr_t bytes = static_cast<std::uintptr_t>(rows) * sizeof(stan::math::var);
            this->_M_impl._M_start = reinterpret_cast<stan::math::var*>(first);
            this->_M_impl._M_finish = reinterpret_cast<stan::math::var*>(first + bytes);
            this->_M_impl._M_end_of_storage = this->_M_impl._M_finish;

      }
      //// (the pointer of an array's elements as the array keeps it, read without making it whole)
      static std::uintptr_t first_of(const std::vector<stan::math::var>& v) noexcept {

            return reinterpret_cast<std::uintptr_t>(static_cast<const held_array&>(v)._M_impl._M_start);

      }

};
inline std::vector<stan::math::var> make_a_held_op_array(
    const std::uintptr_t number,
    const long rows) {

      return held_array(number, rows);

}
template <typename P>
inline bool is_a_held_array(const P& p) {

      if constexpr (std::is_same<std::decay_t<P>, std::vector<stan::math::var>>::value) {
            return (held_array::first_of(p) & 1) != 0;
      } else {
            return false;
      }

}
inline bool is_a_held_op_array(const std::vector<stan::math::var>& v) noexcept {

      return (held_array::first_of(v) & 7) == 1;

}
inline bool is_a_nuisance_array(const std::vector<stan::math::var>& v) noexcept {

      return (held_array::first_of(v) & 7) == 5;

}
inline std::size_t nuisance_position_of_array(const std::vector<stan::math::var>& v) noexcept {

      return static_cast<std::size_t>(held_array::first_of(v) >> 3);

}
inline std::uintptr_t operation_of_a_held_array(const std::vector<stan::math::var>& v) {

      return held_array::first_of(v) >> 3;

}
//// (cut BA60: held_operation_handle_of is defined in operations_piece_03.hpp; declared here so held_array_of's
////  bit-60 hold finds it, its arguments not depending on P)
inline std::uintptr_t held_operation_handle_of(const operand& source, const long rows);
//// (the array of a held vector or of a held array: the same operation, the same rows)
template <typename P>
inline std::vector<stan::math::var> held_array_of(const P& p) {

      if constexpr (is_a_column_of_var<std::decay_t<P>>::value) {
            if (storage_of(p).nico_is_a_nuisance()) {
                  const std::size_t npos = storage_of(p).nico_nuisance_position();
                  if ((npos & (std::size_t{1} << 60)) != 0) {
                        //// (a held vector of nuisance values made whole is a container made during sampling, whatever
                        ////  its size: stopped by name whenever this route runs, until the nuisance read is held)
                        // never_run_unchunked("held_array_of (a held vector of nuisance values made whole)",
                        //                     static_cast<long>(p.rows()));
                        // std::vector<stan::math::var> out(static_cast<std::size_t>(p.rows()));
                        // if (p.rows() > 0) fill_nuisance_values(out.data(), npos, p.rows());
                        // return out;
                        // return {};
                        //// (cut BA60: bit 60 is a column-array element vector (one element of each held column,
                        ////  col_array_row_bit). Its values are put in the evaluation's store made once
                        ////  (values_of_a_nuisance_row, vars_kept_for_a_read), held as one operation of them, and the
                        ////  array holds that operation: nothing is made whole, no buffer)
                        const long n_of_the_array = static_cast<long>(p.rows());
                        operand of_the_values;
                        of_the_values.kind = small_vars;
                        of_the_values.vars = values_of_a_nuisance_row(npos, n_of_the_array);
                        of_the_values.rows = n_of_the_array;
                        of_the_values.leading = n_of_the_array;
                        return held_array(held_operation_handle_of(of_the_values, n_of_the_array), n_of_the_array);
                  }
                  return held_array(npos, static_cast<long>(p.rows()), true);
            }
            operation_is_shared(storage_of(p).nico_operation());
            return held_array(storage_of(p).nico_operation(), static_cast<long>(p.rows()));
      } else if constexpr (std::is_same<std::decay_t<P>,
                                       Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
            using storage_type = Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>;
            const auto& storage = reinterpret_cast<const storage_type&>(p);
            if (storage.nico_is_a_nuisance_row()) {
                  const std::size_t npos = storage.nico_nuisance_position();
                  if ((npos & (std::size_t{1} << 60)) != 0) {
                        //// (a held row of nuisance values made whole is a container made during sampling, whatever its
                        ////  size: stopped by name whenever this route runs, until the nuisance read is held)
                        // never_run_unchunked("held_array_of (a held row of nuisance values made whole)",
                        //                     static_cast<long>(p.size()));
                        // std::vector<stan::math::var> out(static_cast<std::size_t>(p.size()));
                        // if (p.size() > 0) fill_nuisance_values(out.data(), npos, p.size());
                        // return out;
                        // return {};
                        //// (cut BA60: the row twin of the column case above, held the same way)
                        const long n_of_the_array = static_cast<long>(p.size());
                        operand of_the_values;
                        of_the_values.kind = small_vars;
                        of_the_values.vars = values_of_a_nuisance_row(npos, n_of_the_array);
                        of_the_values.rows = n_of_the_array;
                        of_the_values.leading = n_of_the_array;
                        return held_array(held_operation_handle_of(of_the_values, n_of_the_array), n_of_the_array);
                  }
                  return held_array(npos, static_cast<long>(p.size()), true);
            }
            operation_is_shared(storage.nico_operation());
            return held_array(storage.nico_operation(), static_cast<long>(p.size()));
      } else {
            if (is_a_nuisance_array(p)) {
                  return held_array(nuisance_position_of_array(p), static_cast<long>(p.size()), true);
            }
            operation_is_shared(operation_of_a_held_array(p));
            return held_array(operation_of_a_held_array(p), static_cast<long>(p.size()));
      }

}
//// (a reader that is not an operation: the operation's or nuisance's vars of all rows)
inline stan::math::var row_of_an_operation(const long k,
                                           const long i);
//// (the work of making a held array whole, out of line: every begin, end, [] and data of a std::vector of vars
////  reaches make_a_held_array_whole below, and an array that is not held must cost only the inlined test of its
////  first pointer, not a call)
__attribute__((noinline)) inline void make_the_held_array_whole_out_of_line(const std::vector<stan::math::var>& v);
__attribute__((always_inline)) inline void make_a_held_array_whole(const std::vector<stan::math::var>& v) {

      if (__builtin_expect(is_a_held_array(v), 0)) make_the_held_array_whole_out_of_line(v);

}
__attribute__((noinline)) inline void make_the_held_array_whole_out_of_line(const std::vector<stan::math::var>& v) {

      //// (a held array made whole is a container made during sampling, whatever its size: stopped by name whenever it
      ////  is asked for, until every reader of a held array reads it where it is held)
      never_run_unchunked(is_a_nuisance_array(v) ? "make_a_held_array_whole (a held array of nuisance values)"
                                                 : "make_a_held_array_whole (a held operation's array)",
                          static_cast<long>(v.size()));
      // if (is_a_nuisance_array(v)) {
      //       const std::size_t pos = nuisance_position_of_array(v);
      //       const std::size_t count = v.size();
      //       std::vector<stan::math::var> elements(count);
      //       if ((pos & (std::size_t{1} << 60)) != 0) {
      //             if (count > 0) fill_nuisance_values(elements.data(), pos, static_cast<Eigen::Index>(count));
      //       } else {
      //             for (std::size_t i = 0; i < count; i++) elements[i] = nuisance_value(pos + i);
      //       }
      //       const_cast<std::vector<stan::math::var>&>(v).swap(elements);
      //       return;
      // }
      // const std::uintptr_t op_num = operation_of_a_held_array(v);
      // const std::size_t count = v.size();
      // if (count <= 48 && rows_are_cut(static_cast<long>(count))) {
      //       std::vector<stan::math::var> elements(count);
      //       const long op_idx = static_cast<long>(op_num) - 1;
      //       for (std::size_t i = 0; i < count; i++) elements[i] = row_of_an_operation(op_idx, static_cast<long>(i));
      //       const_cast<std::vector<stan::math::var>&>(v).swap(elements);
      //       return;
      // }
      // const stan::math::var* whole = whole_vars_of_the_operation(op_num);
      // std::vector<stan::math::var> elements(whole, whole + count);
      // const_cast<std::vector<stan::math::var>&>(v).swap(elements);

}

//// (the numbers a call binds where they are: what owns them, a block's vector, the storage a map reads, the
////  vector itself; a column vector on the stack lends its buffer, kept until the next evaluation starts)
template <typename T>
struct bound_numbers_are_a_block : std::false_type {};
template <typename X, int R, int C, bool I>
struct bound_numbers_are_a_block<Eigen::Block<X, R, C, I>> : std::true_type {};
template <typename T>
struct bound_numbers_are_a_map : std::false_type {};
template <typename M, int O, typename S>
struct bound_numbers_are_a_map<Eigen::Map<M, O, S>> : std::true_type {};
//// (an Eigen::Map over a stack-local std::vector/Eigen::Matrix points to heap memory, so
////  testing not is_on_the_stack(x.data()) was falsely true; only treat a Map as outliving its
////  caller when its data already lives on the per-evaluation arena or numbers pool)
inline bool pointer_is_on_the_evaluation_arena(const void* const p) {

      if (p == nullptr) return false;
      if (stan::math::ChainableStack::instance_ != nullptr
          && stan::math::ChainableStack::instance_->memalloc_.in_stack(p)) {
            return true;
      }
      if (blocks_of_the_numbers_of_the_evaluation != nullptr) {
            const blocks_of_the_thread& storage = *blocks_of_the_numbers_of_the_evaluation;
            const double* const dp = static_cast<const double*>(p);
            for (int i = 0; i < storage.n; i++) {
                  if (dp >= storage.block[i] && dp < storage.block[i] + storage.capacity[i]) return true;
            }
      }
      //// (cut C2a part B: the engine storages' own blocks, carved apart from the numbers of the evaluation since C2a)
      if (off_tls_aux().blocks_engine_num != nullptr) {
            const blocks_of_the_thread& storage = *off_tls_aux().blocks_engine_num;
            const double* const dp = static_cast<const double*>(p);
            for (int i = 0; i < storage.n; i++) {
                  if (dp >= storage.block[i] && dp < storage.block[i] + storage.capacity[i]) return true;
            }
      }
      return false;

}
//// -------------------------------------------------------------------------------------
//// True when an Eigen::Map and its backing double buffer outlive the current evaluation:
//// arena buffers always outlive it; persistent model data members (Eigen::Map living off
//// the thread stack or in a caller frame above evaluation_frame) also outlive it; local
//// stack Eigen::Map temporaries over stack-local containers return false and are copied.
inline bool map_owner_outlives_evaluation(
    const void* const map_addr,
    const void* const data_ptr) {

      if (pointer_is_on_the_evaluation_arena(data_ptr)) {
            return true;
      }
      if (is_on_the_stack(data_ptr)) {
            return false;
      }
      if (!is_on_the_stack(map_addr)) {
            return true;
      }
      if (evaluation_runs()
          && pointer_to_the_state_of_this_chain() != nullptr
          && pointer_to_the_state_of_this_chain()->evaluation_frame != nullptr
          && static_cast<const char*>(map_addr) > pointer_to_the_state_of_this_chain()->evaluation_frame) {
            return true;
      }
      return false;

}
template <typename X>
inline bool bound_numbers_outlive_their_owner(const X& x) {

      using T = std::decay_t<X>;
      if constexpr (bound_numbers_are_a_block<T>::value) {
            return bound_numbers_outlive_their_owner(x.nestedExpression());
      } else if constexpr (bound_numbers_are_a_map<T>::value) {
            return map_owner_outlives_evaluation(
                static_cast<const void*>(&x),
                static_cast<const void*>(x.data()));
      } else if constexpr (std::is_same<T, Eigen::Matrix<double, -1, 1>>::value) {
            if (!is_on_the_stack(&x)) return true;
            if (!a_buffer_can_be_lent()) return false;
            using numbers_storage = Eigen::DenseStorage<double, -1, -1, 1, T::Options>;
            reinterpret_cast<const numbers_storage&>(x).nico_lend();
            return true;
      } else if constexpr (std::is_same<T, typename T::PlainObject>::value) {
            return !is_on_the_stack(&x);
      } else {
            return false;
      }

}
//// (numbers that die with their owner, read by a closing after it: a copy on the arena of the evaluation, the
////  columns side by side, made chunk by chunk)
inline void keep_the_bound_numbers_on_the_arena(operand& o,
                                                const long stride) {

      const long rows = o.rows;
      const long cols = o.cols;
      double* const kept = numbers_kept_for_a_read(rows * cols);
      const double* const numbers = o.numbers;
      for (long j = 0; j < cols; j++) {
            const auto copied = [&](const long b, const long n) {

                  std::copy(numbers + j * stride + b, numbers + j * stride + b + n, kept + j * rows + b);

            };
            for_each_chunk(rows, copied);
      }
      o.numbers = kept;
      o.leading = rows;

}
//// (copy a 1D slice of double numbers onto the arena if its owner is stack-local, compacting non-unit stride)
template <typename E>
inline void keep_slice_numbers_on_arena_if_local(operand& o,
                                                 const E& owner) {

      if (o.numbers != nullptr && o.rows > 0 && evaluation_runs()
          && !bound_numbers_outlive_their_owner(owner)) {
            double* const kept = numbers_kept_for_a_read(o.rows);
            if (o.stride == 1) {
                  std::memcpy(kept, o.numbers, static_cast<std::size_t>(o.rows) * sizeof(double));
            } else {
                  for (long k = 0; k < o.rows; k++) kept[k] = o.numbers[k * o.stride];
                  o.stride = 1;
            }
            o.numbers = kept;
      }

}
inline bool vars_are_deserializer_parameters(const stan::math::var* p,
                                             const long n) noexcept;
//// (copy a 1D slice of stan::math::var handles onto the arena unless backed by persistent deserializer
////  parameters, compacting non-unit stride so stack-local or reassigned matrices/row_vectors never UAF)
inline void keep_slice_vars_on_arena_if_local(operand& o) {

      if (o.vars != nullptr && o.rows > 0 && evaluation_runs()) {
            if (o.stride == 1 && pointer_is_on_the_evaluation_arena(o.vars)) {
                  return;
            }
            const long span = o.stride > 1 ? (o.rows - 1) * o.stride + 1 : o.rows;
            if (!vars_are_deserializer_parameters(o.vars, span)) {
                  stan::math::var* const kept = vars_kept_for_a_read(o.rows);
                  for (long k = 0; k < o.rows; k++) new (&kept[k]) stan::math::var(o.vars[k * o.stride]);
                  o.vars = kept;
                  o.stride = 1;
            }
      }

}
//// false when the argument cannot be bound (an expression, a matrix of var of cut rows, a row-major matrix)
template <typename V>
inline void materialize_partial_direct_row_write_if_any(V& x);
template <typename Q,
          bool = stan::is_eigen<Q>::value || ::nico::chunked_var::every_call_is_a_var_matrix<Q>::value>
struct nico_is_eigen_row : std::false_type {};
template <typename Q>
struct nico_is_eigen_row<Q, true> : std::integral_constant<bool, Q::RowsAtCompileTime == 1> {};
inline bool vars_are_deserializer_parameters(const stan::math::var* p,
                                             const long n) noexcept;
inline const double* probe_sentinel_double() noexcept {

      static const double value = 0.0;
      return &value;

}
inline double* probe_sentinel_adjoint() noexcept {

      //// (cut TS1: the thread's own place in its aux tables, made once; a shared static was written by every chain's
      ////  thread at once)
      return &off_tls_aux().probe_sentinel_adjoint_of_the_thread;

}
inline const stan::math::var_value<double>* probe_sentinel_var() noexcept {

      static const stan::math::var_value<double> value;
      return &value;

}
inline const int* probe_sentinel_int() noexcept {

      static const int value = 0;
      return &value;

}
template <typename P>
inline bool bind_with_mode(
    operand& o,
    const P& p,
    const bool probe_only) {

      using T = std::decay_t<P>;
      o = operand();
      o.object = static_cast<const void*>(&p);
      if constexpr (std::is_arithmetic<T>::value) {
            o.kind = std::is_integral<T>::value ? one_integer : one_number;
            o.number = static_cast<double>(p);
            return true;
      } else if constexpr (std::is_same<T, stan::math::var_value<double>>::value) {
            o.kind = one_var;
            o.node = p.vi_;
            return true;
      } else if constexpr (::nico::chunked_var::every_call_is_a_var_matrix<T>::value) {
            if constexpr (!std::is_same<typename T::value_type::Scalar, double>::value) {
                  return false;
            } else {
                  if (p.vi_ == nullptr) return false;
                  const auto& val_ref = p.val();
                  auto& adj_ref = p.adj();
                  if constexpr ((Eigen::internal::traits<std::decay_t<decltype(val_ref)>>::Flags
                                 & Eigen::DirectAccessBit) == 0
                                || (Eigen::internal::traits<std::decay_t<decltype(adj_ref)>>::Flags
                                    & Eigen::DirectAccessBit) == 0) {
                        return false;
                  } else {
                        const long n_rows = static_cast<long>(p.rows());
                        const long n_cols = static_cast<long>(p.cols());
                        if (n_cols == 1 || n_rows == 1) {
                              const long len = static_cast<long>(p.size());
                              const double* const val_ptr = val_ref.data();
                              double* const adj_ptr = adj_ref.data();
                              if (len > 0 && (val_ptr == nullptr || adj_ptr == nullptr)) {
                                    return false;
                              }
                              long elem_stride_v = 1;
                              long elem_stride_a = 1;
                              if (len > 1) {
                                    if (&val_ref.coeff(0) != val_ptr || &adj_ref.coeff(0) != adj_ptr) {
                                          return false;
                                    }
                                    elem_stride_v = static_cast<long>(&val_ref.coeff(1) - val_ptr);
                                    elem_stride_a = static_cast<long>(&adj_ref.coeff(1) - adj_ptr);
                                    if (elem_stride_v <= 0 || elem_stride_v != elem_stride_a) {
                                          return false;
                                    }
                              }
                              o.rows = len;
                              o.cols = 1;
                              o.leading = len;
                              o.stride = elem_stride_v;
                              o.numbers = val_ptr;
                              o.adjoints = adj_ptr;
                              o.object = nullptr;
                              o.kind = rows_are_cut(o.rows) ? cut_soa_vars : small_soa_vars;
                              return true;
                        }
                        if constexpr (T::value_type::IsRowMajor) {
                              return false;
                        } else {
                              const long val_inner = static_cast<long>(val_ref.innerStride());
                              const long adj_inner = static_cast<long>(adj_ref.innerStride());
                              const long val_outer = static_cast<long>(val_ref.outerStride());
                              const long adj_outer = static_cast<long>(adj_ref.outerStride());
                              if (val_inner != 1 || adj_inner != 1 || val_outer != adj_outer) {
                                    return false;
                              }
                              if (rows_are_cut(n_rows)) {
                                    return false;
                              }
                              o.rows = n_rows;
                              o.cols = n_cols;
                              o.leading = val_outer;
                              o.stride = 1;
                              o.numbers = val_ref.data();
                              o.adjoints = adj_ref.data();
                              o.object = nullptr;
                              o.kind = small_soa_vars;
                              return true;
                        }
                  }
            }
      } else if constexpr (stan::is_eigen<T>::value) {
            using S = typename T::Scalar;
            o.rows = p.rows();
            o.cols = p.cols();
            if constexpr (std::is_same<S, stan::math::var_value<double>>::value) {
                  if constexpr (is_a_column_of_var<T>::value) {
                        if (storage_of(p).nico_holds_an_operation()) {
                              if (!probe_only && tail_row_fold_of_this_thread != nullptr) {
                                    materialize_partial_direct_row_write_if_any(const_cast<T&>(p));
                              }
                              const long op_idx = static_cast<long>(storage_of(p).nico_operation()) - 1;
                              const operation& held_op = state_of_this_thread().pool[op_idx];
                              if (held_op.forward == &forward_of_a_parameter_column
                                  && held_op.operands[0].stride == 1
                                  && held_op.operands[0].vars != nullptr) {
                                    o.vars = held_op.operands[0].vars;
                                    if (!probe_only) {
                                          ::nico::auto_chunking::a_pointer_is_bound(o.vars);
                                    }
                                    o.rows = held_op.R;
                                    o.cols = 1;
                                    o.leading = o.rows;
                                    o.stride = 1;
                                    o.kind = rows_are_cut(o.rows) ? cut_vars : small_vars;
                                    return true;
                              }
                              o.operation = op_idx;
                              o.kind = held_operation;
                              if (!probe_only) {
                                    operation_is_shared(storage_of(p).nico_operation());
                              }
                              bind_a_read_of_the_nuisance_block(o);
                              return true;
                        }
                        if (storage_of(p).nico_is_a_nuisance()) {
                              const std::size_t pos = storage_of(p).nico_nuisance_position();
                              if (rows_are_cut(o.rows) && (pos & (std::size_t{1} << 60)) == 0) {
                                    if (probe_only) {
                                          o.kind = cut_numbers_with_adjoints;
                                          o.numbers = probe_sentinel_double();
                                          o.adjoints = probe_sentinel_adjoint();
                                          o.leading = o.rows;
                                          o.stride = 1;
                                          return true;
                                    }
                                    const auto num = hold_a_read_of_the_nuisance_block(
                                        pos,
                                        o.rows);
                                    o.operation = static_cast<long>(num) - 1;
                                    o.kind = held_operation;
                                    bind_a_read_of_the_nuisance_block(o);
                                    return true;
                              }
                              if (o.rows > 0 && evaluation_runs()) {
                                    if (probe_only) {
                                          o.vars = probe_sentinel_var();
                                          o.leading = o.rows;
                                          o.kind = small_vars;
                                          return true;
                                    }
                                    stan::math::var_value<double>* const kept = vars_kept_for_a_read(o.rows);
                                    fill_nuisance_values(
                                        kept,
                                        pos,
                                        o.rows);
                                    o.vars = kept;
                                    o.leading = o.rows;
                                    o.kind = small_vars;
                                    return true;
                              }
                        }
                  } else if constexpr (std::is_same<T, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
                        const auto& st = reinterpret_cast<
                            const Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>&>(p);
                        o.rows = p.cols();
                        o.cols = 1;
                        if (st.nico_holds_an_operation()) {
                              const long op_idx = static_cast<long>(st.nico_operation()) - 1;
                              const operation& held_op = state_of_this_thread().pool[op_idx];
                              if (held_op.forward == &forward_of_a_parameter_column
                                  && held_op.operands[0].stride == 1
                                  && held_op.operands[0].vars != nullptr) {
                                    o.vars = held_op.operands[0].vars;
                                    if (!probe_only) {
                                          ::nico::auto_chunking::a_pointer_is_bound(o.vars);
                                    }
                                    o.rows = held_op.R;
                                    o.cols = 1;
                                    o.leading = o.rows;
                                    o.stride = 1;
                                    o.kind = rows_are_cut(o.rows) ? cut_vars : small_vars;
                                    return true;
                              }
                              o.operation = op_idx;
                              o.kind = held_operation;
                              if (!probe_only) {
                                    operation_is_shared(st.nico_operation());
                              }
                              bind_a_read_of_the_nuisance_block(o);
                              return true;
                        }
                        if (st.nico_is_a_nuisance_row()) {
                              const std::size_t pos = st.nico_nuisance_position();
                              if (rows_are_cut(o.rows) && (pos & (std::size_t{1} << 60)) == 0) {
                                    if (probe_only) {
                                          o.kind = cut_numbers_with_adjoints;
                                          o.numbers = probe_sentinel_double();
                                          o.adjoints = probe_sentinel_adjoint();
                                          o.leading = o.rows;
                                          o.stride = 1;
                                          return true;
                                    }
                                    const auto num = hold_a_read_of_the_nuisance_block(
                                        pos,
                                        o.rows);
                                    o.operation = static_cast<long>(num) - 1;
                                    o.kind = held_operation;
                                    bind_a_read_of_the_nuisance_block(o);
                                    return true;
                              }
                              if (o.rows > 0 && evaluation_runs()) {
                                    if (probe_only) {
                                          o.vars = probe_sentinel_var();
                                          o.leading = o.rows;
                                          o.kind = small_vars;
                                          return true;
                                    }
                                    stan::math::var_value<double>* const kept = vars_kept_for_a_read(o.rows);
                                    fill_nuisance_values(
                                        kept,
                                        pos,
                                        o.rows);
                                    o.vars = kept;
                                    o.leading = o.rows;
                                    o.kind = small_vars;
                                    return true;
                              }
                        }
                        o.vars = p.data();
                        o.leading = o.rows;
                        o.kind = rows_are_cut(o.rows) ? cut_vars : small_vars;
                        if (!probe_only) {
                              ::nico::auto_chunking::a_pointer_is_bound(o.vars);
                              //// (a column that lends its buffer is read where it is: a writer takes a buffer of its own
                              ////  first; any other is read at a copy of its vars kept for the read)
                              bool lends_its_buffer = false;
                              if constexpr (is_a_column_of_var<T>::value) {
                                    lends_its_buffer = o.rows > 0 && evaluation_runs()
                                                       && storage_of(p).nico_lends_its_buffer();
                              }
                              if (o.rows > 0 && evaluation_runs()
                                  && !vars_are_deserializer_parameters(
                                      o.vars,
                                      o.rows)
                                  && !lends_its_buffer) {
                                    stan::math::var_value<double>* const kept = vars_kept_for_a_read(o.rows);
                                    for (long i = 0; i < o.rows; i++) {
                                          new (&kept[i]) stan::math::var_value<double>(o.vars[i]);
                                    }
                                    o.vars = kept;
                              }
                        }
                        return true;
                  }
                  if constexpr (!has_direct_access<T>::value || T::IsRowMajor) {
                        return false;
                  } else {
                        if (p.innerStride() != 1) return false;
                        if (o.cols > 1 && p.outerStride() != o.rows) return false;
                        if (rows_are_cut(o.rows) && o.cols != 1) return false;
                        o.vars = p.data();
                        o.leading = o.rows;
                        o.kind = rows_are_cut(o.rows) ? cut_vars : small_vars;
                        //// (never vars the model can still write: a vector that owns its buffer lends it, a
                        ////  writer then takes a buffer of its own; anything else is read at a copy of its vars
                        ////  kept on the arena of the evaluation)
                        if (!probe_only) {
                              ::nico::auto_chunking::a_pointer_is_bound(o.vars);
                              if (o.rows * o.cols > 0 && evaluation_runs()) {
                                    bool never_written = false;
                                    if constexpr (is_a_column_of_var<T>::value) {
                                          never_written = storage_of(p).nico_lends_its_buffer();
                                    }
                                    if (!never_written) {
                                          const long count = o.rows * o.cols;
                                          stan::math::var_value<double>* const kept = vars_kept_for_a_read(count);
                                          for (long i = 0; i < count; i++) {
                                                new (&kept[i]) stan::math::var_value<double>(o.vars[i]);
                                          }
                                          o.vars = kept;
                                    }
                              }
                        }
                        return true;
                  }
            } else if constexpr (std::is_same<S, double>::value) {
                  if constexpr (T::RowsAtCompileTime == 1 && T::ColsAtCompileTime == -1) {
                        o.rows = p.cols();
                        o.cols = 1;
                        if constexpr (!has_direct_access<T>::value) {
                              if (!evaluation_runs()) return false;
                              o.leading = o.rows;
                              o.kind = rows_are_cut(o.rows) ? cut_numbers : small_numbers;
                              if (probe_only) {
                                    o.numbers = probe_sentinel_double();
                                    return true;
                              }
                              double* const kept = numbers_kept_for_a_read(
                                  std::max<long>(
                                      o.rows,
                                      1));
                              Eigen::Map<Eigen::Matrix<double, 1, -1>>(
                                  kept,
                                  o.rows) = p;
                              o.numbers = kept;
                              return true;
                        } else if (p.innerStride() != 1) {
                              if (!evaluation_runs()) return false;
                              o.leading = o.rows;
                              o.kind = rows_are_cut(o.rows) ? cut_numbers : small_numbers;
                              if (probe_only) {
                                    o.numbers = probe_sentinel_double();
                                    return true;
                              }
                              double* const kept = numbers_kept_for_a_read(
                                  std::max<long>(
                                      o.rows,
                                      1));
                              Eigen::Map<Eigen::Matrix<double, 1, -1>>(
                                  kept,
                                  o.rows) = p;
                              o.numbers = kept;
                              return true;
                        } else {
                              o.numbers = p.data();
                              o.leading = o.rows;
                              o.kind = rows_are_cut(o.rows) ? cut_numbers : small_numbers;
                              if (!probe_only && o.rows > 0 && evaluation_runs()
                                  && !bound_numbers_outlive_their_owner(p)) {
                                    keep_the_bound_numbers_on_the_arena(
                                        o,
                                        o.leading);
                              }
                              return true;
                        }
                  } else if constexpr (!has_direct_access<T>::value && T::ColsAtCompileTime == 1) {
                        //// (an expression of numbers that is a column: its values, on the arena)
                        if (!evaluation_runs()) return false;
                        o.leading = o.rows;
                        o.kind = rows_are_cut(o.rows) ? cut_numbers : small_numbers;
                        if (probe_only) {
                              o.numbers = probe_sentinel_double();
                              return true;
                        }
                        double* const kept = numbers_kept_for_a_read(
                            std::max<long>(
                                o.rows,
                                1));
                        Eigen::Map<Eigen::Matrix<double, -1, 1>>(
                            kept,
                            o.rows) = p;
                        o.numbers = kept;
                        return true;
                  } else if constexpr (!has_direct_access<T>::value
                                       || (T::IsRowMajor && T::ColsAtCompileTime != 1)) {
                        return false;
                  } else if (p.innerStride() != 1) {
                        if (!evaluation_runs()) return false;
                        o.leading = o.rows;
                        o.kind = rows_are_cut(o.rows) ? cut_numbers : small_numbers;
                        if (probe_only) {
                              o.numbers = probe_sentinel_double();
                              return true;
                        }
                        const long total = std::max<long>(
                            o.rows * o.cols,
                            1);
                        double* const kept = numbers_kept_for_a_read(total);
                        Eigen::Map<Eigen::Matrix<double, -1, -1>>(
                            kept,
                            o.rows,
                            o.cols) = p;
                        o.numbers = kept;
                        return true;
                  } else {
                        o.numbers = p.data();
                        o.leading = o.cols > 1 ? p.outerStride() : o.rows;
                        o.kind = rows_are_cut(o.rows) ? cut_numbers : small_numbers;
                        if (!probe_only && o.rows * o.cols > 0 && evaluation_runs()
                            && !bound_numbers_outlive_their_owner(p)) {
                              keep_the_bound_numbers_on_the_arena(
                                  o,
                                  o.leading);
                        }
                        return true;
                  }
            } else {
                  return false;
            }
      } else if constexpr (stan::is_std_vector<T>::value) {
            using S = typename T::value_type;
            o.rows = static_cast<long>(p.size());
            if constexpr (std::is_same<S, stan::math::var_value<double>>::value) {
                  if constexpr (std::is_same<T, std::vector<stan::math::var_value<double>>>::value) {
                        if (is_a_held_op_array(p)) {
                              o.operation = static_cast<long>(operation_of_a_held_array(p)) - 1;
                              o.kind = held_operation;
                              if (!probe_only) {
                                    operation_is_shared(operation_of_a_held_array(p));
                              }
                              bind_a_read_of_the_nuisance_block(o);
                              return true;
                        }
                        if (is_a_nuisance_array(p)) {
                              const std::size_t pos = nuisance_position_of_array(p);
                              if (rows_are_cut(o.rows) && (pos & (std::size_t{1} << 60)) == 0) {
                                    if (probe_only) {
                                          o.kind = cut_numbers_with_adjoints;
                                          o.numbers = probe_sentinel_double();
                                          o.adjoints = probe_sentinel_adjoint();
                                          o.leading = o.rows;
                                          o.stride = 1;
                                          return true;
                                    }
                                    const auto num = hold_a_read_of_the_nuisance_block(
                                        pos,
                                        o.rows);
                                    o.operation = static_cast<long>(num) - 1;
                                    o.kind = held_operation;
                                    bind_a_read_of_the_nuisance_block(o);
                                    return true;
                              }
                              if (o.rows > 0 && evaluation_runs()) {
                                    if (probe_only) {
                                          o.vars = probe_sentinel_var();
                                          o.leading = o.rows;
                                          o.kind = small_vars;
                                          return true;
                                    }
                                    stan::math::var_value<double>* const kept = vars_kept_for_a_read(o.rows);
                                    fill_nuisance_values(
                                        kept,
                                        pos,
                                        o.rows);
                                    o.vars = kept;
                                    o.leading = o.rows;
                                    o.kind = small_vars;
                                    return true;
                              }
                        }
                  }
                  o.vars = p.data();
                  o.leading = o.rows;
                  o.kind = rows_are_cut(o.rows) ? cut_vars : small_vars;
                  //// (an array can be written again or die before a closing that read it runs again: its vars
                  ////  on the arena of the evaluation, each as it is)
                  if (!probe_only) {
                        ::nico::auto_chunking::a_pointer_is_bound(o.vars);
                        if (o.rows > 0 && evaluation_runs()) {
                              stan::math::var_value<double>* const kept = vars_kept_for_a_read(o.rows);
                              std::memcpy(
                                  static_cast<void*>(kept),
                                  static_cast<const void*>(p.data()),
                                  static_cast<std::size_t>(o.rows) * sizeof(stan::math::var_value<double>));
                              o.vars = kept;
                        }
                  }
                  return true;
            } else if constexpr (std::is_same<S, double>::value) {
                  o.numbers = p.data();
                  o.leading = o.rows;
                  o.kind = rows_are_cut(o.rows) ? cut_numbers : small_numbers;
                  if (!probe_only && o.rows > 0 && evaluation_runs() && is_on_the_stack(&p)) {
                        keep_the_bound_numbers_on_the_arena(
                            o,
                            o.rows);
                  }
                  return true;
            } else if constexpr (std::is_same<S, int>::value) {
                  o.integers = p.data();
                  o.leading = o.rows;
                  o.kind = rows_are_cut(o.rows) ? cut_integers : small_integers;
                  //// (an array of integers on the stack: a copy on the arena of the evaluation)
                  if (!probe_only && o.rows > 0 && evaluation_runs() && is_on_the_stack(&p)) {
                        int* const kept = integers_kept_for_a_read(o.rows);
                        const int* const integers = o.integers;
                        const auto copied = [&](const long b, const long n) {

                              std::copy(
                                  integers + b,
                                  integers + b + n,
                                  kept + b);

                        };
                        for_each_chunk(
                            o.rows,
                            copied);
                        o.integers = kept;
                  }
                  return true;
            } else {
                  return false;
            }
      } else {
            return false;
      }

}
template <typename P>
inline bool bind(
    operand& o,
    const P& p) {

      return bind_with_mode(
          o,
          p,
          false);

}

//// (a GLM design matrix: direct column-major rows, including vars; a row vector broadcasts)
template <::nico::chunked_var::call name, typename P>
inline bool bind_the_call_operand_with_mode(
    operand& o,
    const P& p,
    const int index,
    const bool probe_only) {

#ifdef NICOSTAN_A4_FUSED
      if constexpr ((name == ::nico::chunked_var::call::of_nico_bernoulli_logit_glm_with_a_tensor_product_basis_lpmf
                     || name == ::nico::chunked_var::call::of_nico_bernoulli_probit_glm_with_a_tensor_product_basis_lpmf)
                    && stan::is_eigen<std::decay_t<P>>::value) {
            using T = std::decay_t<P>;
            using S = typename T::Scalar;
            if (index == 6) {
                  if constexpr (std::is_same<T, var_matrix>::value) {
                        const auto& storage = reinterpret_cast<const var_matrix_storage&>(p);
                        if (!probe_only && is_gp_tagged_storage(storage)) (void)p.data();
                        if (storage.nico_in_columns() && !is_gp_tagged_storage(storage)) {
                              o = operand();
                              o.kind = held_columns;
                              o.rows = p.rows();
                              o.cols = p.cols();
                              o.leading = o.rows;
                              o.object = &storage;
                              for (long j = 0; j < o.cols; j++) {
                                    if (storage.nico_operation_of_the_column(j) == 0) return false;
                              }
                              return true;
                        }
                  }
                  if constexpr (has_direct_access<T>::value && !T::IsRowMajor
                                && (std::is_same<S, stan::math::var_value<double>>::value || std::is_same<S, double>::value)) {
                        o = operand();
                        o.rows = p.rows();
                        o.cols = p.cols();
                        if constexpr (std::is_same<S, stan::math::var_value<double>>::value) {
                              const stan::math::var_value<double>* const src = p.data();
                              const long src_ld = o.cols > 1 ? p.outerStride() : o.rows;
                              if (!probe_only && o.rows * o.cols > 0 && evaluation_runs()) {
                                    stan::math::var_value<double>* const kept = vars_kept_for_a_read(o.rows * o.cols);
                                    for (long j = 0; j < o.cols; j++) {
                                          for (long i = 0; i < o.rows; i++) {
                                                new (&kept[j * o.rows + i]) stan::math::var_value<double>(src[j * src_ld + i]);
                                          }
                                    }
                                    o.vars = kept;
                                    o.leading = o.rows;
                              } else {
                                    o.vars = src;
                                    o.leading = src_ld;
                              }
                              o.kind = small_vars;
                        } else {
                              o.numbers = p.data();
                              o.leading = o.cols > 1 ? p.outerStride() : o.rows;
                              o.kind = small_numbers;
                              if (!probe_only && o.rows * o.cols > 0 && evaluation_runs()
                                  && !bound_numbers_outlive_their_owner(p)) {
                                    keep_the_bound_numbers_on_the_arena(
                                        o,
                                        o.leading);
                              }
                        }
                        return true;
                  }
            }
      }
#endif
      if constexpr (name == ::nico::chunked_var::call::of_nico_bernoulli_logit_glm_with_coefficients_by_group_lpmf
                    && stan::is_eigen<std::decay_t<P>>::value) {
            using T = std::decay_t<P>;
            using S = typename T::Scalar;
            if (index == 4) {
                  if constexpr (std::is_same<T, var_matrix>::value) {
                        const auto& storage = reinterpret_cast<const var_matrix_storage&>(p);
                        if (!probe_only && is_gp_tagged_storage(storage)) (void)p.data();
                        if (storage.nico_in_columns() && !is_gp_tagged_storage(storage)) {
                              o = operand();
                              o.kind = held_columns;
                              o.rows = p.rows();
                              o.cols = p.cols();
                              o.leading = o.rows;
                              o.object = &storage;
                              for (long j = 0; j < o.cols; j++) {
                                    if (storage.nico_operation_of_the_column(j) == 0) return false;
                              }
                              return true;
                        }
                  }
                  if constexpr (has_direct_access<T>::value && !T::IsRowMajor
                                && (std::is_same<S, stan::math::var_value<double>>::value || std::is_same<S, double>::value)) {
                        o = operand();
                        o.rows = p.rows();
                        o.cols = p.cols();
                        o.leading = p.outerStride();
                        if constexpr (std::is_same<S, stan::math::var_value<double>>::value) {
                              o.vars = p.data();
                              o.kind = rows_are_cut(o.rows) ? cut_vars : small_vars;
                              if (!probe_only) {
                                    ::nico::auto_chunking::a_pointer_is_bound(o.vars);
                                    if (o.rows * o.cols > 0 && evaluation_runs()) {
                                          const long span = (o.cols > 1 ? (o.cols - 1) * o.leading : 0) + o.rows;
                                          const bool on_arena = (o.leading == o.rows)
                                              && pointer_is_on_the_evaluation_arena(o.vars);
                                          if (!on_arena
                                              && !vars_are_deserializer_parameters(
                                                  o.vars,
                                                  span)) {
                                                stan::math::var_value<double>* const kept = vars_kept_for_a_read(o.rows * o.cols);
                                                for (long c = 0; c < o.cols; c++) {
                                                      const stan::math::var_value<double>* const src = o.vars + c * o.leading;
                                                      stan::math::var_value<double>* const dst = kept + c * o.rows;
                                                      for (long r = 0; r < o.rows; r++) {
                                                            new (&dst[r]) stan::math::var_value<double>(src[r]);
                                                      }
                                                }
                                                o.vars = kept;
                                                o.leading = o.rows;
                                          }
                                    }
                              }
                        } else {
                              o.numbers = p.data();
                              o.kind = rows_are_cut(o.rows) ? cut_numbers : small_numbers;
                              if (!probe_only && o.rows * o.cols > 0 && evaluation_runs()
                                  && !bound_numbers_outlive_their_owner(p)) {
                                    keep_the_bound_numbers_on_the_arena(
                                        o,
                                        o.leading);
                              }
                        }
                        return true;
                  }
            }
      }
      if constexpr ((name == ::nico::chunked_var::call::of_ordered_logistic_glm_lpmf
                     || name == ::nico::chunked_var::call::of_nico_ordered_logistic_glm_lpmf
                     || name == ::nico::chunked_var::call::of_poisson_log_glm_lpmf
                     || name == ::nico::chunked_var::call::of_bernoulli_logit_glm_lpmf
                     || name == ::nico::chunked_var::call::of_nico_poisson_log_glm_lpmf
                     || name == ::nico::chunked_var::call::of_nico_bernoulli_logit_glm_lpmf
                     || name == ::nico::chunked_var::call::of_normal_id_glm_lpdf
                     || name == ::nico::chunked_var::call::of_neg_binomial_2_log_glm_lpmf
                     || name == ::nico::chunked_var::call::of_binomial_logit_glm_lpmf)
                    && std::is_same<std::decay_t<P>, var_matrix>::value) {
            constexpr int x_idx = (name == ::nico::chunked_var::call::of_binomial_logit_glm_lpmf) ? 2 : 1;
            const auto& storage = reinterpret_cast<const var_matrix_storage&>(p);
            if (!probe_only && index == x_idx && is_gp_tagged_storage(storage)) (void)p.data();
            if (index == x_idx && storage.nico_in_columns() && !is_gp_tagged_storage(storage)) {
                  o = operand();
                  o.kind = held_columns;
                  o.rows = p.rows();
                  o.cols = p.cols();
                  o.leading = o.rows;
                  o.object = &storage;
                  for (long j = 0; j < o.cols; j++) {
                        if (storage.nico_operation_of_the_column(j) == 0) return false;
                  }
                  return true;
            }
      }
      const bool bound = bind_with_mode(
          o,
          p,
          probe_only);
      if constexpr ((name == ::nico::chunked_var::call::of_poisson_log_glm_lpmf
                     || name == ::nico::chunked_var::call::of_bernoulli_logit_glm_lpmf
                     || name == ::nico::chunked_var::call::of_nico_poisson_log_glm_lpmf
                     || name == ::nico::chunked_var::call::of_nico_bernoulli_logit_glm_lpmf
                     || name == ::nico::chunked_var::call::of_normal_id_glm_lpdf
                     || name == ::nico::chunked_var::call::of_neg_binomial_2_log_glm_lpmf
                     || name == ::nico::chunked_var::call::of_binomial_logit_glm_lpmf) && stan::is_eigen<std::decay_t<P>>::value) {
            using T = std::decay_t<P>;
            using S = typename T::Scalar;
            if constexpr (has_direct_access<T>::value
                          && (std::is_same<S, stan::math::var_value<double>>::value || std::is_same<S, double>::value)) {
                  if (((name != ::nico::chunked_var::call::of_binomial_logit_glm_lpmf && (index == 2 || index == 3))
                       || (name == ::nico::chunked_var::call::of_binomial_logit_glm_lpmf && (index == 3 || index == 4))
                       || (name == ::nico::chunked_var::call::of_normal_id_glm_lpdf && (index == 0 || index == 4))
                       || (name == ::nico::chunked_var::call::of_neg_binomial_2_log_glm_lpmf && index == 4))
                      && (p.cols() == 1 || p.rows() == 1)) {
                        if (o.kind == held_operation || o.kind == cut_numbers_with_adjoints) return bound;
                        if (bound
                            && (o.kind == cut_vars || o.kind == small_vars
                                || o.kind == cut_numbers || o.kind == small_numbers)
                            && o.cols == 1 && o.rows == p.size()) {
                              return true;
                        }
                        if (p.innerStride() != 1) {
                              if (!evaluation_runs()) return bound;
                              o.rows = p.size();
                              o.cols = 1;
                              o.leading = o.rows;
                              if (probe_only) {
                                    if constexpr (std::is_same<S, double>::value) {
                                          o.numbers = probe_sentinel_double();
                                          o.kind = rows_are_cut(o.rows) ? cut_numbers : small_numbers;
                                    } else {
                                          o.vars = probe_sentinel_var();
                                          o.kind = rows_are_cut(o.rows) ? cut_vars : small_vars;
                                    }
                                    return true;
                              }
                              const bool is_row = (p.rows() == 1);
                              if constexpr (std::is_same<S, double>::value) {
                                    double* const kept = numbers_kept_for_a_read(
                                        std::max<long>(
                                            o.rows,
                                            1));
                                    for (long k = 0; k < o.rows; k++) {
                                          kept[k] = is_row ? p.coeff(0, k) : p.coeff(k, 0);
                                    }
                                    o.numbers = kept;
                                    o.kind = rows_are_cut(o.rows) ? cut_numbers : small_numbers;
                              } else {
                                    stan::math::var_value<double>* const kept = vars_kept_for_a_read(
                                        std::max<long>(
                                            o.rows,
                                            1));
                                    for (long k = 0; k < o.rows; k++) {
                                          new (&kept[k]) stan::math::var_value<double>(
                                              is_row ? p.coeff(0, k) : p.coeff(k, 0));
                                    }
                                    o.vars = kept;
                                    o.kind = rows_are_cut(o.rows) ? cut_vars : small_vars;
                              }
                              return true;
                        }
                        o.rows = p.size();
                        o.cols = 1;
                        o.leading = o.rows;
                        if constexpr (std::is_same<S, stan::math::var_value<double>>::value) {
                              o.vars = p.data();
                              o.kind = rows_are_cut(o.rows) ? cut_vars : small_vars;
                              if (!probe_only) {
                                    ::nico::auto_chunking::a_pointer_is_bound(o.vars);
                                    keep_slice_vars_on_arena_if_local(o);
                              }
                        } else {
                              o.numbers = p.data();
                              o.kind = rows_are_cut(o.rows) ? cut_numbers : small_numbers;
                              if (!probe_only) {
                                    keep_slice_numbers_on_arena_if_local(
                                        o,
                                        p);
                              }
                        }
                        return true;
                  }
            }
            if constexpr (std::is_same<S, int>::value && has_direct_access<T>::value) {
                  if ((index == 0 || (name == ::nico::chunked_var::call::of_binomial_logit_glm_lpmf && index == 1))
                      && (p.cols() == 1 || p.rows() == 1)) {
                        o.rows = p.size();
                        o.cols = 1;
                        o.leading = o.rows;
                        o.integers = p.data();
                        if (!probe_only && o.rows > 0 && evaluation_runs()
                            && (p.innerStride() != 1 || !bound_numbers_outlive_their_owner(p))) {
                              int* const kept = integers_kept_for_a_read(o.rows);
                              const bool is_row = (p.rows() == 1);
                              for (long k = 0; k < o.rows; k++) {
                                    kept[k] = is_row ? p.coeff(0, k) : p.coeff(k, 0);
                              }
                              o.integers = kept;
                        }
                        o.kind = rows_are_cut(o.rows) ? cut_integers : small_integers;
                        return true;
                  }
            }
      }
      if constexpr ((name == ::nico::chunked_var::call::of_ordered_logistic_glm_lpmf
                     || name == ::nico::chunked_var::call::of_nico_ordered_logistic_glm_lpmf
                     || name == ::nico::chunked_var::call::of_poisson_log_glm_lpmf
                     || name == ::nico::chunked_var::call::of_bernoulli_logit_glm_lpmf
                     || name == ::nico::chunked_var::call::of_nico_poisson_log_glm_lpmf
                     || name == ::nico::chunked_var::call::of_nico_bernoulli_logit_glm_lpmf
                     || name == ::nico::chunked_var::call::of_normal_id_glm_lpdf
                     || name == ::nico::chunked_var::call::of_neg_binomial_2_log_glm_lpmf
                     || name == ::nico::chunked_var::call::of_binomial_logit_glm_lpmf) && stan::is_eigen<std::decay_t<P>>::value) {
            using T = std::decay_t<P>;
            using S = typename T::Scalar;
            constexpr int x_idx = (name == ::nico::chunked_var::call::of_binomial_logit_glm_lpmf) ? 2 : 1;
            if (index == x_idx) {
                  if constexpr (has_direct_access<T>::value
                                && (!T::IsRowMajor || T::RowsAtCompileTime == 1)
                                && (std::is_same<S, stan::math::var_value<double>>::value || std::is_same<S, double>::value)) {
                        if (o.kind == held_operation || o.kind == cut_numbers_with_adjoints) return bound;
                        o.rows = p.rows();
                        o.cols = p.cols();
                        o.leading = T::RowsAtCompileTime == 1 ? 0 : p.outerStride();
                        if constexpr (std::is_same<S, stan::math::var_value<double>>::value) {
                              o.vars = p.data();
                              o.kind = rows_are_cut(o.rows) ? cut_vars : small_vars;
                              if (!probe_only) {
                                    ::nico::auto_chunking::a_pointer_is_bound(o.vars);
                                    if (o.rows * o.cols > 0 && evaluation_runs()) {
                                          if constexpr (T::RowsAtCompileTime == 1) {
                                                const long span = p.innerStride() > 1
                                                    ? (o.cols - 1) * p.innerStride() + 1 : o.cols;
                                                if (!vars_are_deserializer_parameters(
                                                        o.vars,
                                                        span)
                                                    || p.innerStride() != 1) {
                                                      stan::math::var_value<double>* const kept = vars_kept_for_a_read(o.cols);
                                                      for (long c = 0; c < o.cols; c++) {
                                                            new (&kept[c]) stan::math::var_value<double>(p.coeff(0, c));
                                                      }
                                                      o.vars = kept;
                                                }
                                          } else {
                                                const long span = (o.cols > 1 ? (o.cols - 1) * o.leading : 0) + o.rows;
                                                if (!vars_are_deserializer_parameters(
                                                        o.vars,
                                                        span)) {
                                                      stan::math::var_value<double>* const kept = vars_kept_for_a_read(o.rows * o.cols);
                                                      for (long c = 0; c < o.cols; c++) {
                                                            const stan::math::var_value<double>* const src = o.vars + c * o.leading;
                                                            stan::math::var_value<double>* const dst = kept + c * o.rows;
                                                            for (long r = 0; r < o.rows; r++) {
                                                                  new (&dst[r]) stan::math::var_value<double>(src[r]);
                                                            }
                                                      }
                                                      o.vars = kept;
                                                      o.leading = o.rows;
                                                }
                                          }
                                    }
                              }
                        } else {
                              o.numbers = p.data();
                              o.kind = rows_are_cut(o.rows) ? cut_numbers : small_numbers;
                              if (!probe_only && o.rows * o.cols > 0 && evaluation_runs()) {
                                    if constexpr (T::RowsAtCompileTime == 1) {
                                          if (!bound_numbers_outlive_their_owner(p) || p.innerStride() != 1) {
                                                double* const kept = numbers_kept_for_a_read(o.cols);
                                                if (p.innerStride() == 1) {
                                                      std::memcpy(
                                                          kept,
                                                          p.data(),
                                                          static_cast<std::size_t>(o.cols) * sizeof(double));
                                                } else {
                                                      for (long c = 0; c < o.cols; c++) {
                                                            kept[c] = p.coeff(0, c);
                                                      }
                                                }
                                                o.numbers = kept;
                                          }
                                    } else if (!bound_numbers_outlive_their_owner(p)) {
                                          keep_the_bound_numbers_on_the_arena(
                                              o,
                                              o.leading);
                                    }
                              }
                        }
                        return true;
                  }
            }
      }
      return bound;

}
template <::nico::chunked_var::call name, typename P>
inline bool bind_the_call_operand(
    operand& o,
    const P& p,
    const int index) {

      return bind_the_call_operand_with_mode<name>(
          o,
          p,
          index,
          false);

}

template <typename P>
inline bool is_a_held_vector(const P& p) {

      if constexpr (is_a_column_of_var<std::decay_t<P>>::value) {
            return storage_of(p).nico_holds_an_operation();
      } else {
            return false;
      }

}

//// the rows of the cut operands, all the same; 0 when none is cut or two differ
inline long rows_of_the_cut(const operand* o,
                            const int n) {

      long R = 0;
      for (int j = 0; j < n; j++) {
            if (!is_cut(o[j])) continue;
            const long rows = o[j].kind == held_operation ?
            state_of_this_thread().pool[o[j].operation].R : o[j].rows;
            if (R == 0) {
                  R = rows;
            } else if (rows != R) {
                  return 0;
            }
      }
      return R;

}

inline constexpr int broadcast_vector_operand_index(const ::nico::chunked_var::call name) {

      if (name == ::nico::chunked_var::call::of_categorical_lpmf || name == ::nico::chunked_var::call::of_categorical_logit_lpmf) return 1;
      if (name == ::nico::chunked_var::call::of_ordered_logistic_lpmf || name == ::nico::chunked_var::call::of_ordered_probit_lpmf) return 2;
      return -1;

}
template <::nico::chunked_var::call name>
inline long rows_of_the_call(const operand* o,
                              const int n) {

      if constexpr (name == ::nico::chunked_var::call::of_nico_student_t_id_glm_lpdf
                    || name == ::nico::chunked_var::call::of_nico_weibull_log_glm_lpdf
                    || name == ::nico::chunked_var::call::of_nico_weibull_log_glm_lccdf) {
            if (n != 6) return 0;
            return rows_are_cut(o[1].rows) ? o[1].rows : 0;
      } else if constexpr (name == ::nico::chunked_var::call::of_nico_normal_id_glm_lpdf) {
            if (n != 5) return 0;
            return rows_are_cut(o[1].rows) ? o[1].rows : 0;
      } else if constexpr (name == ::nico::chunked_var::call::of_nico_bernoulli_logit_glm_with_coefficients_by_group_lpmf) {
            if (n != 5) return 0;
            return rows_are_cut(o[1].rows) ? o[1].rows : 0;
#ifdef NICOSTAN_A4_FUSED
      } else if constexpr (
          name == ::nico::chunked_var::call::of_nico_proportional_hazards_log_likelihood_with_a_piecewise_linear_baseline_hazard_on_a_grid) {
            if (n != 7) return 0;
            return rows_are_cut(o[1].rows) ? o[1].rows : 0;
      } else if constexpr (
          name == ::nico::chunked_var::call::of_nico_bernoulli_logit_glm_with_a_tensor_product_basis_lpmf
          || name == ::nico::chunked_var::call::of_nico_bernoulli_probit_glm_with_a_tensor_product_basis_lpmf) {
            if (n != 7) return 0;
            return rows_are_cut(o[1].rows) ? o[1].rows : 0;
      } else if constexpr (name == ::nico::chunked_var::call::of_nico_dot_product_exp_of_affine_predictor_by_column) {
            if (n != 6) return 0;
            return rows_are_cut(o[3].rows) ? o[3].rows : 0;
      } else if constexpr (
          name == ::nico::chunked_var::call::of_nico_dot_product_exp_of_affine_predictor_at_quadrature_nodes_by_column) {
            if (n != 8) return 0;
            return rows_are_cut(o[2].rows) ? o[2].rows : 0;
#endif
      } else if constexpr (name == ::nico::chunked_var::call::of_nico_ordered_logistic_lpmf) {
            if (n != 3) return 0;
            return rows_are_cut(o[1].rows) ? o[1].rows : 0;
      } else if constexpr (name == ::nico::chunked_var::of_affine_predictor_with_indexed_effects_and_log_prefix) {
            //// (the rows of X; the effects and the last positions have rows of their own, read at the index)
            if (n != 10) return 0;
            return rows_are_cut(o[2].rows) ? o[2].rows : 0;
      } else if constexpr (name == ::nico::chunked_var::call::of_ordered_logistic_glm_lpmf
                    || name == ::nico::chunked_var::call::of_nico_ordered_logistic_glm_lpmf
                    || name == ::nico::chunked_var::call::of_poisson_log_glm_lpmf
                    || name == ::nico::chunked_var::call::of_bernoulli_logit_glm_lpmf
                     || name == ::nico::chunked_var::call::of_nico_poisson_log_glm_lpmf
                     || name == ::nico::chunked_var::call::of_nico_bernoulli_logit_glm_lpmf
                     || name == ::nico::chunked_var::call::of_normal_id_glm_lpdf
                     || name == ::nico::chunked_var::call::of_neg_binomial_2_log_glm_lpmf
                     || name == ::nico::chunked_var::call::of_binomial_logit_glm_lpmf) {
            constexpr int expected_n = (name == ::nico::chunked_var::call::of_normal_id_glm_lpdf
                                        || name == ::nico::chunked_var::call::of_neg_binomial_2_log_glm_lpmf
                                        || name == ::nico::chunked_var::call::of_binomial_logit_glm_lpmf) ? 5 : 4;
            constexpr int x_idx = (name == ::nico::chunked_var::call::of_binomial_logit_glm_lpmf) ? 2 : 1;
            if (n != expected_n) return 0;
            const long R = o[x_idx].leading == 0 ? o[0].rows : o[x_idx].rows;
            return rows_are_cut(R) ? R : 0;
      } else if constexpr (broadcast_vector_operand_index(name) >= 0) {
            constexpr int bidx = broadcast_vector_operand_index(name);
            long R = 0;
            for (int j = 0; j < n; j++) {
                  if (j == bidx) continue;
                  if (is_cut(o[j])) {
                        if (R == 0) R = o[j].rows;
                        else if (o[j].rows != R) return 0;
                  }
            }
            return rows_are_cut(R) ? R : 0;
      } else {
            return rows_of_the_cut(o, n);
      }

}

//// an elementwise call with a cut operand of R rows: its small columns of the same R rows read as cut rows
//// (every operand a column or one value; a matrix among them leaves all as they are)
template <::nico::chunked_var::call name>
inline void small_columns_of_the_rows_of_the_call(operand* o,
                                                  const int n,
                                                  const long R) {

      if constexpr (name == ::nico::chunked_var::call::of_add || name == ::nico::chunked_var::call::of_subtract || name == ::nico::chunked_var::call::of_elt_multiply
                    || name == ::nico::chunked_var::call::of_elt_divide || name == ::nico::chunked_var::call::of_multiply || name == ::nico::chunked_var::call::of_nico_multiply
                    || name == ::nico::chunked_var::call::of_divide || name == ::nico::chunked_var::call::of_fmin || name == ::nico::chunked_var::call::of_fmax
                    || name == ::nico::chunked_var::call::of_log_sum_exp || name == ::nico::chunked_var::call::of_nico_log_sum_exp) {
            for (int j = 0; j < n; j++) {
                  if (!is_one(o[j]) && o[j].cols != 1) return;
            }
            for (int j = 0; j < n; j++) {
                  if (o[j].rows != R) continue;
                  if (o[j].kind == small_vars) o[j].kind = cut_vars;
                  else if (o[j].kind == small_soa_vars) o[j].kind = cut_soa_vars;
                  else if (o[j].kind == small_numbers) o[j].kind = cut_numbers;
                  else if (o[j].kind == small_integers) o[j].kind = cut_integers;
            }
      }

}
//// a closing with no cut operand whose other operands are columns of the same rows R > 1, some of them vars: its
//// columns read as cut rows, all R rows one piece; R, else 0 (nothing changed)
inline long rows_of_one_piece(operand* o,
                              const int n) {

      if (!chunking_is_on()) return 0;
      long R = 0;
      bool vars = false;
      for (int j = 0; j < n; j++) {
            if (is_one(o[j])) continue;
            if (o[j].kind != small_vars && o[j].kind != small_soa_vars
                && o[j].kind != small_numbers && o[j].kind != small_integers) return 0;
            if (o[j].cols != 1 || o[j].rows < 2 || (R != 0 && o[j].rows != R)) return 0;
            R = o[j].rows;
            vars = vars || o[j].kind == small_vars || o[j].kind == small_soa_vars;
      }
      if (!vars) return 0;
      for (int j = 0; j < n; j++) {
            if (o[j].kind == small_vars) o[j].kind = cut_vars;
            if (o[j].kind == small_soa_vars) o[j].kind = cut_soa_vars;
            if (o[j].kind == small_numbers) o[j].kind = cut_numbers;
            if (o[j].kind == small_integers) o[j].kind = cut_integers;
      }
      return R;

}
//// (the columns of a closing with no cut operand have rows enough to wait; a closing over fewer costs more
////  than Stan's own call)
inline bool columns_of_one_piece_can_wait(const operand* o,
                                          const int n) {

      for (int j = 0; j < n; j++) {
            if (is_one(o[j])) continue;
            if ((o[j].kind == small_vars || o[j].kind == small_soa_vars
                 || o[j].kind == small_numbers || o[j].kind == small_integers)
                && !rows_can_wait(o[j].rows)) return false;
      }
      return true;

}

////
//// ---- The values and adjoints of an operand on the rows of one chunk -----------------------------------------------
////
//// (operand j takes adjoints: one of the first two operands that a plan bound holds an operation, read in the
////  operation's own line of the reverse; else by what the operand is)
inline bool adjoints_go_to(const operation& op,
                           const int j) {

      if (j < operands_in_the_first_lines && op.helds_in_the_plan[j] != nullptr) return true;
      return has_adjoints(op.operands[j]);

}
//// the rows of operand j in this chunk: [b, b + n) (nullptr), or the rows given to the operation by an index read
//// above it; the operand an operation reads at rows of its own (its source): those rows
inline const long* rows_for(const operation& op,
                            const int j) {

      if (op.multi_sources > 0 && j < op.multi_sources) return op.multi_rows[j];
      if (op.concatenates) {
            if (j != 0) return op.rows_of_the_second_source;
            return op.keeps_every_row ? op.rows : op.rows_of_the_source;
      }
      return op.gathers && j == op.source ? op.rows_of_the_source : op.rows;

}

//// (where the list rows_for gives is kept: a plan reads it there again at each chunk)
inline const long* const* where_the_rows_are_for(const operation& op,
                                                 const int j) {

      if (op.multi_sources > 0 && j < op.multi_sources) {
            return static_cast<const long* const*>(&op.multi_rows[j]);
      }
      if (op.concatenates) {
            if (j == 0 && op.keeps_every_row) return &op.rows;
            return static_cast<const long* const*>(j == 0 ? &op.rows_of_the_source : &op.rows_of_the_second_source);
      }
      if (op.gathers && j == op.source) return static_cast<const long* const*>(&op.rows_of_the_source);
      return &op.rows;

}

//// the first of operand j's rows in this chunk when rows_for gives none: the operation's own first row b, or the
//// first of the rows of the source it reads at rows of its own
inline long first_for(const operation& op,
                      const int j,
                      const long b) {

      if (op.multi_sources > 0 && j < op.multi_sources) return op.multi_first[j];
      if (op.concatenates) {
            if (j != 0) return op.first_of_the_second_source;
            return op.keeps_every_row ? b : op.first_of_the_source;
      }
      return op.gathers && j == op.source ? op.first_of_the_source : b;

}
//// (where the first row first_for gives is kept: a plan reads it there again at each chunk)
inline const long* where_the_first_is_for(const operation& op,
                                          const int j) {

      if (op.multi_sources > 0 && j < op.multi_sources) return &op.multi_first[j];
      if (op.concatenates) {
            if (j == 0 && op.keeps_every_row) return &op.first_of_its_rows;
            return j == 0 ? &op.first_of_the_source : &op.first_of_the_second_source;
      }
      if (op.gathers && j == op.source) return &op.first_of_the_source;
      return &op.first_of_its_rows;

}
//// (an operation whose rows are given as a list unless they are the chunk's own: a scan, a fold, a choice of one
////  row, a recurrence or a closing of its own)
inline bool rows_stay_a_list(const operation& x) {

      return x.scans || x.folds || x.selects_one_row || (x.recurrence >= 0 && x.scans)
             || x.connected_closing != nullptr;

}
inline void rows_of_an_index(operation& op,
                             const long b,
                             const long n);
inline const long* count_for(const operation& op,
                              const int j) {

      //// (an index read: the rows it asks of its source in this chunk, as many as its own or fewer)
      if (op.source_rows_of == &rows_of_an_index && j == op.source) return &op.counts_of_the_sources[0];
      if (op.multi_sources > 0 && j < op.multi_sources) return &op.multi_counts[j];
      if (op.concatenates) {
            return j == 0 && op.keeps_every_row ? op.count_of_the_rows : &op.counts_of_the_sources[j];
      }
      if (op.name == static_cast<int>(::nico::chunked_var::call::of_a_sum_over_rows) && j == op.source) {
            return &op.counts_of_the_sources[0];
      }
      return op.count_of_the_rows;

}
inline long rows_in_the_chunk(const operation& op,
                              const long n) {

      return op.count_of_the_rows == nullptr ? n : *op.count_of_the_rows;

}
inline void prepare_the_connected_rows(operation& closing,
                                       const long b,
                                       const long n,
                                       const bool upstream_only) {

      ++chunks_begun_in_the_thread;
      if (state_of_this_thread().prepare_rows != nullptr) {
            state_of_this_thread().prepare_rows(state_of_this_thread().row_requests, closing, b, n,
            upstream_only);
            return;
      }
      if (closing.gathers) closing.source_rows_of(closing, b, n);
      for (std::size_t p = state_of_this_thread().order.size(); p-- > 0;) {
            operation& op = *state_of_this_thread().order[p];
            if (op.gathers && (!upstream_only || op.upstream)) {
                  op.source_rows_of(op, b, rows_in_the_chunk(op, n));
            }
      }

}
//// (the values kept for later closings of the evaluation that runs, and the marks of their rows: blocks of the
//// thread's own, made once and kept; each evaluation takes them from their start again)
inline constexpr off_tls_ptr_proxy<
    blocks_of_the_thread, &off_tls_aux_tables::blocks_kept_vals>
    kept_blocks_of_the_thread{};
inline double* numbers_kept_in_the_evaluation(const long n) {

      if (kept_blocks_of_the_thread == nullptr) {
            kept_blocks_of_the_thread = new blocks_of_the_thread(doubles_of_a_block);
      }
      blocks_of_the_thread& storage = *kept_blocks_of_the_thread;
      if (state_of_this_thread().evaluation_of_the_kept_numbers != state_of_this_thread().evaluations) {
            state_of_this_thread().evaluation_of_the_kept_numbers = state_of_this_thread().evaluations;
            storage.current = 0;
            storage.used = 0;
      }
      return carve_from(storage, n);

}
inline blocks_of_the_thread& kept_value_arena_of_this_thread() {

      state_of_the_thread& s = state_of_this_thread();
      if (s.shared_temps == nullptr) s.shared_temps = new shared_closing_temps_of_the_thread();
      if (s.shared_temps->kept_value_arena == nullptr) {
            s.shared_temps->kept_value_arena = new blocks_of_the_thread(doubles_of_a_block);
            s.shared_temps->free_kept_value_arena = &destroy_kept_value_arena;
            the_vector_of_the_engine_may_grow(s.shared_temps->kept_op_ids, 128, "the kept operation ids of the thread");
            the_vector_of_the_engine_may_grow(s.shared_temps->compact_patches, 128, "the compaction patches of the thread");
            s.shared_temps->kept_op_ids.reserve(128);
            s.shared_temps->compact_patches.reserve(128);
      }
      blocks_of_the_thread& st
          = *static_cast<blocks_of_the_thread*>(s.shared_temps->kept_value_arena);
      if (s.shared_temps->kept_value_eval != s.evaluations) {
            s.shared_temps->kept_value_eval = s.evaluations;
            s.shared_temps->kept_prev_peak_blk = s.shared_temps->kept_cur_peak_blk;
            s.shared_temps->kept_cur_peak_blk = 0;
            s.shared_temps->kept_op_ids.clear();
            st.current = 0;
            st.used = 0;
      }
      return st;

}
inline double* numbers_kept_for_values(const long n) {

      blocks_of_the_thread& st = kept_value_arena_of_this_thread();
      double* out = carve_from(st, n);
      int& pk = state_of_this_thread().shared_temps->kept_cur_peak_blk;
      if (st.current > pk) pk = st.current;
      return out;

}
//// ---- The function steps of a chain kept with its values: R numbers a step column right after its own R, in
////      the same kept block; a table of this thread, by the place of the kept values, emptied at each evaluation
struct kept_steps_of_a_chain {

      const double* base;
      int columns;
      long rows;
      long evaluation;

};
constexpr int places_of_the_kept_steps = 4096;
struct table_of_the_kept_steps_of_a_chain {

      kept_steps_of_a_chain places[places_of_the_kept_steps];
      table_of_the_kept_steps_of_a_chain() {
            for (int i = 0; i < places_of_the_kept_steps; i++) places[i] = kept_steps_of_a_chain{nullptr, 0, 0, -1};
      }

};
struct the_kept_steps_of_the_chain {};
inline kept_steps_of_a_chain* kept_steps_at(const double* base,
                                            const bool make) {

      //// (made once for the chain, at its first gradient, in the chain's workspace. A place holds steps only for the
      ////  evaluation written in it, one of another evaluation is empty, so nothing is cleared between evaluations
      ////  and the table's 96 KB never pass through the cache at the start of a gradient)
      kept_steps_of_a_chain* const table
          = ::nico::made_once_per_chain::object_made_once<table_of_the_kept_steps_of_a_chain,
                                                          the_kept_steps_of_the_chain>().places;
      if (base == nullptr) return nullptr;
      const long now = state_of_this_thread().evaluations;
      const double* const gone = reinterpret_cast<const double*>(std::uintptr_t{1});
      const std::uint64_t key = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(base) >> 3);
      const int first = static_cast<int>((key * 0x9E3779B97F4A7C15ULL) >> 52);
      kept_steps_of_a_chain* free_place = nullptr;
      for (int probe = 0; probe < places_of_the_kept_steps; probe++) {
            kept_steps_of_a_chain& e = table[(first + probe) & (places_of_the_kept_steps - 1)];
            const bool of_now = e.evaluation == now;
            if (of_now && e.base == base) return &e;
            if (of_now && e.base == gone) {
                  if (free_place == nullptr) free_place = &e;
                  continue;
            }
            if (!of_now || e.base == nullptr) {
                  if (!make) return nullptr;
                  kept_steps_of_a_chain* const at = free_place != nullptr ? free_place : &e;
                  *at = kept_steps_of_a_chain{base, 0, 0, now};
                  return at;
            }
      }
      return nullptr;

}
//// (the place moved by the compaction: the same steps, found at the new place)
inline void kept_steps_moved(const double* from,
                             const double* to) {

      kept_steps_of_a_chain* const e = kept_steps_at(from, false);
      if (e == nullptr) return;
      const kept_steps_of_a_chain moved = *e;
      e->base = reinterpret_cast<const double*>(std::uintptr_t{1});
      kept_steps_of_a_chain* const at = kept_steps_at(to, true);
      if (at != nullptr) *at = kept_steps_of_a_chain{to, moved.columns, moved.rows, moved.evaluation};

}
//// (a place given to other values: no steps there)
inline void forget_the_kept_steps_at(const double* base) {

      kept_steps_of_a_chain* const e = kept_steps_at(base, false);
      if (e != nullptr) e->base = reinterpret_cast<const double*>(std::uintptr_t{1});

}
inline long steps_kept_with(const operation& op) {

      if (op.kept_values == nullptr) return 0;
      const kept_steps_of_a_chain* const e = kept_steps_at(op.kept_values, false);
      return e == nullptr ? 0L : op.R * e->columns;

}
//// (an operation run once, all its rows, whose values of every row this evaluation already keeps: a chain whose
////  function steps were kept with them reads them and is not run again; true when it did)
inline bool kept_values_read_by_one_run_once(operation& x);
inline void reclaim_unused_kept_value_blocks(const long eval,
                                             records_on_large_pages<operation>& pool,
                                             const long pool_taken,
                                             const std::vector<char>& in_connected) {

      state_of_the_thread& s = state_of_this_thread();
      if (s.shared_temps == nullptr || s.shared_temps->kept_value_arena == nullptr) return;
      if (s.shared_temps->kept_value_eval != eval) return;
      blocks_of_the_thread& cur = *static_cast<blocks_of_the_thread*>(s.shared_temps->kept_value_arena);
      if (cur.n <= 1 || cur.current == 0) return;
      std::vector<long>& kept_ids = s.shared_temps->kept_op_ids;
      if (kept_ids.empty()) return;
      std::vector<unsigned char>& live = off_tls_aux().reclaim_live;
      std::vector<long>& work = off_tls_aux().reclaim_work;
      the_vector_of_the_engine_may_grow(live, static_cast<std::size_t>(pool_taken), "the live-reclaim marks of the thread");
      live.assign(static_cast<std::size_t>(pool_taken), 0);
      work.clear();
      const auto enqueue = [&](const long id) {
            if (id >= 0 && id < pool_taken && live[id] == 0) {
                  live[id] = 1;
                  the_vector_of_the_engine_may_grow(work, work.size() + 1, "the live-reclaim work queue of the thread");
                  work.push_back(id);
            }
      };
      for (long i = 0; i < pool_taken; i++) {
            const bool in_c = i < static_cast<long>(in_connected.size()) && in_connected[i];
            if (in_c || pool[i].holders > 0) enqueue(i);
      }
      const off_tls_held_closings& pending_hc = off_tls_aux().held_closings;
      if (pending_hc.evaluation == eval) {
            for (int q = 0; q < pending_hc.count; q++) {
                  if (pending_hc.held[q].made == nullptr) enqueue(pending_hc.held[q].k);
            }
      }
      for (std::size_t pos_w = 0; pos_w < work.size(); pos_w++) {
            const operation& cur_op = pool[work[pos_w]];
            for (int j = 0; j < cur_op.n_operands; j++) {
                  const operand& o = cur_op.operands[j];
                  if (o.kind == held_operation) {
                        enqueue(o.operation);
                  } else if (o.kind == held_clone && o.operation >= 0
                             && o.operation < static_cast<long>(s.clones.size())) {
                        enqueue(s.clones[o.operation].original);
                  }
            }
      }
      long live_doubles = 0;
      long dead_doubles = 0;
      std::size_t write_pos = 0;
      for (std::size_t ki = 0; ki < kept_ids.size(); ki++) {
            const long idx = kept_ids[ki];
            if (idx < 0 || idx >= pool_taken) continue;
            operation& op = pool[idx];
            if (op.evaluation_of_the_kept_rows != eval) continue;
            if (op.rows_kept <= 0) {
                  kept_ids[write_pos++] = idx;
                  continue;
            }
            const long need = op.R + steps_kept_with(op) + (op.row_is_kept != nullptr ? (op.R + 7L) / 8L : 0L);
            if (!live[idx]) {
                  dead_doubles += need;
                  op.evaluation_of_the_kept_rows = -1;
                  op.rows_kept = 0;
                  forget_the_kept_steps_at(op.kept_values);
                  op.kept_values = nullptr;
                  op.row_is_kept = nullptr;
                  if (idx < most_operations_of_a_handle) {
                        fast_kept_read_slot& fslot = s.fast_kept_slots[(idx + 1) & 3];
                        const std::uint32_t k_tag = (static_cast<std::uint32_t>(idx + 1) << 2) | 1u;
                        if (fslot.op_tag == k_tag) fslot.op_tag = 0u;
                  }
            } else {
                  live_doubles += need;
                  kept_ids[write_pos++] = idx;
            }
      }
      kept_ids.resize(write_pos);
      if (dead_doubles < cur.block_doubles) return;
      const int keep_mapped = std::max(s.shared_temps->kept_cur_peak_blk,
                                       s.shared_temps->kept_prev_peak_blk);
      if (live_doubles == 0) {
            for (int bi = keep_mapped + 1; bi < cur.n; bi++) {
                  if (cur.block[bi] == nullptr || cur.capacity[bi] <= 0) continue;
                  const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(cur.block[bi]);
                  const std::uintptr_t hi
                      = lo + static_cast<std::size_t>(cur.capacity[bi]) * sizeof(double);
                  const std::uintptr_t plo = (lo + 4095UL) & ~4095UL;
                  const std::uintptr_t phi = hi & ~4095UL;
                  if (phi > plo) ::madvise(reinterpret_cast<void*>(plo), phi - plo, MADV_DONTNEED);
            }
            cur.current = 0;
            cur.used = 0;
            return;
      }
      if (live_doubles > cur.reserved) return;
      blocks_of_the_thread& cb = connected_blocks();
      const int save_cb_cur = cb.current;
      const long save_cb_used = cb.used;
      double* stage = carve_from(cb, live_doubles);
      using compact_patch = shared_closing_temps_of_the_thread::compact_patch;
      std::vector<compact_patch>& patches = s.shared_temps->compact_patches;
      patches.clear();
      const int save_cur = cur.current;
      const long save_used = cur.used;
      long pos = 0;
      cur.current = 0;
      cur.used = 0;
      const auto carve_existing = [&](const long need) -> double* {
            if (cur.used + need > cur.capacity[cur.current]) {
                  ++cur.current;
                  cur.used = 0;
            }
            while (cur.current < cur.n && cur.capacity[cur.current] < need) {
                  ++cur.current;
                  cur.used = 0;
            }
            if (cur.current >= cur.n) return nullptr;
            double* out = cur.block[cur.current] + cur.used;
            cur.used += need;
            return out;
      };
      const auto rollback = [&]() {
            cur.current = save_cur; cur.used = save_used;
            cb.current = save_cb_cur; cb.used = save_cb_used;
      };
      for (const long idx : kept_ids) {
            if (idx < 0 || idx >= pool_taken) continue;
            operation& op = pool[idx];
            if (op.evaluation_of_the_kept_rows != eval || op.rows_kept <= 0) continue;
            if (op.kept_values != nullptr) {
                  const long len = op.R + steps_kept_with(op);
                  double* dst = carve_existing(len);
                  if (dst == nullptr) { rollback(); return; }
                  std::memcpy(stage + pos, op.kept_values, static_cast<std::size_t>(len) * sizeof(double));
                  the_vector_of_the_engine_may_grow(patches, patches.size() + 1, "the compaction patches of the thread");
                  patches.push_back(compact_patch{&op, dst, len, false});
                  pos += len;
            }
            if (op.row_is_kept != nullptr) {
                  const long fd = (op.R + 7L) / 8L;
                  double* fdst = carve_existing(fd);
                  if (fdst == nullptr) { rollback(); return; }
                  std::memcpy(stage + pos, op.row_is_kept, static_cast<std::size_t>(op.R));
                  the_vector_of_the_engine_may_grow(patches, patches.size() + 1, "the compaction patches of the thread");
                  patches.push_back(compact_patch{&op, fdst, fd, true});
                  pos += fd;
            }
      }
      long rpos = 0;
      //// (live kept values move here: no element-read slot may keep a copy of an old place)
      if (!patches.empty()) {
            state_of_the_thread& s_of_the_slots = state_of_this_thread();
            for (int e = 0; e < 4; e++) s_of_the_slots.fast_kept_slots[e].op_tag = 0u;
      }
      for (const compact_patch& pt : patches) {
            if (!pt.is_flag) {
                  std::memcpy(pt.dst, stage + rpos, static_cast<std::size_t>(pt.len) * sizeof(double));
                  if (pt.len > pt.op->R) kept_steps_moved(pt.op->kept_values, pt.dst);
                  pt.op->kept_values = pt.dst;
            } else {
                  std::memcpy(pt.dst, stage + rpos, static_cast<std::size_t>(pt.op->R));
                  pt.op->row_is_kept = reinterpret_cast<unsigned char*>(pt.dst);
            }
            rpos += pt.len;
      }
      cb.current = save_cb_cur;
      cb.used = save_cb_used;
      for (int bi = std::max(cur.current, keep_mapped) + 1; bi < cur.n; bi++) {
            if (cur.block[bi] == nullptr || cur.capacity[bi] <= 0) continue;
            const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(cur.block[bi]);
            const std::uintptr_t hi = lo + static_cast<std::size_t>(cur.capacity[bi]) * sizeof(double);
            const std::uintptr_t plo = (lo + 4095UL) & ~4095UL;
            const std::uintptr_t phi = hi & ~4095UL;
            if (phi > plo) ::madvise(reinterpret_cast<void*>(plo), phi - plo, MADV_DONTNEED);
      }

}
//// (an operation that keeps its values: those it made in this chunk kept at their rows; a copy keeps them in the
//// operation it copies)
inline void keep_the_values(operation& x,
                            const long b,
                            const long n) {

      operation& keeper = x.original >= 0 ? state_of_this_thread().pool[x.original] : x;
      if (!keeper.keeps_its_values || is_open_recurrence(x) || is_open_recurrence(keeper)) return;
      double* kept = keeper.kept_values;
      const double* values = x.values.data();
      const long* rows = x.rows;
      const long R = keeper.R;
      //// (the chunks in their order: the rows kept are the first rows_kept, none marked)
      if (rows == nullptr && keeper.row_is_kept == nullptr && b <= keeper.rows_kept && b + n <= R) {
            std::memcpy(kept + b, values, n * sizeof(double));
            keeper.rows_kept = std::max(keeper.rows_kept, b + n);
            return;
      }
      if (keeper.row_is_kept == nullptr) {
            keeper.row_is_kept = reinterpret_cast<unsigned char*>(numbers_kept_for_values((R + 7) / 8));
            std::memset(keeper.row_is_kept, 1, keeper.rows_kept);
            std::memset(keeper.row_is_kept + keeper.rows_kept, 0, R - keeper.rows_kept);
      }
      unsigned char* is_kept = keeper.row_is_kept;
      long more = 0;
      for (long i = 0; i < n; i++) {
            const long row = rows == nullptr ? b + i : rows[i];
            if (row < 0 || row >= R) continue;
            kept[row] = values[i];
            more += 1 - is_kept[row];
            is_kept[row] = 1;
      }
      keeper.rows_kept += more;

}
//// (a closing that reads values only: the rows it asks of an operation in this chunk are all among those the
//// operation has kept in this evaluation)
inline bool asked_rows_are_kept(const operation& x,
                                const long b,
                                const long count) {

      const operation& keeper = x.original >= 0 ? state_of_this_thread().pool[x.original] : x;
      if (keeper.rows_kept == 0 || x.scans || x.folds || x.selects_one_row
          || x.recurrence >= 0 || is_open_recurrence(keeper) || x.connected_closing != nullptr
          || keeper.evaluation_of_the_kept_rows != state_of_this_thread().evaluations) return false;
      const long* rows = x.rows;
      const unsigned char* is_kept = keeper.row_is_kept;
      //// (no row marked: the first rows_kept rows are kept)
      if (is_kept == nullptr) {
            if (rows == nullptr) return b >= 0 && b + count <= keeper.rows_kept;
            for (long i = 0; i < count; i++) {
                  if (rows[i] < 0 || rows[i] >= keeper.rows_kept) return false;
            }
            return true;
      }
      for (long i = 0; i < count; i++) {
            const long row = rows == nullptr ? b + i : rows[i];
            if (row < 0 || row >= keeper.R || is_kept[row] == 0) return false;
      }
      return true;

}
inline void values_from_the_kept(operation& x,
                                 const long b,
                                 const long count) {

      operation& keeper = x.original >= 0 ? state_of_this_thread().pool[x.original] : x;
      double* values = x.values.data();
      const double* kept = keeper.kept_values;
      const long* rows = x.rows;
      keeper.kept_values_were_read = true;
      keeper.evaluation_its_kept_values_were_last_read = state_of_this_thread().evaluations;
      if (rows == nullptr) {
            std::memcpy(values, kept + b, count * sizeof(double));
      } else {
            for (long i = 0; i < count; i++) values[i] = kept[rows[i]];
      }

}
inline bool values_are_kept(const operation& h);
//// (the numbers the kept values of this evaluation hold so far: the blocks before the one in use, and its used part)
inline long numbers_kept_in_this_evaluation() {

      const blocks_of_the_thread& st = kept_value_arena_of_this_thread();
      long numbers = st.used;
      for (int k = 0; k < st.current && k < st.n; k++) numbers += st.capacity[k];
      return numbers;

}
//// (a quarter of one chunk, in numbers: a block of kept values no larger stays in the cache beside a chunk's own
////  numbers. Cut MW1: a quarter of his calculator's chunk, numbers_of_one_chunk(), in place of this machine's L2; the
////  name is kept for its callers)
inline long numbers_of_a_quarter_of_the_l2_of_a_thread() {

      return numbers_of_one_chunk() / 4L;

}
//// (the closing that runs in this thread has adjoints: set by run_the_closing for its own run, the one around it
////  set again when it returns)
//// (the chain's flag of the closing in hand, kept in the chain's workspace made once)
inline bool& closing_has_adjoints_now_of_this_chain() {

      return ::nico::made_once_per_chain::state_of_this_chain().closing_has_adjoints_now;

}
//// (an operation whose forward calls a maths function of Stan's: a chain with a function step, or the call of a
////  function by its name; arithmetic, reads at an index, products and assignments are none)
inline bool forward_calls_a_maths_function(const operation& x) {

      if (x.chain != nullptr) {
            for (int s = 0; s < x.chain->steps; s++) {
                  if (x.chain->step[s].kind == chain_function) return true;
            }
            return false;
      }
      switch (static_cast<::nico::chunked_var::call>(x.name)) {
            case ::nico::chunked_var::call::of_Phi: case ::nico::chunked_var::call::of_Phi_approx: case ::nico::chunked_var::call::of_inv_Phi: case ::nico::chunked_var::call::of_std_normal_log_qf:
            case ::nico::chunked_var::call::of_std_normal_lcdf: case ::nico::chunked_var::call::of_std_normal_lccdf: case ::nico::chunked_var::call::of_erf: case ::nico::chunked_var::call::of_erfc:
            case ::nico::chunked_var::call::of_inv_erfc: case ::nico::chunked_var::call::of_exp: case ::nico::chunked_var::call::of_exp2: case ::nico::chunked_var::call::of_expm1: case ::nico::chunked_var::call::of_log:
            case ::nico::chunked_var::call::of_log2: case ::nico::chunked_var::call::of_log10: case ::nico::chunked_var::call::of_log1p: case ::nico::chunked_var::call::of_log1m:
            case ::nico::chunked_var::call::of_log1m_exp: case ::nico::chunked_var::call::of_log1p_exp: case ::nico::chunked_var::call::of_log_inv_logit:
            case ::nico::chunked_var::call::of_log1m_inv_logit: case ::nico::chunked_var::call::of_inv_logit: case ::nico::chunked_var::call::of_logit: case ::nico::chunked_var::call::of_inv_cloglog:
            case ::nico::chunked_var::call::of_lgamma: case ::nico::chunked_var::call::of_digamma: case ::nico::chunked_var::call::of_tgamma: case ::nico::chunked_var::call::of_trigamma:
            case ::nico::chunked_var::call::of_tanh: case ::nico::chunked_var::call::of_sinh: case ::nico::chunked_var::call::of_cosh: case ::nico::chunked_var::call::of_asinh: case ::nico::chunked_var::call::of_acosh:
            case ::nico::chunked_var::call::of_atanh: case ::nico::chunked_var::call::of_sin: case ::nico::chunked_var::call::of_cos: case ::nico::chunked_var::call::of_tan: case ::nico::chunked_var::call::of_asin:
            case ::nico::chunked_var::call::of_acos: case ::nico::chunked_var::call::of_atan: case ::nico::chunked_var::call::of_cbrt: case ::nico::chunked_var::call::of_log_sum_exp:
            case ::nico::chunked_var::call::of_log_diff_exp: case ::nico::chunked_var::call::of_pow: case ::nico::chunked_var::call::of_atan2: case ::nico::chunked_var::call::of_hypot:
            case ::nico::chunked_var::call::of_lbeta: case ::nico::chunked_var::call::of_lchoose: case ::nico::chunked_var::call::of_binomial_coefficient_log:
            case ::nico::chunked_var::call::of_log_inv_logit_diff: case ::nico::chunked_var::call::of_lmultiply: case ::nico::chunked_var::call::of_multiply_log:
            case ::nico::chunked_var::call::of_log_mix: case ::nico::chunked_var::call::of_log_softmax: case ::nico::chunked_var::call::of_softmax: case ::nico::chunked_var::call::of_lambert_w0:
            case ::nico::chunked_var::call::of_lambert_wm1:
                  return true;
            default:
                  return false;
      }

}
inline bool kept_values_read_by_one_run_once(operation& x) {

      if (x.chain == nullptr || x.rows != nullptr || !values_are_kept(x) || x.keeps_its_values) return false;
      const operation& keeper = x.original >= 0 ? state_of_this_thread().pool[x.original] : x;
      //// (a chain of arithmetic alone is run again from its operands, as the closing ran it before, unless the kept
      ////  values of the evaluation are few enough to be read from the L2: reading them from further away costs more
      ////  than its additions and products; a chain with a function step is read wherever its values are, the
      ////  function being dearer than any read)
      bool has_a_function = false;
      for (int s = 0; s < x.chain->steps && !has_a_function; s++) {
            has_a_function = x.chain->step[s].kind == chain_function;
      }
      if (!has_a_function && numbers_kept_in_this_evaluation() > numbers_of_a_quarter_of_the_l2_of_a_thread()) {
            return false;
      }
      //// (817gp7f: a closing with adjoints reads only a chain with a function step from the store)
      if (closing_has_adjoints_now_of_this_chain() && !has_a_function) return false;
      bool calls_a_function = false;
      for (int s = 0; s + 1 < x.chain->steps && !calls_a_function; s++) {
            calls_a_function = x.chain->step[s].kind == chain_function;
      }
      if (calls_a_function) {
            const kept_steps_of_a_chain* const e = kept_steps_at(keeper.kept_values, false);
            if (e == nullptr || e->rows < x.R) return false;
      }
      values_from_the_kept(x, 0, x.R);
      return true;

}
inline void run_partial_restore_forward(operation& op,
                                        const long b,
                                        const long count,
                                        const bool keeping) {

      op.forward(op, b, count);
      if (keeping) keep_the_values(op, b, count);
      op.rows = op.partial_saved_rows;
      op.first_of_its_rows = op.partial_saved_first;
      op.requested_rows = op.partial_saved_count;
      op.has_partial_restore = false;
      values_from_the_kept(op, op.first_of_its_rows, op.requested_rows);

}
//// (the_chunk_of_those_run_once: the chunk of their own in which the operations run once are run, so they
////  are not passed over there; in every other chunk they have no rows and are passed over)
inline void forward_of_the_connected_chunk(const long b,
                                           const long n,
                                           const bool upstream_only,
                                           const bool the_chunk_of_those_run_once = false) {

      const bool keeping = !state_of_this_thread().keepers.empty();
      for (operation* op : state_of_this_thread().order) {
            if (op->once && !the_chunk_of_those_run_once) continue;
            if (upstream_only && !op->upstream) continue;
            const long count = rows_in_the_chunk(*op, n);
            if (count > 0) {
                  const bool can_reuse_fwd = !state_of_this_thread().keepers.empty()
                          || (closing_has_adjoints_now_of_this_chain() && !forward_calls_a_maths_function(*op))
                      ? false
                      : (op->rows_kept > 0 && !op->gathers && !op->concatenates
                         && !op->scans && !op->folds && !op->selects_one_row
                         && op->recurrence < 0 && op->connected_closing == nullptr
                         && op->original < 0 && op->multi_sources == 0 && !op->keeps_every_row
                         && !reverse_reads_the_values_of_its_operands(*op)
                         && asked_rows_are_kept(*op, b, count));
                  if (op->reads_its_kept_values || can_reuse_fwd) {
                        values_from_the_kept(*op, b, count);
                  } else if (op->has_partial_restore) {
                        run_partial_restore_forward(*op, b, count, keeping);
                  } else {
                        op->forward(*op, b, count);
                        if (keeping) keep_the_values(*op, b, count);
                  }
            }
            op->written = false;
      }

}

//// the operation an operand holds: one of the pool, or a copy of the closing that runs
inline operation& held_by(const operand& o) {

      return o.kind == held_clone ? state_of_this_thread().clones[o.operation] :
            state_of_this_thread().pool[o.operation];

}

//// (with NICO_AUTO_CHUNKING_REPORT set: a row outside operand j's rows named, with the operation that owns the rows)
inline void check_the_rows(const operation& op,
                           const int j,
                           const long* r,
                           const long b,
                           const long n) {

      const operand& o = op.operands[j];
      for (long i = 0; i < n; i++) {
            const long row = r == nullptr ? b + i : r[i];
            if (row >= 0 && row < o.rows) continue;
            long owner = -1;
            for (long k = 0; k < static_cast<long>(state_of_this_thread().pool.size()); k++) {
                  if (state_of_this_thread().pool[k].rows_of_the_source == r && r != nullptr) owner = k;
            }
            //// (every operation of the closing: its rows, from which operation, its operands)
            const auto owner_of = [](const long* rows) {

                  if (rows == nullptr) return -2L;
                  for (long k = 0; k < static_cast<long>(state_of_this_thread().pool.size()); k++) {
                        if (state_of_this_thread().pool[k].rows_of_the_source == rows) return k;
                  }
                  return -1L;

            };
            for (const long k : state_of_this_thread().connected) {
                  const operation& x = state_of_this_thread().pool[k];
                  std::fprintf(stderr, "  operation %ld %s: R %ld, one piece %d, gathers %d, source %d, workspace %ld rows, "
                               "rows of operation %ld, own rows list %p, operands",
                               k, x.name >= 0 ? ::nico::chunked_var::names_of_the_calls[x.name] : "nuisance", x.R,
                               static_cast<int>(x.one_piece), static_cast<int>(x.gathers), x.source,
                               x.workspace_rows, owner_of(x.rows),
                               static_cast<const void*>(x.rows_of_the_source));
                  for (int q = 0; q < x.n_operands; q++) {
                        std::fprintf(stderr, " [kind %d op %ld rows %ld]", x.operands[q].kind, x.operands[q].operation,
                                     x.operands[q].rows);
                  }
                  std::fprintf(stderr, "\n");
            }
            std::fprintf(stderr, "ROW OUT OF RANGE: %s (R %ld, gathers %d, source %d, rows %s), operand %d (kind %d, %ld "
                         "rows), chunk [%ld, %ld), i %ld, row %ld, rows owned by operation %ld (%s, R %ld)\n",
                         op.name >= 0 ? ::nico::chunked_var::names_of_the_calls[op.name] : "a read of the nuisance block",
                         op.R, static_cast<int>(op.gathers), op.source, op.rows == nullptr ? "none" : "given", j, o.kind,
                         o.rows, b, b + n, i, row, owner,
                         owner >= 0 && state_of_this_thread().pool[owner].name >= 0
                             ?
            ::nico::chunked_var::names_of_the_calls[state_of_this_thread().pool[owner].name] : "-",
                         owner >= 0 ? state_of_this_thread().pool[owner].R : -1L);
            std::abort();
      }

}
////
//// ---- The parameters of the evaluation: one block of NicoStan's ---------------------------------------------------
////
//// The vars the deserializer reads from are the evaluation's parameters, in their order: the block holds their
//// values side by side and their adjoints side by side, made once and kept, the adjoints at zero between
//// evaluations. The varis of the parameters, made one after the other on the tape, are found once per
//// evaluation as runs side by side, so that a vari is placed in the block from its own address. A node of the
//// tape, made once and put on the tape below every operation of the evaluation, adds the block's adjoints into
//// the varis' own at the end of the reverse pass: the gradient is the block's adjoints plus what Stan's own
//// nodes added into the varis.
////
//// (vars of a chunk that are not within the parameters' own array keep their varis)
constexpr bool places_from_the_varis_addresses = false;
typedef std::uintptr_t __attribute__((__may_alias__)) bits_of_a_var;
static_assert(sizeof(stan::math::var) == sizeof(std::uintptr_t), "a stan::math::var is the pointer to its vari");
constexpr std::uintptr_t bytes_of_a_vari = sizeof(stan::math::vari_value<double>);
static_assert(bytes_of_a_vari == 24, "a vari is its table, its value and its adjoint");
//// (varis side by side from first to end, the first at place of the block)
struct run_of_varis {

      std::uintptr_t first;
      std::uintptr_t end;
      long place;

};
constexpr long most_runs_of_varis = 64;
struct adds_the_block_into_the_varis final : public stan::math::vari_base {

      void chain() final;
      void set_zero_adjoint() final;

};
//// (a vector of vars copied into the block: its own pointer and the elements copied, the first place of the
////  copy, the closing that last found its pointers the same, the copy it is, its adjoints handed to its varis or
////  not, refused when an element is not a vari of its own)
struct vector_of_vars_in_the_block {

      static constexpr int max_alt_vars = 16;
      const stan::math::var* vars;
      //// (stays: a fixed count of 16 slots, each a pointer to one other copy of this vector; the copies themselves
      ////  are in the block, never here)
      const stan::math::var* alt_vars[max_alt_vars];
      int n_alt_vars;
      int next_alt_var;
      long extent;
      long place;
      long closing;
      long generation;
      bool handed;
      bool refused;
      bool no_room;

      void clear_alt_vars() {
            n_alt_vars = 0;
            next_alt_var = 0;
      }
      bool matches_vars(const stan::math::var* p) const {
            if (vars == p) return true;
            for (int i = 0; i < n_alt_vars; i++) {
                  if (alt_vars[i] == p) return true;
            }
            return false;
      }
      void remember_alt_vars(const stan::math::var* p) {
            if (n_alt_vars < max_alt_vars) {
                  alt_vars[n_alt_vars++] = p;
            } else {
                  alt_vars[next_alt_var] = p;
                  next_alt_var = (next_alt_var + 1) & (max_alt_vars - 1);
            }
      }

};
//// (the node of a copied vector, on the tape right above its varis: its adjoints into the varis)
struct adds_a_vector_into_its_varis final : public stan::math::vari_base {

      long vector = -1;
      long generation = -1;
      void chain() final;
      void set_zero_adjoint() final;

};
constexpr long most_vectors_in_the_block = 512;
constexpr long slots_of_the_vectors = 1024;
constexpr long most_elements_of_a_vector_in_the_block = 65536;
struct block_of_the_parameters {

      adds_the_block_into_the_varis node;
      const stan::math::var* vars = nullptr;
      long size = 0;
      double* values = nullptr;
      double* adjoints = nullptr;
      long capacity = 0;
      run_of_varis* runs = nullptr;
      long n_runs = 0;
      const void* tape = nullptr;
      std::size_t depth = 0;
      long evaluation = 0;
      bool live = false;
      bool materialized = false;
      //// (the places whose adjoints a chunk added into since they were last zero: from, to)
      long written_from = 0;
      long written_to = 0;
      //// (with NICO_AUTO_CHUNKING_REPORT set: the rows of vars the chunks read and the adjoints they added,
      ////  through the block (placed by the parameters' own array, or by the varis' addresses) and through the
      ////  varis)
      long rows_read_by_the_array = 0;
      long rows_read_by_the_addresses = 0;
      long rows_read_through_the_varis = 0;
      long adjoints_by_the_array = 0;
      long adjoints_by_the_addresses = 0;
      long adjoints_through_the_varis = 0;
      //// (the vectors of vars copied after the parameters: their entries and nodes, made once; a table of
      ////  their places by address, its slots of this evaluation marked by its stamp; the pointers each place was
      ////  copied from; the numbers they take in this evaluation, and the most any evaluation asked for)
      vector_of_vars_in_the_block* vectors = nullptr;
      adds_a_vector_into_its_varis* nodes_of_the_vectors = nullptr;
      long* slot_of_the_vector = nullptr;
      long* stamp_of_the_slot = nullptr;
      std::uintptr_t* copied_from = nullptr;
      long n_vectors = 0;
      long numbers_of_the_vectors = 0;
      long numbers_asked = 0;
      long numbers_wanted = 0;
      long adjoints_zeroed = 0;
      long stamp = 0;
      long generations = 0;
      long vectors_copied = 0;
      long vectors_copied_again = 0;
      long rows_read_by_the_vectors = 0;
      long adjoints_by_the_vectors = 0;
      long vectors_refused = 0;
      long vectors_not_made = 0;

};
inline constexpr off_tls_ptr_proxy<
    block_of_the_parameters, &off_tls_aux_tables::param_block>
    parameters_of_this_thread{};

//// (the adjoints at the places written, back to zero)
inline void zero_the_written_adjoints(block_of_the_parameters& k) {

      if (k.written_to > k.written_from) {
            std::fill(k.adjoints + k.written_from, k.adjoints + k.written_to, 0.0);
      }
      k.written_from = k.capacity;
      k.written_to = 0;

}
//// -------------------------------------------------------------------------------------
//// Materialize parameter block values, vari runs, and reverse flush node on first use
inline void materialize_the_parameters_of_the_evaluation(block_of_the_parameters& k) {

      //// (cut PB1: the block is never built, so k.live stays false and live_block() gives none; every read of the
      ////  parameters gathers from the varis and every add goes to vi_->adj_, the routes below already hold, and its
      ////  values, adjoints, copied_from and runs are never carved nor its two passes over the m parameters run)
      return;
      if (k.materialized || k.vars == nullptr || k.size <= 0) {
            return;
      }
      stan::math::ChainableStack::AutodiffStackStorage* const tape = stan::math::ChainableStack::instance_;
      if (tape == nullptr || k.tape != tape || k.depth != tape->nested_var_stack_sizes_.size()) {
            return;
      }
      if (k.runs == nullptr) {
            const long doubles = most_runs_of_varis * static_cast<long>(sizeof(run_of_varis) / sizeof(double));
            k.runs = reinterpret_cast<run_of_varis*>(
                carve_from(
                    blocks(),
                    doubles));
      }
      const stan::math::var_value<double>* const vars = k.vars;
      const long m = k.size;
      k.n_runs = 0;
      k.n_vectors = 0;
      k.numbers_of_the_vectors = 0;
      k.numbers_asked = 0;
      k.stamp++;
      k.vectors_copied = 0;
      k.vectors_copied_again = 0;
      k.rows_read_by_the_vectors = 0;
      k.adjoints_by_the_vectors = 0;
      k.vectors_refused = 0;
      k.vectors_not_made = 0;
      const long need_cap = m + k.numbers_wanted;
      if (k.capacity < need_cap) {
            const long slack = std::min(
                need_cap / 16L + 64L,
                4096L);
            const long first_room = k.capacity == 0
                ? m + 64L
                : 0L;
            const long wanted = (std::max(
                need_cap + slack,
                first_room) + 7L) / 8L * 8L;
            k.values = carve_in_place_of(
                k.values,
                k.capacity,
                wanted);
            k.adjoints = carve_in_place_of(
                k.adjoints,
                k.capacity,
                wanted);
            k.copied_from = reinterpret_cast<std::uintptr_t*>(
                carve_in_place_of(
                    reinterpret_cast<double*>(k.copied_from),
                    k.capacity,
                    wanted));
            std::fill(
                k.adjoints,
                k.adjoints + need_cap,
                0.0);
            k.capacity = wanted;
            k.adjoints_zeroed = need_cap;
            k.written_from = wanted;
            k.written_to = 0;
      } else if (k.adjoints_zeroed < need_cap) {
            std::fill(
                k.adjoints + k.adjoints_zeroed,
                k.adjoints + need_cap,
                0.0);
            k.adjoints_zeroed = need_cap;
      }
      const bits_of_a_var* const bits = reinterpret_cast<const bits_of_a_var*>(vars);
      double* const values = k.values;
      run_of_varis* const runs = k.runs;
      long n_runs = 0;
      bool runs_hold = places_from_the_varis_addresses;
      for_each_chunk(
          m,
          [&](
              const long b,
              const long n) {

            for (long t = b; t < b + n; t++) {
                  values[t] = vars[t].vi_->val_;
            }
            if (!runs_hold) {
                  return;
            }
            for (long t = b; t < b + n; t++) {
                  const std::uintptr_t a = bits[t];
                  if (n_runs > 0 && a == runs[n_runs - 1].end) {
                        runs[n_runs - 1].end += bytes_of_a_vari;
                  } else if ((a & 7) != 0 || n_runs == most_runs_of_varis) {
                        runs_hold = false;
                        return;
                  } else {
                        runs[n_runs].first = a;
                        runs[n_runs].end = a + bytes_of_a_vari;
                        runs[n_runs].place = t;
                        n_runs++;
                  }
            }

      });
      k.n_runs = runs_hold ? n_runs : 0;
      k.rows_read_by_the_array = 0;
      k.rows_read_by_the_addresses = 0;
      k.rows_read_through_the_varis = 0;
      k.adjoints_by_the_array = 0;
      k.adjoints_by_the_addresses = 0;
      k.adjoints_through_the_varis = 0;
      k.materialized = true;
      k.live = true;
      tape->var_stack_.push_back(&k.node);

}
inline void ensure_parameters_materialized_for_evaluation(const state_of_the_thread& st) {

      block_of_the_parameters* const k = parameters_of_this_thread;
      if (k == nullptr || k->materialized || k->vars == nullptr || k->size <= 0) {
            return;
      }
      if (k->evaluation != st.evaluations) {
            return;
      }
      materialize_the_parameters_of_the_evaluation(*k);

}
//// the vars the deserializer of a var model reads from, m of them: registered lazily for the evaluation
inline void the_parameters_of_the_evaluation(
    const stan::math::var_value<double>* vars,
    const long m) {

      if (!chunking_is_on()) {
            return;
      }
      if (parameters_of_this_thread == nullptr) {
            parameters_of_this_thread = new block_of_the_parameters;
      }
      block_of_the_parameters& k = *parameters_of_this_thread;
      stan::math::ChainableStack::AutodiffStackStorage* const tape = stan::math::ChainableStack::instance_;
      if (k.materialized) {
            zero_the_written_adjoints(k);
      }
      k.live = false;
      k.materialized = false;
      if (m <= 0 || vars == nullptr) {
            k.vars = nullptr;
            k.size = 0;
            return;
      }
      k.vars = vars;
      k.size = m;
      k.tape = tape;
      k.depth = tape->nested_var_stack_sizes_.size();
      k.evaluation = state_of_this_thread().evaluations;

}
inline void adds_the_block_into_the_varis::chain() {

      block_of_the_parameters& k = *parameters_of_this_thread;
      if (!k.live) return;
      const stan::math::var* const vars = k.vars;
      double* const adjoints = k.adjoints;
      const long from = k.written_from;
      const long to = std::min(k.written_to, k.size);
      if (to > from) {
            for_each_chunk(to - from, [&](const long b, const long n) {

                  for (long t = from + b; t < from + b + n; t++) {
                        vars[t].vi_->adj_ += adjoints[t];
                        adjoints[t] = 0.0;
                  }

            });
      }
      k.written_from = k.capacity;
      k.written_to = 0;
      if (reports() && k.evaluation == 2) {
            std::fprintf(stderr, "EVALUATION 2, THE BLOCK OF THE PARAMETERS: %ld parameters in %ld runs of varis "
                         "side by side; rows of vars the chunks read: %ld through the block (%ld placed by the "
                         "parameters' array, %ld by the varis' addresses), %ld through the varis; adjoints they "
                         "added: %ld through the block (%ld, %ld), %ld through the varis\n", k.size, k.n_runs,
                         k.rows_read_by_the_array + k.rows_read_by_the_addresses, k.rows_read_by_the_array,
                         k.rows_read_by_the_addresses, k.rows_read_through_the_varis,
                         k.adjoints_by_the_array + k.adjoints_by_the_addresses, k.adjoints_by_the_array,
                         k.adjoints_by_the_addresses, k.adjoints_through_the_varis);
            std::fprintf(stderr, "EVALUATION 2, THE VECTORS OF VARS COPIED INTO THE BLOCK: %ld vectors, %ld "
                         "numbers (%ld copied again after a write); rows of vars the chunks read through them "
                         "%ld; adjoints they added through them %ld; reads of a vector not copied: %ld with an "
                         "element that is none, %ld that it was not copied for (not read at an index with 4 "
                         "rows for each of its elements, no room, or the reverse pass)\n", k.vectors_copied,
                         k.numbers_of_the_vectors, k.vectors_copied_again, k.rows_read_by_the_vectors,
                         k.adjoints_by_the_vectors, k.vectors_refused, k.vectors_not_made);
      }
      k.live = false;

}
inline void adds_the_block_into_the_varis::set_zero_adjoint() {

      zero_the_written_adjoints(*parameters_of_this_thread);

}
//// (the block of the evaluation that runs, at the level of the tape it was made at; else none)
inline block_of_the_parameters* live_block() {

      block_of_the_parameters* const k = parameters_of_this_thread;
      if (k == nullptr) {
            return nullptr;
      }
      const stan::math::ChainableStack::AutodiffStackStorage* const tape = stan::math::ChainableStack::instance_;
      if (tape == nullptr || k->tape != tape || k->depth != tape->nested_var_stack_sizes_.size()) {
            return nullptr;
      }
      if (!k->materialized) {
            if (k->vars == nullptr || k->size <= 0
                || k->evaluation != state_of_this_thread().evaluations) {
                  return nullptr;
            }
            materialize_the_parameters_of_the_evaluation(*k);
      }
      if (!k->live) {
            return nullptr;
      }
      return k;

}
//// (the n vars at elements (b + i) * stride of vars, or r[i] * stride: true when each is the vari of one run at
////  place base + its element; compared side by side, the lowest and the highest element kept)
inline bool vars_at_places_of_a_run(const block_of_the_parameters& k,
                                    const stan::math::var* vars,
                                    const long* r,
                                    const long b,
                                    const long n,
                                    const long stride,
                                    long& base,
                                    long& lowest,
                                    long& highest) {

      const bits_of_a_var* const bits = reinterpret_cast<const bits_of_a_var*>(vars);
      const long e0 = (r == nullptr ? b : r[0]) * stride;
      const std::uintptr_t a0 = bits[e0];
      const run_of_varis* run = nullptr;
      for (long q = 0; q < k.n_runs; q++) {
            if (a0 >= k.runs[q].first && a0 < k.runs[q].end) {
                  run = k.runs + q;
                  break;
            }
      }
      if (run == nullptr || (a0 - run->first) % bytes_of_a_vari != 0) return false;
      const long place0 = run->place + static_cast<long>((a0 - run->first) / bytes_of_a_vari);
      const long after_the_run = run->place + static_cast<long>((run->end - run->first) / bytes_of_a_vari);
      std::uintptr_t differ = 0;
      lowest = e0;
      highest = e0;
      if (r == nullptr && stride == 1) {
            const bits_of_a_var* const from = bits + e0;
            for (long i = 0; i < n; i++) {
                  differ |= from[i] ^ (a0 + bytes_of_a_vari * static_cast<std::uintptr_t>(i));
            }
            highest = e0 + n - 1;
      } else if (r == nullptr) {
            const std::uintptr_t step = bytes_of_a_vari * static_cast<std::uintptr_t>(stride);
            for (long i = 0; i < n; i++) {
                  differ |= bits[e0 + i * stride] ^ (a0 + step * static_cast<std::uintptr_t>(i));
            }
            highest = e0 + (n - 1) * stride;
      } else {
            for (long i = 0; i < n; i++) {
                  const long e = r[i] * stride;
                  differ |= bits[e] ^ (a0 + bytes_of_a_vari * static_cast<std::uintptr_t>(e - e0));
                  lowest = std::min(lowest, e);
                  highest = std::max(highest, e);
            }
      }
      if (differ != 0 || place0 + (lowest - e0) < run->place || place0 + (highest - e0) >= after_the_run) {
            return false;
      }
      base = place0 - e0;
      return true;

}
//// (the adjoints of a copied vector added into the varis it was copied from, and back to zero)
inline void hand_the_adjoints_to_the_varis(block_of_the_parameters& k,
                                           const vector_of_vars_in_the_block& v) {

      const std::uintptr_t* const from = k.copied_from + v.place;
      double* const adjoints = k.adjoints + v.place;
      for (long t = 0; t < v.extent; t++) {
            reinterpret_cast<stan::math::vari_value<double>*>(from[t])->adj_ += adjoints[t];
            adjoints[t] = 0.0;
      }

}
inline void adds_a_vector_into_its_varis::chain() {

      block_of_the_parameters& k = *parameters_of_this_thread;
      vector_of_vars_in_the_block& v = k.vectors[vector];
      if (v.generation != generation || v.handed) return;
      hand_the_adjoints_to_the_varis(k, v);
      v.handed = true;

}
inline void adds_a_vector_into_its_varis::set_zero_adjoint() {

      block_of_the_parameters& k = *parameters_of_this_thread;
      const vector_of_vars_in_the_block& v = k.vectors[vector];
      if (v.generation != generation || v.handed) return;
      std::fill(k.adjoints + v.place, k.adjoints + v.place + v.extent, 0.0);

}
//// (vector v's pointers copied beside its values, its adjoints from zero, and its node put on the tape right
////  above its varis; an element that holds a row of an operation or a value of a scalar call made its var first,
////  as its first read makes it; false, nothing copied, when an element is none)
inline bool copy_the_vector(block_of_the_parameters& k,
                            const long index) {

      vector_of_vars_in_the_block& v = k.vectors[index];
      const bits_of_a_var* const bits = reinterpret_cast<const bits_of_a_var*>(v.vars);
      for (long t = 0; t < v.extent; t++) {
            if ((bits[t] & bit_of_a_handle) != 0) (void)v.vars[t].vi_.get();
      }
      std::uintptr_t marks = 0;
      std::uintptr_t lowest = ~static_cast<std::uintptr_t>(0);
      for (long t = 0; t < v.extent; t++) {
            marks |= bits[t] & 7;
            lowest = std::min(lowest, static_cast<std::uintptr_t>(bits[t]));
      }
      if (marks != 0 || lowest == 0) {
            ++k.vectors_refused;
            return false;
      }
      std::uintptr_t* const to = k.copied_from + v.place;
      double* const values = k.values + v.place;
      for (long t = 0; t < v.extent; t++) {
            to[t] = bits[t];
            values[t] = reinterpret_cast<const stan::math::vari_value<double>*>(bits[t])->val_;
      }
      std::fill(k.adjoints + v.place, k.adjoints + v.place + v.extent, 0.0);
      v.generation = ++k.generations;
      v.handed = false;
      adds_a_vector_into_its_varis& node = k.nodes_of_the_vectors[index];
      node.vector = index;
      node.generation = v.generation;
      stan::math::ChainableStack::instance_->var_stack_.push_back(&node);
      return true;

}
//// the first place of the copy of a vector of vars of fewer rows than a chunk, extent elements from vars: found
//// by its address, its pointers compared with the ones copied at the first read of each closing; copied (use 1:
//// a read of the chunk's forward before the reverse pass) when not found or written again; for its adjoints (use
//// 2) only while they are not handed to its varis; a vector not found is copied only when may_make; -1 when it
//// keeps its varis
inline void ensure_vector_table_in_the_block(block_of_the_parameters& k) {

      if (k.vectors != nullptr) {
            return;
      }
      k.vectors = new vector_of_vars_in_the_block[most_vectors_in_the_block];
      k.nodes_of_the_vectors = new adds_a_vector_into_its_varis[most_vectors_in_the_block];
      k.slot_of_the_vector = reinterpret_cast<long*>(
          carve_from(
              blocks(),
              slots_of_the_vectors));
      k.stamp_of_the_slot = reinterpret_cast<long*>(
          carve_from(
              blocks(),
              slots_of_the_vectors));
      std::fill(
          k.stamp_of_the_slot,
          k.stamp_of_the_slot + slots_of_the_vectors,
          -1L);

}
inline long vector_in_the_block(block_of_the_parameters& k,
                                const stan::math::var_value<double>* vars,
                                const long extent,
                                const int use,
                                const bool may_make) {

      const bool may_copy = use == 1;
      if (k.vectors == nullptr) {
            if (!may_copy || !may_make || state_of_this_thread().reverse_ran) {
                  return -1;
            }
            ensure_vector_table_in_the_block(k);
      }
      a_pointer_is_bound(vars);
      const std::uintptr_t key = reinterpret_cast<std::uintptr_t>(vars);
      const long closing = state_of_this_thread().closings_entered;
      long slot = static_cast<long>(((key >> 3) * 0x9E3779B97F4A7C15UL) >> 54) & (slots_of_the_vectors - 1);
      for (long probe = 0; probe < slots_of_the_vectors; probe++) {
            if (k.stamp_of_the_slot[slot] != k.stamp) break;
            vector_of_vars_in_the_block& v = k.vectors[k.slot_of_the_vector[slot]];
            if (v.extent == extent && (v.matches_vars(vars)
                || (v.closing == closing && !v.refused && !v.no_room
                    && std::memcmp(k.copied_from + v.place, vars, extent * sizeof(std::uintptr_t)) == 0))) {
                  if (v.no_room || (use == 2 && v.handed)) return -1;
                  if (v.closing == closing) {
                        if (v.refused) return -1;
                        if (!v.matches_vars(vars)) v.remember_alt_vars(vars);
                        return v.place;
                  }
                  if (v.refused) {
                        if (!may_copy || state_of_this_thread().reverse_ran) return -1;
                        v.closing = closing;
                        v.refused = !copy_the_vector(k, k.slot_of_the_vector[slot]);
                        if (!v.refused) ++k.vectors_copied;
                        return v.refused ? -1 : v.place;
                  }
                  if (std::memcmp(k.copied_from + v.place, vars, extent * sizeof(std::uintptr_t)) != 0) {
                        //// (written again: its adjoints to the varis it held, then copied again, in the forward
                        ////  pass only; else read through its varis)
                        if (!may_copy || v.handed || state_of_this_thread().reverse_ran) return -1;
                        hand_the_adjoints_to_the_varis(k, v);
                        v.closing = closing;
                        v.refused = !copy_the_vector(k, k.slot_of_the_vector[slot]);
                        if (!v.refused) ++k.vectors_copied_again;
                        return v.refused ? -1 : v.place;
                  }
                  v.closing = closing;
                  return v.place;
            }
            slot = (slot + 1) & (slots_of_the_vectors - 1);
      }
      if (!may_copy || !may_make || state_of_this_thread().reverse_ran || k.n_vectors == most_vectors_in_the_block
          || k.stamp_of_the_slot[slot] == k.stamp) {
            if (may_copy && reports()) ++k.vectors_not_made;
            return -1;
      }
      //// (with no room left in the block: kept as a vector without room for this evaluation, its numbers asked
      ////  of the next one, as every vector's of this evaluation are)
      const bool room = k.size + k.numbers_of_the_vectors + extent <= k.capacity;
      const long index = k.n_vectors++;
      vector_of_vars_in_the_block& v = k.vectors[index];
      v.vars = vars;
      v.clear_alt_vars();
      v.extent = extent;
      v.place = -1;
      v.closing = closing;
      v.generation = -1;
      v.handed = false;
      v.refused = !room;
      v.no_room = !room;
      k.numbers_asked += extent;
      k.numbers_wanted = std::max(k.numbers_wanted, k.numbers_asked);
      k.slot_of_the_vector[slot] = index;
      k.stamp_of_the_slot[slot] = k.stamp;
      if (!room) {
            if (reports()) ++k.vectors_not_made;
            return -1;
      }
      v.place = k.size + k.numbers_of_the_vectors;
      k.numbers_of_the_vectors += extent;
      v.refused = !copy_the_vector(k, index);
      if (!v.refused) ++k.vectors_copied;
      return v.refused ? -1 : v.place;

}
//// where operand o's vars are in the block for the chunk's rows (element e of o.vars at place base + e, the
//// elements read from lowest to highest): 1 within the parameters' own array, 2 the varis of a run at
//// consecutive places, 3 a vector of vars copied into the block (use: 0 a read, 1 a read that may copy it, 2 its
//// adjoints; copied only when it has fewer rows than a chunk or its reader, of rows_of_the_reader rows, reads it
//// at an index with at least 4 rows for each of its elements), 0 none
inline int place_of_the_vars(block_of_the_parameters& k,
                             const operand& o,
                             const long* r,
                             const long b,
                             const long n,
                             long& base,
                             long& lowest,
                             long& highest,
                             const int use,
                             const long rows_of_the_reader) {

      if (n <= 0) return 0;
      const std::uintptr_t at = reinterpret_cast<std::uintptr_t>(o.vars);
      const std::uintptr_t first = reinterpret_cast<std::uintptr_t>(k.vars);
      const long stride = o.stride;
      if (at >= first && at < first + static_cast<std::uintptr_t>(k.size) * sizeof(stan::math::var)) {
            base = static_cast<long>((at - first) / sizeof(stan::math::var));
            lowest = r == nullptr ? b * stride : 0;
            highest = (r == nullptr ? b + n - 1 : o.rows - 1) * stride;
            return stride >= 0 && highest < k.size - base ? 1 : 0;
      }
      if constexpr (places_from_the_varis_addresses) {
            if (k.n_runs > 0 && stride >= 0 && vars_at_places_of_a_run(k, o.vars, r, b, n, stride, base, lowest,
                                                                         highest)) {
                  return 2;
            }
      }
      if (more_than_one_chunk() && o.vars != nullptr && o.rows >= 1 && stride >= 0) {
            const long extent = (o.rows - 1) * stride + 1;
            //// (the block's own size: a vector longer than the block made once is never copied into it; never a cap
            ////  from the model's N or a number of our own. vector_in_the_block keeps its room test)
            if (extent > k.capacity) return 0;
            //// (a vector is copied into the block only when its reader reads more rows than it holds, so the copy
            ////  is reused; the block's own capacity above is the only size test)
            const bool may_make = rows_of_the_reader > extent;
            base = vector_in_the_block(
                k,
                o.vars,
                extent,
                use,
                may_make);
            if (base < 0) return 0;
            lowest = r == nullptr ? b * stride : 0;
            highest = (r == nullptr ? b + n - 1 : o.rows - 1) * stride;
            return highest < extent ? 3 : 0;
      }
      return 0;

}
//// (every row of the list the same one: its first and last rows first, then the whole list when they agree; at
////  least 8 rows, below that the plain loops cost no more)
inline bool one_row_in_the_list(const long* __restrict__ r,
                                const long n) {

      if (n < 8 || r[0] != r[n - 1]) return false;
      const long row = r[0];
      long differ = 0;
      for (long i = 1; i < n - 1; i++) differ |= r[i] ^ row;
      return differ == 0;

}
//// (cold path: checks if every row index in r[0..n-1] equals r[0] and fills g if so)
__attribute__((noinline)) inline bool numbers_at_rows_same_row(double* __restrict__ g,
                                                               const double* __restrict__ v,
                                                               const long* __restrict__ r,
                                                               const long n,
                                                               const long stride) {

      if (!one_row_in_the_list(r, n)) return false;
      std::fill(g, g + n, v[r[0] * stride]);
      return true;

}
//// (n numbers of v, at the rows r each times the stride, into g; the three never the same storage)
inline void numbers_at_rows(double* __restrict__ g,
                            const double* __restrict__ v,
                            const long* __restrict__ r,
                            const long n,
                            const long stride) {

      if (__builtin_expect(n >= 8 && r[0] == r[n - 1], 0)) {
            if (numbers_at_rows_same_row(g, v, r, n, stride)) return;
      }
      if (stride == 1) {
#ifdef NICO_HAND_WRITTEN_SIMD
#define NICO_HAND_WRITTEN_SIMD_PART 2
#include "../../NicoSIMD/hand_written_SIMD_of_the_auto_chunking_engine.hpp"
#undef NICO_HAND_WRITTEN_SIMD_PART
#else
            long i = 0;
            for (; i + 4 <= n; i += 4) {
                  const double v0 = v[r[i]], v1 = v[r[i + 1]], v2 = v[r[i + 2]], v3 = v[r[i + 3]];
                  g[i] = v0; g[i + 1] = v1; g[i + 2] = v2; g[i + 3] = v3;
            }
            for (; i < n; i++) g[i] = v[r[i]];
#endif
      } else {
            for (long i = 0; i < n; i++) g[i] = v[r[i] * stride];
      }

}
//// (cold path for add_at_rows: single-row four-way reduction or strided scatter-add)
__attribute__((noinline)) inline void add_at_rows_cold(double* __restrict__ a,
                                                       const double* __restrict__ g,
                                                       const long* __restrict__ r,
                                                       const long n,
                                                       const long stride) {

      if (one_row_in_the_list(r, n)) {
            double s0 = 0.0;
            double s1 = 0.0;
            double s2 = 0.0;
            double s3 = 0.0;
            long i = 0;
            for (; i + 4 <= n; i += 4) {
                  s0 += g[i];
                  s1 += g[i + 1];
                  s2 += g[i + 2];
                  s3 += g[i + 3];
            }
            for (; i < n; i++) s0 += g[i];
            a[r[0] * stride] += (s0 + s1) + (s2 + s3);
            return;
      }
      if (stride == 1) {
            for (long i = 0; i < n; i++) a[r[i]] += g[i];
      } else {
            for (long i = 0; i < n; i++) a[r[i] * stride] += g[i];
      }

}
//// (n numbers of g added into a at the rows r each times the stride; a row can come more than once)
inline void add_at_rows(double* __restrict__ a,
                        const double* __restrict__ g,
                        const long* __restrict__ r,
                        const long n,
                        const long stride) {

      if (__builtin_expect(stride != 1 || (n >= 8 && r[0] == r[n - 1]), 0)) {
            add_at_rows_cold(a, g, r, n, stride);
            return;
      }
      //// (rows that come again one after the other, as an index sorted by subject gives them: the row's sum carried
      ////  in a register over its run and written once, the same additions in the same order as one row at a time,
      ////  with no store waited for before the next load of the same row)
      //// for (long i = 0; i < n; i++) a[r[i]] += g[i];
      long i = 0;
      while (i < n) {
            const long row = r[i];
            double sum = a[row] + g[i];
            ++i;
            while (i < n && r[i] == row) {
                  sum += g[i];
                  ++i;
            }
            a[row] = sum;
      }

}
//// cold path of column_of_into: gathers, cut/small vars (including parameter block), strided numbers, integers
__attribute__((noinline)) inline const double* column_of_into_slow(operation& op,
                                                                   const int j,
                                                                   const long b,
                                                                   const long n,
                                                                   const bool gather,
                                                                   double* g) {

      const operand& o = op.operands[j];
      const long* r = rows_for(op, j);
      const long first = r == nullptr ? first_for(op, j, b) : b;
      const long stride = o.stride;
      switch (o.kind) {
      case held_operation:
      case held_clone: {
            const operation& held = held_by(o);
            const double* v = held.values.data();
            if (!held.once && o.positions == nullptr) return v;
            if (!held.once) {
                  if (gather) numbers_at_rows(g, v, o.positions, n, 1);
                  return g;
            }
            if (r == nullptr && first + n <= held.R) return v + first;
            if (r == nullptr && held.R != 1) {
                  throw std::logic_error("auto-chunking: rows outside an operation run once");
            }
            if (gather) {
                  if (r == nullptr) {
                        std::fill(g, g + n, v[0]);
                  } else {
                        numbers_at_rows(g, v, r, n, 1);
                  }
            }
            return g;
      }
      case cut_numbers:
      case cut_numbers_with_adjoints:
      case cut_soa_vars:
      case small_numbers:
      case small_soa_vars: {
            const double* numbers = o.numbers;
            if (r == nullptr && stride == 1) return numbers + first;
            if (gather) {
                  if (r == nullptr) {
                        const double* from = numbers + first * stride;
                        for (long i = 0; i < n; i++) g[i] = from[i * stride];
                  } else {
                        numbers_at_rows(g, numbers, r, n, stride);
                  }
            }
            return g;
      }
      case cut_vars:
      case small_vars: {
            const stan::math::var* vars = o.vars;
            const bool in_place = r == nullptr && stride == 1;
            block_of_the_parameters* const block = gather || in_place ? live_block() : nullptr;
            long base = 0;
            long lowest = 0;
            long highest = 0;
            const int found = block != nullptr
                ? place_of_the_vars(*block, o, r, first, n, base, lowest, highest, gather ? 1 : 0, op.R) : 0;
            if (found != 0) {
                  const double* const values = block->values + base;
                  if (gather && reports()) {
                        check_the_rows(op, j, r, first, n);
                        (found == 1 ? block->rows_read_by_the_array
                         : found == 2 ? block->rows_read_by_the_addresses : block->rows_read_by_the_vectors) += n;
                  }
                  if (in_place) return values + first;
                  if (gather) {
                        if (r == nullptr) {
                              const double* from = values + first * stride;
                              for (long i = 0; i < n; i++) g[i] = from[i * stride];
                        } else {
                              numbers_at_rows(g, values, r, n, stride);
                        }
                  }
                  return g;
            }
            if (gather) {
                  if (reports()) {
                        check_the_rows(op, j, r, first, n);
                        if (parameters_of_this_thread != nullptr) {
                              parameters_of_this_thread->rows_read_through_the_varis += n;
                        }
                  }
                  if (r == nullptr && stride == 1) {
                        const stan::math::var* __restrict__ from = vars + first;
                        long i = 0;
                        for (; i + 4 <= n; i += 4) {
                              const double v0 = from[i].vi_->val_;
                              const double v1 = from[i + 1].vi_->val_;
                              const double v2 = from[i + 2].vi_->val_;
                              const double v3 = from[i + 3].vi_->val_;
                              g[i] = v0; g[i + 1] = v1; g[i + 2] = v2; g[i + 3] = v3;
                        }
                        for (; i < n; i++) g[i] = from[i].vi_->val_;
                  } else if (r == nullptr) {
                        const stan::math::var* from = vars + first * stride;
                        for (long i = 0; i < n; i++) g[i] = from[i * stride].vi_->val_;
                  } else {
                        for (long i = 0; i < n; i++) g[i] = vars[r[i] * stride].vi_->val_;
                  }
            }
            return g;
      }
      case cut_integers:
      case small_integers: {
            const int* integers = o.integers;
            if (gather) {
                  if (r == nullptr) {
                        for (long i = 0; i < n; i++) g[i] = integers[first + i];
                  } else {
                        for (long i = 0; i < n; i++) g[i] = integers[r[i]];
                  }
            }
            return g;
      }
      default:
            return nullptr;
      }

}
//// its operation's workspace (evaluated on the same rows), its own numbers, or its values gathered into g, a
//// column of this operation's workspace (gather false: gathered already, by this chunk's forward)
inline const double* column_of_into(operation& op,
                                    const int j,
                                    const long b,
                                    const long n,
                                    const bool gather,
                                    double* g) {

      if (j < operands_in_the_first_lines && op.columns_in_the_plan[j] != nullptr) {
            return op.columns_in_the_plan[j];
      }
      const operand& o = op.operands[j];
      if (o.column_in_the_plan != nullptr) return o.column_in_the_plan;
      if (rows_for(op, j) == nullptr) {
            if ((o.kind == held_operation || o.kind == held_clone) && o.positions == nullptr) {
                  const operation& held = held_by(o);
                  if (!held.once) return held.values.data();
                  const long first = first_for(op, j, b);
                  if (first + n <= held.R) return held.values.data() + first;
            } else if ((o.kind == cut_numbers || o.kind == cut_numbers_with_adjoints
                        || o.kind == cut_soa_vars || o.kind == small_numbers
                        || o.kind == small_soa_vars)
                       && o.stride == 1) {
                  return o.numbers + first_for(op, j, b);
            }
      }
      return column_of_into_slow(op, j, b, n, gather, g);

}
inline const double* column_of(operation& op,
                               const int j,
                               const long b,
                               const long n,
                               const bool gather) {

      //// (in a plan, at the same rows as its reader: where the plan bound it, nothing else of the operation
      ////  read)
      if (j < operands_in_the_first_lines && op.columns_in_the_plan[j] != nullptr) {
            return op.columns_in_the_plan[j];
      }
      const double* const in_the_plan = op.operands[j].column_in_the_plan;
      if (in_the_plan != nullptr) return in_the_plan;
      double* const g = op.gathered.cols() > j ? op.gathered.col(j).data() : nullptr;
      return column_of_into(op, j, b, n, gather, g);

}

//// the n values of an expression: where they are when they are numbers already, else evaluated once into the scratch
template <typename G>
inline const double* evaluated_once(operation& op,
                                    const long n,
                                    const G& g) {

      if constexpr (std::is_same<G, Eigen::Map<const Eigen::Array<double, -1, 1>>>::value
                    || std::is_same<G, Eigen::Map<Eigen::Array<double, -1, 1>>>::value) {
            return g.data();
      } else {
            Eigen::Map<Eigen::Array<double, -1, 1>> s(op.scratch.col(2).data(), n);
            s = g;
            return s.data();
      }

}
//// non-template cold path of add_into_the_operand receiving an already-evaluated contiguous source pointer s
__attribute__((noinline)) inline void add_into_the_operand_slow_ptr(operation& op,
                                                                    const int j,
                                                                    const long b,
                                                                    const long n,
                                                                    const double* const s) {

      const operand& o = op.operands[j];
      //// (cut G12s: in a loop chunk's seeded pass, an add into an operation taken before the chunk (its adjoints real
      ////  state, never zeroed; its rows not in the slot's table) stops by name (B03 / G04).
      ////  Cut G12c: a clone is its own record with its own adjoints, so its own index against the clones' place.
      ////  Cut G12p: the record written here, held_by(o), by its own place in its own list)
      if (off_tls_aux().c09_seeded_pass_of_the_evaluation == state_of_this_thread().evaluations
          && (o.kind == held_operation || o.kind == held_clone)) {
            const operation& written = held_by(o);
            const long taken_at = written.index_in_its_list;
            const long taken_before = written.in_the_clones ? off_tls_aux().c09_clones_at_open
                                                            : off_tls_aux().c09_pool_at_open;
            if (taken_at >= 0 && taken_at < taken_before) {
                  never_run_unchunked("a loop chunk's seeded pass adds into an operation taken before the chunk (its"
                                      " rows are not in the slot's table yet)",
                                      taken_at);
            }
      }
      //// (cut G12s b: in a seeded pass an add straight into the adjoints of a parameter or of a value made before the
      ////  chunk (the parameter block, a var's node, an array of adjoints) is never in the slot's table and stays after
      ////  the pass, a wrong gradient no test sees: it stops by name (B03 / G04), as BC1 does for the nuisance block)
      const long* r = rows_for(op, j);
      const long first = r == nullptr ? first_for(op, j, b) : b;
      //// (cut SP3: in a seeded pass, an add into a node (one_var, cut_vars, small_vars) goes into the node itself, never
      ////  the block: a node made before the chunk is in read[] (SP3-WALK in piece_07's c09_partials_of_the_slots), whose
      ////  adjoint the pass saves, takes as the slot's partial and puts back; a node made in the window takes the pass's
      ////  own adds. An array of adjoints that is no node's (cut_numbers_with_adjoints, SoA) stays G12s b's stop)
      const bool adds_of_a_seeded_pass = off_tls_aux().c09_seeded_pass_of_the_evaluation == state_of_this_thread().evaluations;
      if (adds_of_a_seeded_pass
          && (o.kind == cut_numbers_with_adjoints || o.kind == cut_soa_vars || o.kind == small_soa_vars)) {
            never_run_unchunked("a loop chunk's seeded pass adds straight into an array of adjoints made before the chunk"
                                " (no node of it in the slot's table)",
                                static_cast<long>(o.kind));
      }
      const long stride = o.stride;
      switch (o.kind) {
      case held_operation:
      case held_clone: {
            operation& held = held_by(o);
            if (held.once) {
                  double* a = held.adjoints.data();
                  if (r != nullptr) {
                        add_at_rows(a, s, r, n, 1);
                  } else if (first + n <= held.R) {
                        double* const dst = a + first;
                        if (__builtin_expect(dst != s, 1)) {
                              double* __restrict__ da = dst;
                              const double* __restrict__ ds = s;
                              for (long i = 0; i < n; i++) da[i] += ds[i];
                        } else {
                              for (long i = 0; i < n; i++) dst[i] += s[i];
                        }
                  } else {
                        //// (the sum in eight running sums, as a vector's sum is taken everywhere else, never one
                        ////  addition waited for before the next)
                        //// double sum = 0.0;
                        //// for (long i = 0; i < n; i++) sum += s[i];
                        //// a[0] += sum;
                        a[0] += sum_in_a_fixed_order(s, n);
                  }
                  break;
            }
            if (o.positions != nullptr) {
                  if (!held.written) {
                        std::fill(held.adjoints.data(), held.adjoints.data() + held.requested_rows, 0.0);
                        held.written = true;
                  }
                  if (o.column_in_the_plan != nullptr) {
                        double* const dst = held.adjoints.data() + o.positions[0];
                        if (__builtin_expect(dst != s, 1)) {
                              double* __restrict__ da = dst;
                              const double* __restrict__ ds = s;
                              for (long i = 0; i < n; i++) da[i] += ds[i];
                        } else {
                              for (long i = 0; i < n; i++) dst[i] += s[i];
                        }
                        break;
                  }
                  add_at_rows(held.adjoints.data(), s, o.positions, n, 1);
                  break;
            }
            double* const dst = held.adjoints.data();
            if (held.written) {
                  if (__builtin_expect(dst != s, 1)) {
                        double* __restrict__ da = dst;
                        const double* __restrict__ ds = s;
                        for (long i = 0; i < n; i++) da[i] += ds[i];
                  } else {
                        for (long i = 0; i < n; i++) dst[i] += s[i];
                  }
            } else {
                  if (__builtin_expect(dst != s && n > 0, 1)) {
                        std::memcpy(dst, s, static_cast<std::size_t>(n) * sizeof(double));
                  }
                  held.written = true;
            }
            break;
      }
      case cut_vars:
      case small_vars: {
            block_of_the_parameters* const block = live_block();
            long base = 0;
            long lowest = 0;
            long highest = 0;
            //// (cut SP3: never the block in a seeded pass; the add goes to the node, held in read[])
            const int found = block != nullptr && !adds_of_a_seeded_pass
                ? place_of_the_vars(*block, o, r, first, n, base, lowest, highest, 2, op.R) : 0;
            if (found != 0) {
                  double* const adjoints = block->adjoints + base;
                  block->written_from = std::min(block->written_from, base + lowest);
                  block->written_to = std::max(block->written_to, base + highest + 1);
                  if (reports()) {
                        (found == 1 ? block->adjoints_by_the_array
                         : found == 2 ? block->adjoints_by_the_addresses : block->adjoints_by_the_vectors) += n;
                  }
                  if (r == nullptr && stride == 1) {
                        double* __restrict__ dst = adjoints + first;
                        const double* __restrict__ ds = s;
                        for (long i = 0; i < n; i++) dst[i] += ds[i];
                  } else if (r == nullptr) {
                        double* to = adjoints + first * stride;
                        for (long i = 0; i < n; i++) to[i * stride] += s[i];
                  } else {
                        add_at_rows(adjoints, s, r, n, stride);
                  }
                  break;
            }
            if (reports() && parameters_of_this_thread != nullptr) {
                  parameters_of_this_thread->adjoints_through_the_varis += n;
            }
            const stan::math::var* vars = o.vars;
            if (r == nullptr) {
                  const stan::math::var* to = vars + first * stride;
                  for (long i = 0; i < n; i++) to[i * stride].vi_->adj_ += s[i];
            } else {
                  for (long i = 0; i < n; i++) vars[r[i] * stride].vi_->adj_ += s[i];
            }
            break;
      }
      case cut_numbers_with_adjoints:
      case cut_soa_vars:
      case small_soa_vars: {
            double* adjoints = o.adjoints;
            if (r == nullptr && stride == 1) {
                  double* __restrict__ dst = adjoints + first;
                  const double* __restrict__ ds = s;
                  for (long i = 0; i < n; i++) dst[i] += ds[i];
            } else if (r == nullptr) {
                  double* to = adjoints + first * stride;
                  for (long i = 0; i < n; i++) to[i * stride] += s[i];
            } else {
                  add_at_rows(adjoints, s, r, n, stride);
            }
            break;
      }
      case one_var: {
            //// (the sum in eight running sums, never one addition waited for before the next)
            //// double sum = 0.0;
            //// for (long i = 0; i < n; i++) sum += s[i];
            //// o.node->adj_ += sum;
            o.node->adj_ += sum_in_a_fixed_order(s, n);
            break;
      }
      default:
            break;
      }

}
//// compact shared non-template handler for contiguous pointer adjoint accumulation
__attribute__((noinline)) inline void add_into_the_operand_ptr(operation& op,
                                                               const int j,
                                                               const long b,
                                                               const long n,
                                                               const double* const src) {

      operation* const in_the_plan = j < operands_in_the_first_lines ? op.helds_in_the_plan[j] : nullptr;
      const operand& o = op.operands[j];
      operation* plan_held = in_the_plan != nullptr ? in_the_plan : o.held_in_the_plan;
      //// (cut G12s: the same stop as in add_into_the_operand_slow_ptr; cut G12c, a clone by its own index; cut G12p:
      ////  the record WRITTEN, the plan's bind when there is one (a bypass binds the source of a copy), else
      ////  held_by(o), by its own place in its own list)
      if constexpr (true) {
            const state_of_the_thread& st_add = state_of_this_thread();
            const off_tls_aux_tables& aux_add = static_cast<const heap_state_of_the_thread&>(st_add).aux;
            if (__builtin_expect(aux_add.c09_seeded_pass_of_the_evaluation == st_add.evaluations, 0)) {
                  if (plan_held != nullptr || o.kind == held_operation || o.kind == held_clone) {
                        const operation& written = plan_held != nullptr ? *plan_held : held_by(o);
                        const long taken_at = written.index_in_its_list;
                        const long taken_before = written.in_the_clones ? aux_add.c09_clones_at_open
                                                                        : aux_add.c09_pool_at_open;
                        if (taken_at >= 0 && taken_at < taken_before) {
                              never_run_unchunked("a loop chunk's seeded pass adds into an operation taken before the chunk (its"
                                                  " rows are not in the slot's table yet)",
                                                  taken_at);
                        }
                  }
                  if (plan_held == nullptr
                      && (o.kind == cut_numbers_with_adjoints || o.kind == cut_soa_vars || o.kind == small_soa_vars)) {
                        never_run_unchunked("a loop chunk's seeded pass adds straight into an array of adjoints made before the chunk"
                                            " (no node of it in the slot's table)",
                                            static_cast<long>(o.kind));
                  }
            }
      } else {
      if (off_tls_aux().c09_seeded_pass_of_the_evaluation == state_of_this_thread().evaluations
          && (plan_held != nullptr || o.kind == held_operation || o.kind == held_clone)) {
            const operation& written = plan_held != nullptr ? *plan_held : held_by(o);
            const long taken_at = written.index_in_its_list;
            const long taken_before = written.in_the_clones ? off_tls_aux().c09_clones_at_open
                                                            : off_tls_aux().c09_pool_at_open;
            if (taken_at >= 0 && taken_at < taken_before) {
                  never_run_unchunked("a loop chunk's seeded pass adds into an operation taken before the chunk (its"
                                      " rows are not in the slot's table yet)",
                                      taken_at);
            }
      }
      //// (cut G12s b / SP3: the same stop as in add_into_the_operand_slow_ptr, before the fast adds below skip it: an
      ////  array of adjoints that is no node's; a one_var's node is in read[] (SP3-WALK), and cut_vars and small_vars
      ////  go on to the slow path, which adds into their nodes)
      if (off_tls_aux().c09_seeded_pass_of_the_evaluation == state_of_this_thread().evaluations
          && plan_held == nullptr
          && (o.kind == cut_numbers_with_adjoints || o.kind == cut_soa_vars || o.kind == small_soa_vars)) {
            never_run_unchunked("a loop chunk's seeded pass adds straight into an array of adjoints made before the chunk"
                                " (no node of it in the slot's table)",
                                static_cast<long>(o.kind));
      }
      }
      if (plan_held == nullptr && (o.kind == held_operation || o.kind == held_clone)
          && o.positions == nullptr && rows_for(op, j) == nullptr) {
            operation& h = held_by(o);
            if (!h.once) plan_held = &h;
      }
      if (__builtin_expect(plan_held != nullptr, 1)) {
            operation& held = *plan_held;
            double* const dst = held.adjoints.data();
            if (held.written) {
                  if (__builtin_expect(dst != src, 1)) {
                        double* __restrict__ da = dst;
                        const double* __restrict__ ds = src;
                        for (long i = 0; i < n; i++) da[i] += ds[i];
                  } else {
                        for (long i = 0; i < n; i++) dst[i] += src[i];
                  }
            } else {
                  if (__builtin_expect(dst != src && n > 0, 1)) {
                        std::memcpy(dst, src, static_cast<std::size_t>(n) * sizeof(double));
                  }
                  held.written = true;
            }
            return;
      }
      if ((o.kind == cut_numbers_with_adjoints || o.kind == cut_soa_vars || o.kind == small_soa_vars)
          && o.stride == 1 && rows_for(op, j) == nullptr) {
            double* __restrict__ dst = o.adjoints + first_for(op, j, b);
            const double* __restrict__ ds = src;
            for (long i = 0; i < n; i++) dst[i] += ds[i];
            return;
      }
      if (o.kind == one_var) {
            o.node->adj_ += sum_in_a_fixed_order(src, n);
            return;
      }
      add_into_the_operand_slow_ptr(op, j, b, n, src);

}
//// the n adjoints of the chunk's rows (an expression, evaluated once, straight into where they go) added into
//// operand j's own at its rows; a held operation's set by the first to arrive in the chunk
template <typename G>
inline void add_into_the_operand(operation& op,
                                 const int j,
                                 const long b,
                                 const long n,
                                 const G& g) {

      if constexpr (std::is_same<G, Eigen::Map<const Eigen::Array<double, -1, 1>>>::value
                    || std::is_same<G, Eigen::Map<Eigen::Array<double, -1, 1>>>::value) {
            add_into_the_operand_ptr(op, j, b, n, g.data());
      } else {
            operation* const in_the_plan = j < operands_in_the_first_lines ? op.helds_in_the_plan[j] : nullptr;
            const operand& o = op.operands[j];
            operation* plan_held = in_the_plan != nullptr ? in_the_plan : o.held_in_the_plan;
            //// (cut G12s: the same stop as in add_into_the_operand_slow_ptr; cut G12c, a clone by its own index; cut
            ////  G12p: the record WRITTEN, the plan's bind when there is one, else held_by(o))
            bool not_seeded = true;
            if constexpr (true) {
                  const state_of_the_thread& st_add = state_of_this_thread();
                  const off_tls_aux_tables& aux_add = static_cast<const heap_state_of_the_thread&>(st_add).aux;
                  not_seeded = (aux_add.c09_seeded_pass_of_the_evaluation != st_add.evaluations);
                  if (__builtin_expect(not_seeded == false, 0)
                      && (plan_held != nullptr || o.kind == held_operation || o.kind == held_clone)) {
                        const operation& written = plan_held != nullptr ? *plan_held : held_by(o);
                        const long taken_at = written.index_in_its_list;
                        const long taken_before = written.in_the_clones ? aux_add.c09_clones_at_open
                                                                        : aux_add.c09_pool_at_open;
                        if (taken_at >= 0 && taken_at < taken_before) {
                              never_run_unchunked("a loop chunk's seeded pass adds into an operation taken before the chunk"
                                                  " (its rows are not in the slot's table yet)",
                                                  taken_at);
                        }
                  }
            } else {
            if (off_tls_aux().c09_seeded_pass_of_the_evaluation == state_of_this_thread().evaluations
                && (plan_held != nullptr || o.kind == held_operation || o.kind == held_clone)) {
                  const operation& written = plan_held != nullptr ? *plan_held : held_by(o);
                  const long taken_at = written.index_in_its_list;
                  const long taken_before = written.in_the_clones ? off_tls_aux().c09_clones_at_open
                                                                  : off_tls_aux().c09_pool_at_open;
                  if (taken_at >= 0 && taken_at < taken_before) {
                        never_run_unchunked("a loop chunk's seeded pass adds into an operation taken before the chunk"
                                            " (its rows are not in the slot's table yet)",
                                            taken_at);
                  }
            }
            }
            if (plan_held != nullptr) {
                  operation& held = *plan_held;
                  Eigen::Map<Eigen::Array<double, -1, 1>> a(held.adjoints.data(), n);
                  if (held.written) {
                        a += g;
                  } else {
                        a = g;
                        held.written = true;
                  }
                  return;
            }
            if (not_seeded
                && (o.kind == cut_numbers_with_adjoints || o.kind == cut_soa_vars || o.kind == small_soa_vars)
                && o.stride == 1 && o.adjoints != nullptr
                && rows_for(op, j) == nullptr && o.positions == nullptr) {
                  Eigen::Map<Eigen::Array<double, -1, 1>>(o.adjoints + first_for(op, j, b), n) += g;
                  return;
            }
            add_into_the_operand_slow_ptr(op, j, b, n, evaluated_once(op, n, g));
      }

}

using column_t = Eigen::Map<const Eigen::Array<double, -1, 1>>;
using one_t = typename Eigen::Array<double, -1, 1>::ConstantReturnType;

//// the body called with each operand as n values of the chunk: its column, or one number n times
template <int count, typename Body, typename... Done>
inline void with_the_operands(operation& op,
                              const long b,
                              const long n,
                              const bool gather,
                              const Body& body,
                              const Done&... done) {

      constexpr int j = sizeof...(Done);
      if constexpr (j == count) {
            body(done...);
      } else {
            //// (one of its first two operands where the plan bound it: nothing of the operand is read)
            const double* const in_the_plan
                = j < operands_in_the_first_lines ? op.columns_in_the_plan[j] : nullptr;
            if (in_the_plan == nullptr && is_one(op.operands[j])) {
                  with_the_operands<count>(op, b, n, gather, body, done...,
                                           Eigen::Array<double, -1, 1>::Constant(n, number_of(op.operands[j])));
            } else {
                  with_the_operands<count>(op, b, n, gather, body, done...,
                                           column_t(in_the_plan != nullptr ? in_the_plan
                                                    : column_of(op, j, b, n, gather), n));
            }
      }

}

template <::nico::chunked_var::call name>
struct kernel_of {

      static constexpr bool exists = false;

};

}  // namespace auto_chunking
}  // namespace nico

////
//// ---- The members of std::vector of var that read or keep its elements: a held array made whole first -----------
////
namespace std {

template <>
inline vector<stan::math::var_value<double>>::vector(const vector& x)
    : _Base(::nico::auto_chunking::is_a_held_array(x) ? 0 : x.size(),
            _Alloc_traits::_S_select_on_copy(x._M_get_Tp_allocator())) {

      if (::nico::auto_chunking::is_a_held_array(x)) {
            if (::nico::auto_chunking::is_a_held_op_array(x)) {
                  ::nico::auto_chunking::operation_is_shared(::nico::auto_chunking::operation_of_a_held_array(x));
            }
            this->_M_impl._M_start = x._M_impl._M_start;
            this->_M_impl._M_finish = x._M_impl._M_finish;
            this->_M_impl._M_end_of_storage = x._M_impl._M_end_of_storage;
      } else {
            this->_M_impl._M_finish = std::__uninitialized_copy_a(
                x.begin(), x.end(), this->_M_impl._M_start, _M_get_Tp_allocator());
      }

}
template <>
inline vector<stan::math::var_value<double>>::vector(const vector& x,
                                                    const allocator_type& allocator)
    : _Base(::nico::auto_chunking::is_a_held_array(x) ? 0 : x.size(), allocator) {

      if (::nico::auto_chunking::is_a_held_array(x)) {
            if (::nico::auto_chunking::is_a_held_op_array(x)) {
                  ::nico::auto_chunking::operation_is_shared(::nico::auto_chunking::operation_of_a_held_array(x));
            }
            this->_M_impl._M_start = x._M_impl._M_start;
            this->_M_impl._M_finish = x._M_impl._M_finish;
            this->_M_impl._M_end_of_storage = x._M_impl._M_end_of_storage;
      } else {
            this->_M_impl._M_finish = std::__uninitialized_copy_a(
                x.begin(), x.end(), this->_M_impl._M_start, _M_get_Tp_allocator());
      }

}

template <>
inline vector<stan::math::var_value<double>>::~vector() noexcept {

      if (::nico::auto_chunking::is_a_held_array(*this)) {
            //// (cut AF1 d: an array that held an operation lets go of it as a vector does, so an array fill's target at
            ////  this address is forgotten (r1, AF1 c))
            if (::nico::auto_chunking::is_a_held_op_array(*this)) {
                  ::nico::auto_chunking::a_vector_lets_go_of_the_completed_fill_mark(this,
                                                                                    ::nico::auto_chunking::operation_of_a_held_array(*this));
            }
            this->_M_impl._M_start = nullptr;
            this->_M_impl._M_finish = nullptr;
            this->_M_impl._M_end_of_storage = nullptr;
      } else {
            std::_Destroy(this->_M_impl._M_start, this->_M_impl._M_finish, _M_get_Tp_allocator());
            _GLIBCXX_ASAN_ANNOTATE_BEFORE_DEALLOC;
      }

}
template <>
inline void vector<stan::math::var_value<double>>::clear() noexcept {

      if (::nico::auto_chunking::is_a_held_array(*this)) {
            //// (cut AF1 d: as the destructor)
            if (::nico::auto_chunking::is_a_held_op_array(*this)) {
                  ::nico::auto_chunking::a_vector_lets_go_of_the_completed_fill_mark(this,
                                                                                    ::nico::auto_chunking::operation_of_a_held_array(*this));
            }
            this->_M_impl._M_start = nullptr;
            this->_M_impl._M_finish = nullptr;
            this->_M_impl._M_end_of_storage = nullptr;
      } else {
            _M_erase_at_end(this->_M_impl._M_start);
      }

}

template <>
inline vector<stan::math::var_value<double>>::iterator vector<stan::math::var_value<double>>::begin() noexcept {

      ::nico::auto_chunking::make_a_held_array_whole(*this);
      return iterator(this->_M_impl._M_start);

}
template <>
inline vector<stan::math::var_value<double>>::const_iterator vector<stan::math::var_value<double>>::begin()
    const noexcept {

      ::nico::auto_chunking::make_a_held_array_whole(*this);
      return const_iterator(this->_M_impl._M_start);

}
template <>
inline vector<stan::math::var_value<double>>::iterator vector<stan::math::var_value<double>>::end() noexcept {

      ::nico::auto_chunking::make_a_held_array_whole(*this);
      return iterator(this->_M_impl._M_finish);

}
template <>
inline vector<stan::math::var_value<double>>::const_iterator vector<stan::math::var_value<double>>::end()
    const noexcept {

      ::nico::auto_chunking::make_a_held_array_whole(*this);
      return const_iterator(this->_M_impl._M_finish);

}
template <>
inline vector<stan::math::var_value<double>>::const_iterator vector<stan::math::var_value<double>>::cbegin()
    const noexcept {

      ::nico::auto_chunking::make_a_held_array_whole(*this);
      return const_iterator(this->_M_impl._M_start);

}
template <>
inline vector<stan::math::var_value<double>>::const_iterator vector<stan::math::var_value<double>>::cend()
    const noexcept {

      ::nico::auto_chunking::make_a_held_array_whole(*this);
      return const_iterator(this->_M_impl._M_finish);

}
template <>
inline vector<stan::math::var_value<double>>::reference vector<stan::math::var_value<double>>::operator[](
    size_type n) noexcept {

      namespace ac = ::nico::auto_chunking;
      if (__builtin_expect(ac::is_a_held_array(*this), 0)) {
            //// (element n of a held array, read where it is held: never the array made whole. A read of the nuisance
            ////  block: the block's own node of that value, made once; an operation: a room of the numbers of the
            ////  evaluation, one element for each of its rows, taken once for the operation in this evaluation and
            ////  set to none, row n filled at its first read, so element n read twice is the same one)
            const long rows = static_cast<long>(this->size());
            if (ac::is_a_nuisance_array(*this)) {
                  const std::size_t position = ac::nuisance_position_of_array(*this);
                  if ((position & (std::size_t{1} << 60)) != 0) {
                        ac::never_run_unchunked("operator[] of a held array of a strided read of the nuisance block",
                                                rows);
                  }
                  ac::nuisance_value(position + n);
                  stan::math::internal::nicostan_nuisance_block_t* block
                      = stan::math::internal::nicostan_nuisance_block_of_this_chain();
                  return reinterpret_cast<stan::math::var&>(block->nodes_by_value_on_the_main_tape[position + n]);
            }
            const long k = static_cast<long>(ac::operation_of_a_held_array(*this)) - 1;
            ac::operation& op = ac::state_of_this_thread().pool[k];
            const long evaluation = ac::state_of_this_thread().evaluations;
            if (op.room_of_its_held_reads == nullptr || op.evaluation_of_its_room != evaluation
                || op.operation_of_its_room != k || op.rows_of_its_room < rows) {
                  op.room_of_its_held_reads = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(rows));
                  for (long i = 0; i < rows; i++) op.room_of_its_held_reads[i].vi_ = nullptr;
                  op.rows_of_its_room = rows;
                  op.evaluation_of_its_room = evaluation;
                  op.operation_of_its_room = k;
            }
            stan::math::var& element = op.room_of_its_held_reads[n];
            if (element.vi_ == nullptr) element = ac::row_of_an_operation(k, static_cast<long>(n));
            return element;
      }
      return *(this->_M_impl._M_start + n);

}
template <>
inline vector<stan::math::var_value<double>>::const_reference vector<stan::math::var_value<double>>::operator[](
    size_type n) const noexcept {

      //// (the same element as the one read through a non-const array: a held array's is read where it is held)
      return const_cast<vector<stan::math::var_value<double>>&>(*this)[n];

}
template <>
inline stan::math::var_value<double>* vector<stan::math::var_value<double>>::data() noexcept {

      ::nico::auto_chunking::make_a_held_array_whole(*this);
      return this->_M_impl._M_start;

}
template <>
inline const stan::math::var_value<double>* vector<stan::math::var_value<double>>::data() const noexcept {

      ::nico::auto_chunking::make_a_held_array_whole(*this);
      return this->_M_impl._M_start;

}
//// (a copy of an array that holds an operation holds the same one; an array that holds one, written over, lets
//// it go)
template <>
inline vector<stan::math::var_value<double>>& vector<stan::math::var_value<double>>::operator=(const vector& x) {

      if (&x == this) return *this;
      if (::nico::auto_chunking::is_a_held_array(x) || ::nico::auto_chunking::is_a_held_array(*this)) {
            //// (cut AF1 d: this address lets go of its operation here: after the swap it would die in the temporary,
            ////  at the temporary's address)
            if (::nico::auto_chunking::is_a_held_op_array(*this)) {
                  ::nico::auto_chunking::a_vector_lets_go_of_the_completed_fill_mark(this,
                                                                                    ::nico::auto_chunking::operation_of_a_held_array(*this));
            }
            vector copy = ::nico::auto_chunking::is_a_held_array(x) ? ::nico::auto_chunking::held_array_of(x)
                                                                     : vector(x);
            this->swap(copy);
            return *this;
      }
      const size_type xlen = x.size();
      if (xlen > capacity()) {
            pointer tmp = _M_allocate_and_copy(xlen, x.begin(), x.end());
            std::_Destroy(this->_M_impl._M_start, this->_M_impl._M_finish, _M_get_Tp_allocator());
            _M_deallocate(this->_M_impl._M_start, this->_M_impl._M_end_of_storage - this->_M_impl._M_start);
            this->_M_impl._M_start = tmp;
            this->_M_impl._M_end_of_storage = this->_M_impl._M_start + xlen;
      } else if (size() >= xlen) {
            std::_Destroy(std::copy(x.begin(), x.end(), begin()), end(), _M_get_Tp_allocator());
      } else {
            std::copy(x._M_impl._M_start, x._M_impl._M_start + size(), this->_M_impl._M_start);
            std::__uninitialized_copy_a(x._M_impl._M_start + size(), x._M_impl._M_finish, this->_M_impl._M_finish,
                                        _M_get_Tp_allocator());
      }
      this->_M_impl._M_finish = this->_M_impl._M_start + xlen;
      return *this;

}
template <>
inline void vector<stan::math::var_value<double>>::reserve(size_type n) {

      ::nico::auto_chunking::make_a_held_array_whole(*this);
      if (n > this->max_size()) __throw_length_error(__N("vector::reserve"));
      if (this->capacity() < n) {
            const size_type old_size = size();
            pointer tmp;
            if constexpr (_S_use_relocate()) {
                  tmp = this->_M_allocate(n);
                  _S_relocate(this->_M_impl._M_start, this->_M_impl._M_finish, tmp, _M_get_Tp_allocator());
            } else {
                  tmp = _M_allocate_and_copy(n, std::__make_move_if_noexcept_iterator(this->_M_impl._M_start),
                                             std::__make_move_if_noexcept_iterator(this->_M_impl._M_finish));
                  std::_Destroy(this->_M_impl._M_start, this->_M_impl._M_finish, _M_get_Tp_allocator());
            }
            _M_deallocate(this->_M_impl._M_start, this->_M_impl._M_end_of_storage - this->_M_impl._M_start);
            this->_M_impl._M_start = tmp;
            this->_M_impl._M_finish = tmp + old_size;
            this->_M_impl._M_end_of_storage = this->_M_impl._M_start + n;
      }

}
template <>
inline void vector<stan::math::var_value<double>>::resize(size_type n) {

      ::nico::auto_chunking::make_a_held_array_whole(*this);
      if (n > size()) {
            _M_default_append(n - size());
      } else if (n < size()) {
            _M_erase_at_end(this->_M_impl._M_start + n);
      }

}
template <>
inline void vector<stan::math::var_value<double>>::resize(size_type n,
                                                          const value_type& x) {

      ::nico::auto_chunking::make_a_held_array_whole(*this);
      if (n > size()) {
            _M_fill_insert(end(), n - size(), x);
      } else if (n < size()) {
            _M_erase_at_end(this->_M_impl._M_start + n);
      }

}

}  // namespace std

namespace nico {
namespace auto_chunking {
inline bool ph_held_can_be_made_whole(const operand& v);
inline bool small_matrix_weights_can_be_made_whole(const operand& v);
}  // namespace auto_chunking
}  // namespace nico

#include <NicoStan/auto_chunking_in_var/kernels_on_numbers.hpp>

namespace nico {
namespace auto_chunking {

////

