#pragma once
//// ---- The deserializer's reads: the parameters' vars where they are, the nuisance block where NicoStan keeps it ------
////
using deserializer_vars_view_state = off_tls_deserializer_vars;
inline void record_deserializer_vars_view(const stan::math::var* first,
                                          const ::Eigen::Index m) noexcept {

      if (m <= 0 || first == nullptr || !evaluation_runs()) return;
      const long ev = state_of_this_thread().evaluations;
      auto& dv = off_tls_aux().deserializer_vars;
      if (dv.evaluation != ev) {
            //// (the two blocks of this evaluation, from the storage made once: min(48, chunk_size) ranges at most)
            static_assert(sizeof(const stan::math::var*) == sizeof(double), "a pointer fits in one number");
            dv.places = std::min(48L, chunk_size_of_the_model());
            dv.lo = reinterpret_cast<const stan::math::var**>(numbers_in_storage_made_once(dv.places));
            dv.hi = reinterpret_cast<const stan::math::var**>(numbers_in_storage_made_once(dv.places));
            dv.evaluation = ev;
            dv.count = 0;
      }
      if (dv.count > 0 && dv.hi[dv.count - 1] == first) {
            dv.hi[dv.count - 1] = first + m;
            return;
      }
      if (dv.count < dv.places) {
            dv.lo[dv.count] = first;
            dv.hi[dv.count] = first + m;
            ++dv.count;
      }

}
inline bool vars_are_deserializer_parameters(const stan::math::var* p,
                                             const long n) noexcept {

      if (p == nullptr || n <= 0) return false;
      const auto& dv = off_tls_aux().deserializer_vars;
      if (dv.evaluation != state_of_this_thread().evaluations) return false;
      for (int idx = 0; idx < dv.count; idx++) {
            if (p >= dv.lo[idx] && p + n <= dv.hi[idx]) return true;
      }
      return false;

}
inline const stan::math::var* replay_of_a_read_of_the_parameters_at_rows(operation& op,
                                                                         const long* rows,
                                                                         const long n) {

      const stan::math::var* const ptr = op.operands[0].vars;
      const long stride = op.operands[0].stride;
      if (rows == nullptr && stride == 1) return ptr;
      stan::math::var* x = vars_kept_for_a_read(n);
      for (long i = 0; i < n; i++) {
            const long row = rows == nullptr ? i : rows[i];
            new (&x[i]) stan::math::var(ptr[row * stride]);
      }
      return x;

}
inline const stan::math::var* replay_of_a_read_of_the_parameters(operation& op) {

      return replay_of_a_read_of_the_parameters_at_rows(op, nullptr, op.R);

}
inline void forward_of_a_parameter_column(operation& op,
                                          const long b,
                                          const long n) {

      if (n <= 0) return;
      const stan::math::var* const ptr = op.operands[0].vars;
      const long stride = op.operands[0].stride;
      double* const out = op.values.data();
      if (op.rows == nullptr) {
            if (stride == 1) {
                  const stan::math::var* const src = ptr + b;
                  for (long i = 0; i < n; i++) out[i] = src[i].vi_->val_;
            } else {
                  const stan::math::var* const src = ptr + b * stride;
                  for (long i = 0; i < n; i++) out[i] = src[i * stride].vi_->val_;
            }
            return;
      }
      for (long i = 0; i < n; i++) {
            out[i] = ptr[op.rows[i] * stride].vi_->val_;
      }

}
inline void reverse_of_a_parameter_column(operation& op,
                                          const long b,
                                          const long n) {

      if (n <= 0) return;
      const stan::math::var* const ptr = op.operands[0].vars;
      const long stride = op.operands[0].stride;
      const double* const in = op.adjoints.data();
      if (op.rows == nullptr) {
            if (stride == 1) {
                  const stan::math::var* const dst = ptr + b;
                  for (long i = 0; i < n; i++) dst[i].vi_->adj_ += in[i];
            } else {
                  const stan::math::var* const dst = ptr + b * stride;
                  for (long i = 0; i < n; i++) dst[i * stride].vi_->adj_ += in[i];
            }
            return;
      }
      for (long i = 0; i < n; i++) {
            ptr[op.rows[i] * stride].vi_->adj_ += in[i];
      }

}
inline std::uintptr_t hold_a_read_of_the_parameters(const stan::math::var* first,
                                                    const Eigen::Index rows,
                                                    const Eigen::Index stride) {

      const long k = next_operation();
      operation& op = state_of_this_thread().pool[k];
      op.name = -1;
      op.n_operands = 0;
      op.operands[0] = operand();
      op.operands[0].kind = rows_are_cut(rows) ? cut_vars : small_vars;
      op.operands[0].vars = first;
      op.operands[0].rows = rows;
      op.operands[0].cols = 1;
      op.operands[0].stride = stride;
      op.R = rows;
      op.one_piece = !rows_are_cut(rows);
      op.folds = false;
      op.selects_one_row = false;
      op.whole = nullptr;
      op.part = nullptr;
      op.gathers = false;
      op.scans = false;
      op.rows = nullptr;
      op.reads_the_nuisance_block = false;
      op.forward = &forward_of_a_parameter_column;
      op.reverse = &reverse_of_a_parameter_column;
      op.replay = &replay_of_a_read_of_the_parameters;
      op.replay_at_rows = &replay_of_a_read_of_the_parameters_at_rows;
      op.replay_at_rows_of = op.replay;
      size_the_workspace(op, 0, 0);
      return static_cast<std::uintptr_t>(k + 1);

}
//// (column j of diag_matrix's k x k result, as stock's dense result holds it: v(j) itself at row j and the one zero
////  of the call (Eigen's setZero, one Scalar(0) copied) at every other row. operands[0].vars is where v(j) is,
////  operands[1].vars where the zero is, operands[0].leading is j. No vari and no store: its reads copy the two
////  pointers, chunk by chunk, into the room the reader gives)
inline void vars_of_a_column_of_a_diagonal(const operation& op,
                                           const long* rows,
                                           const long b,
                                           const long n,
                                           stan::math::var* x) {

      const stan::math::var on_the_diagonal = op.operands[0].vars[0];
      const stan::math::var zero = op.operands[1].vars[0];
      const long j = op.operands[0].leading;
      for (long i = 0; i < n; i++) {
            const long row = rows == nullptr ? b + i : rows[i];
            new (&x[i]) stan::math::var(row == j ? on_the_diagonal : zero);
      }

}
inline const stan::math::var* replay_of_a_column_of_a_diagonal_at_rows(operation& op,
                                                                       const long* rows,
                                                                       const long n) {

      stan::math::var* x = vars_kept_for_a_read(n);
      vars_of_a_column_of_a_diagonal(op, rows, 0, n, x);
      return x;

}
inline const stan::math::var* replay_of_a_column_of_a_diagonal(operation& op) {

      return replay_of_a_column_of_a_diagonal_at_rows(op, nullptr, op.R);

}
inline void forward_of_a_column_of_a_diagonal(operation& op,
                                              const long b,
                                              const long n) {

      if (n <= 0) return;
      const double on_the_diagonal = op.operands[0].vars[0].vi_->val_;
      const double zero = op.operands[1].vars[0].vi_->val_;
      const long j = op.operands[0].leading;
      double* const out = op.values.data();
      for (long i = 0; i < n; i++) {
            const long row = op.rows == nullptr ? b + i : op.rows[i];
            out[i] = row == j ? on_the_diagonal : zero;
      }

}
inline void reverse_of_a_column_of_a_diagonal(operation& op,
                                              const long b,
                                              const long n) {

      if (n <= 0) return;
      stan::math::vari* const on_the_diagonal = op.operands[0].vars[0].vi_;
      stan::math::vari* const zero = op.operands[1].vars[0].vi_;
      const long j = op.operands[0].leading;
      const double* const in = op.adjoints.data();
      for (long i = 0; i < n; i++) {
            const long row = op.rows == nullptr ? b + i : op.rows[i];
            (row == j ? on_the_diagonal : zero)->adj_ += in[i];
      }

}
inline std::uintptr_t hold_a_column_of_a_diagonal(const stan::math::var* on_the_diagonal,
                                                  const stan::math::var* zero,
                                                  const Eigen::Index j,
                                                  const Eigen::Index rows) {

      const long k = next_operation();
      operation& op = state_of_this_thread().pool[k];
      op.name = -1;
      op.n_operands = 0;
      op.operands[0] = operand();
      op.operands[0].kind = small_vars;
      op.operands[0].vars = on_the_diagonal;
      op.operands[0].rows = 1;
      op.operands[0].cols = 1;
      op.operands[0].stride = 1;
      op.operands[0].leading = j;
      op.operands[1] = operand();
      op.operands[1].kind = small_vars;
      op.operands[1].vars = zero;
      op.operands[1].rows = 1;
      op.operands[1].cols = 1;
      op.operands[1].stride = 1;
      op.R = rows;
      op.one_piece = !rows_are_cut(rows);
      op.folds = false;
      op.selects_one_row = false;
      op.whole = nullptr;
      op.part = nullptr;
      op.gathers = false;
      op.scans = false;
      op.rows = nullptr;
      op.reads_the_nuisance_block = false;
      op.forward = &forward_of_a_column_of_a_diagonal;
      op.reverse = &reverse_of_a_column_of_a_diagonal;
      op.replay = &replay_of_a_column_of_a_diagonal;
      op.replay_at_rows = &replay_of_a_column_of_a_diagonal_at_rows;
      op.replay_at_rows_of = op.replay;
      size_the_workspace(op, 0, 0);
      return static_cast<std::uintptr_t>(k + 1);

}
template <typename V>
inline void view_of_the_parameters(V& x,
                                   const stan::math::var* first,
                                   const ::Eigen::Index m) {

      record_deserializer_vars_view(first, m);
      if constexpr (is_a_column_of_var<V>::value) {
            if (rows_are_cut(m) && state_of_this_thread().inside == 0 && evaluation_runs()) {
                  storage_of(x).nico_hold(hold_a_read_of_the_parameters(first, m, 1), m);
                  return;
            }
            storage_of(x).nico_view(first, m);
      } else if constexpr (std::is_same<V, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            if (rows_are_cut(m) && state_of_this_thread().inside == 0 && evaluation_runs()) {
                  using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
                  reinterpret_cast<row_storage&>(x).nico_hold(hold_a_read_of_the_parameters(first, m, 1), m);
                  return;
            }
            x = Eigen::Map<const Eigen::Matrix<stan::math::var, 1, -1>>(first, 1, m);
      } else {
            storage_of(x).nico_view(first, m);
      }

}
template <typename V>
inline void read_of_the_parameters(V& x,
                                   const stan::math::var* first,
                                   const ::Eigen::Index rows,
                                   const ::Eigen::Index cols) {

      static_assert(std::is_same<V, var_matrix>::value, "a column-major matrix of stan::math::var");
      record_deserializer_vars_view(first, rows * cols);
      if (rows_are_cut(cols) && cols > rows && state_of_this_thread().inside == 0 && evaluation_runs()) {
            auto& storage = reinterpret_cast<var_matrix_storage&>(x);
            storage.nico_wait_in_rows(rows, cols);
            for (Eigen::Index i = 0; i < rows; i++) {
                  storage.nico_hold_the_row(i, hold_a_read_of_the_parameters(first + i, cols, rows));
            }
            return;
      }
      if (rows_are_cut(rows) && state_of_this_thread().inside == 0 && evaluation_runs()) {
            auto& storage = reinterpret_cast<var_matrix_storage&>(x);
            storage.nico_wait(rows, cols);
            for (Eigen::Index j = 0; j < cols; j++) {
                  storage.nico_hold_the_column(
                      j, hold_a_read_of_the_parameters(first + j * rows, rows, 1));
            }
            return;
      }
      x = Eigen::Map<const var_matrix>(first, rows, cols);

}
//// (the values of the nuisance block whose shared node was made while a loop chunk (c09, piece 07) was open: the
////  smallest and one past the largest. The node is on Stan's arena, inside the chunk, which the chunk's flush gives
////  back, so the flush gives each such node's adjoint to the block's gradient and forgets the node, as the fused
////  loop's flush does (piece 07, chunk_nuis_pos); BridgeStan's gradient call then never reads a node given back)
struct nuisance_values_made_in_the_open_loop_chunk {
      //// (fill_nuisance_vars_bulk's runs, which are in order)
      int lo = std::numeric_limits<int>::max();
      int hi = 0;
      //// (each value nuisance_value made a leaf for, in the order made, in the store of the one workspace: at most the
      ////  leaves one chunk can hold, so a loop that reads the block out of order (alpha[group[n]]) costs its flush the
      ////  chunk's own leaves, never the block)
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> values;
      Eigen::Index n_values = 0;
};
struct the_nuisance_values_made_in_the_open_loop_chunk {};
//// (the loop engine's bytes of one chunk, the calculator's: piece 07)
inline std::size_t c09_chunk_budget_bytes() noexcept;
//// one value of the nuisance block as one var, shared by every read of it in this gradient (its adjoint added into
//// the block's gradient by BridgeStan's gradient call)
__attribute__((always_inline)) inline stan::math::var nuisance_value(const std::size_t position) {

      stan::math::internal::nicostan_nuisance_block_t* block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
      if (block == nullptr || block->values == nullptr) {
            throw std::logic_error("a value of the nuisance block read with no block");
      }
      auto& nodes = block->nodes_by_value_on_the_main_tape;
      //// (cut NT1: the node table sized once, at the first single read of the block, in the sizing gradients before the
      ////  seal, never at the bridge's call, so a model that reads no single value of the block never makes it; after
      ////  the seal it is never grown: a first single read then stops by name)
      if (static_cast<int>(nodes.size()) < block->size) {
            if (the_workspace_is_sealed()) {
                  throw std::logic_error("auto-chunking: a value of the nuisance block read alone on the main tape after the "
                                         "seal, its node table never sized by the sizing gradients "
                                         "(nodes_by_value_on_the_main_tape); it is never grown in a gradient");
            }
            nodes.assign_once(static_cast<std::size_t>(block->size), nullptr);
      }
      const int value = static_cast<int>(position);
      if (nodes[value] == nullptr) {
            //// (cut N1: the tape, the chain's state and its chunk flag read once, before the leaf is made, which never
            ////  changes them (operator new and the arena's request test only throw; vari.hpp writes no chunk state),
            ////  so nothing is read again after the leaf's out-of-line constructor; the leaf kept in hand, so the
            ////  node is not read back from the table)
            stan::math::ChainableStack::AutodiffStackStorage* const tape_now = stan::math::ChainableStack::instance_;
            ::nico::made_once_per_chain::state_of_a_chain& chain = tape_now->nico_state_of_the_chain_;
            //// (the chain's chunk flag read once for both tests: the note below never changes it; inside a loop chunk
            ////  the second test is true for every value, so it has no expect)
            const std::uint8_t chunk_active = chain.c09_chunk_active;
            stan::math::vari* const leaf = new stan::math::vari(block->values[value], false);
            nodes[value] = leaf;
            if (__builtin_expect((chunk_active & 2) != 0, 0)) {
                  vec_collapse_note_nuisance(leaf, value);
            }
            if ((chunk_active & 1) != 0) {
                  //// (a leaf made inside a nested scope of an open loop chunk is on the arena the scope gives back, so its
                  ////  node would be read after it is gone: stopped by name. c09_open_chunk opens only at the thread's depth)
                  if (__builtin_expect(tape_now->nested_var_stack_sizes_.size() != state_of_this_thread().depth, 0)) {
                        throw std::logic_error("auto-chunking: nuisance_value made a value of the nuisance block inside a "
                                               "nested autodiff scope of an open loop chunk; not chunked yet");
                  }
                  //// (the list made once, by the chain's own pointer: object_made_once only at its first use in the chain)
                  if (__builtin_expect(chain.c09_made_leaves_object == nullptr, 0)) {
                        nuisance_values_made_in_the_open_loop_chunk& list_made_once
                            = ::nico::made_once_per_chain::object_made_once<nuisance_values_made_in_the_open_loop_chunk,
                                                                            the_nuisance_values_made_in_the_open_loop_chunk>();
                        chain.c09_made_leaves_object = static_cast<void*>(&list_made_once);
                  }
                  nuisance_values_made_in_the_open_loop_chunk& made
                      = *static_cast<nuisance_values_made_in_the_open_loop_chunk*>(chain.c09_made_leaves_object);
                  //// (sized once, at its first growth in the set-up gradient, to the most leaves one chunk can hold:
                  ////  each leaf is one vari on the chunk's arena plus one pointer on Stan's stack, and the chunk is
                  ////  flushed once those reach the calculator's bytes of one chunk, so it holds fewer than
                  ////  bytes / sizeof(vari) leaves with a third of a chunk to spare for its last cycle; the block's
                  ////  length when one chunk takes the whole loop)
                  if (made.n_values == made.values.size()) {
                        const std::size_t bytes = c09_chunk_budget_bytes();
                        const Eigen::Index leaves_of_a_chunk
                            = bytes / sizeof(stan::math::vari) < static_cast<std::size_t>(block->size)
                                  ? static_cast<Eigen::Index>(bytes / sizeof(stan::math::vari))
                                  : static_cast<Eigen::Index>(block->size);
                        made.values.grow_keeping(std::max<Eigen::Index>(made.n_values + 1, leaves_of_a_chunk));
                  }
                  //// (stored through the list's own pointer: one store, never a call)
                  made.values.data()[made.n_values] = static_cast<std::uintptr_t>(value);
                  made.n_values++;
            }
            if (value < block->first_value_read_on_the_main_tape) block->first_value_read_on_the_main_tape = value;
            if (value + 1 > block->end_of_the_values_read_on_the_main_tape) {
                  block->end_of_the_values_read_on_the_main_tape = value + 1;
            }
            //// (cut F1: the leaf in hand, so the node is not read back from the table)
            return stan::math::var(leaf);
      }
      return stan::math::var(nodes[value]);

}
inline const stan::math::var* replay_of_a_read_of_the_nuisance_block_at_rows(operation& op,
                                                                 const long* rows,
                                                                 const long n) {

      stan::math::var* x = vars_kept_for_a_read(n);
      for (long i = 0; i < n; i++) {
            x[i] = nuisance_value(op.position + (rows == nullptr ? i : rows[i]) * op.nuisance_stride);
      }
      return x;

}
inline const stan::math::var* replay_of_a_read_of_the_nuisance_block(operation& op) {

      return replay_of_a_read_of_the_nuisance_block_at_rows(op, nullptr, op.R);

}
//// (cut NB2 a: a loop chunk's seeded pass keeps an add into a fixed adjoint element as the slot's partial onto that
////  element, in the slots' store of the workspace (piece_07), in place of the flag of NL1 b; defined in piece_07)
inline void c09_capture_a_seeded_add(double* address,
                                     double partial);
//// (cut N1': the node of one row of an arena column with adjoints, here and no longer after the column's replays in
////  piece 07, so var_of_a_handle (piece 05) makes the one node of a row as the replay at rows makes it)
class nuisance_row_vari final : public stan::math::vari {

      double* const adj_dst_;

 public:
      nuisance_row_vari(const double val,
                        double* const adj_dst) noexcept
          : stan::math::vari(val), adj_dst_(adj_dst) {}
      void chain() final {

            //// (cut NL2: in a loop chunk's seeded pass the add would land in the nuisance gradient, which the pass never
            ////  takes back: it is not made, and a non-zero adjoint is noted for the slot the pass seeds)
            off_tls_aux_tables& aux = off_tls_aux();
            if (__builtin_expect(aux.c09_seeded_pass_of_the_evaluation == state_of_this_thread().evaluations, 0)) {
                  //// (cut NB2 a: the add is kept as the slot's partial onto adj_dst_ itself, added at the slot's chain;
                  ////  before, the flag, which stopped the slot with NL1 b, kept)
                  // if (adj_ != 0.0) aux.c09_seeded_pass_reached_an_array = true;
                  if (adj_ != 0.0) c09_capture_a_seeded_add(adj_dst_, adj_);
                  return;
            }
            if (adj_ != 0.0) {
                  note_if_stepped_slice_overlaps(stan::math::internal::nicostan_nuisance_block_of_this_chain(), adj_dst_, 1);
            }
            *adj_dst_ += adj_;

      }

};
inline const stan::math::var* replay_of_arena_column_with_adjoints_at_rows(operation& op,
                                                                           const long* rows,
                                                                           const long n);
inline const stan::math::var* replay_of_arena_column_with_adjoints(operation& op);
inline void forward_of_a_nuisance_column(operation& op,
                                         const long b,
                                         const long n);
inline void reverse_of_a_nuisance_column(operation& op,
                                         const long b,
                                         const long n);
inline std::uintptr_t hold_an_arena_column_with_adjoints(const double* vals,
                                                         double* adjs,
                                                         const long m,
                                                         const long stride = 1) {

      const long k = next_operation();
      operation& op = state_of_this_thread().pool[k];
      op.name = -1;
      op.n_operands = 0;
      op.R = m;
      op.one_piece = !rows_are_cut(m);
      op.folds = false;
      op.selects_one_row = false;
      op.whole = nullptr;
      op.part = nullptr;
      op.gathers = false;
      op.scans = false;
      op.rows = nullptr;
      op.reads_the_nuisance_block = true;
      op.position = 0;
      op.nuisance_stride = stride;
      op.nuisance_values = vals;
      op.nuisance_gradient = adjs;
      op.forward = &forward_of_a_nuisance_column;
      op.reverse = &reverse_of_a_nuisance_column;
      op.replay = &replay_of_arena_column_with_adjoints;
      op.replay_at_rows = &replay_of_arena_column_with_adjoints_at_rows;
      op.replay_at_rows_of = &replay_of_arena_column_with_adjoints;
      size_the_workspace(op, 0, 0);
      return static_cast<std::uintptr_t>(k + 1);

}
inline std::uintptr_t hold_a_read_of_the_nuisance_block(const std::size_t position,
                                                       const Eigen::Index m) {

      auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
      if ((position & (std::size_t{1} << 60)) != 0 || block == nullptr) {
            throw std::logic_error("auto-chunking: invalid nuisance block read position");
      }
      const long k = next_operation();
      operation& op = state_of_this_thread().pool[k];
      op.name = -1;
      op.n_operands = 0;
      op.R = m;
      op.one_piece = !rows_are_cut(m);
      op.folds = false;
      op.selects_one_row = false;
      op.whole = nullptr;
      op.part = nullptr;
      op.gathers = false;
      op.scans = false;
      op.rows = nullptr;
      op.reads_the_nuisance_block = true;
      op.position = position;
      op.nuisance_stride = 1;
      op.nuisance_values = block->values + position;
      op.nuisance_gradient = block->gradient + position;
      op.forward = &forward_of_a_nuisance_column;
      op.reverse = &reverse_of_a_nuisance_column;
      op.replay = &replay_of_a_read_of_the_nuisance_block;
      size_the_workspace(op, 0, 0);
      return static_cast<std::uintptr_t>(k + 1);

}
static constexpr std::size_t col_array_row_bit = std::size_t{1} << 60;
inline constexpr bool is_col_array_row_pos(const std::size_t pos) noexcept {

      return (pos & col_array_row_bit) != 0;

}
inline constexpr std::size_t encode_col_array_row_pos(const int slot,
                                                      const Eigen::Index row_i) noexcept {

      return col_array_row_bit
             | (static_cast<std::size_t>(slot & 0xFFFFF) << 40)
             | (static_cast<std::size_t>(row_i) & ((std::size_t{1} << 40) - 1));

}
inline void decode_col_array_row_pos(const std::size_t pos,
                                     int& slot,
                                     Eigen::Index& row_i) noexcept {

      slot = static_cast<int>((pos >> 40) & 0xFFFFF);
      row_i = static_cast<Eigen::Index>(pos & ((std::size_t{1} << 40) - 1));

}
inline stan::math::var row_of_an_operation(const long k,
                                           const long i);
inline stan::math::var col_array_element_at(const std::size_t pos,
                                            const Eigen::Index col_j) {

      int slot = 0;
      Eigen::Index row_i = 0;
      decode_col_array_row_pos(pos, slot, row_i);
      if (tail_row_fold_of_this_thread == nullptr || slot < 0
          || static_cast<std::size_t>(slot) >= tail_row_fold_of_this_thread->column_array_hints.size()) {
            throw std::logic_error("auto-chunking: deferred array-of-vectors slot is not active");
      }
      const auto& ch = tail_row_fold_of_this_thread->column_array_hints[static_cast<std::size_t>(slot)];
      if (ch.kind == 0 || ch.evaluation != state_of_this_thread().evaluations
          || ch.col_ops == nullptr || col_j < 0 || col_j >= ch.cols || ch.col_ops[col_j] == 0) {
            throw std::logic_error("auto-chunking: deferred array-of-vectors column op is invalid");
      }
      return row_of_an_operation(static_cast<long>(ch.col_ops[col_j]) - 1, static_cast<long>(row_i));

}
inline void fill_nuisance_values(stan::math::var* dst,
                                 const std::size_t position,
                                 const Eigen::Index count) {

      if (is_col_array_row_pos(position)) {
            int slot = 0;
            Eigen::Index row_i = 0;
            decode_col_array_row_pos(position, slot, row_i);
            if (tail_row_fold_of_this_thread == nullptr || slot < 0
                || static_cast<std::size_t>(slot) >= tail_row_fold_of_this_thread->column_array_hints.size()) {
                  throw std::logic_error("auto-chunking: deferred array-of-vectors slot is not active");
            }
            const auto& ch = tail_row_fold_of_this_thread->column_array_hints[static_cast<std::size_t>(slot)];
            if (ch.kind == 0 || ch.evaluation != state_of_this_thread().evaluations
                || ch.col_ops == nullptr || count > ch.cols) {
                  throw std::logic_error("auto-chunking: deferred array-of-vectors hint expired");
            }
            for (Eigen::Index j = 0; j < count; j++) {
                  new (&dst[j]) stan::math::var(
                      row_of_an_operation(static_cast<long>(ch.col_ops[j]) - 1, static_cast<long>(row_i)));
            }
            return;
      }

      auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
      if (block == nullptr || block->values == nullptr) {
            throw std::logic_error("a value of the nuisance block read with no block");
      }
      auto& nodes = block->nodes_by_value_on_the_main_tape;
      //// (cut NT1: sized at the first read of single values, before the seal only, as in nuisance_value)
      if (static_cast<int>(nodes.size()) < block->size) {
            if (the_workspace_is_sealed()) {
                  throw std::logic_error("auto-chunking: values of the nuisance block read alone on the main tape after the "
                                         "seal, its node table never sized by the sizing gradients "
                                         "(nodes_by_value_on_the_main_tape); it is never grown in a gradient");
            }
            nodes.assign_once(static_cast<std::size_t>(block->size), nullptr);
      }
      const int start = static_cast<int>(position);
      const int end = start + static_cast<int>(count);
      if (start < block->first_value_read_on_the_main_tape) {
            block->first_value_read_on_the_main_tape = start;
      }
      if (end > block->end_of_the_values_read_on_the_main_tape) {
            block->end_of_the_values_read_on_the_main_tape = end;
      }
      stan::math::vari** const np = block->size > 0 ? &nodes[0] + start : nullptr;
      const double* const vp = block->values + start;
      for (Eigen::Index j = 0; j < count; j++) {
            if (np[j] == nullptr) np[j] = new stan::math::vari(vp[j], false);
            new (&dst[j]) stan::math::var(np[j]);
      }

}
inline stan::math::var* values_of_a_nuisance_row(const std::size_t position,
                                    const Eigen::Index cols) {

      stan::math::var* values = vars_kept_for_a_read(cols);
      fill_nuisance_values(values, position, cols);
      return values;

}
inline void forward_of_a_nuisance_column(operation& op,
                                         const long b,
                                         const long n) {

      if (n <= 0) return;
      if (op.rows == nullptr && op.nuisance_stride != 0) {
            const double* input = op.nuisance_values + b * op.nuisance_stride;
            Eigen::Map<Eigen::Matrix<double, -1, 1>> out(op.values.data(), n);
            if (op.nuisance_stride == 1) {
                  out = Eigen::Map<const Eigen::Matrix<double, -1, 1>>(input, n);
            } else {
                  out = Eigen::Map<const Eigen::Matrix<double, -1, 1>, 0, Eigen::InnerStride<-1>>(
                      input, n, Eigen::InnerStride<-1>(op.nuisance_stride));
            }
            return;
      }
      for (long i = 0; i < n; i++) {
            const long row = op.rows == nullptr ? b + i : op.rows[i];
            op.values.coeffRef(i) = op.nuisance_values[row * op.nuisance_stride];
      }

}
inline void reverse_of_a_nuisance_column(operation& op,
                                         const long b,
                                         const long n) {

      if (n <= 0) return;
      if (op.rows == nullptr && op.nuisance_stride != 0) {
            double* output = op.nuisance_gradient + b * op.nuisance_stride;
            const Eigen::Map<const Eigen::Matrix<double, -1, 1>> input(op.adjoints.data(), n);
            if (op.nuisance_stride == 1) {
                  //// (cut NC1, EF1's form for the engine's own reverse: the chunk's rows asked once whether they are first
                  ////  written by this assignment, which records them and writes no zeros; else they are zeroed where first
                  ////  written by the same call and added into; 0 + d is d. A span outside the block (an arena column's
                  ////  adjoints) gives false and is added into, as before)
                  auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
                  if (stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, output, n)) {
                        Eigen::Map<Eigen::Matrix<double, -1, 1>>(output, n) = input;
                  } else {
                        Eigen::Map<Eigen::Matrix<double, -1, 1>>(output, n) += input;
                  }
            } else {
                  //// (a strided read: its span zeroed where first written whole, then added into, as before NC1)
                  zero_the_nuisance_gradient_first_written(op.nuisance_gradient + b * op.nuisance_stride,
                                                           (n - 1) * op.nuisance_stride + 1);
                  Eigen::Map<Eigen::Matrix<double, -1, 1>, 0, Eigen::InnerStride<-1>>(
                      output, n, Eigen::InnerStride<-1>(op.nuisance_stride)) += input;
            }
            return;
      }
      for (long i = 0; i < n; i++) {
            const long row = op.rows == nullptr ? b + i : op.rows[i];
            zero_the_nuisance_gradient_first_written(op.nuisance_gradient + row * op.nuisance_stride, 1);
            op.nuisance_gradient[row * op.nuisance_stride] += op.adjoints.coeff(i);
      }

}
inline std::uintptr_t hold_a_strided_nuisance_column(const std::size_t position,
                                                   const Eigen::Index rows,
                                                   const Eigen::Index stride) {

      const std::uintptr_t number = hold_a_read_of_the_nuisance_block(position, rows);
      operation& op = state_of_this_thread().pool[number - 1];
      op.reads_the_nuisance_block = true;
      op.nuisance_stride = stride;
      op.one_piece = !rows_are_cut(rows);
      op.folds = false;
      op.selects_one_row = false;
      op.forward = &forward_of_a_nuisance_column;
      op.reverse = &reverse_of_a_nuisance_column;
      size_the_workspace(op, 0, 0);
      return number;

}
template <typename Elem>
inline bool nuisance_elem_info(const Elem& elem,
                               std::size_t& pos,
                               Eigen::Index& len) {

      using T = std::decay_t<Elem>;
      if constexpr (std::is_same<T, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
            const auto& st = reinterpret_cast<const row_storage&>(elem);
            if (!st.nico_is_a_nuisance_row()) return false;
            pos = st.nico_nuisance_position();
            if (is_col_array_row_pos(pos)) return false;
            len = elem.size();
            return true;
      } else if constexpr (std::is_same<T, var_vector>::value) {
            const auto& st = storage_of(elem);
            if (!st.nico_is_a_nuisance()) return false;
            pos = st.nico_nuisance_position();
            if (is_col_array_row_pos(pos)) return false;
            len = elem.size();
            return true;
      } else if constexpr (std::is_same<T, std::vector<stan::math::var>>::value) {
            if (!is_a_nuisance_array(elem)) return false;
            pos = nuisance_position_of_array(elem);
            if (is_col_array_row_pos(pos)) return false;
            len = static_cast<Eigen::Index>(elem.size());
            return true;
      } else {
            return false;
      }

}
template <typename Elem>
constexpr int nuisance_array_hint_kind() {

      using T = std::decay_t<Elem>;
      if constexpr (std::is_same<T, Eigen::Matrix<stan::math::var, 1, -1>>::value) return 1;
      if constexpr (std::is_same<T, var_vector>::value) return 2;
      if constexpr (std::is_same<T, std::vector<stan::math::var>>::value) return 3;
      return 0;

}
inline void invalidate_nuisance_array_hints_if_hit(const void* addr) {

      if (tail_row_fold_of_this_thread == nullptr) {
            nuisance_row_array_lo = 0;
            nuisance_row_array_hi = 0;
            return;
      }
      const std::uintptr_t p = reinterpret_cast<std::uintptr_t>(addr);
      auto& aux = *tail_row_fold_of_this_thread;
      std::uintptr_t new_lo = 0;
      std::uintptr_t new_hi = 0;
      for (auto& nh : aux.nuisance_hints) {
            if (nh.kind == 0) continue;
            const auto lo = reinterpret_cast<std::uintptr_t>(nh.data_ptr);
            const auto hi = reinterpret_cast<std::uintptr_t>(nh.end_ptr);
            if (p >= lo && p < hi) {
                  nh.kind = 0;
                  continue;
            }
            if (new_lo == 0 || lo < new_lo) new_lo = lo;
            if (hi > new_hi) new_hi = hi;
      }
      for (auto& ch : aux.column_array_hints) {
            if (ch.kind == 0 || ch.mutated || ch.data_ptr == nullptr) continue;
            const auto lo = reinterpret_cast<std::uintptr_t>(ch.data_ptr);
            const auto hi = reinterpret_cast<std::uintptr_t>(ch.end_ptr);
            if (p >= lo && p < hi) {
                  ch.mutated = true;
                  ch.data_ptr = nullptr;
                  ch.end_ptr = nullptr;
                  continue;
            }
            if (new_lo == 0 || lo < new_lo) new_lo = lo;
            if (hi > new_hi) new_hi = hi;
      }
      nuisance_row_array_lo = new_lo;
      nuisance_row_array_hi = new_hi;

}
inline void register_nuisance_array_hint(const int kind,
                                         const void* data_ptr,
                                         const void* end_ptr,
                                         const std::size_t position,
                                         const Eigen::Index rows,
                                         const Eigen::Index cols) {

      auto& aux = tail_row_fold();
      //// (cut HG1, nothing bigger than min(50, chunk_size) is made during sampling outside the workspace: the hints are
      ////  cleared at every evaluation and keep their capacity, so they reach their size before the seal; after it a
      ////  push that would grow them stops by name, as the nochain tape's does (:2159-2163))
      if (the_workspace_is_sealed() && aux.nuisance_hints.size() == aux.nuisance_hints.capacity()) {
            throw std::logic_error("auto-chunking: the nuisance array hints (nuisance_hints) would grow after the seal "
                                   "(register_nuisance_array_hint); they are sized only before the seal");
      }
      aux.nuisance_hints.emplace_back();
      auto& nh = aux.nuisance_hints.back();
      nh.kind = kind;
      nh.data_ptr = data_ptr;
      nh.end_ptr = end_ptr;
      nh.position = position;
      nh.rows = rows;
      nh.cols = cols;
      nh.evaluation = state_of_this_thread().evaluations;
      const auto lo = reinterpret_cast<std::uintptr_t>(data_ptr);
      const auto hi = reinterpret_cast<std::uintptr_t>(end_ptr);
      if (nuisance_row_array_lo == 0 || lo < nuisance_row_array_lo) nuisance_row_array_lo = lo;
      if (hi > nuisance_row_array_hi) nuisance_row_array_hi = hi;

}
inline int register_column_array_hint(const int kind,
                                      const void* data_ptr,
                                      const void* end_ptr,
                                      const Eigen::Index rows,
                                      const Eigen::Index cols,
                                      const std::uintptr_t* col_ops) {

      if (cols <= 0) return -1;
      auto& aux = tail_row_fold();
      if (aux.column_array_hints.size() >= (std::size_t{1} << 20)) return -1;
      const int slot = static_cast<int>(aux.column_array_hints.size());
      //// (cut HG1 b: as the nuisance hints, sized only before the seal)
      if (the_workspace_is_sealed() && aux.column_array_hints.size() == aux.column_array_hints.capacity()) {
            throw std::logic_error("auto-chunking: the column array hints (column_array_hints) would grow after the "
                                   "seal (register_column_array_hint); they are sized only before the seal");
      }
      aux.column_array_hints.emplace_back();
      auto& ch = aux.column_array_hints[static_cast<std::size_t>(slot)];
      ch.kind = kind;
      ch.mutated = false;
      ch.data_ptr = data_ptr;
      ch.end_ptr = end_ptr;
      ch.rows = rows;
      ch.cols = cols;
      ch.evaluation = state_of_this_thread().evaluations;
      std::uintptr_t* const stored = pointers_kept_for_a_read<std::uintptr_t>(static_cast<long>(cols));
      for (Eigen::Index c = 0; c < cols; c++) {
            stored[c] = col_ops[c];
            operation_is_shared(col_ops[c]);
      }
      ch.col_ops = stored;
      if (data_ptr != nullptr && end_ptr != nullptr) {
            const auto lo = reinterpret_cast<std::uintptr_t>(data_ptr);
            const auto hi = reinterpret_cast<std::uintptr_t>(end_ptr);
            if (nuisance_row_array_lo == 0 || lo < nuisance_row_array_lo) nuisance_row_array_lo = lo;
            if (hi > nuisance_row_array_hi) nuisance_row_array_hi = hi;
      }
      return slot;

}
inline void finalize_column_array_hint_bounds(const int slot,
                                              const void* data_ptr,
                                              const void* end_ptr) noexcept {

      if (tail_row_fold_of_this_thread == nullptr || slot < 0
          || static_cast<std::size_t>(slot) >= tail_row_fold_of_this_thread->column_array_hints.size()) return;
      auto& ch = tail_row_fold_of_this_thread->column_array_hints[static_cast<std::size_t>(slot)];
      ch.data_ptr = data_ptr;
      ch.end_ptr = end_ptr;
      if (data_ptr != nullptr && end_ptr != nullptr) {
            const auto lo = reinterpret_cast<std::uintptr_t>(data_ptr);
            const auto hi = reinterpret_cast<std::uintptr_t>(end_ptr);
            if (nuisance_row_array_lo == 0 || lo < nuisance_row_array_lo) nuisance_row_array_lo = lo;
            if (hi > nuisance_row_array_hi) nuisance_row_array_hi = hi;
      }

}
template <typename Elem>
inline bool extract_col_array_row_pos(const Elem& elem,
                                      std::size_t& pos_out) noexcept {

      using E = std::decay_t<Elem>;
      if constexpr (std::is_same<E, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
            const auto& st = storage_of(elem);
            if (!st.nico_is_a_nuisance()) return false;
            pos_out = st.nico_nuisance_position();
            return is_col_array_row_pos(pos_out);
      } else if constexpr (std::is_same<E, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
            using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
            const auto& st = reinterpret_cast<const row_storage&>(elem);
            if (!st.nico_is_a_nuisance_row()) return false;
            pos_out = st.nico_nuisance_position();
            return is_col_array_row_pos(pos_out);
      } else if constexpr (std::is_same<E, std::vector<stan::math::var_value<double>>>::value) {
            if (!is_a_nuisance_array(elem)) return false;
            pos_out = nuisance_position_of_array(elem);
            return is_col_array_row_pos(pos_out);
      } else {
            return false;
      }

}
template <typename A>
inline const tail_row_fold_state::column_array_hint* find_column_array_hint(const A& rows) {

      const std::size_t m = rows.size();
      if (m == 0 || tail_row_fold_of_this_thread == nullptr) return nullptr;
      constexpr int expected_kind = nuisance_array_hint_kind<typename A::value_type>();
      if constexpr (expected_kind == 0) {
            return nullptr;
      } else {
            const long ev = state_of_this_thread().evaluations;
            for (const auto& ch : tail_row_fold_of_this_thread->column_array_hints) {
                  if (ch.kind == expected_kind && !ch.mutated && ch.evaluation == ev
                      && ch.data_ptr == static_cast<const void*>(rows.data())
                      && ch.rows == static_cast<Eigen::Index>(m)) {
                        if (static_cast<Eigen::Index>(rows[0].size()) == ch.cols
                            && static_cast<Eigen::Index>(rows.back().size()) == ch.cols) {
                              return &ch;
                        }
                  }
            }
            std::size_t pos0 = 0, pos_last = 0;
            if (extract_col_array_row_pos(rows[0], pos0)
                && extract_col_array_row_pos(rows.back(), pos_last)) {
                  int slot0 = -1, slot_last = -1;
                  Eigen::Index r0 = -1, r_last = -1;
                  decode_col_array_row_pos(pos0, slot0, r0);
                  decode_col_array_row_pos(pos_last, slot_last, r_last);
                  if (slot0 == slot_last && slot0 >= 0
                      && static_cast<std::size_t>(slot0) < tail_row_fold_of_this_thread->column_array_hints.size()
                      && r0 == 0 && r_last == static_cast<Eigen::Index>(m) - 1) {
                        const auto& ch = tail_row_fold_of_this_thread->column_array_hints[static_cast<std::size_t>(slot0)];
                        if (ch.kind == expected_kind && !ch.mutated && ch.evaluation == ev
                            && ch.rows == static_cast<Eigen::Index>(m)
                            && static_cast<Eigen::Index>(rows[0].size()) == ch.cols
                            && static_cast<Eigen::Index>(rows.back().size()) == ch.cols) {
                              return &ch;
                        }
                  }
            }
            return nullptr;
      }

}
inline void hold_column_array_fast(Eigen::Matrix<stan::math::var_value<double>, -1, 1>* vecs_ptr,
                                   const Eigen::Index rows,
                                   const Eigen::Index cols,
                                   const std::uintptr_t* col_ops) {

      const int slot = register_column_array_hint(2, nullptr, nullptr, rows, cols, col_ops);
      if (slot < 0) {
            throw std::logic_error("auto-chunking: hold_column_array_fast invalid cols");
      }
      for (Eigen::Index i = 0; i < rows; i++) {
            storage_of(vecs_ptr[i]).nico_hold_nuisance(encode_col_array_row_pos(slot, i), cols);
      }
      finalize_column_array_hint_bounds(slot, vecs_ptr, vecs_ptr + rows);

}
inline void hold_column_array_fast(Eigen::Matrix<stan::math::var_value<double>, 1, -1>* rows_ptr,
                                   const Eigen::Index rows,
                                   const Eigen::Index cols,
                                   const std::uintptr_t* col_ops) {

      using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
      const int slot = register_column_array_hint(1, nullptr, nullptr, rows, cols, col_ops);
      if (slot < 0) {
            throw std::logic_error("auto-chunking: hold_column_array_fast invalid cols");
      }
      for (Eigen::Index i = 0; i < rows; i++) {
            reinterpret_cast<row_storage&>(rows_ptr[i]).nico_hold_nuisance_row(
                encode_col_array_row_pos(slot, i), cols);
      }
      finalize_column_array_hint_bounds(slot, rows_ptr, rows_ptr + rows);

}
inline void hold_column_array_fast(std::vector<std::vector<stan::math::var_value<double>>>& out,
                                   const Eigen::Index rows,
                                   const Eigen::Index cols,
                                   const std::uintptr_t* col_ops) {

      std::vector<stan::math::var>* const data = out.data();
      const int slot = register_column_array_hint(3, nullptr, nullptr, rows, cols, col_ops);
      if (slot < 0) {
            throw std::logic_error("auto-chunking: hold_column_array_fast invalid cols");
      }
      for (Eigen::Index i = 0; i < rows; i++) {
            //// (a held array handle, no element (operations_piece_01.hpp:113-122))
            held_array row(encode_col_array_row_pos(slot, i),
                           cols,
                           true);
            // std::vector<stan::math::var> row = held_array(encode_col_array_row_pos(slot, i), cols, true);
            data[i].swap(row);
      }
      finalize_column_array_hint_bounds(slot, data, data + rows);

}
template <typename A>
inline bool match_nuisance_array_layout(const A& rows,
                                        std::size_t& base_pos,
                                        Eigen::Index& cols_out,
                                        std::size_t& stride_out) {

      const std::size_t m = rows.size();
      if (m == 0) return false;
      constexpr int expected_kind = nuisance_array_hint_kind<typename A::value_type>();
      if constexpr (expected_kind != 0) {
            if (tail_row_fold_of_this_thread != nullptr) {
                  const long ev = state_of_this_thread().evaluations;
                  for (const auto& nh : tail_row_fold_of_this_thread->nuisance_hints) {
                        if (nh.kind == expected_kind && nh.evaluation == ev
                            && nh.data_ptr == static_cast<const void*>(rows.data())
                            && nh.rows == static_cast<Eigen::Index>(m)) {
                              if constexpr (expected_kind == 2) {
                                    if (rows[0].size() == nh.cols && rows.back().size() == nh.cols) {
                                          base_pos = nh.position;
                                          cols_out = nh.cols;
                                          stride_out = static_cast<std::size_t>(nh.cols);
                                          return true;
                                    }
                              } else {
                                    std::size_t p0 = 0, p1 = 0;
                                    Eigen::Index c0 = 0, c1 = 0;
                                    const std::size_t end_pos
                                        = nh.position + (m - 1) * static_cast<std::size_t>(nh.cols);
                                    if (nuisance_elem_info(rows[0], p0, c0) && c0 == nh.cols && p0 == nh.position
                                        && nuisance_elem_info(rows.back(), p1, c1) && c1 == nh.cols
                                        && p1 == end_pos) {
                                          base_pos = nh.position;
                                          cols_out = nh.cols;
                                          stride_out = static_cast<std::size_t>(nh.cols);
                                          return true;
                                    }
                              }
                        }
                  }
            }
      }
      std::size_t pos0 = 0;
      Eigen::Index cols = 0;
      if (!nuisance_elem_info(rows[0], pos0, cols) || cols <= 0) return false;
      std::size_t stride = static_cast<std::size_t>(cols);
      if (m > 1) {
            std::size_t pos1 = 0;
            Eigen::Index cols1 = 0;
            if (!nuisance_elem_info(rows[1], pos1, cols1) || cols1 != cols) return false;
            if (pos1 < pos0 + static_cast<std::size_t>(cols)) return false;
            stride = pos1 - pos0;
      }
      for (std::size_t i = 2; i < m; i++) {
            std::size_t pi = 0;
            Eigen::Index ci = 0;
            if (!nuisance_elem_info(rows[i], pi, ci) || ci != cols || pi != pos0 + i * stride) {
                  return false;
            }
      }
      base_pos = pos0;
      cols_out = cols;
      stride_out = stride;
      return true;

}
template <typename Elem>
inline bool parameter_elem_info(const Elem& elem,
                                const stan::math::var*& ptr,
                                Eigen::Index& len) {

      using T = std::decay_t<Elem>;
      if constexpr (std::is_same<T, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
            const auto& st = reinterpret_cast<const row_storage&>(elem);
            if (st.nico_is_a_nuisance_row() || st.nico_waits()) return false;
            if (st.nico_holds_an_operation()) {
                  const long op_idx = static_cast<long>(st.nico_operation()) - 1;
                  const operation& op = state_of_this_thread().pool[op_idx];
                  if (op.forward == &forward_of_a_parameter_column && op.operands[0].stride == 1
                      && op.operands[0].vars != nullptr) {
                        ptr = op.operands[0].vars;
                        len = op.R;
                        return len > 0;
                  }
                  return false;
            }
            len = elem.size();
            if (len <= 0) return false;
            ptr = elem.data();
            return vars_are_deserializer_parameters(ptr, len);
      } else if constexpr (std::is_same<T, var_vector>::value) {
            const auto& st = storage_of(elem);
            if (st.nico_is_a_nuisance() || st.nico_waits()) return false;
            if (st.nico_holds_an_operation()) {
                  const long op_idx = static_cast<long>(st.nico_operation()) - 1;
                  const operation& op = state_of_this_thread().pool[op_idx];
                  if (op.forward == &forward_of_a_parameter_column && op.operands[0].stride == 1
                      && op.operands[0].vars != nullptr) {
                        ptr = op.operands[0].vars;
                        len = op.R;
                        return len > 0;
                  }
                  return false;
            }
            len = elem.size();
            if (len <= 0) return false;
            ptr = elem.data();
            return vars_are_deserializer_parameters(ptr, len);
      } else if constexpr (std::is_same<T, std::vector<stan::math::var>>::value) {
            if (is_a_nuisance_array(elem)) return false;
            if (is_a_held_op_array(elem)) {
                  const long op_idx = static_cast<long>(operation_of_a_held_array(elem)) - 1;
                  const operation& op = state_of_this_thread().pool[op_idx];
                  if (op.forward == &forward_of_a_parameter_column && op.operands[0].stride == 1
                      && op.operands[0].vars != nullptr) {
                        ptr = op.operands[0].vars;
                        len = op.R;
                        return len > 0;
                  }
                  return false;
            }
            len = static_cast<Eigen::Index>(elem.size());
            if (len <= 0) return false;
            ptr = elem.data();
            return vars_are_deserializer_parameters(ptr, len);
      } else {
            return false;
      }

}
template <typename A>
inline bool match_parameter_array_layout(const A& rows,
                                         const stan::math::var*& base_ptr,
                                         Eigen::Index& cols_out,
                                         Eigen::Index& stride_out) {

      const std::size_t m = rows.size();
      if (m == 0) return false;
      const stan::math::var* ptr0 = nullptr;
      Eigen::Index cols = 0;
      if (!parameter_elem_info(rows[0], ptr0, cols) || cols <= 0) return false;
      Eigen::Index stride = cols;
      if (m > 1) {
            const stan::math::var* ptr1 = nullptr;
            Eigen::Index cols1 = 0;
            if (!parameter_elem_info(rows[1], ptr1, cols1) || cols1 != cols) return false;
            const std::ptrdiff_t diff = ptr1 - ptr0;
            if (diff < cols) return false;
            stride = static_cast<Eigen::Index>(diff);
      }
      for (std::size_t i = 2; i < m; i++) {
            const stan::math::var* pi = nullptr;
            Eigen::Index ci = 0;
            if (!parameter_elem_info(rows[i], pi, ci) || ci != cols
                || pi != ptr0 + static_cast<std::ptrdiff_t>(i) * stride) {
                  return false;
            }
      }
      base_ptr = ptr0;
      cols_out = cols;
      stride_out = stride;
      return true;

}
template <typename M, typename A>
inline bool build_matrix_from_nuisance_rows(M& out,
                                            const A& rows) {

      if constexpr (!std::is_same<M, var_matrix>::value) {
            return false;
      } else {
            if (state_of_this_thread().inside != 0 || !evaluation_runs() || rows.empty()
                || !chunking_is_on()) {
                  return false;
            }
            if (const auto* ch = find_column_array_hint(rows)) {
                  const Eigen::Index m = static_cast<Eigen::Index>(rows.size());
                  if (rows_are_cut(m)) {
                        auto& storage = reinterpret_cast<var_matrix_storage&>(out);
                        storage.nico_wait(
                            m,
                            ch->cols);
                        for (Eigen::Index j = 0; j < ch->cols; j++) {
                              const std::uintptr_t op_handle = ch->col_ops[j];
                              operation_is_shared(op_handle);
                              a_vector_holds_the_operation(op_handle);
                              storage.nico_hold_the_column(
                                  j,
                                  op_handle);
                        }
                        return true;
                  }
            }
            std::size_t position = 0;
            Eigen::Index cols = 0;
            std::size_t stride = 0;
            if (match_nuisance_array_layout(rows, position, cols, stride)) {
                  const Eigen::Index m = static_cast<Eigen::Index>(rows.size());
                  auto& storage = reinterpret_cast<var_matrix_storage&>(out);
                  if (rows_are_cut(cols) && cols > m && stride == static_cast<std::size_t>(cols)) {
                        storage.nico_wait_in_rows(m, cols);
                        for (Eigen::Index i = 0; i < m; i++) {
                              const auto number = hold_a_strided_nuisance_column(
                                  position + static_cast<std::size_t>(i) * stride, cols, 1);
                              storage.nico_hold_the_row(i, number);
                        }
                        return true;
                  }
                  storage.nico_wait(m, cols);
                  for (Eigen::Index j = 0; j < cols; j++) {
                        storage.nico_hold_the_column(j, hold_a_strided_nuisance_column(
                            position + static_cast<std::size_t>(j), m, static_cast<Eigen::Index>(stride)));
                  }
                  return true;
            }
            const stan::math::var* base_ptr = nullptr;
            Eigen::Index pcols = 0;
            Eigen::Index pstride = 0;
            if (match_parameter_array_layout(rows, base_ptr, pcols, pstride)) {
                  const Eigen::Index m = static_cast<Eigen::Index>(rows.size());
                  auto& storage = reinterpret_cast<var_matrix_storage&>(out);
                  if (rows_are_cut(pcols) && pcols > m && pstride == pcols) {
                        storage.nico_wait_in_rows(m, pcols);
                        for (Eigen::Index i = 0; i < m; i++) {
                              storage.nico_hold_the_row(
                                  i, hold_a_read_of_the_parameters(base_ptr + i * pstride, pcols, 1));
                        }
                        return true;
                  }
                  if (rows_are_cut(m)) {
                        storage.nico_wait(
                            m,
                            pcols);
                        for (Eigen::Index j = 0; j < pcols; j++) {
                              storage.nico_hold_the_column(
                                  j,
                                  hold_a_read_of_the_parameters(
                                      base_ptr + j,
                                      m,
                                      pstride));
                        }
                        return true;
                  }
            }
            //// -------------------------------------------------------------------------------------
            //// General deferred column packing for unheld tall or square 2D arrays of var
            const Eigen::Index m_rows = static_cast<Eigen::Index>(rows.size());
            if (rows_are_cut(m_rows)) {
                  const Eigen::Index n_cols = static_cast<Eigen::Index>(rows[0].size());
                  if (n_cols >= 1 && m_rows >= n_cols) {
                        bool all_direct = true;
                        for (Eigen::Index row_idx = 0; row_idx < m_rows; row_idx++) {
                              const auto& row_ref = rows[static_cast<std::size_t>(row_idx)];
                              if (static_cast<Eigen::Index>(row_ref.size()) != n_cols) {
                                    all_direct = false;
                                    break;
                              }
                              if constexpr (std::is_same<typename A::value_type,
                                                         std::vector<stan::math::var_value<double>>>::value) {
                                    if (is_a_held_op_array(row_ref) || is_a_nuisance_array(row_ref)) {
                                          all_direct = false;
                                          break;
                                    }
                              } else {
                                    const auto& r_st = reinterpret_cast<
                                        const Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>&>(row_ref);
                                    if (r_st.nico_holds_an_operation() || r_st.nico_is_a_nuisance_row() || r_st.nico_waits()) {
                                          all_direct = false;
                                          break;
                                    }
                              }
                        }
                        if (all_direct) {
                              stan::math::var_value<double>* const col_buf = vars_kept_for_a_read(m_rows * n_cols);
                              for (Eigen::Index col_idx = 0; col_idx < n_cols; col_idx++) {
                                    stan::math::var_value<double>* const col_dst = col_buf + col_idx * m_rows;
                                    for (Eigen::Index row_idx = 0; row_idx < m_rows; row_idx++) {
                                          new (&col_dst[row_idx]) stan::math::var_value<double>(
                                              rows[static_cast<std::size_t>(row_idx)][static_cast<std::size_t>(col_idx)]);
                                    }
                              }
                              auto& out_st = reinterpret_cast<var_matrix_storage&>(out);
                              out_st.nico_wait(
                                  m_rows,
                                  n_cols);
                              for (Eigen::Index col_idx = 0; col_idx < n_cols; col_idx++) {
                                    const std::uintptr_t op_handle = hold_a_read_of_the_parameters(
                                        col_buf + col_idx * m_rows,
                                        m_rows,
                                        1);
                                    out_st.nico_hold_the_column(
                                        col_idx,
                                        op_handle);
                              }
                              return true;
                        }
                  }
            }
            return false;
      }

}
template <typename M, typename A>
inline bool matrix_from_nuisance_rows(M& out,
                                      const A& rows) {

      return build_matrix_from_nuisance_rows(out, rows);

}
template <typename M, typename A>
inline bool matrix_from_nuisance_2d_array(M& out,
                                          const A& rows) {

      if constexpr (!std::is_same<typename A::value_type, std::vector<stan::math::var>>::value) {
            return false;
      } else {
            return build_matrix_from_nuisance_rows(out, rows);
      }

}
//// -------------------------------------------------------------------------------------
//// Validate a small unheld uniform 2D array of vars, vectors, or row_vectors
template <typename A>
inline bool is_small_uniform_unheld_2d_array(
    const A& rows,
    Eigen::Index& out_cols) {

      out_cols = 0;
      const Eigen::Index m = static_cast<Eigen::Index>(rows.size());
      if (m <= 0 || rows_are_cut(static_cast<long>(m))) {
            return false;
      }
      const Eigen::Index cols = static_cast<Eigen::Index>(rows[0].size());
      if (cols < 1) {
            return false;
      }
      for (Eigen::Index r = 0; r < m; r++) {
            const auto& row_ref = rows[static_cast<std::size_t>(r)];
            if (static_cast<Eigen::Index>(row_ref.size()) != cols) {
                  return false;
            }
            if constexpr (std::is_same<
                              std::decay_t<typename std::decay_t<A>::value_type>,
                              std::vector<stan::math::var_value<double>>>::value) {
                  if (is_a_held_op_array(row_ref) || is_a_nuisance_array(row_ref)) {
                        return false;
                  }
            } else if constexpr (std::is_same<
                                     std::decay_t<typename std::decay_t<A>::value_type>,
                                     Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
                  const auto& st = reinterpret_cast<
                      const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(row_ref);
                  if (st.nico_holds_an_operation() || st.nico_is_a_nuisance() || st.nico_waits()) {
                        return false;
                  }
            } else if constexpr (std::is_same<
                                     std::decay_t<typename std::decay_t<A>::value_type>,
                                     Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
                  const auto& st = reinterpret_cast<
                      const Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>&>(row_ref);
                  if (st.nico_holds_an_operation() || st.nico_is_a_nuisance_row() || st.nico_waits()) {
                        return false;
                  }
            } else {
                  return false;
            }
      }
      out_cols = cols;
      return true;

}
//// -------------------------------------------------------------------------------------
//// Gather one column of a small unheld uniform 2D array by a cut multi-index: the number of the operation that
//// holds the gather (0 when it is not held), never a vector of its rows
template <typename A, typename I>
inline std::uintptr_t gather_column_of_small_2d_array(const A& rows,
                                                      const Eigen::Index col_zero,
                                                      const I& idx_one_based) {

      //// (the gather is held only outside a chunk, with chunking on, in an evaluation, over cut rows
      ////  (gather_by_an_index, operations_piece_06.hpp:614-615); any other call would fill a vector of every row
      ////  of the index, so it stops by name)
      if (state_of_this_thread().inside != 0 || !chunking_is_on() || !evaluation_runs()
          || !rows_are_cut(static_cast<long>(idx_one_based.size()))) {
            never_run_unchunked("gather_column_of_small_2d_array (a gather that is not held)",
                                static_cast<long>(idx_one_based.size()));
      }
      const Eigen::Index m = static_cast<Eigen::Index>(rows.size());
      stan::math::var_value<double>* const kept = vars_kept_for_a_read(m);
      for (Eigen::Index r = 0; r < m; r++) {
            if constexpr (std::is_same<
                              std::decay_t<typename std::decay_t<A>::value_type>,
                              std::vector<stan::math::var_value<double>>>::value) {
                  new (&kept[r]) stan::math::var_value<double>(
                      rows[static_cast<std::size_t>(r)][static_cast<std::size_t>(col_zero)]);
            } else {
                  new (&kept[r]) stan::math::var_value<double>(
                      rows[static_cast<std::size_t>(r)].coeff(col_zero));
            }
      }
      Eigen::Matrix<stan::math::var_value<double>, -1, 1> col_src;
      reinterpret_cast<Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(col_src).nico_view(
          kept,
          m);
      //// (the gather is held, by the stop above: only the number of its operation is kept)
      return storage_of(gather_by_an_index(col_src,
                                           idx_one_based)).nico_operation();
      // return gather_by_an_index(
      //     col_src,
      //     idx_one_based);

}
template <typename A, typename Idx1>
inline std::decay_t<A> sub_array_of_held_col_array(
    const A& rows,
    const Idx1& idx1,
    const char* name,
    bool& ok) {

      using OutVec = std::decay_t<A>;
      using Elem = std::decay_t<typename OutVec::value_type>;
      ok = false;
      if (state_of_this_thread().inside != 0 || !evaluation_runs() || rows.empty()
          || !chunking_is_on()) {
            return OutVec{};
      }
      const Eigen::Index m = static_cast<Eigen::Index>(rows.size());
      const std::uintptr_t* src_ops = nullptr;
      Eigen::Index cols = 0;
      bool from_col_hint = false;
      bool from_small_unheld = false;
      std::size_t nuis_base = 0;
      std::size_t nuis_stride = 0;
      if (const auto* ch = find_column_array_hint(rows)) {
            if (ch->cols < 1 || ch->col_ops == nullptr) return OutVec{};
            cols = ch->cols;
            src_ops = ch->col_ops;
            from_col_hint = true;
      } else if (match_nuisance_array_layout(rows, nuis_base, cols, nuis_stride)) {
            if (cols < 1) return OutVec{};
      } else if constexpr (std::is_same<std::decay_t<Idx1>, stan::model::index_multi>::value) {
            if (!is_small_uniform_unheld_2d_array(
                    rows,
                    cols)) {
                  return OutVec{};
            }
            from_small_unheld = true;
      } else {
            return OutVec{};
      }
      const auto idx_size = stan::model::rvalue_index_size(idx1, m);
      stan::math::check_greater_or_equal("array[..., ...] indexing", "size", idx_size, 0);
      if (idx_size == 0) {
            ok = true;
            return OutVec{};
      }
      if (!rows_are_cut(static_cast<long>(idx_size))) return OutVec{};
      std::uintptr_t* const sub_ops = pointers_kept_for_a_read<std::uintptr_t>(static_cast<long>(cols));
      if constexpr (std::is_same<std::decay_t<Idx1>, stan::model::index_multi>::value) {
            if (from_small_unheld) {
                  const long count = static_cast<long>(idx1.ns_.size());
                  const auto validate = [&](
                      const long b,
                      const long n) {

                        for (long j = 0; j < n; j++) {
                              stan::math::check_range(
                                  "array[..., ...] index",
                                  name,
                                  rows.size(),
                                  idx1.ns_[static_cast<std::size_t>(b + j)]);
                        }

                  };
                  for_each_chunk(
                      count,
                      validate);
                  for (Eigen::Index c = 0; c < cols; c++) {
                        //// (the number of the held gather's operation only, no vector of its rows)
                        const std::uintptr_t gop = gather_column_of_small_2d_array(rows,
                                                                                   c,
                                                                                   idx1.ns_);
                        // const Eigen::Matrix<stan::math::var_value<double>, -1, 1> gathered = gather_column_of_small_2d_array(
                        //     rows,
                        //     c,
                        //     idx1.ns_);
                        // const auto& g_st = reinterpret_cast<
                        //     const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(gathered);
                        // if (not g_st.nico_holds_an_operation()) {
                        //       return OutVec{};
                        // }
                        // const std::uintptr_t gop = g_st.nico_operation();
                        if (gop == 0) {
                              return OutVec{};
                        }
                        operation_is_shared(gop);
                        sub_ops[c] = gop;
                  }
            } else {
                  for (Eigen::Index c = 0; c < cols; c++) {
                        const std::uintptr_t whole_op = from_col_hint
                            ? src_ops[c]
                            : hold_a_strided_nuisance_column(
                                  nuis_base + static_cast<std::size_t>(c), m, static_cast<Eigen::Index>(nuis_stride));
                        //// (a held array is three tagged pointers, no element (operations_piece_01.hpp:99-123); the gather
                        ////  of a held array is held (array_by_an_index ends in held_array_of): only its operation is kept,
                        ////  0 for an empty gather)
                        const held_array whole(whole_op,
                                               m);
                        const std::uintptr_t gop = operation_of_a_held_array(array_by_an_index(whole,
                                                                                               idx1.ns_,
                                                                                               name));
                        // const std::vector<stan::math::var> whole = held_array(whole_op, m);
                        // const std::vector<stan::math::var> gathered = array_by_an_index(whole, idx1.ns_, name);
                        // if (not is_a_held_array(gathered)) return OutVec{};
                        // const std::uintptr_t gop = operation_of_a_held_array(gathered);
                        if (gop == 0) return OutVec{};
                        operation_is_shared(gop);
                        sub_ops[c] = gop;
                  }
            }
      } else {
            const int first = stan::model::rvalue_at(0, idx1);
            const int last = stan::model::rvalue_at(idx_size - 1, idx1);
            stan::math::check_range("array[..., ...] index", name, m, first);
            stan::math::check_range("array[..., ...] index", name, m, last);
            for (Eigen::Index c = 0; c < cols; c++) {
                  std::uintptr_t sop = 0;
                  if (from_col_hint) {
                        if (first == 1 && static_cast<Eigen::Index>(idx_size) == m) {
                              sop = src_ops[c];
                        } else {
                              //// (a held array handle, no element; only the slice's operation number is kept,
                              ////  0 for an empty slice, refused below)
                              const held_array whole(src_ops[c],
                                                     m);
                              sop = operation_of_a_held_array(range_of_a_held_array(whole,
                                                                                    first - 1,
                                                                                    idx_size));
                              // const std::vector<stan::math::var> whole = held_array(src_ops[c], m);
                              // const std::vector<stan::math::var> sliced
                              //     = range_of_a_held_array(whole, first - 1, idx_size);
                              // if (not is_a_held_array(sliced)) return OutVec{};
                              // sop = operation_of_a_held_array(sliced);
                        }
                  } else {
                        const std::size_t slice_pos
                            = nuis_base + static_cast<std::size_t>(first - 1) * nuis_stride
                              + static_cast<std::size_t>(c);
                        sop = hold_a_strided_nuisance_column(
                            slice_pos, static_cast<Eigen::Index>(idx_size), static_cast<Eigen::Index>(nuis_stride));
                  }
                  if (sop == 0) return OutVec{};
                  operation_is_shared(sop);
                  sub_ops[c] = sop;
            }
      }
      //// (cut RZ1: the model's own array of idx_size held arrays is a container made during sampling, whatever its
      ////  size: stopped by name whenever this route runs, until the outer array is held itself, as piece_10's
      ////  rep_array of a vector. Before, the array made here, kept)
      ::nico::auto_chunking::never_run_unchunked("a sub-array of a held 2-D array (an outer array of held arrays)",
                                                 static_cast<long>(idx_size));
      // OutVec out(static_cast<std::size_t>(idx_size));
      // if constexpr (std::is_same<Elem, std::vector<stan::math::var_value<double>>>::value) {
      //       hold_column_array_fast(out, static_cast<Eigen::Index>(idx_size), cols, sub_ops);
      // } else {
      //       hold_column_array_fast(out.data(), static_cast<Eigen::Index>(idx_size), cols, sub_ops);
      // }
      // ok = true;
      // return out;
      return OutVec{};

}
//// -------------------------------------------------------------------------------------
//// Deferred row and column subsetting on a held 2D array of vars, vectors, or row_vectors
template <typename A, typename Idx1, typename Idx2>
inline std::decay_t<A> sub_array_of_held_col_array_cols(
    const A& rows,
    const Idx1& idx1,
    const Idx2& idx2,
    const char* name,
    bool& ok) {

      ok = false;
      if (state_of_this_thread().inside != 0
          || !evaluation_runs()
          || rows.empty()
          || !chunking_is_on()) {
            return std::decay_t<A>{};
      }
      const Eigen::Index m = static_cast<Eigen::Index>(rows.size());
      const std::uintptr_t* src_ops = nullptr;
      Eigen::Index src_cols = 0;
      bool from_col_hint = false;
      bool from_small_unheld = false;
      std::size_t nuis_base = 0;
      std::size_t nuis_stride = 0;
      if (const tail_row_fold_state::column_array_hint* const ch = find_column_array_hint(rows)) {
            if (ch->cols < 1 || ch->col_ops == nullptr) {
                  return std::decay_t<A>{};
            }
            src_cols = ch->cols;
            src_ops = ch->col_ops;
            from_col_hint = true;
      } else if (match_nuisance_array_layout(
                     rows,
                     nuis_base,
                     src_cols,
                     nuis_stride)) {
            if (src_cols < 1) {
                  return std::decay_t<A>{};
            }
      } else if constexpr (std::is_same<std::decay_t<Idx1>, stan::model::index_multi>::value) {
            if (!is_small_uniform_unheld_2d_array(
                    rows,
                    src_cols)) {
                  return std::decay_t<A>{};
            }
            from_small_unheld = true;
      } else {
            return std::decay_t<A>{};
      }
      const auto row_idx_size = stan::model::rvalue_index_size(
          idx1,
          m);
      stan::math::check_greater_or_equal(
          "array[..., ...] indexing",
          "size",
          row_idx_size,
          0);
      if (row_idx_size == 0) {
            ok = true;
            return std::decay_t<A>{};
      }
      const auto col_idx_size = stan::model::rvalue_index_size(
          idx2,
          src_cols);
      stan::math::check_greater_or_equal(
          "array[..., ...] indexing",
          "size",
          col_idx_size,
          0);
      if (col_idx_size <= 0) {
            return std::decay_t<A>{};
      }
      if (!rows_are_cut(static_cast<long>(row_idx_size))) {
            return std::decay_t<A>{};
      }
      //// (the selected columns, indices of the data: the chain's vector of this place, made once and the same at
      ////  every call; it grows only before the seal, a larger size after it is an error naming it; no array on the
      ////  stack)
      static_assert(sizeof(Eigen::Index) == sizeof(double), "an index fits in one number");
      Eigen::Index* const selected_cols = reinterpret_cast<Eigen::Index*>(
          ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2611240003L>>(
              std::max(1L, static_cast<long>(col_idx_size))).data());
      for (Eigen::Index cj = 0; cj < static_cast<Eigen::Index>(col_idx_size); cj++) {
            const int col_one_based = stan::model::rvalue_at(
                static_cast<int>(cj),
                idx2);
            stan::math::check_range(
                "array[..., ...] column index",
                name,
                src_cols,
                col_one_based);
            selected_cols[cj] = static_cast<Eigen::Index>(col_one_based - 1);
      }
      std::uintptr_t* const sub_ops = pointers_kept_for_a_read<std::uintptr_t>(static_cast<long>(col_idx_size));
      if constexpr (std::is_same<std::decay_t<Idx1>, stan::model::index_multi>::value) {
            if (from_small_unheld) {
                  const long count = static_cast<long>(idx1.ns_.size());
                  const auto validate = [&](
                      const long b,
                      const long n) {

                        for (long j = 0; j < n; j++) {
                              stan::math::check_range(
                                  "array[..., ...] index",
                                  name,
                                  rows.size(),
                                  idx1.ns_[static_cast<std::size_t>(b + j)]);
                        }

                  };
                  for_each_chunk(
                      count,
                      validate);
                  for (Eigen::Index cj = 0; cj < static_cast<Eigen::Index>(col_idx_size); cj++) {
                        const Eigen::Index src_c = selected_cols[cj];
                        //// (the number of the held gather's operation only, no vector of its rows)
                        const std::uintptr_t gop = gather_column_of_small_2d_array(rows,
                                                                                   src_c,
                                                                                   idx1.ns_);
                        // const Eigen::Matrix<stan::math::var_value<double>, -1, 1> gathered = gather_column_of_small_2d_array(
                        //     rows,
                        //     src_c,
                        //     idx1.ns_);
                        // const auto& g_st = reinterpret_cast<
                        //     const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(gathered);
                        // if (not g_st.nico_holds_an_operation()) {
                        //       return std::decay_t<A>{};
                        // }
                        // const std::uintptr_t gop = g_st.nico_operation();
                        if (gop == 0) {
                              return std::decay_t<A>{};
                        }
                        operation_is_shared(gop);
                        sub_ops[cj] = gop;
                  }
            } else {
                  for (Eigen::Index cj = 0; cj < static_cast<Eigen::Index>(col_idx_size); cj++) {
                        const Eigen::Index src_c = selected_cols[cj];
                        const std::uintptr_t whole_op = from_col_hint
                            ? src_ops[src_c]
                            : hold_a_strided_nuisance_column(
                                  nuis_base + static_cast<std::size_t>(src_c),
                                  m,
                                  static_cast<Eigen::Index>(nuis_stride));
                        //// (a held array is three tagged pointers, no element (operations_piece_01.hpp:99-123); the gather
                        ////  of a held array is held (array_by_an_index ends in held_array_of): only its operation is kept,
                        ////  0 for an empty gather)
                        const held_array whole(whole_op,
                                               m);
                        const std::uintptr_t gop = operation_of_a_held_array(array_by_an_index(whole,
                                                                                               idx1.ns_,
                                                                                               name));
                        // const std::vector<stan::math::var_value<double>> whole = held_array(
                        //     whole_op,
                        //     m);
                        // const std::vector<stan::math::var_value<double>> gathered = array_by_an_index(
                        //     whole,
                        //     idx1.ns_,
                        //     name);
                        // if (not is_a_held_array(gathered)) {
                        //       return std::decay_t<A>{};
                        // }
                        // const std::uintptr_t gop = operation_of_a_held_array(gathered);
                        if (gop == 0) {
                              return std::decay_t<A>{};
                        }
                        operation_is_shared(gop);
                        sub_ops[cj] = gop;
                  }
            }
      } else {
            const int first = stan::model::rvalue_at(
                0,
                idx1);
            const int last = stan::model::rvalue_at(
                static_cast<int>(row_idx_size - 1),
                idx1);
            stan::math::check_range(
                "array[..., ...] index",
                name,
                m,
                first);
            stan::math::check_range(
                "array[..., ...] index",
                name,
                m,
                last);
            for (Eigen::Index cj = 0; cj < static_cast<Eigen::Index>(col_idx_size); cj++) {
                  const Eigen::Index src_c = selected_cols[cj];
                  std::uintptr_t sop = 0;
                  if (from_col_hint) {
                        if (first == 1 && static_cast<Eigen::Index>(row_idx_size) == m) {
                              sop = src_ops[src_c];
                        } else {
                              //// (a held array handle, no element; only the slice's operation number is kept,
                              ////  0 for an empty slice, refused below)
                              const held_array whole(src_ops[src_c],
                                                     m);
                              sop = operation_of_a_held_array(range_of_a_held_array(whole,
                                                                                    first - 1,
                                                                                    row_idx_size));
                              // const std::vector<stan::math::var_value<double>> whole = held_array(
                              //     src_ops[src_c],
                              //     m);
                              // const std::vector<stan::math::var_value<double>> sliced = range_of_a_held_array(
                              //     whole,
                              //     first - 1,
                              //     row_idx_size);
                              // if (not is_a_held_array(sliced)) {
                              //       return std::decay_t<A>{};
                              // }
                              // sop = operation_of_a_held_array(sliced);
                        }
                  } else {
                        const std::size_t slice_pos
                            = nuis_base + static_cast<std::size_t>(first - 1) * nuis_stride
                              + static_cast<std::size_t>(src_c);
                        sop = hold_a_strided_nuisance_column(
                            slice_pos,
                            static_cast<Eigen::Index>(row_idx_size),
                            static_cast<Eigen::Index>(nuis_stride));
                  }
                  if (sop == 0) {
                        return std::decay_t<A>{};
                  }
                  operation_is_shared(sop);
                  sub_ops[cj] = sop;
            }
      }
      //// (cut RZ1: as sub_array_of_held_col_array above, the outer array of row_idx_size held arrays is a container made
      ////  during sampling: stopped by name. Before, the array made here, kept)
      ::nico::auto_chunking::never_run_unchunked("a sub-array of the columns of a held 2-D array (an outer array of held arrays)",
                                                 static_cast<long>(row_idx_size));
      // std::decay_t<A> out(static_cast<std::size_t>(row_idx_size));
      // if constexpr (std::is_same<std::decay_t<typename std::decay_t<A>::value_type>,
      //                            std::vector<stan::math::var_value<double>>>::value) {
      //       hold_column_array_fast(
      //           out,
      //           static_cast<Eigen::Index>(row_idx_size),
      //           static_cast<Eigen::Index>(col_idx_size),
      //           sub_ops);
      // } else {
      //       hold_column_array_fast(
      //           out.data(),
      //           static_cast<Eigen::Index>(row_idx_size),
      //           static_cast<Eigen::Index>(col_idx_size),
      //           sub_ops);
      // }
      // ok = true;
      // return out;
      return std::decay_t<A>{};

}
template <typename A, typename Idx1>
inline std::vector<stan::math::var> column_slice_of_nuisance_array(
    const A& rows,
    const Idx1& idx1,
    const Eigen::Index col_1based,
    const char* name,
    bool& ok) {

      ok = false;
      if (state_of_this_thread().inside != 0 || !evaluation_runs() || rows.empty()
          || !chunking_is_on()) {
            return {};
      }
      if (const auto* ch = find_column_array_hint(rows)) {
            stan::math::check_range("array[..., uni] column index", name, ch->cols, col_1based);
            const Eigen::Index col0 = col_1based - 1;
            const Eigen::Index m = static_cast<Eigen::Index>(rows.size());
            const std::uintptr_t col_op = ch->col_ops[col0];
            if constexpr (std::is_same<std::decay_t<Idx1>, stan::model::index_multi>::value) {
                  if (!rows_are_cut(static_cast<long>(idx1.ns_.size()))) return {};
                  //// (a held array handle, no element (operations_piece_01.hpp:99-123))
                  const held_array whole(col_op,
                                         m);
                  // const std::vector<stan::math::var> whole = held_array(col_op, m);
                  ok = true;
                  return array_by_an_index(whole, idx1.ns_, name);
            } else {
                  const auto idx_size = stan::model::rvalue_index_size(idx1, m);
                  stan::math::check_greater_or_equal("array[..., ...] indexing", "size", idx_size, 0);
                  if (idx_size == 0) {
                        ok = true;
                        return {};
                  }
                  const int first = stan::model::rvalue_at(0, idx1);
                  const int last = stan::model::rvalue_at(idx_size - 1, idx1);
                  stan::math::check_range("array[..., ...] index", name, m, first);
                  stan::math::check_range("array[..., ...] index", name, m, last);
                  ok = true;
                  //// (a held array handle, no element (operations_piece_01.hpp:99-123))
                  const held_array whole(col_op,
                                         m);
                  // const std::vector<stan::math::var> whole = held_array(col_op, m);
                  if (first == 1 && idx_size == m) return whole;
                  return range_of_a_held_array(whole, first - 1, idx_size);
            }
      }
      std::size_t base_pos = 0;
      Eigen::Index cols = 0;
      std::size_t stride = 0;
      if (match_nuisance_array_layout(rows, base_pos, cols, stride)) {
            stan::math::check_range("array[..., uni] column index", name, cols, col_1based);
            const Eigen::Index col0 = col_1based - 1;
            const Eigen::Index m = static_cast<Eigen::Index>(rows.size());
            if constexpr (std::is_same<std::decay_t<Idx1>, stan::model::index_multi>::value) {
                  if (!rows_are_cut(static_cast<long>(idx1.ns_.size()))) return {};
                  const auto whole_op = hold_a_strided_nuisance_column(
                      base_pos + static_cast<std::size_t>(col0), m, static_cast<Eigen::Index>(stride));
                  //// (a held array handle, no element (operations_piece_01.hpp:99-123))
                  const held_array whole(whole_op,
                                         m);
                  // const std::vector<stan::math::var> whole = held_array(whole_op, m);
                  ok = true;
                  return array_by_an_index(whole, idx1.ns_, name);
            } else {
                  const auto idx_size = stan::model::rvalue_index_size(idx1, m);
                  stan::math::check_greater_or_equal("array[..., ...] indexing", "size", idx_size, 0);
                  if (idx_size == 0) {
                        ok = true;
                        return {};
                  }
                  const int first = stan::model::rvalue_at(0, idx1);
                  const int last = stan::model::rvalue_at(idx_size - 1, idx1);
                  stan::math::check_range("array[..., ...] index", name, m, first);
                  stan::math::check_range("array[..., ...] index", name, m, last);
                  const std::size_t slice_pos
                      = base_pos + static_cast<std::size_t>(first - 1) * stride
                        + static_cast<std::size_t>(col0);
                  ok = true;
                  if (!rows_are_cut(static_cast<long>(idx_size)) && buffers_go_on_the_arena() && !inside_a_chunk()) {
                        constexpr long header_numbers
                            = static_cast<long>(buffer_of_vars<stan::math::var_value<double>>::header / sizeof(double));
                        double* const block = numbers_kept_for_a_read(header_numbers + static_cast<long>(idx_size));
                        std::uint64_t* const hdr = reinterpret_cast<std::uint64_t*>(block);
                        hdr[0] = 3;
                        hdr[1] = static_cast<std::uint64_t>(header_numbers + static_cast<long>(idx_size)) * sizeof(double);
                        hdr[2] = 0;
                        hdr[3] = 0;
                        stan::math::var_value<double>* const elements
                            = reinterpret_cast<stan::math::var_value<double>*>(block + header_numbers);
                        for (Eigen::Index i = 0; i < idx_size; i++) {
                              new (&elements[i]) stan::math::var_value<double>(nuisance_value(slice_pos + static_cast<std::size_t>(i) * stride));
                        }
                        range_of_an_array<stan::math::var_value<double>> chosen(elements, static_cast<std::size_t>(idx_size));
                        return static_cast<std::vector<stan::math::var_value<double>>>(std::move(chosen));
                  }
                  //// (every slice, cut or small, is the held strided read: no array is made for a small one)
                  const std::uintptr_t op_num = hold_a_strided_nuisance_column(slice_pos, idx_size, static_cast<Eigen::Index>(stride));
                  return held_array(op_num, idx_size);
                  //// std::vector<stan::math::var> out(static_cast<std::size_t>(idx_size));
                  //// for (Eigen::Index i = 0; i < idx_size; i++) {
                  ////       out[static_cast<std::size_t>(i)]
                  ////           = nuisance_value(slice_pos + static_cast<std::size_t>(i) * stride);
                  //// }
                  //// return out;
            }
      }
      const stan::math::var* base_ptr = nullptr;
      Eigen::Index pcols = 0;
      Eigen::Index pstride = 0;
      if (!match_parameter_array_layout(rows, base_ptr, pcols, pstride)) {
            if constexpr (std::is_same<std::decay_t<Idx1>, stan::model::index_multi>::value) {
                  Eigen::Index small_cols = 0;
                  const long count = static_cast<long>(idx1.ns_.size());
                  if (rows_are_cut(count)
                      && is_small_uniform_unheld_2d_array(
                          rows,
                          small_cols)) {
                        stan::math::check_range(
                            "array[..., uni] column index",
                            name,
                            small_cols,
                            col_1based);
                        const auto validate = [&](
                            const long b,
                            const long n) {

                              for (long j = 0; j < n; j++) {
                                    stan::math::check_range(
                                        "array[..., ...] index",
                                        name,
                                        rows.size(),
                                        idx1.ns_[static_cast<std::size_t>(b + j)]);
                              }

                        };
                        for_each_chunk(
                            count,
                            validate);
                        //// (the number of the held gather's operation only; the array returned holds it, count rows,
                        ////  as held_array_of does for a held column: operations_piece_01.hpp:186-187)
                        const std::uintptr_t gop = gather_column_of_small_2d_array(rows,
                                                                                   col_1based - 1,
                                                                                   idx1.ns_);
                        if (gop != 0) {
                              operation_is_shared(gop);
                              ok = true;
                              return held_array(gop,
                                                count);
                        }
                        // const Eigen::Matrix<stan::math::var_value<double>, -1, 1> gathered = gather_column_of_small_2d_array(
                        //     rows,
                        //     col_1based - 1,
                        //     idx1.ns_);
                        // const auto& g_st = reinterpret_cast<
                        //     const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(gathered);
                        // if (g_st.nico_holds_an_operation()) {
                        //       ok = true;
                        //       return held_array_of(gathered);
                        // }
                  }
            }
            return {};
      }
      stan::math::check_range("array[..., uni] column index", name, pcols, col_1based);
      const Eigen::Index col0 = col_1based - 1;
      const Eigen::Index m = static_cast<Eigen::Index>(rows.size());
      if constexpr (std::is_same<std::decay_t<Idx1>, stan::model::index_multi>::value) {
            if (!rows_are_cut(static_cast<long>(idx1.ns_.size()))) return {};
            const auto whole_op = hold_a_read_of_the_parameters(base_ptr + col0, m, pstride);
            //// (a held array handle, no element (operations_piece_01.hpp:99-123))
            const held_array whole(whole_op,
                                   m);
            // const std::vector<stan::math::var> whole = held_array(whole_op, m);
            ok = true;
            return array_by_an_index(whole, idx1.ns_, name);
      } else {
            const auto idx_size = stan::model::rvalue_index_size(idx1, m);
            stan::math::check_greater_or_equal("array[..., ...] indexing", "size", idx_size, 0);
            if (idx_size == 0) {
                  ok = true;
                  return {};
            }
            const int first = stan::model::rvalue_at(0, idx1);
            const int last = stan::model::rvalue_at(idx_size - 1, idx1);
            stan::math::check_range("array[..., ...] index", name, m, first);
            stan::math::check_range("array[..., ...] index", name, m, last);
            const stan::math::var* const slice_ptr
                = base_ptr + static_cast<std::ptrdiff_t>(first - 1) * pstride + col0;
            ok = true;
            if (!rows_are_cut(static_cast<long>(idx_size)) && buffers_go_on_the_arena() && !inside_a_chunk()) {
                  constexpr long header_numbers
                      = static_cast<long>(buffer_of_vars<stan::math::var_value<double>>::header / sizeof(double));
                  double* const block = numbers_kept_for_a_read(header_numbers + static_cast<long>(idx_size));
                  std::uint64_t* const hdr = reinterpret_cast<std::uint64_t*>(block);
                  hdr[0] = 3;
                  hdr[1] = static_cast<std::uint64_t>(header_numbers + static_cast<long>(idx_size)) * sizeof(double);
                  hdr[2] = 0;
                  hdr[3] = 0;
                  stan::math::var_value<double>* const elements
                      = reinterpret_cast<stan::math::var_value<double>*>(block + header_numbers);
                  for (Eigen::Index i = 0; i < idx_size; i++) {
                        new (&elements[i]) stan::math::var_value<double>(slice_ptr[i * pstride]);
                  }
                  range_of_an_array<stan::math::var_value<double>> chosen(elements, static_cast<std::size_t>(idx_size));
                  return static_cast<std::vector<stan::math::var_value<double>>>(std::move(chosen));
            }
            //// (every slice, cut or small, is the held read of the parameters: no array is made for a small one)
            const std::uintptr_t op_num = hold_a_read_of_the_parameters(slice_ptr, idx_size, pstride);
            return held_array(op_num, idx_size);
            //// std::vector<stan::math::var> out(static_cast<std::size_t>(idx_size));
            //// for (Eigen::Index i = 0; i < idx_size; i++) {
            ////       out[static_cast<std::size_t>(i)] = slice_ptr[i * pstride];
            //// }
            //// return out;
      }

}
//// where the last arrays read from the nuisance block keep their vars, in this evaluation
using an_array_read_of_the_nuisance_block = off_tls_nuisance_array_read;
inline bool can_read_nuisance_row_array_fast() {

      auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
      return block != nullptr && block->values != nullptr
             && state_of_this_thread().inside == 0 && chunking_is_on() && evaluation_runs();

}
inline void hold_nuisance_row_array_fast(
    Eigen::Matrix<stan::math::var_value<double>, 1, -1>* rows_ptr,
    const std::size_t position,
    const Eigen::Index rows,
    const Eigen::Index cols) {

      using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
      const std::size_t ucols = static_cast<std::size_t>(cols);
      if (rows_are_cut(rows) && cols > 0) {
            //// (min(49, chunk_size) rows or more: each column a strided read of the block and the rows held as
            ////  rows of those columns, as a column written across the rows of a 2D array is held)
            std::uintptr_t* const col_ops = pointers_kept_for_a_read<std::uintptr_t>(static_cast<long>(cols));
            for (Eigen::Index c = 0; c < cols; c++) {
                  col_ops[c] = hold_a_strided_nuisance_column(
                      position + static_cast<std::size_t>(c),
                      rows,
                      cols);
            }
            hold_column_array_fast(
                rows_ptr,
                rows,
                cols,
                col_ops);
            return;
      }
      for (Eigen::Index i = 0; i < rows; i++) {
            const std::size_t pos = position + static_cast<std::size_t>(i) * ucols;
            reinterpret_cast<row_storage&>(rows_ptr[i]).nico_hold_nuisance_row(pos, cols);
      }
      register_nuisance_array_hint(1, rows_ptr, rows_ptr + rows, position, rows, cols);

}
inline void hold_nuisance_vec_array_fast(
    Eigen::Matrix<stan::math::var_value<double>, -1, 1>* vecs_ptr,
    const std::size_t position,
    const Eigen::Index rows,
    const Eigen::Index cols) {

      const std::size_t ucols = static_cast<std::size_t>(cols);
      if (rows_are_cut(cols)) {
            for (Eigen::Index i = 0; i < rows; i++) {
                  const std::size_t pos = position + static_cast<std::size_t>(i) * ucols;
                  storage_of(vecs_ptr[i]).nico_hold(
                      hold_a_read_of_the_nuisance_block(pos, cols), cols);
            }
            return;
      }
      if (rows_are_cut(rows) && cols > 0) {
            //// (min(49, chunk_size) rows or more: each column a strided read of the block and the vectors held as
            ////  rows of those columns, as a column written across the rows of a 2D array is held)
            std::uintptr_t* const col_ops = pointers_kept_for_a_read<std::uintptr_t>(static_cast<long>(cols));
            for (Eigen::Index c = 0; c < cols; c++) {
                  col_ops[c] = hold_a_strided_nuisance_column(
                      position + static_cast<std::size_t>(c),
                      rows,
                      cols);
            }
            hold_column_array_fast(
                vecs_ptr,
                rows,
                cols,
                col_ops);
            return;
      }
      for (Eigen::Index i = 0; i < rows; i++) {
            const std::size_t pos = position + static_cast<std::size_t>(i) * ucols;
            storage_of(vecs_ptr[i]).nico_hold_nuisance(pos, cols);
      }
      register_nuisance_array_hint(2, vecs_ptr, vecs_ptr + rows, position, rows, cols);

}
inline void hold_nuisance_2d_array_fast(
    std::vector<std::vector<stan::math::var_value<double>>>& out,
    const std::size_t position,
    const Eigen::Index rows,
    const Eigen::Index cols) {

      const std::size_t ucols = static_cast<std::size_t>(cols);
      std::vector<stan::math::var>* const data = out.data();
      if (rows_are_cut(rows) && cols > 0) {
            //// (min(49, chunk_size) rows or more: each column a strided read of the block and the arrays held as
            ////  rows of those columns, as a column written across the rows of a 2D array is held)
            std::uintptr_t* const col_ops = pointers_kept_for_a_read<std::uintptr_t>(static_cast<long>(cols));
            for (Eigen::Index c = 0; c < cols; c++) {
                  col_ops[c] = hold_a_strided_nuisance_column(
                      position + static_cast<std::size_t>(c),
                      rows,
                      cols);
            }
            hold_column_array_fast(
                out,
                rows,
                cols,
                col_ops);
            return;
      }
      for (Eigen::Index i = 0; i < rows; i++) {
            const std::size_t pos = position + static_cast<std::size_t>(i) * ucols;
            //// (a held array handle, no element (operations_piece_01.hpp:113-122))
            held_array row(pos,
                           cols,
                           true);
            // std::vector<stan::math::var> row = held_array(pos, cols, true);
            data[i].swap(row);
      }
      register_nuisance_array_hint(3, data, data + rows, position, rows, cols);

}
inline void keep_an_array_read_of_the_nuisance_block(const void* vars,
                                                     const std::size_t position,
                                                     const Eigen::Index m) {

      auto& aux = off_tls_aux();
      auto& read = aux.array_reads_nuisance[aux.next_array_read_nuisance];
      aux.next_array_read_nuisance = (aux.next_array_read_nuisance + 1) % 8;
      read.vars = vars;
      read.position = position;
      read.m = m;
      read.evaluation = state_of_this_thread().evaluations;

}
//// an array read from the nuisance block, reshaped column-major: the matrix reads the block where it is
template <typename M, typename X>
inline bool matrix_from_an_array_read_of_the_nuisance_block(
    M& out,
    const X& x,
    const Eigen::Index rows,
    const Eigen::Index cols) {

      if constexpr (!std::is_same<M, var_matrix>::value || !std::is_same<typename X::value_type, stan::math::var>::value) {
            return false;
      } else {
            if constexpr (std::is_same<std::decay_t<X>, std::vector<stan::math::var_value<double>>>::value) {
                  if (is_a_held_op_array(x)) {
                        return false;
                  }
                  if (is_a_nuisance_array(x)) {
                        const std::size_t npos = nuisance_position_of_array(x);
                        if (!is_col_array_row_pos(npos)
                            && state_of_this_thread().inside == 0
                            && evaluation_runs()
                            && chunking_is_on()
                            && rows > 0
                            && cols > 0
                            && static_cast<Eigen::Index>(x.size()) == rows * cols
                            && (rows_are_cut(rows) || rows_are_cut(cols))) {
                              read_of_the_nuisance_block(
                                  out,
                                  npos,
                                  rows,
                                  cols);
                              return true;
                        }
                        return false;
                  }
            }
            const auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
            const Eigen::Index m = static_cast<Eigen::Index>(x.size());
            if (block == nullptr || state_of_this_thread().inside != 0 || !evaluation_runs()
            || !chunking_is_on() || m == 0
                || m != rows * cols || !(rows_are_cut(rows) || rows_are_cut(cols))) return false;
            const auto& nodes = block->nodes_by_value_on_the_main_tape;
            for (const auto& read : off_tls_aux().array_reads_nuisance) {
                  if (read.vars != static_cast<const void*>(x.data()) || read.m != m
                      || read.evaluation != state_of_this_thread().evaluations) continue;
                  if (read.position + static_cast<std::size_t>(m) > nodes.size()
                      || x.front().vi_ != nodes[read.position]
                      || x.back().vi_ != nodes[read.position + m - 1]) {
                        return false;
                  }
                  read_of_the_nuisance_block(out, read.position, rows, cols);
                  return true;
            }
            return false;
      }

}
//// Column vectors hold cut reads; row vectors hold their nuisance offsets.

inline void fill_nuisance_vars_bulk(stan::math::var* dst,
                                     const std::size_t position,
                                     const Eigen::Index count) {

      if (count <= 0) return;
      auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
      if (block == nullptr || block->values == nullptr) {
            throw std::logic_error("a read of the nuisance block with no block");
      }
      auto& nodes = block->nodes_by_value_on_the_main_tape;
      //// (cut NT1: sized at the first read of single values, before the seal only, as in nuisance_value)
      if (static_cast<int>(nodes.size()) < block->size) {
            if (the_workspace_is_sealed()) {
                  throw std::logic_error("auto-chunking: values of the nuisance block made whole on the main tape after the "
                                         "seal, its node table never sized by the sizing gradients "
                                         "(nodes_by_value_on_the_main_tape); it is never grown in a gradient");
            }
            nodes.assign_once(static_cast<std::size_t>(block->size), nullptr);
      }
      const int start = static_cast<int>(position);
      const int end = start + static_cast<int>(count);
      if (start < block->first_value_read_on_the_main_tape) block->first_value_read_on_the_main_tape = start;
      if (end > block->end_of_the_values_read_on_the_main_tape) {
            block->end_of_the_values_read_on_the_main_tape = end;
      }
      auto& stack = *stan::math::ChainableStack::instance_;
      auto& nochain = stack.var_nochain_stack_;
      //// (Stan's tape of the nodes with no chain, kept by the chain across gradients (recover_memory clears it and keeps
      ////  its capacity): never sized here. Before the seal the vari's own push grows it, doubling, so it reaches its size
      ////  in the set-up gradient; after the seal a push that would grow it stops by name, tested at the push itself, so
      ////  a value whose node this gradient made already, which pushes nothing, never stops it)
      const bool the_tape_is_sealed = the_workspace_is_sealed();
      stan::math::vari** const np = block->size > 0 ? &nodes[0] + start : nullptr;
      const double* const vp = block->values + start;
      //// (nodes made here while a loop chunk is open lie in its arena: their values recorded for the chunk's flush, as
      ////  nuisance_value records them)
      if (__builtin_expect((c09_chunk_active_of_this_chain() & 1) != 0, 0)) {
            nuisance_values_made_in_the_open_loop_chunk& made
                = ::nico::made_once_per_chain::object_made_once<nuisance_values_made_in_the_open_loop_chunk,
                                                                the_nuisance_values_made_in_the_open_loop_chunk>();
            if (start < made.lo) made.lo = start;
            if (end > made.hi) made.hi = end;
      }
      for (Eigen::Index i = 0; i < count; i++) {
            stan::math::vari* v = np[i];
            if (v == nullptr) {
                  if (the_tape_is_sealed && nochain.size() == nochain.capacity()) {
                        throw std::logic_error("auto-chunking: Stan's tape of the nodes with no chain (var_nochain_stack_) "
                                               "would grow after the seal at a read of the nuisance block "
                                               "(fill_nuisance_vars_bulk); it is sized only before the seal");
                  }
                  v = new stan::math::vari(vp[i], false);
                  np[i] = v;
            }
            new (&dst[i]) stan::math::var(v);
      }

}
template <typename V>
inline void read_of_the_nuisance_block(V& x,
                                       const std::size_t position,
                                       const Eigen::Index m) {

      auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
      if (block == nullptr || block->values == nullptr) {
            throw std::logic_error("a read of the nuisance block with no block");
      }
      if constexpr (is_a_column_of_var<V>::value) {
            if (rows_are_cut(m) && state_of_this_thread().inside == 0 && evaluation_runs()) {
                  storage_of(x).nico_hold(hold_a_read_of_the_nuisance_block(position, m), m);
                  return;
            }
      } else if constexpr (std::is_same<V, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            if (state_of_this_thread().inside == 0 && chunking_is_on() && evaluation_runs()) {
                  using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
                  reinterpret_cast<row_storage&>(x).nico_hold_nuisance_row(position, m);
                  return;
            }
      }
      //// (every size, in an evaluation or not: a column of vars reads them where they are kept in the storage made
      ////  once (the arena only before the chain's workspace is allocated); a row vector that is not held stops by
      ////  name, never made whole)
      // if (evaluation_runs() && bigger_than_min_of_50_and_chunk_size(static_cast<long>(m))) {
      if constexpr (is_a_column_of_var<V>::value) {
            stan::math::var* const kept = vars_kept_for_a_read(static_cast<long>(m));
            fill_nuisance_vars_bulk(kept,
                                    position,
                                    m);
            storage_of(x).nico_view(kept,
                                    m);
            return;
      } else {
            never_run_unchunked("read_of_the_nuisance_block (a vector of nuisance values made whole)",
                                static_cast<long>(m));
      }
      // }
      // x.resize(m);
      // fill_nuisance_vars_bulk(x.data(), position, m);

}
//// each matrix column reads its contiguous part of the nuisance block
template <typename V>
inline void read_of_the_nuisance_block(V& x,
                                       const std::size_t position,
                                       const Eigen::Index rows,
                                       const Eigen::Index cols) {

      auto* block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
      if (block == nullptr || block->values == nullptr) {
            throw std::logic_error("a read of the nuisance block with no block");
      }
      static_assert(std::is_same<V, var_matrix>::value, "a column-major matrix of stan::math::var");
      if (rows_are_cut(cols) && cols > rows && state_of_this_thread().inside == 0 && evaluation_runs()) {
            auto& storage = reinterpret_cast<var_matrix_storage&>(x);
            storage.nico_wait_in_rows(rows, cols);
            for (Eigen::Index i = 0; i < rows; i++) {
                  storage.nico_hold_the_row(i, hold_a_strided_nuisance_column(position + i, cols, rows));
            }
            return;
      }
      if (rows_are_cut(rows) && state_of_this_thread().inside == 0 && evaluation_runs()) {
            auto& storage = reinterpret_cast<var_matrix_storage&>(x);
            storage.nico_wait(rows, cols);
            for (Eigen::Index j = 0; j < cols; j++) {
                  storage.nico_hold_the_column(j, hold_a_read_of_the_nuisance_block(position + j * rows, rows));
            }
            return;
      }
      //// (every size in an evaluation: every column held as a read of the block, one piece when its rows are not cut;
      ////  inside a chunk, or with no evaluation running, it stops by name, never made whole)
      // if (evaluation_runs() && bigger_than_min_of_50_and_chunk_size(static_cast<long>(rows * cols))) {
      if (not evaluation_runs()) {
            never_run_unchunked("read_of_the_nuisance_block (a matrix of nuisance values made whole outside an evaluation)",
                                static_cast<long>(rows * cols));
      }
      if (state_of_this_thread().inside != 0) {
            never_run_unchunked("read_of_the_nuisance_block (a matrix of nuisance values made whole in a chunk)",
                                static_cast<long>(rows * cols));
      }
      auto& storage = reinterpret_cast<var_matrix_storage&>(x);
      storage.nico_wait(rows,
                        cols);
      for (Eigen::Index j = 0; j < cols; j++) {
            storage.nico_hold_the_column(j,
                                         hold_a_read_of_the_nuisance_block(position + j * rows,
                                                                           rows));
      }
      // }
      // x.resize(rows, cols);
      // fill_nuisance_vars_bulk(x.data(), position, rows * cols);

}

//// Column-major flattening keeps each column connected, with only its active rows in the chunk.
//// (the part, 0 or 1, that one row of the flattening comes from, and its row in that part)
inline long source_row_of_concatenated_columns(const operation& op,
                                               const long row,
                                               int& j) {

      const long width_of_rows = op.operands[1].leading;
      const bool interleaved = op.operands[0].leading > 0;
      const long within = interleaved ? row % width_of_rows : row;
      const long first = interleaved ? op.operands[0].leading : op.operands[0].rows;
      j = within < first ? 0 : 1;
      const long width = j == 0 ? first : width_of_rows - first;
      return interleaved ? (row / width_of_rows) * width + within - (j == 0 ? 0 : first)
                         : row - (j == 0 ? 0 : first);

}
inline bool rows_list_is_contiguous(const long* const rows,
                                    const long b,
                                    const long n,
                                    long& eff_b) noexcept {

      if (rows == nullptr) {
            eff_b = b;
            return true;
      }
      if (n <= 0) {
            eff_b = 0;
            return true;
      }
      const long b0 = rows[0];
      if (rows[n - 1] != b0 + n - 1) return false;
      for (long i = 1; i < n - 1; i++) {
            if (rows[i] != b0 + i) return false;
      }
      eff_b = b0;
      return true;

}
inline void rows_of_concatenated_columns(operation& op,
                                          const long b,
                                          const long n) {

      op.counts_of_the_sources[0] = 0;
      op.counts_of_the_sources[1] = 0;
      op.rows_of_the_source = op.list_of_the_source;
      op.rows_of_the_second_source = op.list_of_the_second_source;
      const long width_of_rows = op.operands[1].leading;
      const long first = op.operands[0].leading;
      long eff_b = b;
      if (first <= 0 && rows_list_is_contiguous(op.rows, b, n, eff_b)) {
            const long rows_of_the_first = op.operands[0].rows;
            const long in_the_first = std::min(std::max(rows_of_the_first - eff_b, 0L), n);
            const long c1 = n - in_the_first;
            const long start1 = std::max(eff_b, rows_of_the_first) - rows_of_the_first;
            op.counts_of_the_sources[0] = in_the_first;
            op.counts_of_the_sources[1] = c1;
            if (rows_as_slices) {
                  op.rows_of_the_source = nullptr;
                  op.first_of_the_source = eff_b;
                  op.rows_of_the_second_source = nullptr;
                  op.first_of_the_second_source = start1;
                  return;
            }
            long* const r0 = op.rows_of_the_source;
            long* const r1 = op.rows_of_the_second_source;
            for (long k = 0; k < in_the_first; k++) r0[k] = eff_b + k;
            for (long k = 0; k < c1; k++) r1[k] = start1 + k;
            return;
      }
      if (first > 0 && op.rows == nullptr) {
            const auto count0_before = [first, width_of_rows](const long pos) {
                  return (pos / width_of_rows) * first + std::min(pos % width_of_rows, first);
            };
            const long start0 = count0_before(b);
            const long c0 = count0_before(b + n) - start0;
            const long start1 = b - start0;
            if (rows_as_slices && width_of_rows > first) {
                  op.counts_of_the_sources[0] = c0;
                  op.counts_of_the_sources[1] = n - c0;
                  op.rows_of_the_source = nullptr;
                  op.first_of_the_source = start0;
                  op.rows_of_the_second_source = nullptr;
                  op.first_of_the_second_source = start1;
                  return;
            }
            long* const r0 = op.rows_of_the_source;
            long* const r1 = op.rows_of_the_second_source;
            for (long k = 0; k < c0; k++) r0[k] = start0 + k;
            const long c1 = n - c0;
            for (long k = 0; k < c1; k++) r1[k] = start1 + k;
            op.counts_of_the_sources[0] = c0;
            op.counts_of_the_sources[1] = c1;
            return;
      }
      const long* const __restrict__ given = op.rows;
      long* const __restrict__ r0 = op.rows_of_the_source;
      long* const __restrict__ r1 = op.rows_of_the_second_source;
      long c0 = 0;
      long c1 = 0;
      long b0 = 0;
      long b1 = 0;
      bool slice0 = rows_as_slices;
      bool slice1 = rows_as_slices;
      if (first <= 0) {
            const long lim0 = op.operands[0].rows;
            for (long i = 0; i < n; i++) {
                  const long row = given[i];
                  if (row < lim0) {
                        if (c0 == 0) b0 = row;
                        else if (row != b0 + c0) slice0 = false;
                        r0[c0++] = row;
                  } else {
                        const long src = row - lim0;
                        if (c1 == 0) b1 = src;
                        else if (src != b1 + c1) slice1 = false;
                        r1[c1++] = src;
                  }
            }
      } else {
            const long second = width_of_rows - first;
            for (long i = 0; i < n; i++) {
                  const long row = given[i];
                  const long q = row / width_of_rows;
                  const long within = row - q * width_of_rows;
                  if (within < first) {
                        const long src = q * first + within;
                        if (c0 == 0) b0 = src;
                        else if (src != b0 + c0) slice0 = false;
                        r0[c0++] = src;
                  } else {
                        const long src = q * second + (within - first);
                        if (c1 == 0) b1 = src;
                        else if (src != b1 + c1) slice1 = false;
                        r1[c1++] = src;
                  }
            }
      }
      op.counts_of_the_sources[0] = c0;
      op.counts_of_the_sources[1] = c1;
      if (slice0 && c0 > 0) {
            op.rows_of_the_source = nullptr;
            op.first_of_the_source = b0;
      }
      if (slice1 && c1 > 0) {
            op.rows_of_the_second_source = nullptr;
            op.first_of_the_second_source = b1;
      }

}
//// (the part, 0 or 1, of each row of the chunk in turn: rows one after the other counted on, others divided)
struct part_of_each_row {

      const operation& op;
      const long b;
      const long width_of_rows;
      const long first;
      long within;
      part_of_each_row(const operation& o,
                       const long b_of_the_chunk)
          : op(o), b(b_of_the_chunk), width_of_rows(o.operands[1].leading), first(o.operands[0].leading),
            within(o.operands[0].leading > 0 && o.rows == nullptr ? b_of_the_chunk % o.operands[1].leading : 0) {}
      int of(const long i) {

            if (first <= 0) {
                  const long row = op.rows == nullptr ? b + i : op.rows[i];
                  return row < op.operands[0].rows ? 0 : 1;
            }
            if (op.rows != nullptr) return op.rows[i] % width_of_rows < first ? 0 : 1;
            const int j = within < first ? 0 : 1;
            if (++within == width_of_rows) within = 0;
            return j;

      }

};
template <typename F>
inline bool runs_of_concatenated_columns(const operation& op,
                                         const long b,
                                         const long n,
                                         F&& f) {

      long eff_b = b;
      const long first = op.operands[0].leading;
      if (!rows_list_is_contiguous(op.rows, b, n, eff_b)) {
            if (first <= 0 && op.rows != nullptr && n > 0) {
                  const long c0 = op.counts_of_the_sources[0];
                  const long c1 = op.counts_of_the_sources[1];
                  if (c0 + c1 != n) return false;
                  if (c1 == 0) {
                        f(0, 0L, 0L, n);
                        return true;
                  }
                  if (c0 == 0) {
                        f(1, 0L, 0L, n);
                        return true;
                  }
                  const long lim0 = op.operands[0].rows;
                  bool partitioned = true;
                  if (c1 <= c0) {
                        for (long i = c0; i < n; i++) {
                              if (op.rows[i] < lim0) {
                                    partitioned = false;
                                    break;
                              }
                        }
                  } else {
                        for (long i = 0; i < c0; i++) {
                              if (op.rows[i] >= lim0) {
                                    partitioned = false;
                                    break;
                              }
                        }
                  }
                  if (partitioned) {
                        f(0, 0L, 0L, c0);
                        f(1, 0L, c0, c1);
                        return true;
                  }
            }
            return false;
      }
      //// (stays: one place for each of the two parts, never data of the model)
      long position[2] = {0, 0};
      if (first <= 0) {
            const long n0
                = std::max(0L, std::min(n, static_cast<long>(op.operands[0].rows) - eff_b));
            if (n0 != op.counts_of_the_sources[0] || n - n0 != op.counts_of_the_sources[1]) {
                  return false;
            }
            if (n0 > 0) f(0, 0L, 0L, n0);
            if (n - n0 > 0) f(1, 0L, n0, n - n0);
            return true;
      }
      const long width = op.operands[1].leading;
      if (width <= first) return false;
      long within = eff_b % width;
      //// (stays: one count for each of the two parts, never data of the model)
      long count[2] = {0, 0};
      for (long i = 0; i < n;) {
            const int j = within < first ? 0 : 1;
            const long run = std::min(n - i, j == 0 ? first - within : width - within);
            count[j] += run;
            i += run;
            within += run;
            if (within == width) within = 0;
      }
      if (count[0] != op.counts_of_the_sources[0] || count[1] != op.counts_of_the_sources[1]) {
            return false;
      }
      within = eff_b % width;
      for (long i = 0; i < n;) {
            const int j = within < first ? 0 : 1;
            const long run = std::min(n - i, j == 0 ? first - within : width - within);
            f(j, position[j], i, run);
            position[j] += run;
            i += run;
            within += run;
            if (within == width) within = 0;
      }
      return true;

}
inline void forward_of_concatenated_columns(operation& op,
                                             const long b,
                                             const long n) {

      long first_position = 0;
      long second_position = 0;
      //// (each part's values once, read row by row; stays: one pointer for each of the two parts, the values
      ////  themselves in the blocks column_of gives)
      const double* values_of_the_part[2] = {nullptr, nullptr};
      for (int j = 0; j < 2; j++) {
            if (op.counts_of_the_sources[j] > 0) {
                  values_of_the_part[j] = column_of(op, j, b, op.counts_of_the_sources[j], true);
            }
      }
      double* const __restrict__ y = op.values.data();
      const long first = op.operands[0].leading;
      const long width = op.operands[1].leading;
      if (first > 0 && op.rows == nullptr && width > first) {
            const double* __restrict__ p0 = values_of_the_part[0];
            const double* __restrict__ p1 = values_of_the_part[1];
            const long second = width - first;
            long within = b % width;
            long i = 0;
            if (within > 0 && i < n) {
                  if (within < first) {
                        const long t = std::min(first - within, n - i);
                        for (long k = 0; k < t; k++) y[i++] = *p0++;
                        within += t;
                  }
                  if (within >= first && i < n) {
                        const long t = std::min(width - within, n - i);
                        for (long k = 0; k < t; k++) y[i++] = *p1++;
                        within = 0;
                  }
            }
            for (; i + width <= n; i += width) {
                  for (long k = 0; k < first; k++) y[i + k] = p0[k];
                  for (long k = 0; k < second; k++) y[i + first + k] = p1[k];
                  p0 += first;
                  p1 += second;
            }
            if (i < n) {
                  const long t0 = std::min(first, n - i);
                  for (long k = 0; k < t0; k++) y[i++] = *p0++;
                  const long t1 = std::min(second, n - i);
                  for (long k = 0; k < t1; k++) y[i++] = *p1++;
            }
            return;
      }
      if (op.counts_of_the_sources[1] == 0 && op.counts_of_the_sources[0] == n) {
            if (n > 0) std::memcpy(y, values_of_the_part[0], static_cast<std::size_t>(n) * sizeof(double));
            return;
      }
      if (op.counts_of_the_sources[0] == 0 && op.counts_of_the_sources[1] == n) {
            if (n > 0) std::memcpy(y, values_of_the_part[1], static_cast<std::size_t>(n) * sizeof(double));
            return;
      }
      if (runs_of_concatenated_columns(op, b, n, [&](const int j, const long from, const long at,
                                                     const long count) {

                std::memcpy(y + at, values_of_the_part[j] + from,
                            static_cast<std::size_t>(count) * sizeof(double));

          })) {
            return;
      }
      const double* const __restrict__ p0 = values_of_the_part[0];
      const double* const __restrict__ p1 = values_of_the_part[1];
      if (first <= 0 && op.rows != nullptr) {
            const long lim0 = op.operands[0].rows;
            const long* const __restrict__ given = op.rows;
            for (long i = 0; i < n; i++) {
                  y[i] = given[i] < lim0 ? p0[first_position++] : p1[second_position++];
            }
            return;
      }
      part_of_each_row part(op, b);
      for (long i = 0; i < n; i++) {
            const int j = part.of(i);
            y[i] = j == 0 ? p0[first_position++] : p1[second_position++];
      }

}
inline void reverse_of_concatenated_columns(operation& op,
                                             const long b,
                                             const long n) {

      long first_position = 0;
      long second_position = 0;
      const double* const __restrict__ a = op.adjoints.data();
      const long first = op.operands[0].leading;
      const long width = op.operands[1].leading;
      if (op.counts_of_the_sources[1] == 0 && op.counts_of_the_sources[0] == n) {
            if (n > 0 && adjoints_go_to(op, 0)) {
                  const operand& o0 = op.operands[0];
                  const bool same_buf
                      = (o0.kind == held_operation || o0.kind == held_clone)
                        && held_by(o0).adjoints.data() == a;
                  if (!same_buf) {
                        add_into_the_operand(op, 0, b, n, column_t(a, n));
                        return;
                  }
            } else {
                  return;
            }
      }
      if (op.counts_of_the_sources[0] == 0 && op.counts_of_the_sources[1] == n) {
            if (n > 0 && adjoints_go_to(op, 1)) {
                  const operand& o1 = op.operands[1];
                  const bool same_buf
                      = (o1.kind == held_operation || o1.kind == held_clone)
                        && held_by(o1).adjoints.data() == a;
                  if (!same_buf) {
                        add_into_the_operand(op, 1, b, n, column_t(a, n));
                        return;
                  }
            } else {
                  return;
            }
      }
      if (first > 0 && op.rows == nullptr && width > first) {
            double* __restrict__ s0 = op.scratch.col(0).data();
            double* __restrict__ s1 = op.scratch.col(1).data();
            const long second = width - first;
            long within = b % width;
            long i = 0;
            if (within > 0 && i < n) {
                  if (within < first) {
                        const long t = std::min(first - within, n - i);
                        for (long k = 0; k < t; k++) *s0++ = a[i++];
                        within += t;
                  }
                  if (within >= first && i < n) {
                        const long t = std::min(width - within, n - i);
                        for (long k = 0; k < t; k++) *s1++ = a[i++];
                        within = 0;
                  }
            }
            for (; i + width <= n; i += width) {
                  for (long k = 0; k < first; k++) s0[k] = a[i + k];
                  for (long k = 0; k < second; k++) s1[k] = a[i + first + k];
                  s0 += first;
                  s1 += second;
            }
            if (i < n) {
                  const long t0 = std::min(first, n - i);
                  for (long k = 0; k < t0; k++) *s0++ = a[i++];
                  const long t1 = std::min(second, n - i);
                  for (long k = 0; k < t1; k++) *s1++ = a[i++];
            }
      } else if (!runs_of_concatenated_columns(op, b, n, [&](const int j, const long from, const long at,
                                                             const long count) {

                       std::memcpy(op.scratch.col(j).data() + from, a + at,
                                   static_cast<std::size_t>(count) * sizeof(double));

                 })) {
            double* const __restrict__ s0 = op.scratch.col(0).data();
            double* const __restrict__ s1 = op.scratch.col(1).data();
            if (first <= 0 && op.rows != nullptr) {
                  const long lim0 = op.operands[0].rows;
                  const long* const __restrict__ given = op.rows;
                  for (long i = 0; i < n; i++) {
                        if (given[i] < lim0) s0[first_position++] = a[i];
                        else s1[second_position++] = a[i];
                  }
            } else {
                  part_of_each_row part(op, b);
                  for (long i = 0; i < n; i++) {
                        const int j = part.of(i);
                        if (j == 0) s0[first_position++] = a[i];
                        else s1[second_position++] = a[i];
                  }
            }
      }
      for (int j = 0; j < 2; j++) {
            const long count = op.counts_of_the_sources[j];
            if (count == 0 || !adjoints_go_to(op, j)) continue;
            const column_t adjoints(op.scratch.col(j).data(), count);
            add_into_the_operand(op, j, b, count, adjoints);
      }

}
struct multi_write_mapping {
      std::int16_t* branch_of_row = nullptr;
      int* src_of_row = nullptr;
      long rows = 0;
};
inline void rows_of_multi_write(operation& op,
                                const long b,
                                const long n) {

      const int B = op.multi_sources;
      const auto& mm = *static_cast<const multi_write_mapping*>(op.operands[B].object);
      std::int16_t* __restrict__ route
          = reinterpret_cast<std::int16_t*>(op.scratch.col(std::max(B, 3)).data());
      //// (one slot for each operand of the operation, max_operands = 16 the engine's fixed count of operand slots,
      ////  never data of the model; cut R0C: made only while a chunk holds more than their 16 elements, the rule's
      ////  bound min(48, chunk_size - 1), each under its own test of that bound; else a stop by name)
      static_assert(max_operands == 16, "the slots of a multi-source write are 16, one for each operand");
      if (!(::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(16L))) {
            throw std::logic_error("auto-chunking: rows_of_multi_write's 16 slots, one for each operand, are made only "
                                   "while a chunk holds more than 16 elements; this chunk holds "
                                   + std::to_string(::nico::auto_chunking::chunk_size_of_the_model()));
      }
      if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(16L)) {
      std::array<long, 16> counts;  //// (rows_of_multi_write: the rows of each source)
      if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(16L)) {
      std::array<long, 16> lows;  //// (rows_of_multi_write: the least base of each source)
      if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(16L)) {
      std::array<long, 16> highs;  //// (rows_of_multi_write: the most base of each source)
      for (int m = 0; m < B; m++) {
            counts[m] = 0;
            lows[m] = std::numeric_limits<long>::max();
            highs[m] = std::numeric_limits<long>::min();
            op.multi_rows[m] = op.multi_lists[m];
      }
      const long* __restrict__ given = op.rows;
      if (given == nullptr) {
            const std::int16_t* __restrict__ br_arr = mm.branch_of_row + b;
            const int* __restrict__ src_arr = mm.src_of_row + b;
            if (rows_as_slices && n > 0) {
                  const int b0 = br_arr[0];
                  const int s0 = src_arr[0];
                  if (br_arr[n - 1] == b0 && src_arr[n - 1] == s0 + static_cast<int>(n - 1)) {
                        int bad = 0;
                        for (long i = 0; i < n; i++) {
                              bad |= (br_arr[i] ^ b0) | (src_arr[i] ^ (s0 + static_cast<int>(i)));
                        }
                        if (bad == 0) {
                              for (int m = 0; m < B; m++) op.multi_counts[m] = 0;
                              op.multi_counts[b0] = n;
                              op.multi_rows[b0] = nullptr;
                              op.multi_first[b0] = s0;
                              return;
                        }
                  }
            }
            for (long i = 0; i < n; i++) {
                  const int br = br_arr[i];
                  const long src = static_cast<long>(src_arr[i]);
                  route[i] = static_cast<std::int16_t>(br);
                  const long pos = counts[br]++;
                  op.multi_lists[br][pos] = src;
                  const long base = src - pos;
                  lows[br] = std::min(lows[br], base);
                  highs[br] = std::max(highs[br], base);
            }
      } else {
            const std::int16_t* __restrict__ br_arr = mm.branch_of_row;
            const int* __restrict__ src_arr = mm.src_of_row;
            for (long i = 0; i < n; i++) {
                  const long r = given[i];
                  const int br = br_arr[r];
                  const long src = static_cast<long>(src_arr[r]);
                  route[i] = static_cast<std::int16_t>(br);
                  const long pos = counts[br]++;
                  op.multi_lists[br][pos] = src;
                  const long base = src - pos;
                  lows[br] = std::min(lows[br], base);
                  highs[br] = std::max(highs[br], base);
            }
      }
      for (int m = 0; m < B; m++) {
            op.multi_counts[m] = counts[m];
            if (rows_as_slices && counts[m] > 0 && lows[m] == highs[m]) {
                  op.multi_rows[m] = nullptr;
                  op.multi_first[m] = lows[m];
            }
      }
      }
      }
      }

}
inline void forward_of_multi_write(operation& op,
                                   const long b,
                                   const long n) {

      const int B = op.multi_sources;
      //// (one slot for each operand of the operation, max_operands = 16 the engine's fixed count of operand slots: a
      ////  pointer to its column, its one number when it is one number, its place; cut R0C: made only while a chunk
      ////  holds more than their 16 elements, each under its own test of that bound; else a stop by name)
      if (!(::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(16L))) {
            throw std::logic_error("auto-chunking: forward_of_multi_write's 16 slots, one for each operand, are made only "
                                   "while a chunk holds more than 16 elements; this chunk holds "
                                   + std::to_string(::nico::auto_chunking::chunk_size_of_the_model()));
      }
      if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(16L)) {
      std::array<const double*, 16> columns;  //// (forward_of_multi_write: each source's column)
      if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(16L)) {
      std::array<double, 16> numbers;  //// (forward_of_multi_write: each source's one number)
      if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(16L)) {
      std::array<long, 16> taken;  //// (forward_of_multi_write: the rows taken of each source)
      for (int m = 0; m < B; m++) {
            taken[m] = 0;
            columns[m] = nullptr;
            numbers[m] = 0.0;
            if (is_one(op.operands[m])) {
                  numbers[m] = number_of(op.operands[m]);
            } else if (op.multi_counts[m] > 0) {
                  columns[m] = column_of(op, m, b, op.multi_counts[m], true);
            }
      }
      const std::int16_t* __restrict__ route
          = reinterpret_cast<const std::int16_t*>(op.scratch.col(std::max(B, 3)).data());
      double* __restrict__ values = op.values.data();
      for (int m = 0; m < B; m++) {
            if (op.multi_counts[m] != n || n <= 0) continue;
            if (columns[m] == nullptr) {
                  std::fill(values, values + n, numbers[m]);
            } else if (columns[m] != values) {
                  std::memcpy(values, columns[m], static_cast<std::size_t>(n) * sizeof(double));
            }
            return;
      }
      for (long i = 0; i < n; i++) {
            const int m = route[i];
            const long pos = taken[m]++;
            values[i] = columns[m] == nullptr ? numbers[m] : columns[m][pos];
      }
      }
      }
      }

}
inline void reverse_of_multi_write(operation& op,
                                   const long b,
                                   const long n) {

      const int B = op.multi_sources;
      for (int m = 0; m < B; m++) {
            if (op.multi_counts[m] != n || n <= 0) continue;
            if (adjoints_go_to(op, m)) add_into_the_operand(op, m, b, n, column_t(op.adjoints.data(), n));
            return;
      }
      const std::int16_t* __restrict__ route
          = reinterpret_cast<const std::int16_t*>(op.scratch.col(std::max(B, 3)).data());
      const double* __restrict__ adj = op.adjoints.data();
      //// (one slot for each operand of the operation, max_operands = 16 the engine's fixed count of operand slots: its
      ////  place and a pointer to its scratch column; cut R0C: made only while a chunk holds more than their 16
      ////  elements, each under its own test of that bound; else a stop that names the chunk and the call)
      if (!(::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(16L))) {
            throw std::logic_error("auto-chunking: reverse_of_multi_write's 16 slots, one for each operand, are made only "
                                   "while a chunk holds more than 16 elements; this chunk holds "
                                   + std::to_string(::nico::auto_chunking::chunk_size_of_the_model()));
      }
      if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(16L)) {
      std::array<long, 16> taken;  //// (reverse_of_multi_write: the rows taken of each source)
      if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(16L)) {
      std::array<double*, 16> sc;  //// (reverse_of_multi_write: each source's scratch column)
      for (int m = 0; m < B; m++) {
            taken[m] = 0;
            sc[m] = op.scratch.col(m).data();
      }
      for (long i = 0; i < n; i++) {
            const int m = route[i];
            sc[m][taken[m]++] = adj[i];
      }
      for (int m = 0; m < B; m++) {
            const long count = op.multi_counts[m];
            if (count == 0 || !adjoints_go_to(op, m)) continue;
            const column_t adjoints(sc[m], count);
            add_into_the_operand(op, m, b, count, adjoints);
      }
      }
      }

}
inline void forward_of_unwritten_values(operation& op,
                                         const long,
                                         const long n) {

      op.values.topRows(n).setConstant(std::numeric_limits<double>::quiet_NaN());

}
inline void reverse_of_unwritten_values(operation&,
                                         const long,
                                         const long) {

}
//// (made whole: values never written)
inline const stan::math::var* replay_of_unwritten_values_at_rows(operation&,
                                                     const long*,
                                                     const long n) {

      stan::math::var* x = vars_kept_for_a_read(n);
      write_not_a_number(x, n);
      return x;

}
inline const stan::math::var* replay_of_unwritten_values(operation& op) {

      return replay_of_unwritten_values_at_rows(op, nullptr, op.R);

}
inline stan::math::var var_of_the_replay(const operand& o,
                             const stan::math::var* whole,
                             const long i);
//// (row i from operand part[i] at its row source[i], each of the two made at its own rows only)
inline const stan::math::var* vars_of_two_operands_at_rows(const operand& first,
                                               const operand& second,
                                               const int* part,
                                               const long* source,
                                               const long n) {

      //// (stay: one count, one pointer and one place for each of the two parts; the rows themselves are in the
      ////  blocks rows_kept_for_a_read gives)
      long count[2] = {0, 0};
      for (long i = 0; i < n; i++) ++count[part[i]];
      long* rows[2] = {rows_kept_for_a_read(count[0]), rows_kept_for_a_read(count[1])};
      long at[2] = {0, 0};
      for (long i = 0; i < n; i++) rows[part[i]][at[part[i]]++] = source[i];
      const stan::math::var* v[2] = {count[0] > 0 ? vars_at_rows(first, rows[0], count[0]) : nullptr,
                         count[1] > 0 ? vars_at_rows(second, rows[1], count[1]) : nullptr};
      stan::math::var* x = vars_kept_for_a_read(n);
      at[0] = 0;
      at[1] = 0;
      for (long i = 0; i < n; i++) x[i] = v[part[i]][at[part[i]]++];
      return x;

}
//// (made whole: each row read from its own part, as the forward reads it)
inline const stan::math::var* replay_of_concatenated_columns_at_rows(operation& op,
                                                         const long* rows,
                                                         const long n) {

      inside_the_engine inside;
      int* part = integers_kept_for_a_read(n);
      long* source = rows_kept_for_a_read(n);
      for (long i = 0; i < n; i++) {
            int j = 0;
            source[i] = source_row_of_concatenated_columns(op, rows == nullptr ? i : rows[i], j);
            part[i] = j;
      }
      return vars_of_two_operands_at_rows(op.operands[0], op.operands[1], part, source, n);

}
inline const stan::math::var* replay_of_concatenated_columns(operation& op) {

      return replay_of_concatenated_columns_at_rows(op, nullptr, op.R);

}
inline operand unwritten_values(const long rows) {

      const long k = next_operation();
      operation& op = state_of_this_thread().pool[k];
      op.name = static_cast<int>(::nico::chunked_var::call::of_to_vector);
      op.propto = false;
      op.reads_the_nuisance_block = false;
      op.n_operands = 0;
      op.R = rows;
      op.one_piece = !rows_are_cut(rows);
      op.gathers = false;
      op.folds = false;
      op.selects_one_row = false;
      op.scans = false;
      op.rows = nullptr;
      op.whole = nullptr;
      op.part = nullptr;
      op.replay = &replay_of_unwritten_values;
      op.forward = &forward_of_unwritten_values;
      op.reverse = &reverse_of_unwritten_values;
      size_the_workspace(op, 0, 0);
      operand out;
      out.kind = held_operation;
      out.operation = k;
      out.rows = rows;
      return out;

}
inline bool view_of_an_operand(const operation& x,
                               operand& source,
                               long& first,
                               long& stride);
inline operand range_of_an_operand(const operand& source,
                                   const long first,
                                   const long count,
                                   const long stride);
inline operand connect_columns_of_a_vector(const operand& left,
                                            const operand& right) {

      //// (cut VF1: two stride-1 views of ONE base, the right one starting where the left
      ////  ends, are one range of that base, in that order: exact by construction. So a whole read of a fill held
      ////  by such views (SG1 c's x[i] views joined in i order) comes back to the base, and range_of_an_operand
      ////  gives the base itself when the range is all of it. Views at another stride are left as they are (VF1 b
      ////  NO-GO: their join is the base permuted))
      if (left.kind == held_operation && right.kind == held_operation && left.positions == nullptr
          && right.positions == nullptr && left.operation >= 0 && right.operation >= 0
          && left.operation < state_of_this_thread().taken && right.operation < state_of_this_thread().taken) {
            operand left_base;
            operand right_base;
            long left_first = 0;
            long left_stride = 0;
            long right_first = 0;
            long right_stride = 0;
            const operation& lo = state_of_this_thread().pool[static_cast<std::size_t>(left.operation)];
            const operation& ro = state_of_this_thread().pool[static_cast<std::size_t>(right.operation)];
            if (view_of_an_operand(lo, left_base, left_first, left_stride)
                && view_of_an_operand(ro, right_base, right_first, right_stride)
                && left_base.kind == held_operation && right_base.kind == held_operation
                && left_base.operation == right_base.operation && left_stride == 1 && right_stride == 1
                && left_first + left.rows == right_first) {
                  return range_of_an_operand(left_base, left_first, left.rows + right.rows, 1);
            }
      }
      const long k = next_operation();
      operation& op = state_of_this_thread().pool[k];
      op.name = static_cast<int>(::nico::chunked_var::call::of_to_vector);
      op.propto = false;
      op.reads_the_nuisance_block = false;
      op.n_operands = 2;
      op.operands[0] = left;
      op.operands[1] = right;
      op.operands[0].leading = 0;
      op.R = left.rows + right.rows;
      op.one_piece = !rows_are_cut(op.R);
      op.gathers = true;
      op.concatenates = true;
      op.source = 0;
      op.source_rows_of = &rows_of_concatenated_columns;
      op.folds = false;
      op.selects_one_row = false;
      op.scans = false;
      op.rows = nullptr;
      op.whole = nullptr;
      op.part = nullptr;
      op.replay = &replay_of_concatenated_columns;
      op.forward = &forward_of_concatenated_columns;
      op.reverse = &reverse_of_concatenated_columns;
      size_the_workspace(op, 0, 0);
      operand out;
      out.kind = held_operation;
      out.operation = k;
      out.rows = op.R;
      return out;

}
inline operand connect_columns_of_a_vector(const var_matrix_storage& storage,
                                            const long rows,
                                            const long first,
                                            const long end) {

      if (end - first == 1) {
            const std::uintptr_t col_num = storage.nico_operation_of_the_column(first);
            if (col_num == 0) {
                  return unwritten_values(rows);
            }
            operation_is_shared(col_num);
            var_vector column;
            storage_of(column).nico_hold(
                col_num,
                rows);
            operand source;
            (void)bind(
                source,
                column);
            source.object = nullptr;
            return source;
      }
      const long middle = first + (end - first) / 2;
      const operand left = connect_columns_of_a_vector(storage, rows, first, middle);
      const operand right = connect_columns_of_a_vector(storage, rows, middle, end);
      return connect_columns_of_a_vector(left, right);

}
//// (a matrix held in rows, each row a read of the nuisance block every so many places as the matrix has rows, row
////  r at the place after row r - 1: the matrix in its columns one after the other is that stretch of the block
////  itself; out given one read of the whole stretch, as the read of one row is given, which its readers read in
////  place)
inline bool rows_are_the_nuisance_block_in_its_order(const var_matrix_storage& storage,
                                                     const long cols,
                                                     const long rows,
                                                     operand& out) {

      if (rows < 2 || cols < 1) return false;
      const operation* first_row = nullptr;
      for (long r = 0; r < rows; r++) {
            const std::uintptr_t number = storage.nico_operation_of_the_row(r);
            if (number == 0) return false;
            const operation& row = state_of_this_thread().pool[static_cast<long>(number) - 1];
            if (!row.reads_the_nuisance_block || row.nuisance_values == nullptr || row.nuisance_gradient == nullptr
                || row.nuisance_stride != rows || row.R != cols || row.rows != nullptr) {
                  return false;
            }
            if (r == 0) {
                  first_row = &row;
            } else if (row.position != first_row->position + static_cast<std::size_t>(r)
                       || row.nuisance_values != first_row->nuisance_values + r
                       || row.nuisance_gradient != first_row->nuisance_gradient + r) {
                  return false;
            }
      }
      const std::size_t position = first_row->position;
      //// (the block the rows read is the one a new read is made of)
      const auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
      if (block == nullptr || block->values + position != first_row->nuisance_values
          || block->gradient + position != first_row->nuisance_gradient) {
            return false;
      }
      const std::uintptr_t number = hold_a_read_of_the_nuisance_block(position, rows * cols);
      out = operand();
      out.kind = held_operation;
      out.operation = static_cast<long>(number) - 1;
      out.rows = rows * cols;
      bind_a_read_of_the_nuisance_block(out);
      return true;

}
inline operand connect_rows_of_a_vector(const var_matrix_storage& storage,
                                         const long cols,
                                         const long first,
                                         const long end) {

      //// (the whole matrix, its rows reads of the nuisance block in its own order: that stretch of the block, with
      ////  no concatenation of its rows made and run in every chunk, forward and reverse)
      if (first == 0 && end > 1) {
            operand whole;
            if (rows_are_the_nuisance_block_in_its_order(storage, cols, end, whole)) return whole;
      }
      if (end - first == 1) {
            const std::uintptr_t number = storage.nico_operation_of_the_row(first);
            if (number == 0) return unwritten_values(cols);
            operand out;
            out.kind = held_operation;
            out.operation = static_cast<long>(number) - 1;
            out.rows = cols;
            operation_is_shared(number);
            bind_a_read_of_the_nuisance_block(out);
            return out;
      }
      const long middle = first + (end - first) / 2;
      const operand left = connect_rows_of_a_vector(storage, cols, first, middle);
      const operand right = connect_rows_of_a_vector(storage, cols, middle, end);
      const long k = next_operation();
      operation& op = state_of_this_thread().pool[k];
      op.name = static_cast<int>(::nico::chunked_var::call::of_to_vector);
      op.propto = false;
      op.reads_the_nuisance_block = false;
      op.n_operands = 2;
      op.operands[0] = left;
      op.operands[1] = right;
      op.R = left.rows + right.rows;
      op.one_piece = !rows_are_cut(op.R);
      op.operands[0].leading = middle - first;
      op.operands[1].leading = end - first;
      op.gathers = true;
      op.concatenates = true;
      op.source = 0;
      op.source_rows_of = &rows_of_concatenated_columns;
      op.folds = false;
      op.selects_one_row = false;
      op.scans = false;
      op.rows = nullptr;
      op.whole = nullptr;
      op.part = nullptr;
      op.replay = &replay_of_concatenated_columns;
      op.forward = &forward_of_concatenated_columns;
      op.reverse = &reverse_of_concatenated_columns;
      size_the_workspace(op, 0, 0);
      operand out;
      out.kind = held_operation;
      out.operation = k;
      out.rows = op.R;
      return out;

}
inline long connect_two_operands(const operand& x,
                                 const operand& y,
                                 const long rows,
                                 const bool product,
                                 const ::nico::chunked_var::call mul_name = ::nico::chunked_var::call::of_multiply);
template <typename V>
inline bool bind_a_connected_vector(operand& out,
                                    const V& x);
template <typename V>
inline bool vector_has_a_connection(const V& x);
inline void rows_of_an_affine_view(operation& op,
                                   const long b,
                                   const long n);
inline operand range_of_an_operand(const operand& source,
                                   const long first,
                                   const long count,
                                   const long stride = 1);
//// (an operation that reads one operand at rows first + i stride, as a range or a row of a matrix made of a
////  vector does: that operand, the first row and the stride; a view of such a view is one view of the operand
////  under both, composed; false when it is no such view)
inline bool view_of_an_operand(const operation& x,
                               operand& source,
                               long& first,
                               long& stride) {

      const auto is_a_view = [](const operation& y) {

            return y.name == static_cast<int>(::nico::chunked_var::call::of_an_index) && y.gathers && y.n_operands == 2
                   && y.source_rows_of == &rows_of_an_affine_view;

      };
      if (!is_a_view(x)) return false;
      source = x.operands[0];
      first = static_cast<long>(x.operands[1].number);
      stride = x.operands[1].stride;
      for (int depth = 0; depth < 16 && source.kind == held_operation; depth++) {
            const operation& inner = state_of_this_thread().pool[source.operation];
            if (!is_a_view(inner)) break;
            first = static_cast<long>(inner.operands[1].number) + first * inner.operands[1].stride;
            stride *= inner.operands[1].stride;
            source = inner.operands[0];
      }
      return true;

}
//// (a matrix held in rows whose row i reads one held operation at rows base + i + j rows, or held in columns
////  whose column j reads it at rows base + j rows + i: its elements in column-major order are that
////  operation's rows [base, base + rows cols); that operation and base, else false)
inline bool matrix_is_a_stretch_of_one_vector(const var_matrix_storage& storage,
                                              const long rows,
                                              const long cols,
                                              operand& source,
                                              long& base) {

      if (is_gp_tagged_storage(storage)) return false;
      const bool in_rows = storage.nico_in_rows();
      if ((!in_rows && !storage.nico_in_columns()) || rows <= 0 || cols <= 0) return false;
      const long count = in_rows ? rows : cols;
      const long length = in_rows ? cols : rows;
      for (long q = 0; q < count; q++) {
            const std::uintptr_t number = in_rows ? storage.nico_operation_of_the_row(q)
                                                  : storage.nico_operation_of_the_column(q);
            if (number == 0) return false;
            const operation& x = state_of_this_thread().pool[number - 1];
            operand from;
            long first = 0;
            long stride = 0;
            if (x.R != length || !view_of_an_operand(x, from, first, stride) || from.kind != held_operation) {
                  return false;
            }
            const long offset = in_rows ? q : q * rows;
            if (length > 1 && stride != (in_rows ? rows : 1)) return false;
            if (q == 0) {
                  source = from;
                  base = first - offset;
                  if (base < 0) return false;
            } else if (from.operation != source.operation || first - offset != base) {
                  return false;
            }
      }
      return base + rows * cols <= state_of_this_thread().pool[source.operation].R;

}
//// (a matrix held in rows, P of them, each row p either reading one held vector at rows base + p + c P, c = 0 to
////  C - 1, or an operation of its own of C rows; at least one of the first kind: the vector and base, for each
////  row 0 or its place among the others, and the others' operations)
inline bool rows_read_stretches_of_one_vector(const var_matrix_storage& storage,
                                              const long P,
                                              const long C,
                                              operand& source,
                                              long& base,
                                              int* operand_of_row,
                                              long* others,
                                              int& n_others) {

      if (!storage.nico_in_rows() || P < 2 || P + 1 > max_operands || C < 1) return false;
      bool found = false;
      n_others = 0;
      for (long p = 0; p < P; p++) {
            const std::uintptr_t number = storage.nico_operation_of_the_row(p);
            if (number == 0) return false;
            const operation& x = state_of_this_thread().pool[number - 1];
            if (x.R != C) return false;
            operand from;
            long first = 0;
            long stride = 0;
            const bool view = view_of_an_operand(x, from, first, stride) && from.kind == held_operation
                              && (stride == P || C == 1);
            if (view && !found && first - p >= 0) {
                  source = from;
                  base = first - p;
                  found = true;
                  operand_of_row[p] = 0;
                  continue;
            }
            if (view && found && from.operation == source.operation && first - p == base) {
                  operand_of_row[p] = 0;
                  continue;
            }
            others[n_others++] = static_cast<long>(number) - 1;
            operand_of_row[p] = n_others;
      }
      if (!found || 1 + n_others > max_operands) return false;
      return base + C * P <= state_of_this_thread().pool[source.operation].R;

}

