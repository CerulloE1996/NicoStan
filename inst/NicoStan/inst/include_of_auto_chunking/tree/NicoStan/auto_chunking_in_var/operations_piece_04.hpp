#pragma once
inline void vec_collapse_check_handed_owners_after_seal(
    const stan::math::ChainableStack::AutodiffStackStorage* tape);
inline void forward_of_a_collapsed_vec(operation& op, long, long);
//// -------------------------------------------------------------------------------------
//// Tracks set_zero_all_adjoints calls so unit-seeded closing nodes drop stale seeds
class closing_zero_epoch_vari final : public stan::math::vari_base {

 public:
      closing_zero_epoch_vari() {

            if (stan::math::ChainableStack::instance_ != nullptr) {
                  stan::math::ChainableStack::instance_->var_stack_.push_back(this);
            }

      }
      void chain() final {}
      void set_zero_adjoint() noexcept final {

            state_of_this_thread().zero_adjoints_epoch++;

      }

};
//// -------------------------------------------------------------------------------------
//// Zeroes an arena adjoint buffer when set_zero_all_adjoints resets the reverse tape
class arena_adjoints_zero_vari final : public stan::math::vari_base {

      double* const ptr_;
      const long count_;

 public:
      arena_adjoints_zero_vari(
          double* const ptr,
          const long count) noexcept
          : ptr_(ptr),
            count_(count) {

            if (stan::math::ChainableStack::instance_ != nullptr) {
                  stan::math::ChainableStack::instance_->var_stack_.push_back(this);
            }

      }
      void chain() final {}
      void set_zero_adjoint() noexcept final {

            if (ptr_ != nullptr && count_ > 0) {
                  std::memset(
                      ptr_,
                      0,
                      static_cast<std::size_t>(count_) * sizeof(double));
            }

      }

};
inline bool clm1_at_top_level_main_tape() noexcept {

      const stan::math::internal::nicostan_nuisance_block_t* const block
          = stan::math::internal::nicostan_nuisance_block;
      const stan::math::ChainableStack::AutodiffStackStorage* const inst = stan::math::ChainableStack::instance_;
      return block != nullptr && block->chunk_local_leapfrog_step != nullptr && inst != nullptr
             && inst == block->identity_of_the_main_tape
             && inst->nested_var_stack_sizes_.size() == block->nested_depth_of_the_main_tape;

}
struct clm1_piece03_step_scope {

      bool prev;
      explicit clm1_piece03_step_scope(const bool enable) noexcept
          : prev(off_tls_aux().clm1_allow_piece03_step) {
            off_tls_aux().clm1_allow_piece03_step = enable;
      }
      ~clm1_piece03_step_scope() {
            off_tls_aux().clm1_allow_piece03_step = prev;
      }

};
class closing_node final : public stan::math::vari {

      const long operation_;
      const double seed_;
      const long evaluation_;
      const std::uint64_t zero_epoch_;

 public:
      closing_node(
          const double value,
          const long operation,
          const double seed)
          : stan::math::vari(value),
            operation_(operation),
            seed_(seed),
            evaluation_(state_of_this_thread().evaluations),
            zero_epoch_(state_of_this_thread().zero_adjoints_epoch) {

            state_of_the_thread& st = state_of_this_thread();
            if (st.zero_epoch_node_eval != st.evaluations) {
                  //// (cut ZE1: a node made inside an open loop chunk goes back with the chunk's window, so the evaluation
                  ////  is marked only for one made outside a chunk; a closing made later outside a chunk makes its own)
                  if (!(::nico::made_once_per_chain::this_thread_has_a_chain()
                        && (c09_chunk_active_of_this_chain() & 1) != 0)) {
                        st.zero_epoch_node_eval = st.evaluations;
                  }
                  (void)new closing_zero_epoch_vari();
            }

      }
      void chain() final {

            state_of_the_thread& st = state_of_this_thread();
            if (evaluation_ != st.evaluations || operation_ < 0 || operation_ >= st.taken) {
                  return;
            }
            before_the_first_reverse();
            vec_collapse_check_handed_owners_after_seal(stan::math::ChainableStack::instance_);
            st.reverse_ran = true;
            st.pool[operation_].seed_of_the_closing = adj_;
            st.pool[operation_].name_of_the_seed = st.pool[operation_].name;
            st.pool[operation_].rows_of_the_seed = st.pool[operation_].R;
            const double effective_seed = (zero_epoch_ == st.zero_adjoints_epoch) ? seed_ : 0.0;
            //// (cut PU1: in the cross-iteration probe's undo the closing adds the exact negative of what the probe's +1
            ////  pass added, (1 - s) undone by (-1 + s); in a loop chunk's seeded pass, linear in its seed, the seed of
            ////  the forward does not apply and the partial is adj_ alone; any other reverse as before)
            const off_tls_aux_tables& aux_of_the_closing = off_tls_aux();
            const double rest = aux_of_the_closing.c09_undo_of_the_probe_of_the_evaluation == st.evaluations
                ? adj_ + effective_seed
                : aux_of_the_closing.c09_seeded_pass_of_the_evaluation == st.evaluations ? adj_
                                                                                          : adj_ - effective_seed;
            if (rest != 0.0) {
                  //// (cut PS1: in a loop chunk's seeded pass, a closing of an operation taken before the chunk would run
                  ////  kernels whose adds land on nodes the slot's table does not hold, a gradient no test sees: it stops
                  ////  by name (B03 / G04) before it runs)
                  if (aux_of_the_closing.c09_seeded_pass_of_the_evaluation == st.evaluations
                      && operation_ < aux_of_the_closing.c09_pool_at_open) {
                        never_run_unchunked("a loop chunk's seeded pass runs a closing of an operation taken before the"
                                            " chunk (its adds are not in the slot's table)",
                                            operation_);
                  }
                  closing_value_skip_scope skip_scope(true);
                  const bool allow_clm1 = (operation_ == aux_of_the_closing.earliest_closing_reading_block
                                           && clm1_at_top_level_main_tape()
                                           && aux_of_the_closing.c09_seeded_pass_of_the_evaluation != st.evaluations
                                           && aux_of_the_closing.c09_undo_of_the_probe_of_the_evaluation != st.evaluations);
                  const clm1_piece03_step_scope step_scope(allow_clm1);
                  run_the_closing(operation_, rest, -1);
            }

      }

};

////
//// ---- Closings held back: the pending ones over the same rows run together, one forward and one reverse ----
////
//// (see the edit's header: held, pending, what forces it, the same rows)
constexpr int name_of_a_held_closing = -1000;
constexpr int most_held_closings = 32;
static_assert(sizeof(off_tls_held_closings::held) / sizeof(off_tls_held_closings::held[0])
                  == most_held_closings,
              "off_tls_held_closings::held matches most_held_closings");
using held_closing = off_tls_held_closing_item;
using held_closings_of_the_thread = off_tls_held_closings;
inline held_closings_of_the_thread& held_closings_of_this_evaluation() {

      auto& hc = off_tls_aux().held_closings;
      if (hc.evaluation != state_of_this_thread().evaluations) {
            hc.evaluation = state_of_this_thread().evaluations;
            hc.count = 0;
      }
      return hc;

}
struct piece04_walk_workspace_of_the_chain {

      template <typename T>
      struct buf {
            T* data = nullptr;
            std::size_t cap = 0;
            void ensure(const std::size_t need, const bool zero_init, const char* const name) {
                  if (need <= cap) return;
                  const std::size_t next = cap == 0 ? need : (need > cap * 2U ? need : cap * 2U);
                  T* const p = static_cast<T*>(::nico::made_once_per_chain::take(
                      alignof(T) < 64U ? 64U : alignof(T), next * sizeof(T), name));
                  if (zero_init) {
                        std::memset(p, 0, next * sizeof(T));
                  }
                  if (data != nullptr) {
                        if (cap > 0) std::memcpy(p, data, cap * sizeof(T));
                        ::nico::made_once_per_chain::release(data);
                  }
                  data = p;
                  cap = next;
            }
            void release_now() noexcept {
                  if (data != nullptr) {
                        ::nico::made_once_per_chain::release(data);
                        data = nullptr;
                        cap = 0;
                  }
            }
      };

      buf<char> walk_seen;
      buf<long> walk_found;
      buf<unsigned> held_under;
      buf<long> held_touched;
      buf<const void*> held_read_ptr;
      buf<int> held_read_q;
      buf<char> scan_seen;
      buf<long> scan_q;
      buf<off_tls_aux_tables::chunk_window_entry> chunk_windows;
      std::size_t chunk_windows_count = 0;
      long chunk_windows_eval = -1;
      //// (the windows by (operation, first row): open addressing, a place holding its window's number + 1 (0 an empty
      ////  place), a power of two of places at least twice the windows; so the window of a row is found in O(1), never
      ////  by a walk of every window of the evaluation; emptied when the evaluation changes)
      buf<std::size_t> chunk_window_places;
      std::size_t chunk_window_n_places = 0;
      //// (the number of windows of the evaluation when the open loop chunk opened (c09_open_chunk, piece 07): every
      ////  window above it was made in that chunk, and its flush forgets them all)
      std::size_t chunk_windows_at_the_chunk_open = 0;

      ~piece04_walk_workspace_of_the_chain() noexcept {
            walk_seen.release_now();
            walk_found.release_now();
            held_under.release_now();
            held_touched.release_now();
            held_read_ptr.release_now();
            held_read_q.release_now();
            scan_seen.release_now();
            scan_q.release_now();
            chunk_windows.release_now();
            chunk_window_places.release_now();
      }

};
inline piece04_walk_workspace_of_the_chain& piece04_walk_workspace() {

      return ::nico::made_once_per_chain::object_made_once<piece04_walk_workspace_of_the_chain, piece04_walk_workspace_of_the_chain>();

}
//// (at the start of every evaluation: every store of the walks that is sized to the pool grows to the records the
////  pool's blocks already hold, so the pool taking a block late in one evaluation is met before the next one, by the
////  sizing evaluations before the seal, never by a block taken during a later evaluation)
inline void grow_the_walks_with_the_pool() {

      piece04_walk_workspace_of_the_chain& ws = piece04_walk_workspace();
      const std::size_t n_pool = state_of_this_thread().pool.capacity();
      ws.walk_seen.ensure(n_pool, true, "piece04 walk_seen");
      ws.walk_found.ensure(n_pool, false, "piece04 walk_found");
      ws.held_under.ensure(n_pool, true, "piece04 held_under");
      ws.held_touched.ensure(n_pool, false, "piece04 held_touched");
      ws.scan_seen.ensure(n_pool, true, "piece04 scan_seen");
      ws.scan_q.ensure(n_pool, false, "piece04 scan_q");

}
//// (the operations under closing k and k itself, each once, given to visit; marks given back cleared)
template <typename Visit>
inline void walk_the_operations_under(const long k,
                                      const Visit& visit) {

      piece04_walk_workspace_of_the_chain& ws = piece04_walk_workspace();
      records_on_large_pages<operation>& pool = state_of_this_thread().pool;
      const std::size_t n_pool = pool.capacity();
      ws.walk_seen.ensure(n_pool, true, "piece04 walk_seen");
      ws.walk_found.ensure(n_pool, false, "piece04 walk_found");
      char* const seen = ws.walk_seen.data;
      long* const found = ws.walk_found.data;
      std::size_t n_found = 0;
      found[n_found++] = k;
      seen[k] = 1;
      for (std::size_t next = 0; next < n_found; next++) {
            const long j = found[next];
            const operation& x = pool[j];
            visit(x, j);
            for (int i = 0; i < x.n_operands; i++) {
                  const operand& o = x.operands[i];
                  if (o.kind != held_operation || o.operation < 0 || seen[o.operation] != 0) continue;
                  seen[o.operation] = 1;
                  found[n_found++] = o.operation;
            }
      }
      for (std::size_t idx = 0; idx < n_found; idx++) seen[found[idx]] = 0;

}
inline bool a_closing_can_be_held(const operation& c,
                                  const long k,
                                  const double seed) {

      const state_of_the_thread& s = state_of_this_thread();
      if (s.inside != 0 || !evaluation_runs() || s.reverse_ran || !chunking_is_on() || seed == 0.0) {
            return false;
      }
      if (c.one_piece || c.folds || c.selects_one_row || c.gathers || c.scans || c.multiplies_chunks || c.connected_closing != nullptr
          || c.R <= 0 || c.forward_of_the_closing == nullptr || c.reverse_of_the_closing == nullptr) return false;
      if (held_closings_of_this_evaluation().count == most_held_closings) return false;
      const stan::math::stack_alloc& arena = stan::math::ChainableStack::instance_->memalloc_;
      bool can = true;
      walk_the_operations_under(k, [&](const operation& x, const long) {

            //// (s9: a closing that reads a scan may be held: the closings run together run its passes once)
            for (int i = 0; i < x.n_operands; i++) {
                  const operand& o = x.operands[i];
                  if ((o.kind == cut_vars || o.kind == small_vars) && o.vars != nullptr
                      && !arena.in_stack(o.vars)) {
                        //// (v1: the vars of a buffer of the pool of the evaluation, its buffer kept from now on)
                        const long span = o.cols > 1 ? o.leading * (o.cols - 1) + o.rows : o.rows;
                        if (vars_are_in_the_pool_of_the_evaluation(o.vars)) {
                              a_pointer_is_bound(o.vars);
                        } else if (!vars_are_deserializer_parameters(o.vars, span > 0 ? span : 1L)) {
                              can = false;
                        }
                  }
            }

      });
      return can;

}
__attribute__((noinline)) inline stan::math::var node_recorded_in_the_ring(
    const int name,
    const operand_of_a_node& a,
    const operand_of_a_node& b);
inline void run_the_held_closings_impl(const bool may_step);
inline void run_the_held_closings();
inline bool closing_reads_the_nuisance_block(const long k) {

      const stan::math::internal::nicostan_nuisance_block_t* const block
          = stan::math::internal::nicostan_nuisance_block;
      bool reads = false;
      walk_the_operations_under(k, [&](const operation& x, const long) {
            if (reads) return;
            if (x.reads_the_nuisance_block) {
                  reads = true;
                  return;
            }
            if (block == nullptr || block->gradient == nullptr) return;
            for (int i = 0; i < x.n_operands; i++) {
                  const operand& o = x.operands[i];
                  if (o.kind == cut_numbers_with_adjoints && o.adjoints >= block->gradient
                      && o.adjoints < block->gradient + block->size) {
                        reads = true;
                        return;
                  }
            }
      });
      return reads;

}
inline bool vec_collapse_record_or_consume_closing(const long k,
                                                   const double seed,
                                                   stan::math::var& out);
inline stan::math::var vec_collapse_eval_held_row(const long dep_op,
                                                  const long row);
inline bool vec_collapse_has_planned_next_loop(const long R) noexcept;
inline void vec_collapse_note_rec_start(const void* vec_data,
                                        const long R) noexcept;
inline void vec_collapse_note_recurrence_failed(const void* vec_data,
                                                const long R,
                                                const long held_op);
inline void vec_collapse_update_probe_held_op(const void* vec_obj,
                                              const long held_op) noexcept;
inline void vec_collapse_note_owned_by_other_path(const void* vec_obj, long R, long held_op, bool is_row_zero);
inline void vec_collapse_throw_if_recurrence_owner_failed(const void* vec_obj,
                                                          long R);
inline void vec_collapse_disarm_clean() noexcept;
inline void vec_collapse_set_caller_anchor(const std::uintptr_t anchor) noexcept;
inline bool vec_collapse_has_probe_for(const void* vec_data, long R) noexcept;
inline bool vec_collapse_is_held_array_target(const std::vector<stan::math::var_value<double>>& x) noexcept;
__attribute__((noinline)) inline bool vec_collapse_arm_array_at_row(std::vector<stan::math::var_value<double>>& x,
                                          const stan::math::var_value<double>& y,
                                          const long start_row);
inline bool vec_collapse_write_array_row(std::vector<stan::math::var_value<double>>& x,
                                         const stan::math::var_value<double>& y,
                                         const long i);
//// (the value of closing k asked by the model, its seed given: held, a handle; else run now, as before)
inline stan::math::var value_of_a_closing(const long k,
                                          const double seed) {

      {
            stan::math::var fused_out;
            if (vec_collapse_record_or_consume_closing(k, seed, fused_out)) return fused_out;
      }
      const operation& c = state_of_this_thread().pool[k];
      if (!a_closing_can_be_held(c, k, seed)) {
            //// (the closings held before it and still pending run first)
            held_closings_of_the_thread& pending = held_closings_of_this_evaluation();
            for (int i = 0; i < pending.count; i++) {
                  if (pending.held[i].made == nullptr) {
                        run_the_held_closings_impl(false);
                        break;
                  }
            }
            if (seed == 0.0 && closing_reads_the_nuisance_block(k)) {
                  off_tls_aux_tables& aux_c = off_tls_aux();
                  if (aux_c.clm1_has_later_grad_reader == false
                      && aux_c.earliest_closing_reading_block == -1
                      && clm1_at_top_level_main_tape()) {
                        aux_c.earliest_closing_reading_block = k;
                  }
                  aux_c.clm1_has_later_grad_reader = true;
            }
            state_of_this_thread().pool[k].seed_of_the_closing = seed;
            const double value = run_the_closing(k, seed, -1);
            return stan::math::var(new closing_node(value, k, seed));
      }
      held_closings_of_the_thread& h = held_closings_of_this_evaluation();
      const int index = h.count++;
      h.held[index].k = k;
      h.held[index].seed = seed;
      h.held[index].made = nullptr;
      operand_of_a_node a;
      a.is_a_number = true;
      a.number = static_cast<double>(index);
      operand_of_a_node b;
      b.is_a_number = true;
      b.number = 0.0;
      return node_recorded_in_the_ring(name_of_a_held_closing, a, b);

}
//// (is the handle a node of the ring that holds a closing held back in this evaluation and not run yet)
inline bool node_is_a_held_closing(const std::uintptr_t handle) {

      if ((handle & 3) != 3) return false;
      ring_of_the_thread& ring = ring_of_this_thread();
      if (ring.nodes.empty()) return false;
      const long q = sequence_of_a_handle(handle);
      const node_of_the_ring& node = ring.nodes[place_in_the_ring(q)];
      return node.sequence == q && node.name == name_of_a_held_closing && node.made == nullptr;

}
//// (the closings run together: each one's place in the pool, where its operands start among the operation's,
////  its seed and its value; its own operands kept while the operation runs)
struct closings_run_together {

      int count = 0;
      operation* ops[most_held_closings];
      long k[most_held_closings];
      int first_operand[most_held_closings];
      double seed[most_held_closings];
      double value[most_held_closings];
      operand kept[max_operands];

};
inline closings_run_together& together_of(const operation& op) {

      closings_run_together* t = nullptr;
      std::memcpy(&t, op.call_object, sizeof(t));
      return *t;

}
//// (closing m given its operands as the operation of them all holds them in this chunk: where the plan bound
////  them, their rows and their copies)
inline operation& a_closing_of_them(operation& all,
                                    const closings_run_together& t,
                                    const int m) {

      operation& c = *t.ops[m];
      c.seed_of_the_closing = t.seed[m];
      for (int j = 0; j < c.n_operands; j++) {
            const int i = t.first_operand[m] + j;
            c.operands[j] = all.operands[i];
            if (j < operands_in_the_first_lines) {
                  c.columns_in_the_plan[j] = i < operands_in_the_first_lines ? all.columns_in_the_plan[i]
                                                                             : all.operands[i].column_in_the_plan;
                  c.helds_in_the_plan[j] = i < operands_in_the_first_lines ? all.helds_in_the_plan[i]
                                                                           : all.operands[i].held_in_the_plan;
            }
      }
      c.rows = all.rows;
      c.count_of_the_rows = all.count_of_the_rows;
      c.first_of_its_rows = all.first_of_its_rows;
      return c;

}
inline double forward_of_closings_together(operation& op,
                                           const long b,
                                           const long n) {

      closings_run_together& t = together_of(op);
      for (int m = 0; m < t.count; m++) {
            operation& c = a_closing_of_them(op, t, m);
            c.first_row_of_the_chunk = b;
            c.check_ordinal_of_the_chunk = 0;
            //// (cut MF1 (iv): a member whose chunk's checks failed adds 0 and skips its reverse of this chunk;
            ////  t.value is not read before the members' kept failures are thrown after the together run)
            double value_of_the_chunk = 0.0;
            (void)forward_of_the_closing_in_stocks_order(c, b, n, value_of_the_chunk);
            t.value[m] += value_of_the_chunk;
      }
      return 0.0;

}
inline void reverse_of_closings_together(operation& op,
                                         const long b,
                                         const long n,
                                         const double) {

      closings_run_together& t = together_of(op);
      for (int m = 0; m < t.count; m++) {
            operation& c = a_closing_of_them(op, t, m);
            if (c.its_chunk_failed_a_check) continue;
            c.reverse_of_the_closing(c, b, n, t.seed[m]);
      }

}
//// (every pending closing run: those of the same rows whose operations meet together, each other alone; each
////  one's node made)
inline void run_the_held_closings_impl(const bool may_step) {

      off_tls_aux_tables& aux_h = off_tls_aux();
      held_closings_of_the_thread& h = aux_h.held_closings;
      state_of_the_thread& st_h = state_of_this_thread();
      records_on_large_pages<operation>& pool = st_h.pool;
      const bool can_step = may_step && aux_h.clm1_has_later_grad_reader == false
                            && st_h.inside == 0 && clm1_at_top_level_main_tape()
                            && aux_h.c09_seeded_pass_of_the_evaluation != st_h.evaluations
                            && aux_h.c09_undo_of_the_probe_of_the_evaluation != st_h.evaluations;
      //// (cut R0C: the tables of the held closings, most_held_closings = 32 each, are made only while a chunk holds more
      ////  than their 32 elements, the rule's bound min(48, chunk_size - 1), each under its own test of it; else a stop
      ////  that names the chunk)
      static_assert(most_held_closings == 32, "the held closings run together are at most 32");
      if (!(::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(32L))) {
            throw std::logic_error("auto-chunking: run_the_held_closings' tables of 32 closings are made only while a chunk "
                                   "holds more than 32 elements; this chunk holds "
                                   + std::to_string(::nico::auto_chunking::chunk_size_of_the_model()));
      }
      if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(32L)) {
      std::array<int, 32> pending;  //// (run_the_held_closings: the closings not yet made)
      int n = 0;
      for (int i = 0; i < h.count; i++) {
            if (h.held[i].made == nullptr) pending[n++] = i;
      }
      if (n == 0) return;
      if (n == 1 && !reports()) {
            held_closing& one = h.held[pending[0]];
            pool[one.k].seed_of_the_closing = one.seed;
            double value = 0.0;
            {
                  const clm1_piece03_step_scope step_scope(can_step);
                  value = run_the_closing(one.k, one.seed, -1);
            }
            one.made = new closing_node(value, one.k, one.seed);
            return;
      }
      //// (the closings under each operation, one bit each)
      piece04_walk_workspace_of_the_chain& ws = piece04_walk_workspace();
      const std::size_t n_pool = pool.capacity();
      ws.held_under.ensure(n_pool, true, "piece04 held_under");
      ws.held_touched.ensure(n_pool, false, "piece04 held_touched");
      unsigned* const under = ws.held_under.data;
      long* const touched = ws.held_touched.data;
      std::size_t n_touched = 0;
      std::size_t n_read_vectors = 0;
      const auto push_read_vector = [&](const void* const ptr, const int q_idx) {
            ws.held_read_ptr.ensure(n_read_vectors + 1U, false, "piece04 held_read_ptr");
            ws.held_read_q.ensure(n_read_vectors + 1U, false, "piece04 held_read_q");
            ws.held_read_ptr.data[n_read_vectors] = ptr;
            ws.held_read_q.data[n_read_vectors] = q_idx;
            ++n_read_vectors;
      };
      unsigned closings_reading_block_mask = 0u;
      const stan::math::internal::nicostan_nuisance_block_t* const block_clm1
          = stan::math::internal::nicostan_nuisance_block;
      for (int q = 0; q < n; q++) {
            walk_the_operations_under(h.held[pending[q]].k, [&](const operation& x, const long j) {

                  if (under[j] == 0u) touched[n_touched++] = j;
                  under[j] |= 1u << q;
                  if (x.reads_the_nuisance_block) {
                        closings_reading_block_mask = closings_reading_block_mask | (1u << q);
                  }
                  if (x.reads_the_nuisance_block && x.nuisance_values != nullptr) {
                        push_read_vector(x.nuisance_values, q);
                  }
                  for (int i = 0; i < x.n_operands; i++) {
                        const operand& o = x.operands[i];
                        const void* first = nullptr;
                        if (o.kind == cut_vars) first = o.vars;
                        if (o.kind == cut_numbers || o.kind == cut_numbers_with_adjoints) first = o.numbers;
                        if (o.kind == cut_numbers_with_adjoints && block_clm1 != nullptr && block_clm1->gradient != nullptr
                            && o.adjoints >= block_clm1->gradient
                            && o.adjoints < block_clm1->gradient + block_clm1->size) {
                              closings_reading_block_mask = closings_reading_block_mask | (1u << q);
                        }
                        if (first != nullptr) push_read_vector(first, q);
                  }

            });
      }
      //// (closings q and g read the same cut vector)
      const auto read_the_same_vector = [&](const int q,
                                            const int g) {

            for (std::size_t ai = 0; ai < n_read_vectors; ai++) {
                  if (ws.held_read_q.data[ai] != q) continue;
                  const void* const ap = ws.held_read_ptr.data[ai];
                  for (std::size_t bi = 0; bi < n_read_vectors; bi++) {
                        if (ws.held_read_q.data[bi] == g && ws.held_read_ptr.data[bi] == ap) return true;
                  }
            }
            return false;

      };
      //// (groups: a pending closing joins the first group of the same rows that it meets)
      if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(32L)) {
      std::array<int, 32> group_of;  //// (run_the_held_closings: each closing's group)
      if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(32L)) {
      std::array<unsigned, 32> members;  //// (run_the_held_closings: the members of each group)
      if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(32L)) {
      std::array<int, 32> operands_of;  //// (run_the_held_closings: the operands of each closing)
      for (int q = 0; q < n; q++) {
            group_of[q] = q;
            members[q] = 1u << q;
            operands_of[q] = pool[h.held[pending[q]].k].n_operands;
      }
      for (int q = 0; q < n; q++) {
            const operation& c = pool[h.held[pending[q]].k];
            //// (cut PL2, cdb946f3's FASTER WAY: a closing with stock's plain LOG_ZERO return is scanned once a call,
            ////  here. One whose deciding operands meet it (1) or are held (-1) decides in run_the_closing alone: it joins
            ////  no group, and its operand count past max_operands makes every later closing pass it at the first test)
            if (c.meets_a_whole_call_return_of_the_closing != nullptr && c.meets_a_whole_call_return_of_the_closing(c) != 0) {
                  operands_of[q] = max_operands + 1;
                  continue;
            }
            for (int g = 0; g < q; g++) {
                  if (group_of[g] != g) continue;
                  const operation& d = pool[h.held[pending[g]].k];
                  if (d.R != c.R || operands_of[g] + c.n_operands > max_operands) continue;
                  //// (an operation under closing q and under a closing of the group: never together)
                  bool share = false;
                  for (std::size_t ti = 0; ti < n_touched; ti++) {
                        const long j = touched[ti];
                        if ((under[j] & members[g]) != 0u && (under[j] & (1u << q)) != 0u) {
                              share = true;
                              break;
                        }
                  }
                  //// (s9: closings that share an operation run together: the shared operations once)
                  bool meet = share;
                  for (int m = 0; !meet && m < n; m++) {
                        if ((members[g] & (1u << m)) != 0u) meet = read_the_same_vector(q, m);
                  }
                  if (!meet) continue;
                  group_of[q] = g;
                  members[g] |= 1u << q;
                  operands_of[g] += c.n_operands;
                  break;
            }
      }
      for (std::size_t ti = 0; ti < n_touched; ti++) under[touched[ti]] = 0u;
      int last_block_g = -1;
      for (int g = 0; g < n; g++) {
            if (group_of[g] == g && (members[g] & closings_reading_block_mask) != 0u) {
                  last_block_g = g;
            }
      }
      long together = 0;
      for (int g = 0; g < n; g++) {
            if (group_of[g] != g) continue;
            if (members[g] == (1u << g)) {
                  held_closing& one = h.held[pending[g]];
                  double value = 0.0;
                  {
                        const clm1_piece03_step_scope step_scope(can_step && g == last_block_g);
                        value = run_the_closing(one.k, one.seed, -1);
                  }
                  one.made = new closing_node(value, one.k, one.seed);
                  continue;
            }
            //// (one operation over the operands of them all; each closing bound as a closing is)
            if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(32L)) {
            closings_run_together t_local;  //// (run_the_held_closings: the closings of this group, five tables of 32)
            closings_run_together* t = &t_local;
            if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(32L)) {
            std::array<int, 32> held_idx;  //// (run_the_held_closings: each closing's place among the held)
            const long place = next_operation();
            operation& all = state_of_this_thread().pool[place];
            const operation& first = pool[h.held[pending[g]].k];
            all.name = static_cast<int>(::nico::chunked_var::call::of_sum);
            all.propto = false;
            all.reads_the_nuisance_block = false;
            all.gathers = false;
            all.source = 0;
            all.source_rows_of = nullptr;
            all.folds = false;
            all.selects_one_row = false;
            all.scans = false;
            all.rows = nullptr;
            all.n_operands = 0;
            for (int q = g; q < n; q++) {
                  if ((members[g] & (1u << q)) == 0u) continue;
                  const int idx_h = pending[q];
                  operation& c = pool[h.held[idx_h].k];
                  const int m = t->count++;
                  held_idx[m] = idx_h;
                  t->ops[m] = &c;
                  t->k[m] = h.held[idx_h].k;
                  t->seed[m] = h.held[idx_h].seed;
                  t->value[m] = 0.0;
                  t->first_operand[m] = all.n_operands;
                  for (int j = 0; j < c.n_operands; j++) {
                        t->kept[all.n_operands] = c.operands[j];
                        all.operands[all.n_operands++] = c.operands[j];
                  }
            }
            all.R = first.R;
            all.one_piece = false;
            all.whole = nullptr;
            all.part = nullptr;
            all.replay = nullptr;
            all.forward_of_the_closing = &forward_of_closings_together;
            all.reverse_of_the_closing = &reverse_of_closings_together;
            std::memcpy(all.call_object, &t, sizeof(t));
            size_the_workspace(all, 0, 0);
            {
                  connected_workspace_scope scope;
                  const bool prev_cg = off_tls_aux().closing_has_gather;
                  off_tls_aux().closing_has_gather = true;
                  //// (each closing's workspace at the most rows a chunk of a closing has: cut MW1, a closing's chunk is
                  ////  his calculator's bytes over its row's bytes, never more rows than the model's chunk of them)
                  const long rows = rows_bound_at(std::min(all.R, chunk_size_of(all.R)));
                  for (int m = 0; m < t->count; m++) {
                        operation& c = *t->ops[m];
                        size_the_workspace(c, c.small_values.rows(), rows);
                        bind_the_connected_workspace(c, c.workspace_rows);
                        //// (cut MF1 (ii): each member's checks keep their failure in the member's own record)
                        clear_the_kept_failure_of_a_check(c);
                  }
                  off_tls_aux().closing_has_gather = prev_cg;
                  //// (cut SD1: each member's reverse takes its one seed at every chunk, so its one-number operands keep
                  ////  their partials seed-free and take the seed once after the last chunk)
                  const one_numbers_wait_for_the_seed_in_this_pass one_numbers_of_the_members(t->ops, t->count);
                  //// (cut GLM1 b: each member's value made once from its chunks' sum, below)
                  const the_value_is_made_once_in_this_call values_of_the_members_made_once(t->ops, t->count);
                  {
                        const clm1_piece03_step_scope step_scope(can_step && g == last_block_g);
                        (void)run_the_closing(place, 1.0, -1);
                  }
                  //// (cut MF1 (ii): stock runs the model's functions one after another, so the first member, in the
                  ////  model's order m, with a kept failure throws it)
                  for (int m = 0; m < t->count; m++) throw_the_kept_failure_of_a_check(*t->ops[m]);
                  for (int m = 0; m < t->count; m++) give_the_one_numbers_their_seed(*t->ops[m], t->seed[m]);
            }
            for (int m = 0; m < t->count; m++) {
                  operation& c = *t->ops[m];
                  for (int j = 0; j < c.n_operands; j++) {
                        c.operands[j] = t->kept[t->first_operand[m] + j];
                        if (j < operands_in_the_first_lines) {
                              c.columns_in_the_plan[j] = nullptr;
                              c.helds_in_the_plan[j] = nullptr;
                        }
                  }
                  c.rows = nullptr;
                  c.count_of_the_rows = nullptr;
                  //// (cut ME1: a mean's closing gives its whole sequential sum, divided by R once here, stock's a.mean())
                  // const double value_of_it
                  //     = c.name == static_cast<int>(::nico::chunked_var::call::of_mean) ? t->value[m] / static_cast<double>(c.R)
                  //                                                                        : t->value[m];
                  //// (cut GLM1: a member whose stock value has terms made once over all N, given its chunks' sum)
                  const double sum_of_its_chunks
                      = c.name == static_cast<int>(::nico::chunked_var::call::of_mean) ? t->value[m] / static_cast<double>(c.R)
                                                                                         : t->value[m];
                  const double value_of_it = c.value_made_once_of_the_closing != nullptr
                      ? c.value_made_once_of_the_closing(c, sum_of_its_chunks)
                      : sum_of_its_chunks;
                  h.held[held_idx[m]].made = new closing_node(value_of_it, t->k[m], t->seed[m]);
            }
            together += t->count;
            }
            }
      }
      if (reports() && state_of_this_thread().evaluations == 2) {
            std::fprintf(stderr, "HELD CLOSINGS: %d run, %ld of them together with another over the same rows\n",
                         n, together);
      }
      }
      }
      }
      }

}
inline void run_the_held_closings() {

      run_the_held_closings_impl(true);

}
inline stan::math::vari* vari_of_a_held_closing(const long index) {

      held_closings_of_the_thread& h = off_tls_aux().held_closings;
      if (h.evaluation != state_of_this_thread().evaluations || index < 0 || index >= h.count) {
            throw std::logic_error("auto-chunking: a closing held in an evaluation that ended");
      }
      if (h.held[index].made == nullptr) run_the_held_closings();
      return h.held[index].made;

}

//// ---- An operation made whole for Stan's own code through one closing ------------------------------------
//// (the values of all the rows of each operation it reads, run by the engine, one after the other, and the
////  adjoints Stan's vars of those rows got)
struct whole_vector_of_a_closing {

      double* values;
      double* adjoints;
      long rows;

};
inline double forward_of_a_whole_vector(operation& op,
                                        const long b,
                                        const long n) {

      const auto& w = **reinterpret_cast<whole_vector_of_a_closing* const*>(op.call_object);
      for (int j = 0; j < op.n_operands; j++) {
            const double* const values = column_of(op, j, b, n, true);
            std::copy(values, values + n, w.values + j * w.rows + b);
      }
      return 0.0;

}
inline void reverse_of_a_whole_vector(operation& op,
                                      const long b,
                                      const long n,
                                      const double seed) {

      const auto& w = **reinterpret_cast<whole_vector_of_a_closing* const*>(op.call_object);
      Eigen::Map<Eigen::Array<double, -1, 1>> g(op.scratch.col(0).data(), n);
      for (int j = 0; j < op.n_operands; j++) {
            const double* const adjoints = w.adjoints + j * w.rows + b;
            for (long i = 0; i < n; i++) g.coeffRef(i) = seed * adjoints[i];
            give(op, j, b, n, 1.0, g);
      }

}
//// (on the tape before the vars of the rows: reached at the reverse after everything that read them, it
////  takes their adjoints and runs the closing's reverse once)
class node_of_a_whole_vector final : public stan::math::vari {

      const long operation_;
      const stan::math::var_value<double>* const vars_;
      const long count_;
      const long evaluation_;

 public:
      node_of_a_whole_vector(
          const long operation,
          const stan::math::var_value<double>* vars,
          const long count)
          : stan::math::vari(0.0),
            operation_(operation),
            vars_(vars),
            count_(count),
            evaluation_(state_of_this_thread().evaluations) {}
      void chain() final {

            state_of_the_thread& st = state_of_this_thread();
            if (evaluation_ != st.evaluations || operation_ < 0 || operation_ >= st.taken) {
                  return;
            }
            before_the_first_reverse();
            vec_collapse_check_handed_owners_after_seal(stan::math::ChainableStack::instance_);
            st.reverse_ran = true;
            operation& op = st.pool[operation_];
            const auto& w = **reinterpret_cast<whole_vector_of_a_closing* const*>(op.call_object);
            //// (cut SA1 b, as NL2: a loop chunk's seeded pass never runs a closing of an operation taken before the chunk:
            ////  it is not run, and a non-zero adjoint of its vars is noted for the slot the pass seeds)
            if (__builtin_expect(off_tls_aux().c09_seeded_pass_of_the_evaluation == st.evaluations, 0)
                && operation_ < off_tls_aux().c09_pool_at_open) {
                  for (long i = 0; i < count_; i++) {
                        if (vars_[i].vi_->adj_ != 0.0) {
                              off_tls_aux().c09_seeded_pass_reached_an_array = true;
                              break;
                        }
                  }
                  return;
            }
            bool any = false;
            for (long i = 0; i < count_; i++) {
                  w.adjoints[i] = vars_[i].vi_->adj_;
                  any = any || w.adjoints[i] != 0.0;
            }
            if (any) {
                  (void)run_the_closing(
                      operation_,
                      1.0,
                      -1);
            }

      }

};
struct the_chunk_win_val_buf_of_the_chain {};
struct the_chunk_win_adj_buf_of_the_chain {};
inline double* chunk_win_val_buf_of_the_chain(const long need) {
      return ::nico::made_once_per_chain::vector_of_the_chain<
          double,
          the_chunk_win_val_buf_of_the_chain>(need).data();
}
inline double* chunk_win_adj_buf_of_the_chain(const long need) {
      return ::nico::made_once_per_chain::vector_of_the_chain<
          double,
          the_chunk_win_adj_buf_of_the_chain>(need).data();
}
//// (a single-chunk window of a cut deferred operation: forward and reverse run strictly one chunk [b, b + n)
////  into reusable per-thread chunk buffers, never materializing all R rows at once)
inline double forward_of_a_chunk_window(operation& op,
                                        const long b,
                                        const long n) {

      if (closing_has_adjoints_now_of_this_chain()) return 0.0;
      //// (op is strictly a single-chunk window [0, op.R) with op.one_piece == true, op.R <= chunk_size; b is chunk-local 0)
      if (!op.one_piece || b != 0 || n > op.R) {
            throw std::logic_error("auto-chunking: chunk window buffer indexed outside single-chunk local range");
      }
      double* const buf = chunk_win_val_buf_of_the_chain(op.R);
      const double* const values = column_of(op, 0, 0, n, true);
      std::copy(values, values + n, buf);
      return 0.0;

}
inline void reverse_of_a_chunk_window(operation& op,
                                      const long b,
                                      const long n,
                                      const double seed) {

      if (!adjoints_go_to(op, 0)) return;
      if (!op.one_piece || b != 0 || n > op.R) {
            throw std::logic_error("auto-chunking: chunk window adjoint buffer indexed outside single-chunk local range");
      }
      double* const adjoints = chunk_win_adj_buf_of_the_chain(op.R);
      if (seed != 1.0) {
            for (long i = 0; i < n; i++) adjoints[i] *= seed;
      }
      add_into_the_operand_ptr(op, 0, 0, n, adjoints);

}
inline double forward_of_a_chunk_window_batch(operation& op,
                                              const long b,
                                              const long n) {

      if (closing_has_adjoints_now_of_this_chain()) return 0.0;
      if (!op.one_piece || b != 0 || n > op.R) {
            throw std::logic_error("auto-chunking: batch chunk window buffer indexed outside single-chunk local range");
      }
      const int m = op.n_operands;
      const std::size_t stride = static_cast<std::size_t>(op.R);
      const std::size_t need = static_cast<std::size_t>(m) * stride;
      double* const buf = chunk_win_val_buf_of_the_chain(static_cast<long>(need));
      for (int j = 0; j < m; j++) {
            const double* const values = column_of(op, j, 0, n, true);
            std::copy(values, values + n, buf + static_cast<std::size_t>(j) * stride);
      }
      return 0.0;

}
inline void reverse_of_a_chunk_window_batch(operation& op,
                                            const long b,
                                            const long n,
                                            const double seed) {

      if (!op.one_piece || b != 0 || n > op.R) {
            throw std::logic_error("auto-chunking: batch chunk window adjoint buffer indexed outside single-chunk local range");
      }
      const int m = op.n_operands;
      const std::size_t stride = static_cast<std::size_t>(op.R);
      double* const base = chunk_win_adj_buf_of_the_chain(static_cast<long>(static_cast<std::size_t>(m) * stride));
      for (int j = 0; j < m; j++) {
            double* const adjoints = base + static_cast<std::size_t>(j) * stride;
            bool any_j = false;
            for (long i = 0; i < n; i++) {
                  if (adjoints[i] != 0.0) { any_j = true; break; }
            }
            if (any_j && adjoints_go_to(op, j)) {
                  if (seed != 1.0) {
                        for (long i = 0; i < n; i++) adjoints[i] *= seed;
                  }
                  add_into_the_operand_ptr(op, j, 0, n, adjoints);
            }
      }

}
class node_of_a_chunk_window final : public stan::math::vari {

      const long operation_;
      const stan::math::var_value<double>* const vars_;
      const long count_;
      const long evaluation_;

 public:
      node_of_a_chunk_window(
          const long operation,
          const stan::math::var_value<double>* vars,
          const long count)
          : stan::math::vari(0.0),
            operation_(operation),
            vars_(vars),
            count_(count),
            evaluation_(state_of_this_thread().evaluations) {}
      void chain() final {

            state_of_the_thread& st = state_of_this_thread();
            if (evaluation_ != st.evaluations || operation_ < 0 || operation_ >= st.taken) {
                  return;
            }
            before_the_first_reverse();
            vec_collapse_check_handed_owners_after_seal(stan::math::ChainableStack::instance_);
            st.reverse_ran = true;
            //// (cut SA1 b, as NL2: a loop chunk's seeded pass never runs a closing of an operation taken before the chunk:
            ////  it is not run, and a non-zero adjoint of its vars is noted for the slot the pass seeds)
            if (__builtin_expect(off_tls_aux().c09_seeded_pass_of_the_evaluation == st.evaluations, 0)
                && operation_ < off_tls_aux().c09_pool_at_open) {
                  for (long i = 0; i < count_; i++) {
                        if (vars_[i].vi_->adj_ != 0.0) {
                              off_tls_aux().c09_seeded_pass_reached_an_array = true;
                              break;
                        }
                  }
                  return;
            }
            double* const buf = chunk_win_adj_buf_of_the_chain(count_);
            bool any = false;
            for (long i = 0; i < count_; i++) {
                  const double a = vars_[i].vi_->adj_;
                  buf[i] = a;
                  any = any || a != 0.0;
            }
            if (any) {
                  (void)run_the_closing(
                      operation_,
                      1.0,
                      -1);
            }

      }

};
class node_of_a_chunk_window_batch final : public stan::math::vari {

      const long operation_;
      const stan::math::var_value<double>* const vars_;
      const int n_ops_;
      const long count_;
      const long evaluation_;

 public:
      node_of_a_chunk_window_batch(
          const long operation,
          const stan::math::var_value<double>* vars,
          const int n_ops,
          const long count)
          : stan::math::vari(0.0),
            operation_(operation),
            vars_(vars),
            n_ops_(n_ops),
            count_(count),
            evaluation_(state_of_this_thread().evaluations) {}
      void chain() final {

            state_of_the_thread& st = state_of_this_thread();
            if (evaluation_ != st.evaluations || operation_ < 0 || operation_ >= st.taken) {
                  return;
            }
            before_the_first_reverse();
            vec_collapse_check_handed_owners_after_seal(stan::math::ChainableStack::instance_);
            st.reverse_ran = true;
            //// (cut SA1 b, as NL2: a loop chunk's seeded pass never runs a closing of an operation taken before the chunk:
            ////  it is not run, and a non-zero adjoint of its vars is noted for the slot the pass seeds)
            if (__builtin_expect(off_tls_aux().c09_seeded_pass_of_the_evaluation == st.evaluations, 0)
                && operation_ < off_tls_aux().c09_pool_at_open) {
                  const std::size_t all_of_its_vars = static_cast<std::size_t>(n_ops_) * static_cast<std::size_t>(count_);
                  for (std::size_t idx = 0; idx < all_of_its_vars; idx++) {
                        if (vars_[idx].vi_->adj_ != 0.0) {
                              off_tls_aux().c09_seeded_pass_reached_an_array = true;
                              break;
                        }
                  }
                  return;
            }
            const std::size_t total = static_cast<std::size_t>(n_ops_) * static_cast<std::size_t>(count_);
            double* const buf = chunk_win_adj_buf_of_the_chain(static_cast<long>(total));
            bool any = false;
            for (std::size_t idx = 0; idx < total; idx++) {
                  const double a = vars_[idx].vi_->adj_;
                  buf[idx] = a;
                  any = any || a != 0.0;
            }
            if (any) {
                  (void)run_the_closing(
                      operation_,
                      1.0,
                      -1);
            }

      }

};
inline std::size_t chunk_window_hash(const long k,
                                     const long b,
                                     const std::size_t mask) {

      std::uint64_t h = (static_cast<std::uint64_t>(k) * 0x9e3779b97f4a7c15ULL)
          ^ (static_cast<std::uint64_t>(b) * 0xbf58476d1ce4e5b9ULL);
      h ^= h >> 30;
      return static_cast<std::size_t>(h) & mask;

}
inline stan::math::var* lookup_chunk_window_entry(const long eval_id,
                                                  const long k,
                                                  const long b) {

      piece04_walk_workspace_of_the_chain& ws = piece04_walk_workspace();
      if (ws.chunk_windows_eval != eval_id || ws.chunk_windows.data == nullptr || ws.chunk_window_n_places == 0) {
            return nullptr;
      }
      //// (the window of (k, b) by its place in the table, O(1); its vars nullptr once a flushed chunk gave its nodes
      ////  back, so the window is made again)
      const std::size_t mask = ws.chunk_window_n_places - 1U;
      for (std::size_t place = chunk_window_hash(k, b, mask); ws.chunk_window_places.data[place] != 0;
           place = (place + 1U) & mask) {
            const auto& e = ws.chunk_windows.data[ws.chunk_window_places.data[place] - 1U];
            if (e.op_k == k && e.b == b) {
                  return e.vars;
            }
      }
      return nullptr;

}
inline void store_chunk_window_entry(const long eval_id,
                                     const long k,
                                     const long b,
                                     const long n,
                                     stan::math::var* const vars) {

      piece04_walk_workspace_of_the_chain& ws = piece04_walk_workspace();
      if (ws.chunk_windows_eval != eval_id) {
            ws.chunk_windows_eval = eval_id;
            ws.chunk_windows_count = 0;
            if (ws.chunk_window_n_places > 0) {
                  std::memset(ws.chunk_window_places.data, 0, ws.chunk_window_n_places * sizeof(std::size_t));
            }
      }
      //// (the windows kept in the order they were made, each new one at the end, so those a flushed chunk made are
      ////  the last ones; a window of (k, b) made again takes the place of the old one in the table)
      ws.chunk_windows.ensure(ws.chunk_windows_count + 1U, false, "piece04 chunk_windows");
      ws.chunk_windows.data[ws.chunk_windows_count++] = off_tls_aux_tables::chunk_window_entry{eval_id, k, b, n, vars};
      //// (the table regrown past half full to the smallest power of two of at least four times the windows, then every
      ////  window put in again; else only the new one)
      std::size_t first_to_put = ws.chunk_windows_count - 1U;
      if (2U * ws.chunk_windows_count > ws.chunk_window_n_places) {
            std::size_t places = 16U;
            while (places < 4U * ws.chunk_windows_count) places *= 2U;
            ws.chunk_window_places.release_now();
            ws.chunk_window_places.ensure(places, true, "piece04 chunk_window_places");
            ws.chunk_window_n_places = places;
            first_to_put = 0;
      }
      const std::size_t mask = ws.chunk_window_n_places - 1U;
      for (std::size_t idx = first_to_put; idx < ws.chunk_windows_count; idx++) {
            const auto& e = ws.chunk_windows.data[idx];
            std::size_t place = chunk_window_hash(e.op_k, e.b, mask);
            while (ws.chunk_window_places.data[place] != 0) {
                  const auto& there = ws.chunk_windows.data[ws.chunk_window_places.data[place] - 1U];
                  if (there.op_k == e.op_k && there.b == e.b) break;
                  place = (place + 1U) & mask;
            }
            ws.chunk_window_places.data[place] = idx + 1U;
      }

}
inline operand operand_of_an_operation(const long k);
inline stan::math::vari_value<double>* chunk_window_var_of_operation(const long k,
                                                                     const long i) {

      state_of_the_thread& st = state_of_this_thread();
      if (stan::math::ChainableStack::instance_ == nullptr
          || stan::math::ChainableStack::instance_->nested_var_stack_sizes_.size() != st.depth) {
            return nullptr;
      }
      const long R = st.pool[static_cast<std::size_t>(k)].R;
      if (R <= 0 || i < 0 || i >= R) return nullptr;
      const long chunk_len = std::max(1L, chunk_size_of(R));
      const long b = (i / chunk_len) * chunk_len;
      const long n = std::min(chunk_len, R - b);
      if (n <= 0) return nullptr;
      if (stan::math::var* const cached = lookup_chunk_window_entry(st.evaluations, k, b)) {
            return cached[i - b].vi_.get();
      }
      operation_is_shared(static_cast<std::uintptr_t>(k + 1));
      const operand slice_op = range_of_an_operand(operand_of_an_operation(k), b, n, 1);
      const long c = next_operation();
      operation& op = state_of_this_thread().pool[static_cast<std::size_t>(c)];
      op.name = static_cast<int>(::nico::chunked_var::call::of_to_vector);
      op.propto = false;
      op.reads_the_nuisance_block = false;
      op.n_operands = 1;
      op.operands[0] = slice_op;
      bind_a_read_of_the_nuisance_block(op.operands[0]);
      op.R = n;
      op.one_piece = true;
      op.gathers = false;
      op.source = 0;
      op.source_rows_of = nullptr;
      op.folds = false;
      op.selects_one_row = false;
      op.scans = false;
      op.rows = nullptr;
      op.whole = nullptr;
      op.part = nullptr;
      op.replay = nullptr;
      op.scratch_columns = 1;
      op.forward_of_the_closing = &forward_of_a_chunk_window;
      op.reverse_of_the_closing = &reverse_of_a_chunk_window;
      size_the_workspace(op, 0, 0);
      (void)chunk_win_val_buf_of_the_chain(n);
      (void)run_the_closing(c, 0.0, -1);
      stan::math::var* const vars = vars_kept_for_a_read(n);
      (void)new node_of_a_chunk_window(c, vars, n);
      const double* const vals = chunk_win_val_buf_of_the_chain(n);
      for (long r = 0; r < n; r++) {
            new (&vars[r]) stan::math::var(new stan::math::vari(vals[r], false));
      }
      store_chunk_window_entry(state_of_this_thread().evaluations, k, b, n, vars);
      if (c09_chunk_active_of_this_chain() != 0) {
            if (n > off_tls_aux().c09_window_rows) {
                  off_tls_aux().c09_window_rows = n;
            }
            off_tls_aux().c09_window_adds_seen = 0;
      }
      return vars[i - b].vi_.get();

}
inline bool a_closing_makes_it_whole(const operation& op);
inline bool batch_chunk_window_for_ops(const long* const op_ks,
                                       const int total_ops,
                                       const long i,
                                       const stan::math::var** const out_ptrs,
                                       long& out_b,
                                       long& out_n) {

      state_of_the_thread& st = state_of_this_thread();
      if (total_ops <= 0 || st.inside != 0 || st.reverse_ran || !chunking_is_on() || !evaluation_runs()
          || stan::math::ChainableStack::instance_ == nullptr
          || stan::math::ChainableStack::instance_->nested_var_stack_sizes_.size() != st.depth) {
            return false;
      }
      const long k0 = op_ks[0];
      if (k0 < 0 || k0 >= st.taken) return false;
      const long R = st.pool[static_cast<std::size_t>(k0)].R;
      if (R <= 0 || i < 0 || i >= R || !rows_are_cut(R)) return false;
      for (int idx = 0; idx < total_ops; idx++) {
            const long k = op_ks[idx];
            if (k < 0 || k >= st.taken) return false;
            const operation& h = st.pool[static_cast<std::size_t>(k)];
            if (h.R != R || h.recurrence >= 0 || h.scans || h.folds || h.selects_one_row
                || h.connected_closing != nullptr || h.original >= 0 || h.whole != nullptr
                || h.reads_the_nuisance_block || h.forward == &forward_of_a_parameter_column
                || (!a_closing_makes_it_whole(h) && h.forward == nullptr)) {
                  return false;
            }
      }
      const long chunk_len = std::max(1L, chunk_size_of(R));
      const long b = (i / chunk_len) * chunk_len;
      const long n = std::min(chunk_len, R - b);
      if (n <= 0) return false;
      const long eval_id = st.evaluations;
      int idx_cur = 0;
      while (idx_cur < total_ops) {
            int batch_pos[max_operands];
            long batch_ks[max_operands];
            int m = 0;
            while (idx_cur < total_ops && m < max_operands) {
                  const long k = op_ks[idx_cur];
                  if (stan::math::var* const cached = lookup_chunk_window_entry(eval_id, k, b)) {
                        out_ptrs[idx_cur] = cached;
                  } else {
                        batch_pos[m] = idx_cur;
                        batch_ks[m] = k;
                        ++m;
                  }
                  ++idx_cur;
            }
            if (m == 0) break;
            operand slices[max_operands];
            for (int j = 0; j < m; j++) {
                  const long k = batch_ks[j];
                  operation_is_shared(static_cast<std::uintptr_t>(k + 1));
                  slices[j] = range_of_an_operand(operand_of_an_operation(k), b, n, 1);
            }
            const long c = next_operation();
            operation& op = state_of_this_thread().pool[static_cast<std::size_t>(c)];
            op.name = static_cast<int>(::nico::chunked_var::call::of_to_vector);
            op.propto = false;
            op.reads_the_nuisance_block = false;
            op.n_operands = m;
            for (int j = 0; j < m; j++) {
                  op.operands[j] = slices[j];
                  bind_a_read_of_the_nuisance_block(op.operands[j]);
            }
            op.R = n;
            op.one_piece = true;
            op.gathers = false;
            op.source = 0;
            op.source_rows_of = nullptr;
            op.folds = false;
            op.selects_one_row = false;
            op.scans = false;
            op.rows = nullptr;
            op.whole = nullptr;
            op.part = nullptr;
            op.replay = nullptr;
            op.scratch_columns = 1;
            op.forward_of_the_closing = &forward_of_a_chunk_window_batch;
            op.reverse_of_the_closing = &reverse_of_a_chunk_window_batch;
            size_the_workspace(op, 0, 0);
            const std::size_t total = static_cast<std::size_t>(m) * static_cast<std::size_t>(n);
            (void)chunk_win_val_buf_of_the_chain(static_cast<long>(total));
            (void)run_the_closing(c, 0.0, -1);
            stan::math::var* const vars = vars_kept_for_a_read(static_cast<long>(total));
            (void)new node_of_a_chunk_window_batch(c, vars, m, n);
            const double* const vals = chunk_win_val_buf_of_the_chain(static_cast<long>(total));
            for (std::size_t u = 0; u < total; u++) {
                  new (&vars[u]) stan::math::var(new stan::math::vari(vals[u], false));
            }
            for (int j = 0; j < m; j++) {
                  stan::math::var* const col_vars
                      = vars + static_cast<std::size_t>(j) * static_cast<std::size_t>(n);
                  out_ptrs[batch_pos[j]] = col_vars;
                  store_chunk_window_entry(eval_id, batch_ks[j], b, n, col_vars);
            }
      }
      out_b = b;
      out_n = n;
      return true;

}
inline bool a_closing_makes_it_whole(const operation& op) {

      const state_of_the_thread& s = state_of_this_thread();
      if (s.inside != 0 || !evaluation_runs() || s.reverse_ran || !chunking_is_on()) return false;
      if (op.name < 0 || op.R <= 0 || op.scans || op.recurrence >= 0 || op.connected_closing != nullptr
          || op.reads_the_nuisance_block) return false;
      for (int j = 0; j < op.n_operands; j++) {
            if (op.operands[j].kind == held_operation) return true;
      }
      return false;

}
//// (count operations of the same rows, at most max_operands of them, made whole through one closing)
inline void whole_through_a_closing(const long* places,
                                    const int count) {

      const long R = state_of_this_thread().pool[places[0]].R;
      //// (cut rows are never made whole through a closing: stop before anything is made)
      if (rows_are_cut(R)) {
            const int first_name = state_of_this_thread().pool[places[0]].name;
            never_run_unchunked(first_name >= 0 ? ::nico::chunked_var::names_of_the_calls[first_name]
                                                : "a read of the nuisance block", R);
      }
      const long c = next_operation();
      operation& op = state_of_this_thread().pool[c];
      op.name = static_cast<int>(::nico::chunked_var::call::of_to_vector);
      op.propto = false;
      op.reads_the_nuisance_block = false;
      op.n_operands = count;
      for (int j = 0; j < count; j++) {
            op.operands[j] = operand();
            op.operands[j].kind = held_operation;
            op.operands[j].operation = places[j];
            op.operands[j].rows = R;
      }
      op.R = R;
      op.one_piece = !rows_are_cut(R);
      op.gathers = false;
      op.source = 0;
      op.source_rows_of = nullptr;
      op.folds = false;
      op.selects_one_row = false;
      op.scans = false;
      op.rows = nullptr;
      op.whole = nullptr;
      op.part = nullptr;
      op.replay = nullptr;
      op.forward_of_the_closing = &forward_of_a_whole_vector;
      op.reverse_of_the_closing = &reverse_of_a_whole_vector;
      double* const values = numbers_kept_for_a_read(count * R);
      double* const adjoints = numbers_kept_for_a_read(count * R);
      //// (the call holds where they are: kept on the arena of the evaluation)
      whole_vector_of_a_closing* const kept = new (bytes_on_the_arena(sizeof(whole_vector_of_a_closing)))
          whole_vector_of_a_closing{values, adjoints, R};
      new (op.call_object) whole_vector_of_a_closing*(kept);
      size_the_workspace(op, 0, 0);
      (void)run_the_closing(c, 0.0, -1);
      std::size_t target_pos = 0;
      for (int j = 0; j < count; j++) {
            const std::size_t tp = state_of_this_thread().pool[places[j]].created_var_stack_size;
            if (tp > target_pos) target_pos = tp;
      }
      const std::size_t before_count = (stan::math::ChainableStack::instance_ != nullptr)
                                           ? stan::math::ChainableStack::instance_->var_stack_.size()
                                           : 0;
      const std::size_t shift0 = state_of_this_thread().whole_rotate_shift;
      stan::math::var* const vars = vars_kept_for_a_read(count * R);
      (void)new node_of_a_whole_vector(c, vars, count * R);
      rotate_late_varis_before_consumers(target_pos, before_count, shift0);
      for (long i = 0; i < count * R; i++) vars[i] = stan::math::var(values[i]);
      for (int j = 0; j < count; j++) {
            operation& made = state_of_this_thread().pool[places[j]];
            made.whole = vars + j * R;
            made.shared = true;
      }

}
//// (the operations a matrix holds, count of them in its table, each of rows rows: those not whole yet that a
////  closing makes whole, each once, through one closing for every max_operands of them)
inline void whole_together_through_closings(const std::uintptr_t* table,
                                            const long count,
                                            const long rows) {

      long places[max_operands];
      int n = 0;
      for (long i = 0; i <= count; i++) {
            if (i < count && table[i] != 0) {
                  const long place = static_cast<long>(table[i] >> 3) - 1;
                  const operation& x = state_of_this_thread().pool[place];
                  bool taken = x.whole != nullptr || x.R != rows || !a_closing_makes_it_whole(x);
                  for (int j = 0; j < n && !taken; j++) taken = places[j] == place;
                  if (!taken) places[n++] = place;
            }
            if (n == max_operands || (i == count && n > 0)) {
                  if (reports()) {
                        std::fprintf(stderr, "MADE WHOLE TOGETHER %d operations of %ld rows\n", n, rows);
                  }
                  whole_through_a_closing(places, n);
                  n = 0;
            }
      }

}

//// A finite-input check reads held values through their connected computation, without making vars.
struct finite_input_names {

      const char* function;
      const char* name;

};
inline double check_finite_values_of_a_chunk(operation& op,
                                             const long b,
                                             const long n) {

      const auto& names = *reinterpret_cast<const finite_input_names*>(op.call_object);
      const column_t values(column_of(op, 0, b, n, true), n);
      stan::math::check_finite(names.function, names.name, values);
      return 0.0;

}
inline void check_finite_held_input(const char* function,
                                   const char* name,
                                   const operand& input) {

      const long k = next_operation();
      operation& op = state_of_this_thread().pool[k];
      op.name = static_cast<int>(::nico::chunked_var::call::of_nico_bernoulli_logit_glm_with_coefficients_by_group_lpmf);
      op.propto = false;
      op.reads_the_nuisance_block = false;
      op.n_operands = 1;
      op.operands[0] = input;
      op.R = input.rows;
      op.one_piece = !rows_are_cut(op.R);
      op.gathers = false;
      op.source = 0;
      op.source_rows_of = nullptr;
      op.folds = false;
      op.selects_one_row = false;
      op.scans = false;
      op.rows = nullptr;
      op.whole = nullptr;
      op.part = nullptr;
      op.replay = nullptr;
      op.forward_of_the_closing = &check_finite_values_of_a_chunk;
      op.reverse_of_the_closing = nullptr;
      static_assert(sizeof(finite_input_names) <= sizeof(op.call_object), "the names fit in the call");
      new (op.call_object) finite_input_names{function, name};
      size_the_workspace(op, 0, 0);
      (void)run_the_closing(k, 0.0, -1);

}

//// (an element read k of a held operation: counted, the first of the evaluation kept, the adjoints' storage sized
//// once)
inline void register_an_element_read(operation& op,
                                     const long k) {

      op.element_of = -1;
      const operand& o = op.operands[0];
      if (o.kind != held_operation) return;
      operation& h = state_of_this_thread().pool[o.operation];
      //// (an open recurrence can still append rows that read this node: batching at the first read reverses out of order)
      if (h.R <= 0 || op.winning_row < 0 || op.winning_row >= h.R || is_open_recurrence(h)) return;
      //// (cut EB1: a read made inside an open loop chunk of an operation made before it is not batched: the chunk's
      ////  flush reverses it and gives its operation back, so a batch it led would never run for the reads after it;
      ////  its node runs its own row in its chunk's reverse)
      if (::nico::made_once_per_chain::this_thread_has_a_chain() && (c09_chunk_active_of_this_chain() & 1) != 0
          && o.operation < off_tls_aux().c09_pool_at_open) {
            return;
      }
      if (h.evaluation_of_the_element_reads != state_of_this_thread().evaluations) {
            h.evaluation_of_the_element_reads = state_of_this_thread().evaluations;
            h.first_element_read = k;
            h.element_reads = 0;
            h.element_reads_reversed = 0;
            h.element_reads_at_once = false;
            h.element_reads_have_adjoints = false;
            //// Allocated lazily at first reverse only when element_reads_at_once is true.
            h.adjoints_of_the_element_reads = nullptr;
      }
      ++h.element_reads;
      op.element_of = o.operation;

}
//// (check whether operation root_k or any ancestor in its DAG is a scan or fold, where a single-row
////  reverse would cost O(R) or O(R log R) and batching >= 2 element reads is strictly O(R))
inline bool op_has_scan_or_fold(const long root_k) {

      state_of_the_thread& s = state_of_this_thread();
      if (root_k < 0 || root_k >= s.taken) return false;
      piece04_walk_workspace_of_the_chain& ws = piece04_walk_workspace();
      const std::size_t n_pool = s.pool.capacity();
      ws.scan_seen.ensure(n_pool, true, "piece04 scan_seen");
      ws.scan_q.ensure(n_pool, false, "piece04 scan_q");
      char* const mk = ws.scan_seen.data;
      long* const q_buf = ws.scan_q.data;
      std::size_t q_len = 0;
      mk[root_k] = 1;
      q_buf[q_len++] = root_k;
      bool found = false;
      for (std::size_t q_head = 0; q_head < q_len; q_head++) {
            const operation& x = s.pool[q_buf[q_head]];
            if (x.scans || x.folds) { found = true; break; }
            for (int i = 0; i < x.n_operands; i++) {
                  const operand& o = x.operands[i];
                  if (o.kind != held_operation || o.operation < 0 || o.operation >= s.taken) continue;
                  if (!mk[o.operation]) {
                        mk[o.operation] = 1;
                        q_buf[q_len++] = o.operation;
                  }
            }
      }
      for (std::size_t idx = 0; idx < q_len; idx++) mk[q_buf[idx]] = 0;
      return found;

}
//// (the adjoints of every element read of an operation, given to its rows at once)
inline void reverse_of_the_element_reads(operation& op,
                                         const long b,
                                         const long n,
                                         const double seed) {

      const double* adjoints = state_of_this_thread().pool[op.element_of].adjoints_of_the_element_reads + b;
      if (seed == 1.0) {
            if (adjoints_go_to(op, 0)) add_into_the_operand_ptr(op, 0, b, n, adjoints);
            return;
      }
      if (op.scratch.cols() > 0 && op.scratch.rows() >= n) {
            double* g = op.scratch.col(0).data();
            for (long i = 0; i < n; i++) g[i] = seed * adjoints[i];
            if (adjoints_go_to(op, 0)) add_into_the_operand_ptr(op, 0, b, n, g);
      } else {
            double* g = numbers_of_the_chains(n);
            for (long i = 0; i < n; i++) g[i] = seed * adjoints[i];
            if (adjoints_go_to(op, 0)) add_into_the_operand_ptr(op, 0, b, n, g);
      }

}
inline bool compute_kept_values_of_gathered_scan(const long scan_op) {

      state_of_the_thread& s = state_of_this_thread();
      if (scan_op < 0 || scan_op >= s.taken) return false;
      if (values_are_kept(s.pool[scan_op])) return true;
      mark_to_keep_its_values(scan_op);
      const long c = next_operation();
      operation& op = s.pool[c];
      op.name = static_cast<int>(::nico::chunked_var::call::of_an_element);
      op.propto = false;
      op.reads_the_nuisance_block = false;
      op.gathers = false;
      op.source = 0;
      op.source_rows_of = nullptr;
      op.scans = false;
      op.rows = nullptr;
      op.n_operands = 1;
      op.operands[0] = operand_of_an_operation(scan_op);
      op.R = rows_of_the_cut(op.operands, 1);
      op.one_piece = !rows_are_cut(op.R);
      op.whole = nullptr;
      op.part = nullptr;
      (void)kernel_of_a_selection<true>::choose(op);
      size_the_workspace(op, 0, 0);
      op.winning_row = 0;
      op.count = 1;
      op.element_of = -1;
      (void)run_the_closing(c, 0.0, -1);
      return values_are_kept(s.pool[scan_op]);

}
inline void reverse_gathered_scan(const long scan_op,
                                  double* const scan_adj) {

      state_of_the_thread& s = state_of_this_thread();
      if (scan_op < 0 || scan_op >= s.taken || scan_adj == nullptr) return;
      const long R = s.pool[scan_op].R;
      bool any = false;
      for (long i = 0; i < R; i++) {
            if (scan_adj[i] != 0.0) { any = true; break; }
      }
      if (!any) return;
      const long c = next_operation();
      operation& op = s.pool[c];
      op.name = static_cast<int>(::nico::chunked_var::call::of_an_element);
      op.propto = false;
      op.reads_the_nuisance_block = false;
      op.gathers = false;
      op.source = 0;
      op.source_rows_of = nullptr;
      op.scans = false;
      op.rows = nullptr;
      op.n_operands = 1;
      op.operands[0] = operand_of_an_operation(scan_op);
      op.R = R;
      op.one_piece = !rows_are_cut(op.R);
      op.whole = nullptr;
      op.part = nullptr;
      (void)kernel_of_a_selection<true>::choose(op);
      size_the_workspace(op, 0, 0);
      op.winning_row = 0;
      op.count = 1;
      op.element_of = scan_op;
      op.reverse_of_the_closing = &reverse_of_the_element_reads;
      double* const saved_adj = s.pool[scan_op].adjoints_of_the_element_reads;
      s.pool[scan_op].adjoints_of_the_element_reads = scan_adj;
      {
            closing_value_skip_scope skip_scope(true);
            (void)run_the_closing(c, 1.0, -1);
      }
      s.pool[scan_op].adjoints_of_the_element_reads = saved_adj;

}
//// (cut NB2 b: defined in operations_piece_07.hpp)
inline void c09_capture_a_seeded_element_read(long parent_op,
                                              long row,
                                              double partial);
//// (max, min, an element: its adjoint goes to the row that holds the value, that one row run again; the element reads
//// of one operation, at least one in 32 of its rows, or >= 2 reads of any scan/fold DAG: their adjoints kept, and
//// given to its rows at once by the reverse of the first read, the last one reversed)
class node_of_one_row final : public stan::math::vari {

      const long operation_;
      const long evaluation_;

 public:
      node_of_one_row(
          const double value,
          const long operation)
          : stan::math::vari(value),
            operation_(operation),
            evaluation_(state_of_this_thread().evaluations) {}
      void chain() final {

            state_of_the_thread& st = state_of_this_thread();
            if (evaluation_ != st.evaluations || operation_ < 0 || operation_ >= st.taken) {
                  return;
            }
            before_the_first_reverse();
            vec_collapse_check_handed_owners_after_seal(stan::math::ChainableStack::instance_);
            st.reverse_ran = true;
            operation& op = st.pool[operation_];
            //// (cut EB1 c: the parent of an element read, batched (element_of) or, as EB1 leaves it inside an open loop
            ////  chunk, not batched (its one held operand))
            const long seeded_parent
                = op.element_of >= 0 ? op.element_of
                  : (op.name == static_cast<int>(::nico::chunked_var::call::of_an_element) && op.n_operands == 1
                     && op.operands[0].kind == held_operation)
                        ? op.operands[0].operation
                        : -1;
            //// (cut SA1 b, as NL2: a loop chunk's seeded pass never runs a closing of an operation taken before the chunk,
            ////  nor adds into the element reads of a parent taken before it (its first read runs them only after the
            ////  pass): nothing is run or counted, and a non-zero adjoint is noted for the slot the pass seeds)
            if (__builtin_expect(off_tls_aux().c09_seeded_pass_of_the_evaluation == st.evaluations, 0)
                && (operation_ < off_tls_aux().c09_pool_at_open
                    || (seeded_parent >= 0 && seeded_parent < off_tls_aux().c09_pool_at_open))) {
                  if (adj_ != 0.0) {
                        if (seeded_parent >= 0) {
                              c09_capture_a_seeded_element_read(seeded_parent, op.winning_row, adj_);
                        } else {
                              off_tls_aux().c09_seeded_pass_reached_an_array = true;
                        }
                  }
                  return;
            }
            if (op.element_of >= 0) {
                  operation& h = st.pool[op.element_of];
                  if (h.element_reads_reversed++ == 0) {
                        h.element_reads_at_once = 32 * h.element_reads >= h.R
                            || (h.element_reads >= 2 && op_has_scan_or_fold(op.element_of));
                        if (h.element_reads_at_once) {
                              if (h.adjoints_of_the_element_reads == nullptr) {
                                    h.adjoints_of_the_element_reads = numbers_kept_for_a_read(h.R);
                              }
                              std::fill(
                                  h.adjoints_of_the_element_reads,
                                  h.adjoints_of_the_element_reads + h.R,
                                  0.0);
                        }
                  }
                  if (h.element_reads_at_once) {
                        h.adjoints_of_the_element_reads[op.winning_row] += adj_;
                        h.element_reads_have_adjoints = h.element_reads_have_adjoints || adj_ != 0.0;
                        if (operation_ != h.first_element_read) {
                              return;
                        }
                        if (h.element_reads_have_adjoints) {
                              void (*const reverse)(operation&, long, long, double) = op.reverse_of_the_closing;
                              op.reverse_of_the_closing = &reverse_of_the_element_reads;
                              {
                                    closing_value_skip_scope skip_scope(true);
                                    (void)run_the_closing(
                                        operation_,
                                        1.0,
                                        -1);
                              }
                              op.reverse_of_the_closing = reverse;
                        }
                        std::fill(
                            h.adjoints_of_the_element_reads,
                            h.adjoints_of_the_element_reads + h.R,
                            0.0);
                        return;
                  }
            }
            if (adj_ != 0.0) {
                  run_the_closing(
                      operation_,
                      adj_,
                      op.winning_row);
            }

      }

};
//// (a later element read of an operation that already kept its values in this evaluation and has its
////  first_element_read node_of_one_row earlier on the outer tape: zero pool entry, O(1) value read,
////  scatters adj_ into adjoints_of_the_element_reads so first_element_read runs one chunked reverse)
class node_of_kept_row final : public stan::math::vari {

      const long parent_op_;
      const long row_;
      const long evaluation_;

 public:
      node_of_kept_row(
          const double value,
          const long parent_op,
          const long row) noexcept
          : stan::math::vari(value),
            parent_op_(parent_op),
            row_(row),
            evaluation_(state_of_this_thread().evaluations) {}
      void chain() final {

            state_of_the_thread& s = state_of_this_thread();
            if (evaluation_ != s.evaluations || parent_op_ < 0 || parent_op_ >= s.taken) {
                  return;
            }
            before_the_first_reverse();
            vec_collapse_check_handed_owners_after_seal(stan::math::ChainableStack::instance_);
            s.reverse_ran = true;
            //// (cut SA1 b, as NL2: a loop chunk's seeded pass never adds into the element reads of a parent taken before
            ////  the chunk (its first read runs them only after the pass), nor runs that parent's closing: nothing is run
            ////  or counted, and a non-zero adjoint is noted for the slot the pass seeds)
            if (__builtin_expect(off_tls_aux().c09_seeded_pass_of_the_evaluation == s.evaluations, 0)
                && parent_op_ < off_tls_aux().c09_pool_at_open) {
                  if (adj_ != 0.0) {
                        c09_capture_a_seeded_element_read(parent_op_, row_, adj_);
                  }
                  return;
            }
            operation& h = s.pool[parent_op_];
            if (h.element_reads_reversed++ == 0) {
                  h.element_reads_at_once = 32 * h.element_reads >= h.R
                      || (h.element_reads >= 2 && op_has_scan_or_fold(parent_op_));
                  if (h.element_reads_at_once) {
                        if (h.adjoints_of_the_element_reads == nullptr) {
                              h.adjoints_of_the_element_reads = numbers_kept_for_a_read(h.R);
                        }
                        std::fill(
                            h.adjoints_of_the_element_reads,
                            h.adjoints_of_the_element_reads + h.R,
                            0.0);
                  }
            }
            if (h.element_reads_at_once) {
                  h.adjoints_of_the_element_reads[row_] += adj_;
                  h.element_reads_have_adjoints = h.element_reads_have_adjoints || adj_ != 0.0;
                  return;
            }
            if (adj_ != 0.0 && h.first_element_read >= 0) {
                  operation& fop = s.pool[h.first_element_read];
                  const long saved_row = fop.winning_row;
                  fop.winning_row = row_;
                  run_the_closing(
                      h.first_element_read,
                      adj_,
                      row_);
                  fop.winning_row = saved_row;
            }

      }

};

////
//// ---- Stan's v[i] of a held vector: a closing of its one row, its value from that row, its adjoint to it ----------
////
template <typename V>
inline bool element_is_the_engines(const V& v) {

      if constexpr (std::is_same<std::decay_t<V>, var_matrix>::value) {
            const var_matrix_storage& storage = reinterpret_cast<const var_matrix_storage&>(v);
            if (!storage.nico_in_columns() && !storage.nico_in_rows() && !storage.nico_holds_the_whole()) return false;
            return state_of_this_thread().inside == 0 && evaluation_runs()
                   && ((storage.nico_in_columns() && !is_gp_tagged_storage(storage))
                       || storage.nico_in_rows()
                       || storage.nico_holds_the_whole());
      } else if constexpr (std::is_same<std::decay_t<V>,
                                      std::vector<stan::math::var_value<double>>>::value) {
            return is_a_held_op_array(v) && state_of_this_thread().inside == 0 && evaluation_runs();
      } else {
            //// (the vector's own bits first: no thread state read for a vector that holds nothing)
            return is_a_held_vector(v) && state_of_this_thread().inside == 0 && evaluation_runs();
      }

}
//// (one row of an operand: a closing of its one row, its value from that row, its adjoint to it)
inline bool try_zero_op_single_row_var(const operand& o,
                                       long row,
                                       int depth,
                                       stan::math::var& out);
inline bool try_fast_single_row_var(const operand& o,
                                    long row,
                                    stan::math::var& out);
inline stan::math::var one_row_of_an_operand(const operand& o,
                                             const long i) {

      {
            stan::math::var fast_v;
            if (try_fast_single_row_var(o, i, fast_v)) return fast_v;
      }
      {
            state_of_the_thread& st_er = state_of_this_thread();
            //// (cut EB1 b: no kept-row node joins a batch from inside an open loop chunk for an operation made before it,
            ////  as EB1 keeps the element reads there out of the batch)
            const bool a_read_in_an_open_chunk_of_an_earlier_operation
                = ::nico::made_once_per_chain::this_thread_has_a_chain() && (c09_chunk_active_of_this_chain() & 1) != 0
                  && o.operation < off_tls_aux().c09_pool_at_open;
            if (o.kind == held_operation && o.operation >= 0 && o.operation < st_er.taken
                && !a_read_in_an_open_chunk_of_an_earlier_operation
                && o.stride == 1 && o.positions == nullptr
                && st_er.inside == 0 && !st_er.reverse_ran
                && stan::math::ChainableStack::instance_ != nullptr
                && stan::math::ChainableStack::instance_->nested_var_stack_sizes_.size() == st_er.depth) {
                  operation& h_er = st_er.pool[o.operation];
                  if (h_er.R > 0 && i >= 0 && i < h_er.R && !is_open_recurrence(h_er)
                      && h_er.evaluation_of_the_element_reads == st_er.evaluations
                      && h_er.first_element_read >= 0 && h_er.first_element_read < st_er.taken
                      && h_er.element_reads >= 1
                      && st_er.pool[h_er.first_element_read].element_of == o.operation
                      && row_is_kept_of(h_er, i)) {
                        ++h_er.element_reads;
                        h_er.kept_values_were_read = true;
                        h_er.evaluation_its_kept_values_were_last_read = st_er.evaluations;
                        return stan::math::var(new node_of_kept_row(h_er.kept_values[i], o.operation, i));
                  }
            }
      }
      const long k = next_operation();
      operation& op = state_of_this_thread().pool[k];
      op.name = static_cast<int>(::nico::chunked_var::call::of_an_element);
      op.propto = false;
      op.reads_the_nuisance_block = false;
      op.gathers = false;
      op.source = 0;
      op.source_rows_of = nullptr;
      op.scans = false;
      op.rows = nullptr;
      op.n_operands = 1;
      op.operands[0] = o;
      op.R = rows_of_the_cut(op.operands, 1);
      op.one_piece = !rows_are_cut(op.R);
      op.whole = nullptr;
      op.part = nullptr;
      (void)kernel_of_a_selection<true>::choose(op);
      size_the_workspace(op, 0, 0);
      op.winning_row = i;
      op.count = 1;
      register_an_element_read(op, k);
      //// (the row of an operation that has kept its value in this evaluation: read there, with no closing; its
      ////  adjoint goes to the row as that of any element read)
      if (o.kind == held_operation && o.operation >= 0 && o.stride == 1
          && row_is_kept_of(state_of_this_thread().pool[o.operation], i)) {
            operation& h_elem = state_of_this_thread().pool[o.operation];
            h_elem.kept_values_were_read = true;
            h_elem.evaluation_its_kept_values_were_last_read = state_of_this_thread().evaluations;
            return stan::math::var(new node_of_one_row(h_elem.kept_values[i], k));
      }
      if (o.kind == held_operation && o.operation >= 0 && o.stride == 1 && o.positions == nullptr
          && more_than_one_chunk() && rows_are_cut(op.R)) {
            operation& h_keep = state_of_this_thread().pool[o.operation];
            if (h_keep.element_reads >= 2 && !is_open_recurrence(h_keep) && !h_keep.folds
                && !h_keep.selects_one_row && h_keep.connected_closing == nullptr
                && h_keep.original < 0 && !h_keep.reads_the_nuisance_block
                && !row_is_kept_of(h_keep, i)) {
                  mark_to_keep_its_values(o.operation);
            }
      }
      const double value = run_the_closing(k, 0.0, i);
      return stan::math::var(new node_of_one_row(value, k));

}
//// (operation k as an operand)
inline operand operand_of_an_operation(const long k) {

      state_of_this_thread().pool[k].shared = true;
      operand o;
      o.kind = held_operation;
      o.operation = k;
      o.rows = state_of_this_thread().pool[k].R;
      bind_a_read_of_the_nuisance_block(o);
      return o;

}
//// (the VALUE of row i of the operation a handle holds, asked where only the value is read (Stan's
////  var::val(): a comparison, value_of, an integer made of a value): read where the operation keeps its
////  values in this evaluation; when it keeps none yet, it is marked to keep them and the closing an element
////  read runs, which reads values only, runs every row of it once and keeps them. No operation, closing or
////  node for every later row. Kept values are this evaluation's (kept with its number) and an operation
////  never changes once made (a later write makes another): they cannot be stale. Where the operation's rows
////  can still change, or it reads the nuisance block, or inside the engine, in the reverse pass or with one
////  chunk: nullptr, and Stan's own path)
__attribute__((noinline)) inline const double* value_of_a_row_of_an_operation_the_whole_way(
    const std::uintptr_t handle) {

      if ((handle & bit_of_a_node) != 0) return nullptr;
      state_of_the_thread& s = state_of_this_thread();
      if (s.inside != 0 || s.reverse_ran || !chunking_is_on() || !evaluation_runs()) return nullptr;
      const long k = operation_of_a_handle(handle);
      const long i = row_of_a_handle(handle);
      if (k < 0 || k >= s.taken) return nullptr;
      operation& h = s.pool[k];
      if (i >= 0 && i < h.R && h.forward == &forward_of_a_parameter_column
          && h.operands[0].vars != nullptr) {
            return &h.operands[0].vars[i * h.operands[0].stride].vi_->val_;
      }
      if (i >= 0 && i < h.R && h.reads_the_nuisance_block) {
            if (h.replay == &replay_of_arena_column_with_adjoints && h.nuisance_values != nullptr) {
                  return h.nuisance_values + i * h.nuisance_stride;
            }
            stan::math::internal::nicostan_nuisance_block_t* const blk
                = stan::math::internal::nicostan_nuisance_block_of_this_chain();
            if (blk != nullptr && blk->values != nullptr) {
                  const std::size_t pos
                      = h.position + static_cast<std::size_t>(i) * static_cast<std::size_t>(h.nuisance_stride);
                  if (pos < static_cast<std::size_t>(blk->size)) return blk->values + pos;
            }
            return nullptr;
      }
      if (i < 0 || i >= h.R || h.recurrence >= 0 || h.scans || h.folds || h.selects_one_row
          || h.connected_closing != nullptr || h.original >= 0) return nullptr;
      if (!row_is_kept_of(h, i)) {
            if (h.forward == &kernel_of_one_operand<values_of_an_index>::forward
                && h.n_operands == 2 && !h.concatenates && h.multi_sources == 0) {
                  const operand& src_o = h.operands[0];
                  const operand& idx_o = h.operands[1];
                  const operation& src_check = s.pool[src_o.operation];
                  const bool src_all_kept = values_are_kept(src_check);
                  const bool src_some_kept = !src_all_kept
                      && src_check.evaluation_of_the_kept_rows == s.evaluations
                      && src_check.rows_kept > 0 && src_check.kept_values != nullptr;
                  if (src_o.kind == held_operation && src_o.operation >= 0 && src_o.operation < s.taken
                      && src_o.stride == 1 && src_o.positions == nullptr
                      && (src_all_kept || src_some_kept)
                      && (idx_o.kind == cut_integers || idx_o.kind == small_integers)
                      && idx_o.integers != nullptr && idx_o.rows == h.R
                      && idx_o.stride == 1 && idx_o.positions == nullptr) {
                        const long src_R = src_check.R;
                        const int* const __restrict__ idx = idx_o.integers;
                        const long R_h = h.R;
                        bool in_range = true;
                        if (src_all_kept) {
                              for (long r = 0; r < R_h; r++) {
                                    if (idx[r] < 1 || idx[r] > src_R) {
                                          in_range = false;
                                          break;
                                    }
                              }
                        } else {
                              const unsigned char* const __restrict__ rk_ptr = src_check.row_is_kept;
                              const long rk_n = src_check.rows_kept;
                              for (long r = 0; r < R_h; r++) {
                                    const long rr = static_cast<long>(idx[r]) - 1;
                                    if (rr < 0 || rr >= src_R
                                        || (rk_ptr == nullptr ? rr >= rk_n : rk_ptr[rr] == 0)) {
                                          in_range = false;
                                          break;
                                    }
                              }
                        }
                        if (in_range) {
                              mark_to_keep_its_values(k);
                              operation& h_now = s.pool[k];
                              operation& src_now = s.pool[src_o.operation];
                              const bool already_alloc
                                  = h_now.evaluation_of_the_kept_rows == s.evaluations
                                    && h_now.kept_values != nullptr;
                              double* const __restrict__ dst
                                  = already_alloc ? h_now.kept_values : numbers_kept_for_values(R_h);
                              if (!already_alloc) forget_the_kept_steps_at(dst);
                              const double* const __restrict__ sv = src_now.kept_values;
                              for (long r = 0; r < R_h; r++) dst[r] = sv[idx[r] - 1];
                              if (!already_alloc) {
                                    if (s.shared_temps != nullptr) {
                                          the_vector_of_the_engine_may_grow(s.shared_temps->kept_op_ids, s.shared_temps->kept_op_ids.size() + 1, "the kept operation ids of the thread");
                                          s.shared_temps->kept_op_ids.push_back(k);
                                    }
                                    s.reported_numbers_kept += R_h;
                                    ++s.reported_operations_that_kept;
                              }
                              src_now.kept_values_were_read = true;
                              src_now.evaluation_its_kept_values_were_last_read = s.evaluations;
                              h_now.kept_values = dst;
                              h_now.evaluation_of_the_kept_rows = s.evaluations;
                              h_now.row_is_kept = nullptr;
                              h_now.rows_kept = R_h;
                              h_now.run_in_evaluation = s.evaluations;
                              h_now.run_all_rows_in_evaluation = s.evaluations;
                              h_now.run_by_closing = ++s.closings_run;
                              if (h_now.holders > 0) h_now.was_held_at_seed0 = true;
                        }
                  }
            }
      }
      if (!row_is_kept_of(s.pool[k], i)) {
            mark_to_keep_its_values(k);
            const long c = next_operation();
            operation& op = s.pool[c];
            op.name = static_cast<int>(::nico::chunked_var::call::of_an_element);
            op.propto = false;
            op.reads_the_nuisance_block = false;
            op.gathers = false;
            op.source = 0;
            op.source_rows_of = nullptr;
            op.scans = false;
            op.rows = nullptr;
            op.n_operands = 1;
            op.operands[0] = operand_of_an_operation(k);
            op.R = rows_of_the_cut(op.operands, 1);
            op.one_piece = !rows_are_cut(op.R);
            op.whole = nullptr;
            op.part = nullptr;
            (void)kernel_of_a_selection<true>::choose(op);
            size_the_workspace(op, 0, 0);
            op.winning_row = i;
            op.count = 1;
            //// (no element read registered: no node of it is on the tape, so it gives no adjoint)
            op.element_of = -1;
            const double value = run_the_closing(c, 0.0, i);
            if (!row_is_kept_of(s.pool[k], i)) {
                  double* const one = numbers_on_the_arena(1);
                  *one = value;
                  return one;
            }
      }
      operation& kept = s.pool[k];
      kept.kept_values_were_read = true;
      kept.evaluation_its_kept_values_were_last_read = s.evaluations;
      if (values_are_kept(kept)) {
            if (k >= 0 && k < most_operations_of_a_handle && kept.R > 0 && kept.R < (1L << 30)) {
                  fast_kept_read_slot& fslot = s.fast_kept_slots[(k + 1) & 3];
                  fslot.op_tag = (static_cast<std::uint32_t>(k + 1) << 2) | 1u;
                  fslot.rows = static_cast<std::uint32_t>(kept.R);
                  fslot.kept_values = kept.kept_values;
                  if (s.inside == 0 && !s.reverse_ran && s.open && chunking_is_on()) {
                        fast_kept_reads_of_this_chain() = s.fast_kept_slots;
                  }
            }
      }
      return kept.kept_values + i;

}
//// (a row of the operation a value read read last, every row of which this evaluation keeps: read there at once,
////  outside the engine and before the reverse pass; any other read the whole way)
__attribute__((always_inline)) inline const double* value_of_a_row_of_an_operation(const std::uintptr_t handle) {

      state_of_the_thread* const s = pointer_to_the_state_of_this_chain();
      if (s != nullptr && (handle & bit_of_a_node) == 0 && s->inside == 0 && !s->reverse_ran) {
            const long k = operation_of_a_handle(handle);
            const long i = row_of_a_handle(handle);
            if (__builtin_expect(static_cast<unsigned long>(k) < static_cast<unsigned long>(s->taken), 1)) {
                  //// (cut TH2 b, G-a: a row of an operation in the held pool, given back by a
                  ////  flush, is read as var_of_a_handle reads it (cut SR1c, r4): no number here, so the caller's val()
                  ////  goes through get() to var_of_a_handle, which stops by name, never another operation's row; the aux
                  ////  is the chain's own, in the state already loaded, so no second load of the thread's state)
                  //// (cut XR1-P: in the probe, a row of an operation a probe flush would have given back is seen)
                  if (__builtin_expect(c09_the_probe_of_the_process.load(std::memory_order_relaxed), 0)
                      && s->pool[k].given_back_in_the_probe) {
                        static_cast<heap_state_of_the_thread*>(s)->aux.c09_xr1_seen = true;
                  }
                  const off_tls_aux_tables& aux_of_the_read = static_cast<const heap_state_of_the_thread*>(s)->aux;
                  if (__builtin_expect(aux_of_the_read.c09_held && k >= aux_of_the_read.c09_held_pool_lo
                                       && k < aux_of_the_read.c09_held_pool_hi, 0)) {
                        return nullptr;
                  }
                  const operation& op = s->pool[k];
                  if (__builtin_expect(op.R > 0 && op.evaluation_of_the_kept_rows == s->evaluations
                                       && op.rows_kept == op.R && op.kept_values_were_read
                                       && static_cast<unsigned long>(i) < static_cast<unsigned long>(op.R), 1)) {
                        if (k < most_operations_of_a_handle && op.R < (1L << 30) && s->open && chunking_is_on()) {
                              fast_kept_read_slot& fslot = s->fast_kept_slots[(k + 1) & 3];
                              fslot.op_tag = (static_cast<std::uint32_t>(k + 1) << 2) | 1u;
                              fslot.rows = static_cast<std::uint32_t>(op.R);
                              fslot.kept_values = op.kept_values;
                              fast_kept_reads_of_this_chain() = s->fast_kept_slots;
                        }
                        return op.kept_values + i;
                  }
            }
      }
      return value_of_a_row_of_an_operation_the_whole_way(handle);

}
//// (is row i of a recurrence written)
inline bool row_is_written(const recurrence_of_an_operation& rec,
                           const long i) {

      if constexpr (true) {
            prediction_of_a_recurrence& pr = state_of_this_thread().recording;
            if (__builtin_expect(pr.fast, 0) && pr.rec == &rec && pr.segment != nullptr
                && pr.row > pr.segment->last_row + 1) {
                  pr.segment->last_row = pr.row - 1;
            }
      }
      if (rec.pattern_of_row != nullptr) {
            return i >= 0 && i < rec.patterned_rows && rec.pattern_of_row[i] >= 0;
      }
      for (int s = rec.n_segments - 1; s >= 0; s--) {
            if (i >= rec.segments[s].first_row && i <= rec.segments[s].last_row) return true;
      }
      return false;

}
//// (do rows b to b + n - 1 hold a row written of the recurrence)
inline bool rows_hold_a_written_row(const recurrence_of_an_operation& rec,
                                    const long b,
                                    const long n) {

      if constexpr (true) {
            prediction_of_a_recurrence& pr = state_of_this_thread().recording;
            if (__builtin_expect(pr.fast, 0) && pr.rec == &rec && pr.segment != nullptr
                && pr.row > pr.segment->last_row + 1) {
                  pr.segment->last_row = pr.row - 1;
            }
      }
      if (rec.pattern_of_row != nullptr) {
            return rec.patterned_last >= b && rec.patterned_first <= b + n - 1;
      }
      for (int s = 0; s < rec.n_segments; s++) {
            if (rec.segments[s].first_row <= b + n - 1 && rec.segments[s].last_row >= b) return true;
      }
      return false;

}
//// row i of operation k: a handle (a row of a recurrence not written yet is its first operand's row)
struct written_elements_overlay {

      long R = 0;
      long written_count = 0;
      stan::math::vari** nodes = nullptr;
      double* consts = nullptr;
      bool all_written = false;
      bool has_base = true;

};
inline void forward_of_written_elements_overlay(operation& op,
                                                const long b,
                                                const long n);
inline void reverse_of_written_elements_overlay(operation& op,
                                                const long b,
                                                const long n);
inline const stan::math::var* replay_of_written_elements_overlay_at_rows(operation& op,
                                                                         const long* rows,
                                                                         const long n);
inline const stan::math::var* replay_of_written_elements_overlay(operation& op);
inline stan::math::var row_of_an_operation(const long k,
                               const long i);
__attribute__((noinline)) inline stan::math::var row_of_an_operation_the_whole_way(const long k,
                                                                                const long i) {

      state_of_the_thread& state = state_of_this_thread();
      const prediction_of_a_recurrence& prediction = state.recording;
      if (!prediction.fast && k >= 0 && k < state.taken && i >= 0) {
            const operation& chk = state.pool[k];
            if (chk.name == static_cast<int>(::nico::chunked_var::call::of_an_element_written) && i < chk.R) {
                  if (chk.forward == &forward_of_written_elements_overlay
                      && chk.operands[1].kind == small_integers && chk.operands[1].object != nullptr) {
                        const auto& ov = *static_cast<const written_elements_overlay*>(chk.operands[1].object);
                        stan::math::vari* const vi = ov.nodes[i];
                        if (vi != nullptr) {
                              const auto* const const_sentinel
                                  = reinterpret_cast<stan::math::vari*>(std::uintptr_t{1});
                              return vi == const_sentinel ? stan::math::var(ov.consts[i]) : stan::math::var(vi);
                        }
                        if (!ov.all_written && ov.has_base) {
                              if (chk.operands[0].kind == held_operation) {
                                    return row_of_an_operation(chk.operands[0].operation, i);
                              }
                              return one_row_of_an_operand(chk.operands[0], i);
                        }
                        return stan::math::var(std::numeric_limits<double>::quiet_NaN());
                  } else if (chk.forward == &kernel_of_append_row::forward && chk.n_operands == 2 && !chk.gathers) {
                        if (i == chk.winning_row) {
                              return chk.operands[1].kind == one_var
                                  ? stan::math::var(chk.operands[1].node)
                                  : stan::math::var(chk.operands[1].number);
                        }
                        if (chk.operands[0].kind == held_operation) {
                              return row_of_an_operation(chk.operands[0].operation, i);
                        }
                        return one_row_of_an_operand(chk.operands[0], i);
                  }
            }
      }
      state.pool[k].shared = true;
      //// (the row confirmed: the recurrence's last row written, and the rows of the operations it reads that
      ////  are no recurrence, are their handles)
      if (prediction.fast) {
            if (k == prediction.held && i == prediction.row - 1) {
                  return stan::math::var(reinterpret_cast<stan::math::vari*>(handle_of_a_row(k, i)));
            }
            for (int m = 0; m < prediction.n_sources_with_no_recurrence; m++) {
                  if (k == prediction.sources_with_no_recurrence[m] && i >= 0 && i < most_rows_of_a_handle) {
                        return stan::math::var(reinterpret_cast<stan::math::vari*>(handle_of_a_row(k, i)));
                  }
            }
      }
      const bool recorded = prediction.op != nullptr && prediction.held == k;
      const operation& held = recorded ? *prediction.op : state.pool[k];
      if (!prediction.fast && held.whole != nullptr && held.recurrence < 0
          && i >= 0 && i < held.R) {
            return held.whole[i];
      }
      const recurrence_of_an_operation* rec = held.recurrence < 0 ? nullptr
          : recorded && held.recurrence == prediction.recurrence && prediction.rec->operation == k
              ? prediction.rec : &state.recurrences[held.recurrence];
      if (rec != nullptr && !row_is_written(*rec, i)) {
            const operand& first = held.operands[0];
            if (first.kind == held_operation) return row_of_an_operation(first.operation, i);
            if (first.kind == cut_vars || first.kind == small_vars) return first.vars[i * first.stride];
            return one_row_of_an_operand(first, i);
      }
      if (k >= most_operations_of_a_handle || i >= most_rows_of_a_handle) {
            return one_row_of_an_operand(operand_of_an_operation(k), i);
      }
      return stan::math::var(reinterpret_cast<stan::math::vari*>(handle_of_a_row(k, i)));

}
//// (s7e: row i of operation k as a handle: the row confirmed (the recurrence's last row written, or a row of an
////  operation it reads that is no recurrence) here, inlined where an element is read; any other the whole way)
__attribute__((always_inline)) inline stan::math::var row_of_an_operation(const long k,
                                                                          const long i) {

      if (::nico::made_once_per_chain::this_thread_has_a_chain()
          && (c09_chunk_active_of_this_chain() & 2) != 0) {
            const std::uint8_t saved_flag = c09_chunk_active_of_this_chain();
            c09_chunk_active_of_this_chain() = 0;
            stan::math::var fast_v;
            const bool got_fast = try_fast_single_row_var(operand_of_an_operation(k), i, fast_v);
            c09_chunk_active_of_this_chain() = saved_flag;
            if (got_fast) {
                  return fast_v;
            }
            return vec_collapse_eval_held_row(k, i);
      }
      state_of_the_thread& state = state_of_this_thread();
      const prediction_of_a_recurrence& prediction = state.recording;
      if (prediction.fast) {
            bool confirmed = (k == prediction.held && i == prediction.row - 1)
                || (prediction.n_sources_with_no_recurrence > 0
                    && k == prediction.sources_with_no_recurrence[0]
                    && i >= 0 && i < most_rows_of_a_handle);
            for (int m = 1; !confirmed && m < prediction.n_sources_with_no_recurrence; m++) {
                  confirmed = k == prediction.sources_with_no_recurrence[m] && i >= 0
                      && i < most_rows_of_a_handle;
            }
            if (confirmed) {
                  state.pool[k].shared = true;
                  return stan::math::var(reinterpret_cast<stan::math::vari*>(handle_of_a_row(k, i)));
            }
      }
      return row_of_an_operation_the_whole_way(k, i);

}
template <typename V>
__attribute__((always_inline)) inline stan::math::var element_of_a_held_vector(const V& v,
                                                                   const Eigen::Index i) {

      if constexpr (is_a_column_of_var<std::decay_t<V>>::value) {
            if (storage_of(v).nico_holds_an_operation()) {
                  return row_of_an_operation(static_cast<long>(storage_of(v).nico_operation()) - 1,
                                             static_cast<long>(i));
            }
      }
      operand o;
      (void)bind(o, v);
      return one_row_of_an_operand(o, static_cast<long>(i));

}
//// (R vars gathered into ONE block of the storage made once when R is bigger than min(50, chunk_size), else the
////  arena: var_of_r(r, x[r]) writes the var of element r and says whether it could; nullptr when one could not.
////  A plain loop on the chain's own thread, as element_of_a_held_vector may make a node)
template <typename F>
inline const stan::math::var* vars_gathered_into_one_block(const long R,
                                                          const F& var_of_r) {

      stan::math::var* const x = vars_kept_for_a_read(R);
      for (long r = 0; r < R; r++) {
            if (!var_of_r(r, x[r])) return nullptr;
      }
      return x;

}
//// (a scalar vari forwarding its adjoint into one element of a structure-of-arrays var container)
class soa_element_vari final : public stan::math::vari {

      double* const adj_dst_;
      const std::uint64_t expected_epoch_;

 public:
      soa_element_vari(const double val,
                       double* const adj_dst) noexcept
          : stan::math::vari(val),
            adj_dst_(adj_dst),
            expected_epoch_(state_of_this_thread().evaluations) {}
      void chain() final {

            if (state_of_this_thread().evaluations != expected_epoch_) return;
            //// (cut NL2: in a loop chunk's seeded pass the add would land in the structure's adjoints, which the pass
            ////  never takes back: it is not made, and a non-zero adjoint is noted for the slot the pass seeds)
            off_tls_aux_tables& aux = off_tls_aux();
            if (__builtin_expect(aux.c09_seeded_pass_of_the_evaluation == state_of_this_thread().evaluations, 0)) {
                  //// (cut NB2 a: after the epoch test, the add kept as the slot's partial onto adj_dst_ itself; before,
                  ////  the flag of NL1 b, kept)
                  // if (adj_ != 0.0) aux.c09_seeded_pass_reached_an_array = true;
                  if (adj_ != 0.0 && adj_dst_ != nullptr) c09_capture_a_seeded_add(adj_dst_, adj_);
                  return;
            }
            if (adj_dst_ != nullptr) {
                  if (adj_ != 0.0) {
                        note_if_stepped_slice_overlaps(stan::math::internal::nicostan_nuisance_block_of_this_chain(),
                                                       adj_dst_, 1);
                  }
                  *adj_dst_ += adj_;
            }

      }

};
//// row i of an operand of a replay: the vars of an operation made once, the vars or numbers where they are, or one
inline stan::math::var var_of_the_replay(const operand& o,
                             const stan::math::var* whole,
                             const long i) {

      switch (o.kind) {
      case held_operation:
      case cut_numbers_with_adjoints:
            return whole[i];
      case cut_vars:
      case small_vars:
            return o.vars[i * o.stride];
      case cut_soa_vars:
      case small_soa_vars:
            return stan::math::var_value<double>(
                new soa_element_vari(
                    o.numbers[i * o.stride],
                    o.adjoints + i * o.stride));
      case cut_numbers:
      case small_numbers:
            return stan::math::var(o.numbers[i * o.stride]);
      case cut_integers:
      case small_integers:
            return stan::math::var(static_cast<double>(o.integers[i * o.stride]));
      case one_var:
            return stan::math::var(o.node);
      case one_number:
      case one_integer:
            return stan::math::var(o.number);
      default:
            throw std::logic_error("auto-chunking: an operand of a replay of two operands is not read");
      }

}
//// (two operands, row by row: Stan's own operation on the vars of each row, on the evaluation's tape, counted)
template <::nico::chunked_var::call name>
inline const stan::math::var* replay_of_two_operands_at_rows(operation& op,
                                                 const long* rows,
                                                 const long n) {

      inside_the_engine inside;
      const stan::math::var* v[2] = {nullptr, nullptr};
      stan::math::var one[2];
      for (int j = 0; j < 2; j++) {
            if (is_one(op.operands[j])) one[j] = var_of_the_replay(op.operands[j], nullptr, 0);
            else v[j] = vars_at_rows(op.operands[j], rows, n);
      }
      if constexpr (name == ::nico::chunked_var::call::of_elt_divide || name == ::nico::chunked_var::call::of_divide) {
            //// (cut QD1 (iii): a division replayed by Stan's own divide or elt_divide on the replayed rows, so its nodes
            ////  are stock's: divide's reciprocal forms, elt_divide's own. n is under the bound here, as both callers stop
            ////  first, whole_vars_of_the_operation (piece_00) and the read at rows (piece_07), by rows_are_cut; said again
            ////  here. A dividend of numbers by a divisor of vars goes in as numbers, stock's elt_divide (v a) / z)
            if (rows_are_cut(n)) never_run_unchunked(::nico::chunked_var::names_of_the_calls[static_cast<int>(name)], n);
            stan::math::var* x = vars_kept_for_a_read(n);
            if (v[0] == nullptr && v[1] == nullptr) {
                  for (long i = 0; i < n; i++) x[i] = one[0] / one[1];
                  return x;
            }
            Eigen::Map<Eigen::Matrix<stan::math::var, -1, 1>> out(x, n);
            const Eigen::Map<const Eigen::Matrix<stan::math::var, -1, 1>> m0(v[0], v[0] == nullptr ? 0 : n);
            const Eigen::Map<const Eigen::Matrix<stan::math::var, -1, 1>> m1(v[1], v[1] == nullptr ? 0 : n);
            if constexpr (name == ::nico::chunked_var::call::of_divide) {
                  if (v[1] == nullptr) {
                        out = stan::math::divide(m0, one[1]);
                  } else if (v[0] == nullptr) {
                        out = stan::math::divide(one[0], m1);
                  } else {
                        out = stan::math::divide(m0, m1);
                  }
            } else {
                  const operand& o0 = op.operands[0];
                  if (v[1] == nullptr) {
                        out = stan::math::elt_divide(m0, one[1]);
                  } else if (v[0] == nullptr) {
                        out = stan::math::elt_divide(one[0], m1);
                  } else if (!has_adjoints(o0) && has_adjoints(op.operands[1])) {
                        if (rows != nullptr || (o0.kind != cut_numbers && o0.kind != small_numbers)) {
                              never_run_unchunked("a replay of elt_divide of numbers by vars at rows (its numbers are no column)", n);
                        }
                        const Eigen::Map<const Eigen::Matrix<double, -1, 1>, 0, Eigen::InnerStride<>> x0(o0.numbers, n, Eigen::InnerStride<>(o0.stride));
                        out = stan::math::elt_divide(x0, m1);
                  } else {
                        out = stan::math::elt_divide(m0, m1);
                  }
            }
            return x;
      }
      stan::math::var* x = vars_kept_for_a_read(n);
      for (long i = 0; i < n; i++) {
            const stan::math::var a = v[0] == nullptr ? one[0] : v[0][i];
            const stan::math::var z = v[1] == nullptr ? one[1] : v[1][i];
            if constexpr (name == ::nico::chunked_var::call::of_add) {
                  x[i] = a + z;
            } else if constexpr (name == ::nico::chunked_var::call::of_subtract) {
                  x[i] = a - z;
            } else if constexpr (name == ::nico::chunked_var::call::of_elt_multiply || name == ::nico::chunked_var::call::of_multiply) {
                  x[i] = a * z;
            } else if constexpr (name == ::nico::chunked_var::call::of_elt_divide || name == ::nico::chunked_var::call::of_divide) {
                  x[i] = a / z;
            } else if constexpr (name == ::nico::chunked_var::call::of_fmin) {
                  x[i] = stan::math::fmin(a, z);
            } else {
                  x[i] = stan::math::fmax(a, z);
            }
      }
      return x;

}
template <::nico::chunked_var::call name>
inline const stan::math::var* replay_of_two_operands(operation& op) {

      return replay_of_two_operands_at_rows<name>(op, nullptr, op.R);

}

//// ---- A sum of two columns, one a product of two columns made for it: one operation x * y + z -------------
////
//// (Stan's add(z, elt_multiply(x, y)) or add(elt_multiply(x, y), z), however the model writes it: the sum
////  reads the product's two operands at the same rows, and the product, read by nothing then, never runs;
////  its replay row by row: Stan's own fma on the vars of each row, on the evaluation's tape, counted)
inline const stan::math::var* replay_of_a_product_added_at_rows(operation& op,
                                                                 const long* rows,
                                                                 const long n) {

      inside_the_engine inside;
      const stan::math::var* v[3] = {nullptr, nullptr, nullptr};
      stan::math::var one[3];
      for (int j = 0; j < 3; j++) {
            if (is_one(op.operands[j])) one[j] = var_of_the_replay(op.operands[j], nullptr, 0);
            else v[j] = vars_at_rows(op.operands[j], rows, n);
      }
      stan::math::var* out = vars_kept_for_a_read(n);
      for (long i = 0; i < n; i++) {
            out[i] = stan::math::fma(v[0] == nullptr ? one[0] : v[0][i], v[1] == nullptr ? one[1] : v[1][i],
                                     v[2] == nullptr ? one[2] : v[2][i]);
      }
      return out;

}
inline const stan::math::var* replay_of_a_product_added(operation& op) {

      return replay_of_a_product_added_at_rows(op, nullptr, op.R);

}
//// ---- A chain of arithmetic of columns made for one another: one operation ----------------------------------
////
//// (numbers of the thread for the steps of a chain: the operands' numbers repeated, the steps' values and
////  adjoints, those of the operands; made once, larger when a chunk needs more)
struct chain_numbers_scratch_of_the_chain {
      double* data = nullptr;
      long cap = 0;
      ~chain_numbers_scratch_of_the_chain() {
            ::nico::made_once_per_chain::release(data);
            data = nullptr;
            cap = 0;
      }
};
inline double* numbers_of_the_chains(const long n) {

      struct the_chain_numbers_scratch_of_the_chain {};
      chain_numbers_scratch_of_the_chain& buf = ::nico::made_once_per_chain::object_made_once<
          chain_numbers_scratch_of_the_chain,
          the_chain_numbers_scratch_of_the_chain>();
      if (buf.cap < n) {
            double* const next = static_cast<double*>(::nico::made_once_per_chain::take(
                64,
                static_cast<std::size_t>(n) * sizeof(double),
                "numbers_of_the_chains"));
            ::nico::made_once_per_chain::release(buf.data);
            buf.data = next;
            buf.cap = n;
      }
      return buf.data;

}
struct kernel_of_a_chain_of_arithmetic {

      //// (a small vector read at an index by a step: all its values)
      static bool small_vector(const operand& o) {

            return o.kind == small_vars || o.kind == small_numbers;

      }
      //// (the numbers of the thread each operand takes, from where: the chunk's rows, or all the values of a
      ////  small vector; their sum)
      static std::uint16_t scalar_operand_mask(const operation& op) noexcept {

            std::uint16_t m = 0;
            for (int j = 0; j < op.n_operands && j < 16; j++) {
                  if (is_one(op.operands[j])) m |= static_cast<std::uint16_t>(1u << j);
            }
            return m;

      }
      static long room_of_the_operands(const operation& op,
                                       const long n,
                                       const std::uint16_t op_mask,
                                       const std::uint16_t omask,
                                       long* at_place) {

            const std::uint16_t gmask = op.chain->gather_index_mask;
            const std::uint16_t tmask = op.chain->gather_table_mask;
            long room = 0;
            for (int j = 0; j < op.n_operands; j++) {
                  at_place[j] = room;
                  if (((op_mask >> j) & 1) == 0 || ((gmask >> j) & 1) != 0 || ((omask >> j) & 1) != 0) continue;
                  const operand& o = op.operands[j];
                  if (((tmask >> j) & 1) != 0 || small_vector(o)) {
                        const bool is_num = (o.kind == small_numbers || o.kind == cut_numbers);
                        if ((is_num && o.stride == 1) || !bigger_than_min_of_50_and_chunk_size(o.rows)
                            || !is_num) {
                              continue;
                        }
                        room += std::max(n, o.rows);
                  } else {
                        room += n;
                  }
            }
            return room;

      }
      static std::uint16_t numbers_of_the_operands(operation& op,
                                                   const long b,
                                                   const long n,
                                                   const bool gather,
                                                   const std::uint16_t op_mask,
                                                   const std::uint16_t omask,
                                                   double* one_val,
                                                   double* repeated,
                                                   const long* at_place,
                                                   const double** at) {

            const std::uint16_t gmask = op.chain->gather_index_mask;
            const std::uint16_t tmask = op.chain->gather_table_mask;
            std::uint16_t adv_mask = 0;
            for (int j = 0; j < op.n_operands; j++) {
                  if (((op_mask >> j) & 1) == 0 || ((gmask >> j) & 1) != 0) {
                        at[j] = op.values.data();
                        continue;
                  }
                  const operand& o = op.operands[j];
                  if (((omask >> j) & 1) != 0) {
                        one_val[j] = number_of(o);
                        at[j] = op.values.data();
                        continue;
                  }
                  double* const r = repeated + at_place[j];
                  if (((tmask >> j) & 1) != 0 || small_vector(o)) {
                        const bool is_num = (o.kind == small_numbers || o.kind == cut_numbers);
                        if (is_num && o.stride == 1) {
                              at[j] = o.numbers;
                        } else if (o.rows > 0 && !bigger_than_min_of_50_and_chunk_size(o.rows)) {
                              const chain_of_arithmetic& ch = *op.chain;
                              const long eval = state_of_this_thread().evaluations;
                              if (ch.cached_table_eval != eval) {
                                    ch.cached_table_eval = eval;
                                    for (int m = 0; m < max_operands; m++) {
                                          ch.cached_tables[m] = nullptr;
                                    }
                              }
                              const void* const src_p = is_num
                                  ? static_cast<const void*>(o.numbers)
                                  : static_cast<const void*>(o.vars);
                              if (ch.cached_tables[j] != nullptr
                                  && ch.cached_table_src[j] == src_p
                                  && ch.cached_table_stride[j] == o.stride
                                  && ch.cached_table_rows[j] == o.rows) {
                                    at[j] = ch.cached_tables[j];
                              } else {
                                    const long rows_tbl = o.rows;
                                    const long stride_tbl = o.stride;
                                    double* __restrict__ const tbl
                                        = numbers_of_the_evaluation(rows_tbl);
                                    if (is_num) {
                                          const double* const from = o.numbers;
                                          for (long k = 0; k < rows_tbl; k++) {
                                                tbl[k] = from[k * stride_tbl];
                                          }
                                    } else {
                                          const stan::math::var* const from = o.vars;
                                          for (long k = 0; k < rows_tbl; k++) {
                                                tbl[k] = from[k * stride_tbl].vi_->val_;
                                          }
                                    }
                                    ch.cached_table_src[j] = src_p;
                                    ch.cached_table_stride[j] = stride_tbl;
                                    ch.cached_table_rows[j] = rows_tbl;
                                    ch.cached_tables[j] = tbl;
                                    at[j] = tbl;
                              }
                        } else if (o.rows <= 0 || !is_num) {
                              at[j] = op.values.data();
                        } else {
                              const long rows_tbl = o.rows;
                              const long stride_tbl = o.stride;
                              double* __restrict__ const to = r;
                              if (is_num) {
                                    const double* const from = o.numbers;
                                    for (long k = 0; k < rows_tbl; k++) {
                                          to[k] = from[k * stride_tbl];
                                    }
                              } else {
                                    const stan::math::var* const from = o.vars;
                                    for (long k = 0; k < rows_tbl; k++) {
                                          to[k] = from[k * stride_tbl].vi_->val_;
                                    }
                              }
                              at[j] = r;
                        }
                  } else {
                        at[j] = column_of(op, j, b, n, gather);
                        if (j < 16) adv_mask |= static_cast<std::uint16_t>(1u << j);
                  }
            }
            return adv_mask;

      }
      //// (the inputs a step of that kind reads)
      static int inputs_of_a_step(const int kind) {

            if (kind == chain_fma) return 3;
            return kind == chain_minus || kind == chain_square || kind == chain_function ? 1 : 2;

      }
      __attribute__((always_inline)) static inline void value_of_the_step(const operation& op,
                                    const long b,
                                    const long off,
                                    const long chunk_n,
                                    const step_of_a_chain& s,
                                    const double* const* at,
                                    const double* one_val,
                                    const std::uint16_t omask,
                                    const long n,
                                    double* __restrict__ to) {

            const bool sx = s.in[0] < 16 && ((omask >> s.in[0]) & 1) != 0;
            const bool sy = s.in[1] < 16 && ((omask >> s.in[1]) & 1) != 0;
            const bool sz = s.in[2] < 16 && ((omask >> s.in[2]) & 1) != 0;
            const column_t x(at[s.in[0]], n);
            const column_t y(at[s.in[1]], n);
            const column_t z(at[s.in[2]], n);
            values_t out(to, n);
            switch (s.kind) {
            case chain_add:
                  if (!sx && !sy) out = x + y;
                  else if (!sx && sy) out = x + one_val[s.in[1]];
                  else if (sx && !sy) out = one_val[s.in[0]] + y;
                  else out.setConstant(one_val[s.in[0]] + one_val[s.in[1]]);
                  break;
            case chain_subtract:
                  if (!sx && !sy) out = x - y;
                  else if (!sx && sy) out = x - one_val[s.in[1]];
                  else if (sx && !sy) out = one_val[s.in[0]] - y;
                  else out.setConstant(one_val[s.in[0]] - one_val[s.in[1]]);
                  break;
            case chain_multiply:
                  if (!sx && !sy) out = x * y;
                  else if (!sx && sy) out = x * one_val[s.in[1]];
                  else if (sx && !sy) out = one_val[s.in[0]] * y;
                  else out.setConstant(one_val[s.in[0]] * one_val[s.in[1]]);
                  break;
            case chain_divide:
                  if constexpr (true) {
                        if (sx == false && sy == false) {
                              out = x / y;
                        } else if (sx == false && sy) {
                              const double sv = one_val[s.in[1]];
                              const double inv_s = 1.0 / sv;
                              if (std::isfinite(sv) && sv != 0.0 && std::isfinite(inv_s) && inv_s != 0.0) {
                                    out = x * inv_s;
                              } else {
                                    out = x / sv;
                              }
                        } else if (sx && sy == false) {
                              out = one_val[s.in[0]] / y;
                        } else {
                              out.setConstant(one_val[s.in[0]] / one_val[s.in[1]]);
                        }
                  } else {
                  if (!sx && !sy) out = x / y;
                  else if (!sx && sy) out = x / one_val[s.in[1]];
                  else if (sx && !sy) out = one_val[s.in[0]] / y;
                  else out.setConstant(one_val[s.in[0]] / one_val[s.in[1]]);
                  }
                  break;
            case chain_minus:
                  if (!sx) out = -x;
                  else out.setConstant(-one_val[s.in[0]]);
                  break;
            case chain_square:
                  if (!sx) out = x.square();
                  else { const double v0 = one_val[s.in[0]]; out.setConstant(v0 * v0); }
                  break;
            case chain_gather: {
                  const operand& src = op.operands[s.in[0]];
                  const bool direct_vars = (src.kind == small_vars || src.kind == cut_vars)
                      && bigger_than_min_of_50_and_chunk_size(src.rows);
                  const double* __restrict__ v = at[s.in[0]];
                  if (((op.chain->gather_index_mask >> s.in[1]) & 1) != 0) {
                        const int* const base = op.operands[s.in[1]].integers;
                        const long* const r = rows_for(op, s.in[1]);
                        if (r == nullptr) {
                              const int* __restrict__ idx = base + first_for(op, s.in[1], b) + off;
                              //// (an index that is one value over these rows, as the pattern or the study of a
                              ////  chunk of subjects kept in their sorted order is: the table's entry read once.
                              ////  The first and the last are compared first, so rows whose index changes pay
                              ////  nothing more)
                              bool one_value = n >= 8 && idx[0] == idx[n - 1];
                              if (one_value) {
                                    const int first_index = idx[0];
                                    int differs = 0;
                                    for (long i = 1; i < n - 1; i++) differs |= idx[i] ^ first_index;
                                    one_value = differs == 0;
                              }
                              if (one_value) {
                                    const long entry = static_cast<long>(idx[0]) - 1;
                                    std::fill(to, to + n,
                                              !direct_vars ? v[entry] : src.vars[entry * src.stride].vi_->val_);
                              } else if (!direct_vars) {
                                    for (long i = 0; i < n; i++) to[i] = v[idx[i] - 1];
                              } else {
                                    const stan::math::var* const vars = src.vars;
                                    const long st = src.stride;
                                    for (long i = 0; i < n; i++) to[i] = vars[(static_cast<long>(idx[i]) - 1) * st].vi_->val_;
                              }
                        } else {
                              const long* const __restrict__ rs = r + off;
                              if (!direct_vars) {
                                    for (long i = 0; i < n; i++) to[i] = v[base[rs[i]] - 1];
                              } else {
                                    const stan::math::var* const vars = src.vars;
                                    const long st = src.stride;
                                    for (long i = 0; i < n; i++) to[i] = vars[(static_cast<long>(base[rs[i]]) - 1) * st].vi_->val_;
                              }
                        }
                  } else {
                        if (sy) {
                              const long idx0 = static_cast<long>(one_val[s.in[1]]) - 1;
                              const double val0 = !direct_vars ? v[idx0] : src.vars[idx0 * src.stride].vi_->val_;
                              std::fill(to, to + n, val0);
                        } else {
                              const double* const index = at[s.in[1]];
                              if (!direct_vars) {
                                    for (long i = 0; i < n; i++) to[i] = v[static_cast<long>(index[i]) - 1];
                              } else {
                                    const stan::math::var* const vars = src.vars;
                                    const long st = src.stride;
                                    for (long i = 0; i < n; i++) to[i] = vars[(static_cast<long>(index[i]) - 1) * st].vi_->val_;
                              }
                        }
                  }
                  break;
            }
            default: {
                  //// (the fma step: Stan's own fma of numbers, std::fma, one rounding)
                  const double one_x = sx ? one_val[s.in[0]] : 0.0;
                  const double one_y = sy ? one_val[s.in[1]] : 0.0;
                  const double one_z = sz ? one_val[s.in[2]] : 0.0;
                  for (long i = 0; i < n; i++) {
                        out.coeffRef(i) = std::fma(sx ? one_x : x.coeff(i),
                                                   sy ? one_y : y.coeff(i),
                                                   sz ? one_z : z.coeff(i));
                  }
                  break;
            }
            }

      }
      static void forward(operation& op,
                          const long b,
                          const long n) {

            const chain_of_arithmetic& c = *op.chain;
            if (op.n_operands == 1 && c.steps == 2
                && c.step[0].kind == chain_minus && c.step[0].in[0] == 0
                && c.step[1].kind == chain_function && c.step[1].in[0] == first_step_of_a_chain
                && !is_one(op.operands[0]) && ((c.gather_table_mask | c.gather_index_mask) == 0)
                && !small_vector(op.operands[0]) && !op.keeps_its_values && op.original < 0 && n > 0) {
                  const double* __restrict__ x = column_of(op, 0, b, n, true);
                  double* __restrict__ neg = (n <= op.scratch.rows() && op.scratch.cols() > 0)
                      ? op.scratch.col(0).data() : numbers_of_the_chains(n);
                  for (long i = 0; i < n; i++) neg[i] = -x[i];
                  c.values_of_step[1](neg, op.values.data(), n);
                  if (op.adjoints.data() != nullptr && n <= op.scratch.rows()) {
                        op.chain_steps_of_chunk = chunks_begun_in_the_thread;
                        op.chain_steps_first = b;
                        op.chain_steps_count = n;
                  }
                  return;
            }
            if constexpr (true) {
                  if (op.n_operands == 2 && c.steps == 2 && n > 0
                      && c.step[1].kind == chain_function && c.step[1].in[0] == first_step_of_a_chain
                      && ((c.gather_table_mask | c.gather_index_mask) == 0)
                      && op.keeps_its_values == false && op.original < 0) {
                        const int k0 = c.step[0].kind;
                        const int in0 = c.step[0].in[0];
                        const int in1 = c.step[0].in[1];
                        const bool o0_one = is_one(op.operands[0]);
                        const bool o1_one = is_one(op.operands[1]);
                        if ((k0 == chain_multiply || k0 == chain_divide || k0 == chain_add || k0 == chain_subtract)
                            && ((in0 == 0 && in1 == 1) || (in0 == 1 && in1 == 0))
                            && (o0_one != o1_one)) {
                              const int v_idx = o0_one ? 1 : 0;
                              const int s_idx = o0_one ? 0 : 1;
                              const bool v_is_first = (in0 == v_idx);
                              if ((k0 != chain_divide || v_is_first) && small_vector(op.operands[v_idx]) == false) {
                                    const double* __restrict__ x = column_of(op, v_idx, b, n, true);
                                    const double s = number_of(op.operands[s_idx]);
                                    double* __restrict__ buf = (n <= op.scratch.rows() && op.scratch.cols() > 0)
                                        ? op.scratch.col(0).data() : numbers_of_the_chains(n);
                                    if (k0 == chain_multiply) {
                                          for (long i = 0; i < n; i++) buf[i] = x[i] * s;
                                    } else if (k0 == chain_divide) {
                                          const double inv_s = 1.0 / s;
                                          if (std::isfinite(s) && s != 0.0 && std::isfinite(inv_s) && inv_s != 0.0) {
                                                for (long i = 0; i < n; i++) buf[i] = x[i] * inv_s;
                                          } else {
                                                for (long i = 0; i < n; i++) buf[i] = x[i] / s;
                                          }
                                    } else if (k0 == chain_add) {
                                          for (long i = 0; i < n; i++) buf[i] = x[i] + s;
                                    } else if (v_is_first) {
                                          for (long i = 0; i < n; i++) buf[i] = x[i] - s;
                                    } else {
                                          for (long i = 0; i < n; i++) buf[i] = s - x[i];
                                    }
                                    c.values_of_step[1](buf, op.values.data(), n);
                                    if (op.adjoints.data() != nullptr && n <= op.scratch.rows()) {
                                          op.chain_steps_of_chunk = chunks_begun_in_the_thread;
                                          op.chain_steps_first = b;
                                          op.chain_steps_count = n;
                                    }
                                    return;
                              }
                        }
                  }
            }
            const std::uint16_t omask = scalar_operand_mask(op);
            long at_place[max_operands];
            const long room = room_of_the_operands(op, n, 0xFFFFu, omask, at_place);
            const long tile_rows = std::max(128L, std::min(512L, 2048L / std::max(1, c.steps)));
            const long step_cap = std::min(std::max(1L, n), tile_rows);
            double* const numbers = numbers_of_the_chains(room + c.steps * step_cap);
            double one_val[max_operands] = {};
            const double* base_at[max_operands];
            const std::uint16_t adv_mask = numbers_of_the_operands(
                op, b, n, true, 0xFFFFu, omask, one_val, numbers, at_place, base_at);
            const bool keep_steps = op.adjoints.data() != nullptr && n <= op.scratch.rows();
            //// (a chain that keeps its values for a later closing keeps its function steps' values beside them,
            ////  in rows from 0 in order)
            const operation& keeper = op.original >= 0 ? state_of_this_thread().pool[op.original] : op;
            kept_steps_of_a_chain* const steps_kept = keeper.keeps_its_values && op.rows == nullptr
                    && keeper.evaluation_of_the_kept_rows == state_of_this_thread().evaluations
                ? kept_steps_at(keeper.kept_values, false) : nullptr;
            double* const steps_kept_to = steps_kept != nullptr && b == steps_kept->rows && b + n <= keeper.R
                ? keeper.kept_values + keeper.R : nullptr;
            const double* at[first_step_of_a_chain + most_steps_of_a_chain];
            for (long off = 0; off < n; off += step_cap) {
                  const long len = std::min(step_cap, n - off);
                  for (int j = 0; j < op.n_operands; j++) {
                        at[j] = ((adv_mask >> j) & 1) != 0 ? base_at[j] + off : base_at[j];
                  }
                  for (int s = 0; s < c.steps; s++) {
                        const int kept = (keep_steps && s + 1 < c.steps) ? c.column_of_step[s] : -1;
                        double* const to = s + 1 == c.steps ? op.values.data() + off
                            : (kept >= 0 && kept < op.scratch.cols()) ? op.scratch.col(kept).data() + off
                            : numbers + room + s * step_cap;
                        if (c.step[s].kind == chain_function) {
                              const int in0 = c.step[s].in[0];
                              if (in0 < 16 && ((omask >> in0) & 1) != 0) {
                                    std::fill(to, to + len, one_val[in0]);
                                    c.values_of_step[s](to, to, len);
                              } else {
                                    c.values_of_step[s](at[in0], to, len);
                              }
                        } else {
                              value_of_the_step(op, b, off, n, c.step[s], at, one_val, omask, len, to);
                        }
                        at[first_step_of_a_chain + s] = to;
                        if (steps_kept_to != nullptr && c.step[s].kind == chain_function && s + 1 < c.steps) {
                              const int column = c.column_of_step[s];
                              if (column >= 0 && column < steps_kept->columns) {
                                    double* const into = steps_kept_to + static_cast<long>(column) * keeper.R + b;
                                    std::memcpy(into + off, to, static_cast<std::size_t>(len) * sizeof(double));
                              }
                        }
                  }
            }
            if (steps_kept_to != nullptr) steps_kept->rows = b + n;
            if (keep_steps) {
                  op.chain_steps_of_chunk = chunks_begun_in_the_thread;
                  op.chain_steps_first = b;
                  op.chain_steps_count = n;
            }

      }
      static void reverse(operation& op,
                          const long b,
                          const long n) {

            const long L = op.n_operands;
            const chain_of_arithmetic& c = *op.chain;
            if (L == 1 && c.steps == 2 && n > 0 && op.written
                && c.step[0].kind == chain_minus && c.step[0].in[0] == 0
                && c.step[1].kind == chain_function && c.step[1].in[0] == first_step_of_a_chain
                && ((c.adjoint_skips_input_mask >> 1) & 1u) != 0u
                && !is_one(op.operands[0]) && ((c.gather_table_mask | c.gather_index_mask) == 0)
                && !small_vector(op.operands[0])) {
                  if (!adjoints_go_to(op, 0)) return;
                  double* __restrict__ tmp = (n <= op.scratch.rows() && op.scratch.cols() > 0)
                      ? op.scratch.col(0).data() : numbers_of_the_chains(n);
                  c.adjoint_of_step[1](nullptr, op.values.data(), op.adjoints.data(), tmp, n);
                  operation* const h = op.helds_in_the_plan[0] != nullptr
                      ? op.helds_in_the_plan[0] : op.operands[0].held_in_the_plan;
                  if (h != nullptr && h->adjoints.data() != nullptr
                      && h->adjoints.data() != op.adjoints.data()) {
                        double* __restrict__ dst = h->adjoints.data();
                        if (h->written) {
                              for (long i = 0; i < n; i++) dst[i] -= tmp[i];
                        } else {
                              for (long i = 0; i < n; i++) dst[i] = -tmp[i];
                              h->written = true;
                        }
                  } else {
                        for (long i = 0; i < n; i++) tmp[i] = -tmp[i];
                        add_into_the_operand(op, 0, b, n, column_t(tmp, n));
                  }
                  return;
            }
            if constexpr (true) {
                  if (L == 2 && c.steps == 2 && n > 0 && op.written
                      && c.step[1].kind == chain_function && c.step[1].in[0] == first_step_of_a_chain
                      && ((c.adjoint_skips_input_mask >> 1) & 1u) != 0u
                      && ((c.gather_table_mask | c.gather_index_mask) == 0)) {
                        const int k0 = c.step[0].kind;
                        const int in0 = c.step[0].in[0];
                        const int in1 = c.step[0].in[1];
                        const bool o0_one = is_one(op.operands[0]);
                        const bool o1_one = is_one(op.operands[1]);
                        if ((k0 == chain_multiply || k0 == chain_divide || k0 == chain_add || k0 == chain_subtract)
                            && ((in0 == 0 && in1 == 1) || (in0 == 1 && in1 == 0))
                            && (o0_one != o1_one)) {
                              const int v_idx = o0_one ? 1 : 0;
                              const int s_idx = o0_one ? 0 : 1;
                              const bool v_is_first = (in0 == v_idx);
                              if ((k0 != chain_divide || v_is_first)
                                  && small_vector(op.operands[v_idx]) == false
                                  && adjoints_go_to(op, s_idx) == false) {
                                    if (adjoints_go_to(op, v_idx) == false) return;
                                    const double s = number_of(op.operands[s_idx]);
                                    const double inv_s = (k0 == chain_divide) ? (1.0 / s) : 1.0;
                                    const bool use_inv_mul = (k0 == chain_divide)
                                                             && std::isfinite(s) && s != 0.0
                                                             && std::isfinite(inv_s) && inv_s != 0.0;
                                    const bool is_div = (k0 == chain_divide) && (use_inv_mul == false);
                                    const double scale = use_inv_mul ? inv_s
                                        : ((k0 == chain_multiply) ? s
                                           : ((k0 == chain_subtract && v_is_first == false) ? -1.0 : 1.0));
                                    const state_of_the_thread& st_ch = state_of_this_thread();
                                    const bool not_seeded
                                        = (static_cast<const heap_state_of_the_thread&>(st_ch).aux.c09_seeded_pass_of_the_evaluation
                                           != st_ch.evaluations);
                                    operation* const h = op.helds_in_the_plan[v_idx] != nullptr
                                        ? op.helds_in_the_plan[v_idx] : op.operands[v_idx].held_in_the_plan;
                                    const bool direct_h = not_seeded && h != nullptr && h->adjoints.data() != nullptr
                                                          && h->adjoints.data() != op.adjoints.data()
                                                          && op.operands[v_idx].positions == nullptr
                                                          && rows_for(op, v_idx) == nullptr;
                                    if (direct_h && h->written == false) {
                                          double* __restrict__ dst = h->adjoints.data();
                                          if (is_div == false && scale > 0.0 && std::isfinite(scale) && scale != 1.0
                                              && c.adjoint_scaled_of_the_function != nullptr
                                              && c.adjoint_of_step[1] == c.adjoint_of_the_function) {
                                                c.adjoint_scaled_of_the_function(nullptr, op.values.data(), op.adjoints.data(), dst, n, scale);
                                                h->written = true;
                                                return;
                                          }
                                          c.adjoint_of_step[1](nullptr, op.values.data(), op.adjoints.data(), dst, n);
                                          if (is_div) {
                                                for (long i = 0; i < n; i++) dst[i] = dst[i] / s;
                                          } else if (scale == -1.0) {
                                                for (long i = 0; i < n; i++) dst[i] = -dst[i];
                                          } else if (scale != 1.0) {
                                                for (long i = 0; i < n; i++) dst[i] = dst[i] * scale;
                                          }
                                          h->written = true;
                                          return;
                                    }
                                    double* __restrict__ tmp = (n <= op.scratch.rows() && op.scratch.cols() > 0)
                                        ? op.scratch.col(0).data() : numbers_of_the_chains(n);
                                    c.adjoint_of_step[1](nullptr, op.values.data(), op.adjoints.data(), tmp, n);
                                    if (direct_h) {
                                          double* __restrict__ dst = h->adjoints.data();
                                          if (h->written) {
                                                if (is_div) {
                                                      for (long i = 0; i < n; i++) dst[i] = dst[i] + tmp[i] / s;
                                                } else if (scale == 1.0) {
                                                      for (long i = 0; i < n; i++) dst[i] = dst[i] + tmp[i];
                                                } else if (scale == -1.0) {
                                                      for (long i = 0; i < n; i++) dst[i] = dst[i] - tmp[i];
                                                } else {
                                                      for (long i = 0; i < n; i++) dst[i] = dst[i] + tmp[i] * scale;
                                                }
                                          } else {
                                                if (is_div) {
                                                      for (long i = 0; i < n; i++) dst[i] = tmp[i] / s;
                                                } else if (scale == -1.0) {
                                                      for (long i = 0; i < n; i++) dst[i] = -tmp[i];
                                                } else {
                                                      for (long i = 0; i < n; i++) dst[i] = tmp[i] * scale;
                                                }
                                                h->written = true;
                                          }
                                    } else {
                                          if (is_div) {
                                                for (long i = 0; i < n; i++) tmp[i] = tmp[i] / s;
                                          } else if (scale == -1.0) {
                                                for (long i = 0; i < n; i++) tmp[i] = -tmp[i];
                                          } else if (scale != 1.0) {
                                                for (long i = 0; i < n; i++) tmp[i] = tmp[i] * scale;
                                          }
                                          add_into_the_operand(op, v_idx, b, n, column_t(tmp, n));
                                    }
                                    return;
                              }
                        }
                  }
            }
            bool has_adj[max_operands] = {};
            bool any = false;
            for (int j = 0; j < L; j++) {
                  has_adj[j] = adjoints_go_to(op, j);
                  any = any || has_adj[j];
            }
            if (!any || n <= 0) return;
            const int S = c.steps;
            const std::uint16_t omask = scalar_operand_mask(op);
            const bool scratch_valid = (op.chain_steps_of_chunk == chunks_begun_in_the_thread
                                        && op.chain_steps_first == b && op.chain_steps_count == n
                                        && n <= op.scratch.rows());
            //// (its function steps' values kept by the closing that ran it, when its forward did not run here)
            const operation& keeper = op.original >= 0 ? state_of_this_thread().pool[op.original] : op;
            const kept_steps_of_a_chain* const kept_across = !scratch_valid && op.rows == nullptr
                    && keeper.evaluation_of_the_kept_rows == state_of_this_thread().evaluations
                ? kept_steps_at(keeper.kept_values, false) : nullptr;
            const bool steps_kept_across = kept_across != nullptr && b >= 0 && b + n <= kept_across->rows;
            const double* const steps_kept_from = steps_kept_across ? keeper.kept_values + keeper.R : nullptr;
            const auto step_is_kept = [&](const int s) {

                  if (c.step[s].kind != chain_function) return false;
                  const int kept = c.column_of_step[s];
                  if (scratch_valid) return kept >= 0 && kept < op.scratch.cols();
                  return steps_kept_across && kept >= 0 && kept < kept_across->columns;

            };
            bool needed[most_steps_of_a_chain] = {};
            std::uint16_t need_op = 0;
            const auto flows = [&](const int k) {

                  return k >= first_step_of_a_chain || has_adj[k];

            };
            const auto need = [&](const int k) {

                  if (k >= first_step_of_a_chain) {
                        needed[k - first_step_of_a_chain] = true;
                  } else if (k >= 0 && k < 16) {
                        need_op |= static_cast<std::uint16_t>(1u << k);
                  }

            };
            for (int s = 0; s < S; s++) {
                  const step_of_a_chain& st = c.step[s];
                  switch (st.kind) {
                  case chain_multiply:
                  case chain_fma:
                        if (flows(st.in[1])) need(st.in[0]);
                        if (flows(st.in[0])) need(st.in[1]);
                        break;
                  case chain_divide:
                        need(st.in[1]);
                        if (flows(st.in[1]) && s + 1 < S) needed[s] = true;
                        break;
                  case chain_square:
                        need(st.in[0]);
                        break;
                  case chain_function:
                        if (flows(st.in[0])) {
                              if (((c.adjoint_skips_input_mask >> s) & 1u) == 0u) need(st.in[0]);
                              if (((c.adjoint_skips_output_mask >> s) & 1u) == 0u && s + 1 < S) needed[s] = true;
                        }
                        break;
                  case chain_gather:
                        if (flows(st.in[0]) && ((c.gather_index_mask >> st.in[1]) & 1) == 0) need(st.in[1]);
                        break;
                  default:
                        break;
                  }
            }
            for (int s = S - 2; s >= 0; s--) {
                  if (!needed[s] || step_is_kept(s)) continue;
                  const step_of_a_chain& st = c.step[s];
                  for (int k = 0; k < inputs_of_a_step(st.kind); k++) {
                        if (st.kind == chain_gather && k == 1 && ((c.gather_index_mask >> st.in[1]) & 1) != 0) continue;
                        need(st.in[k]);
                  }
            }
            if ((need_op & static_cast<std::uint16_t>(~c.rev_reads_operand_mask)) != 0) {
                  need_op = 0xFFFFu;
            }
            long at_place[max_operands];
            const long room = room_of_the_operands(op, n, need_op, omask, at_place);
            const std::uint16_t tmask = c.gather_table_mask;
            bool is_tbl_op[max_operands] = {};
            bool direct_tbl_scatter[max_operands] = {};
            operation* cand_held[max_operands] = {};
            operation* direct_held[max_operands] = {};
            bool prev_held_written[max_operands] = {};
            for (int j = 0; j < L; j++) {
                  if (!has_adj[j] || ((omask >> j) & 1) != 0) continue;
                  is_tbl_op[j] = ((tmask >> j) & 1) != 0 || small_vector(op.operands[j]);
                  if (is_tbl_op[j] && ((tmask >> j) & 1) != 0) {
                        const operand& o = op.operands[j];
                        if ((o.kind == small_vars || o.kind == cut_vars) && o.vars != nullptr
                            && bigger_than_min_of_50_and_chunk_size(o.rows)) {
                              bool gather_table_only = true;
                              for (int s = 0; s < S && gather_table_only; s++) {
                                    const step_of_a_chain& st = c.step[s];
                                    const int nin = inputs_of_a_step(st.kind);
                                    for (int k = 0; k < nin; k++) {
                                          if (st.in[k] == j && !(st.kind == chain_gather && k == 0)) {
                                                gather_table_only = false;
                                                break;
                                          }
                                    }
                              }
                              direct_tbl_scatter[j] = gather_table_only;
                        }
                  }
                  if (!is_tbl_op[j]) {
                        operation* const hp = j < operands_in_the_first_lines ? op.helds_in_the_plan[j] : nullptr;
                        cand_held[j] = hp != nullptr ? hp : op.operands[j].held_in_the_plan;
                  }
            }
            long adj_room = 0;
            long adj_place[max_operands];
            const long tile_rows = std::max(128L, std::min(512L, 2048L / std::max(1, S)));
            const long step_cap = std::min(n, tile_rows);
            for (int j = 0; j < L; j++) {
                  adj_place[j] = adj_room;
                  if (!has_adj[j] || ((omask >> j) & 1) != 0) continue;
                  operation* const h = cand_held[j];
                  if (h != nullptr && h->adjoints.data() != nullptr && h->adjoints.data() != op.adjoints.data()) {
                        bool unique_h = true;
                        for (int j2 = 0; j2 < L; j2++) {
                              if (j2 != j && cand_held[j2] != nullptr
                                  && (cand_held[j2] == h || cand_held[j2]->adjoints.data() == h->adjoints.data())) {
                                    unique_h = false;
                                    break;
                              }
                        }
                        if (unique_h) {
                              direct_held[j] = h;
                              prev_held_written[j] = h->written;
                              continue;
                        }
                  }
                  if (direct_tbl_scatter[j]) continue;
                  if (step_cap == n && c.uses[j] == 1 && !is_tbl_op[j]) continue;
                  adj_room += is_tbl_op[j] ? std::max(n, op.operands[j].rows) : n;
            }
            double* const numbers = numbers_of_the_chains(room + 2 * S * step_cap + adj_room);
            double* const values = numbers + room;
            double* const adjoints = values + S * step_cap;
            double* const of_the_operands = adjoints + S * step_cap;
            double one_val[max_operands] = {};
            const double* base_at[max_operands];
            const std::uint16_t adv_mask = numbers_of_the_operands(
                op, b, n, false, need_op, omask, one_val, numbers, at_place, base_at);
            bool any_written_op[max_operands] = {};
            double one_adj[max_operands] = {};
            const double* at[first_step_of_a_chain + most_steps_of_a_chain];
            for (long off = 0; off < n; off += step_cap) {
                  const long len = std::min(step_cap, n - off);
                  for (int j = 0; j < L; j++) {
                        at[j] = ((adv_mask >> j) & 1) != 0 ? base_at[j] + off : base_at[j];
                  }
                  for (int s = 0; s < S; s++) at[first_step_of_a_chain + s] = op.values.data() + off;
                  for (int s = 0; s + 1 < S; s++) {
                        if (!needed[s]) continue;
                        if (step_is_kept(s)) {
                              const long column = c.column_of_step[s];
                              at[first_step_of_a_chain + s] = scratch_valid
                                  ? op.scratch.col(column).data() + off
                                  : steps_kept_from + column * keeper.R + b + off;
                              continue;
                        }
                        if (c.step[s].kind == chain_function) {
                              const int in0 = c.step[s].in[0];
                              if (in0 < 16 && ((omask >> in0) & 1) != 0) {
                                    std::fill(values + s * step_cap, values + s * step_cap + len, one_val[in0]);
                                    c.values_of_step[s](values + s * step_cap, values + s * step_cap, len);
                              } else {
                                    c.values_of_step[s](at[in0], values + s * step_cap, len);
                              }
                        } else {
                              value_of_the_step(op, b, off, n, c.step[s], at, one_val, omask, len, values + s * step_cap);
                        }
                        at[first_step_of_a_chain + s] = values + s * step_cap;
                  }
                  bool written[first_step_of_a_chain + most_steps_of_a_chain] = {};
                  const auto give = [&](const int k,
                                        const auto& g) {

                        if (k >= first_step_of_a_chain) {
                              values_t into(adjoints + (k - first_step_of_a_chain) * step_cap, len);
                              if (written[k]) {
                                    into += g;
                              } else {
                                    into = g;
                                    written[k] = true;
                              }
                              return;
                        }
                        if (!has_adj[k]) return;
                        if (k < 16 && ((omask >> k) & 1) != 0) {
                              one_adj[k] += g.sum();
                              return;
                        }
                        if (direct_held[k] != nullptr) {
                              values_t into(direct_held[k]->adjoints.data() + off, len);
                              if (prev_held_written[k] || written[k]) {
                                    into += g;
                              } else {
                                    into = g;
                              }
                              written[k] = true;
                              any_written_op[k] = true;
                              return;
                        }
                        if (step_cap == n && c.uses[k] == 1 && !is_tbl_op[k]) {
                              add_into_the_operand(op, k, b, n, g);
                              return;
                        }
                        values_t into(of_the_operands + adj_place[k] + off, len);
                        if (written[k]) {
                              into += g;
                        } else {
                              into = g;
                              written[k] = true;
                              any_written_op[k] = true;
                        }

                  };
                  for (int s = S - 1; s >= 0; s--) {
                        if (s + 1 < S && !written[first_step_of_a_chain + s]) continue;
                        const step_of_a_chain& st = c.step[s];
                        const bool sx = st.in[0] < 16 && ((omask >> st.in[0]) & 1) != 0;
                        const bool sy = st.in[1] < 16 && ((omask >> st.in[1]) & 1) != 0;
                        const column_t a(s + 1 == S ? op.adjoints.data() + off : adjoints + s * step_cap, len);
                        const column_t x(at[st.in[0]], len);
                        const column_t y(at[st.in[1]], len);
                        const column_t v(at[first_step_of_a_chain + s], len);
                        switch (st.kind) {
                        case chain_add:
                              give(st.in[0], a);
                              give(st.in[1], a);
                              break;
                        case chain_subtract:
                              give(st.in[0], a);
                              give(st.in[1], -a);
                              break;
                        case chain_multiply:
                              if (sy) give(st.in[0], a * one_val[st.in[1]]);
                              else give(st.in[0], a * y);
                              if (sx) give(st.in[1], a * one_val[st.in[0]]);
                              else give(st.in[1], a * x);
                              break;
                        case chain_divide:
                              if (sy) {
                                    const double yv = one_val[st.in[1]];
                                    const double inv_y = 1.0 / yv;
                                    if (std::isfinite(yv) && yv != 0.0 && std::isfinite(inv_y) && inv_y != 0.0) {
                                          give(st.in[0], a * inv_y);
                                          give(st.in[1], (-inv_y) * (a * v));
                                    } else {
                                          give(st.in[0], a / yv);
                                          give(st.in[1], -a * v / yv);
                                    }
                              } else {
                                    give(st.in[0], a / y);
                                    give(st.in[1], -a * v / y);
                              }
                              break;
                        case chain_minus:
                              give(st.in[0], -a);
                              break;
                        case chain_square:
                              if (sx) give(st.in[0], (2.0 * one_val[st.in[0]]) * a);
                              else give(st.in[0], 2.0 * a * x);
                              break;
                        case chain_gather: {
                              if (!has_adj[st.in[0]]) break;
                              const operand& tbl_op = op.operands[st.in[0]];
                              const long tbl_rows = tbl_op.rows;
                              const double* __restrict__ ap = a.data();
                              //// (an index that is one value over these rows: the table's entry takes the sum of the
                              ////  rows' adjoints at once, nothing kept aside for it)
                              if (((c.gather_index_mask >> st.in[1]) & 1) != 0 && ((tmask >> st.in[0]) & 1) != 0
                                  && len >= 8 && (tbl_op.kind == small_vars || tbl_op.kind == cut_vars)
                                  && rows_for(op, st.in[1]) == nullptr) {
                                    const int* __restrict__ idx
                                        = op.operands[st.in[1]].integers + first_for(op, st.in[1], b) + off;
                                    if (idx[0] == idx[len - 1]) {
                                          const int first_index = idx[0];
                                          int differs = 0;
                                          for (long i = 1; i < len - 1; i++) differs |= idx[i] ^ first_index;
                                          if (differs == 0) {
                                                const long entry = static_cast<long>(first_index) - 1;
                                                tbl_op.vars[entry * tbl_op.stride].vi_->adj_ += a.sum();
                                                break;
                                          }
                                    }
                              }
                              if (direct_tbl_scatter[st.in[0]]
                                  || (((c.gather_index_mask >> st.in[1]) & 1) != 0
                                      && ((tmask >> st.in[0]) & 1) != 0
                                      && (tbl_op.kind == small_vars || tbl_op.kind == cut_vars)
                                      && bigger_than_min_of_50_and_chunk_size(tbl_rows))) {
                                    const stan::math::var* const vars = tbl_op.vars;
                                    const long st_v = tbl_op.stride;
                                    if (((c.gather_index_mask >> st.in[1]) & 1) != 0) {
                                          const int* const base = op.operands[st.in[1]].integers;
                                          const long* const r = rows_for(op, st.in[1]);
                                          if (r == nullptr) {
                                                const int* __restrict__ idx = base + first_for(op, st.in[1], b) + off;
                                                if (direct_tbl_scatter[st.in[0]] || len < 4
                                                    || (idx[0] == idx[1] && idx[len >> 1] == idx[(len >> 1) + 1])) {
                                                      int cur = idx[0];
                                                      double acc = ap[0];
                                                      for (long i = 1; i < len; i++) {
                                                            const int id = idx[i];
                                                            if (id == cur) {
                                                                  acc += ap[i];
                                                            } else {
                                                                  vars[(static_cast<long>(cur) - 1) * st_v].vi_->adj_ += acc;
                                                                  cur = id;
                                                                  acc = ap[i];
                                                            }
                                                      }
                                                      vars[(static_cast<long>(cur) - 1) * st_v].vi_->adj_ += acc;
                                                      break;
                                                }
                                          } else {
                                                const long* const __restrict__ rs = r + off;
                                                if (direct_tbl_scatter[st.in[0]] || len < 4
                                                    || (base[rs[0]] == base[rs[1]] && base[rs[len >> 1]] == base[rs[(len >> 1) + 1]])) {
                                                      int cur = base[rs[0]];
                                                      double acc = ap[0];
                                                      for (long i = 1; i < len; i++) {
                                                            const int id = base[rs[i]];
                                                            if (id == cur) {
                                                                  acc += ap[i];
                                                            } else {
                                                                  vars[(static_cast<long>(cur) - 1) * st_v].vi_->adj_ += acc;
                                                                  cur = id;
                                                                  acc = ap[i];
                                                            }
                                                      }
                                                      vars[(static_cast<long>(cur) - 1) * st_v].vi_->adj_ += acc;
                                                      break;
                                                }
                                          }
                                    } else if (direct_tbl_scatter[st.in[0]]) {
                                          if (sy) {
                                                const long entry = static_cast<long>(one_val[st.in[1]]) - 1;
                                                vars[entry * st_v].vi_->adj_ += a.sum();
                                          } else {
                                                const double* const index = at[st.in[1]];
                                                long cur = static_cast<long>(index[0]) - 1;
                                                double acc = ap[0];
                                                for (long i = 1; i < len; i++) {
                                                      const long id = static_cast<long>(index[i]) - 1;
                                                      if (id == cur) {
                                                            acc += ap[i];
                                                      } else {
                                                            vars[cur * st_v].vi_->adj_ += acc;
                                                            cur = id;
                                                            acc = ap[i];
                                                      }
                                                }
                                                vars[cur * st_v].vi_->adj_ += acc;
                                          }
                                          break;
                                    }
                              }
                              double* __restrict__ to = of_the_operands + adj_place[st.in[0]];
                              if (!any_written_op[st.in[0]]) {
                                    std::fill(to, to + tbl_rows, 0.0);
                                    any_written_op[st.in[0]] = true;
                              }
                              if (((c.gather_index_mask >> st.in[1]) & 1) != 0) {
                                    const int* const base = op.operands[st.in[1]].integers;
                                    const long* const r = rows_for(op, st.in[1]);
                                    //// (an entry that comes again one row after the other: its sum carried over
                                    ////  the run and written once, the same additions in the same order)
                                    if (r == nullptr) {
                                          const int* __restrict__ idx = base + first_for(op, st.in[1], b) + off;
                                          //// for (long i = 0; i < len; i++) to[idx[i] - 1] += ap[i];
                                          long i = 0;
                                          while (i < len) {
                                                const int entry = idx[i];
                                                double sum = to[entry - 1] + ap[i];
                                                ++i;
                                                while (i < len && idx[i] == entry) sum += ap[i++];
                                                to[entry - 1] = sum;
                                          }
                                    } else {
                                          const long* const __restrict__ rs = r + off;
                                          //// for (long i = 0; i < len; i++) to[base[rs[i]] - 1] += ap[i];
                                          long i = 0;
                                          while (i < len) {
                                                const int entry = base[rs[i]];
                                                double sum = to[entry - 1] + ap[i];
                                                ++i;
                                                while (i < len && base[rs[i]] == entry) sum += ap[i++];
                                                to[entry - 1] = sum;
                                          }
                                    }
                              } else {
                                    if (sy) {
                                          to[static_cast<long>(one_val[st.in[1]]) - 1] += a.sum();
                                    } else {
                                          const double* const index = at[st.in[1]];
                                          for (long i = 0; i < len; i++) to[static_cast<long>(index[i]) - 1] += ap[i];
                                    }
                              }
                              break;
                        }
                        case chain_function: {
                              if (!flows(st.in[0])) break;
                              const int in0 = st.in[0];
                              double* d = adjoints + s * step_cap;
                              bool direct_step = false;
                              bool direct_op_in = false;
                              if (in0 >= first_step_of_a_chain && !written[in0]) {
                                    d = adjoints + (in0 - first_step_of_a_chain) * step_cap;
                                    written[in0] = true;
                                    direct_step = true;
                              } else if (in0 < first_step_of_a_chain && has_adj[in0]
                                         && ((omask >> in0) & 1) == 0
                                         && direct_held[in0] != nullptr
                                         && !prev_held_written[in0] && !written[in0]) {
                                    d = direct_held[in0]->adjoints.data() + off;
                                    written[in0] = true;
                                    any_written_op[in0] = true;
                                    direct_op_in = true;
                              }
                              if (sx && ((c.adjoint_skips_input_mask >> s) & 1u) == 0u) {
                                    double* const sx_buf = values + s * step_cap;
                                    std::fill(sx_buf, sx_buf + len, one_val[in0]);
                                    c.adjoint_of_step[s](sx_buf, at[first_step_of_a_chain + s], a.data(), d, len);
                              } else {
                                    c.adjoint_of_step[s](at[in0], at[first_step_of_a_chain + s], a.data(), d, len);
                              }
                              if (!direct_step && !direct_op_in) give(in0, column_t(d, len));
                              break;
                        }
                        default:
                              if (sy) give(st.in[0], a * one_val[st.in[1]]);
                              else give(st.in[0], a * y);
                              if (sx) give(st.in[1], a * one_val[st.in[0]]);
                              else give(st.in[1], a * x);
                              give(st.in[2], a);
                              break;
                        }
                  }
            }
            for (int j = 0; j < L && j < 16; j++) {
                  if (((omask >> j) & 1) != 0 && has_adj[j] && one_adj[j] != 0.0) {
                        op.operands[j].node->adj_ += one_adj[j];
                  }
            }
            for (int j = 0; j < L; j++) {
                  if (!any_written_op[j]) continue;
                  if (direct_held[j] != nullptr) {
                        direct_held[j]->written = true;
                        continue;
                  }
                  const operand& o = op.operands[j];
                  const double* const g = of_the_operands + adj_place[j];
                  if (is_tbl_op[j]) {
                        for (long k = 0; k < o.rows; k++) {
                              if (g[k] != 0.0) o.vars[k * o.stride].vi_->adj_ += g[k];
                        }
                  } else {
                        add_into_the_operand(op, j, b, n, column_t(g, n));
                  }
            }

      }

};
//// (its replay row by row: Stan's own arithmetic on the vars of each row, on the evaluation's tape, counted)
inline const stan::math::var* replay_of_a_chain_at_rows(operation& op,
                                                         const long* rows,
                                                         const long n) {

      inside_the_engine inside;
      const chain_of_arithmetic& c = *op.chain;
      const stan::math::var* v[max_operands] = {};
      stan::math::var one[max_operands];
      for (int j = 0; j < op.n_operands; j++) {
            const operand& o = op.operands[j];
            if (is_one(o)) one[j] = var_of_the_replay(o, nullptr, 0);
            else if (o.kind != small_vars && o.kind != small_numbers
                     && ((c.gather_table_mask >> j) & 1) == 0)
                  v[j] = vars_at_rows(o, rows, n);
      }
      stan::math::var* out = vars_kept_for_a_read(n);
      stan::math::var s[most_steps_of_a_chain];
      for (long i = 0; i < n; i++) {
            const auto in = [&](const int k) -> stan::math::var {

                  if (k >= first_step_of_a_chain) return s[k - first_step_of_a_chain];
                  return v[k] == nullptr ? one[k] : v[k][i];

            };
            for (int t = 0; t < c.steps; t++) {
                  const step_of_a_chain& st = c.step[t];
                  switch (st.kind) {
                  case chain_add: s[t] = in(st.in[0]) + in(st.in[1]); break;
                  case chain_subtract: s[t] = in(st.in[0]) - in(st.in[1]); break;
                  case chain_multiply: s[t] = in(st.in[0]) * in(st.in[1]); break;
                  case chain_divide: s[t] = in(st.in[0]) / in(st.in[1]); break;
                  case chain_minus: s[t] = -in(st.in[0]); break;
                  case chain_square: s[t] = stan::math::square(in(st.in[0])); break;
                  case chain_function: s[t] = c.var_of_step[t](in(st.in[0])); break;
                  case chain_gather: {
                        const operand& o = op.operands[st.in[0]];
                        const long r = static_cast<long>(in(st.in[1]).val()) - 1;
                        s[t] = (o.kind == small_vars || o.kind == cut_vars)
                            ? o.vars[r * o.stride]
                            : stan::math::var(o.numbers[r * o.stride]);
                        break;
                  }
                  default: s[t] = stan::math::fma(in(st.in[0]), in(st.in[1]), in(st.in[2])); break;
                  }
            }
            out[i] = s[c.steps - 1];
      }
      return out;

}
inline const stan::math::var* replay_of_a_chain(operation& op) {

      return replay_of_a_chain_at_rows(op, nullptr, op.R);

}
//// (a function of one operand whose kernel ends a chain: its values and adjoints of a column, Stan's own on a
////  var)
template <typename F, typename = void>
struct function_ends_a_chain : std::false_type {};
template <typename F>
struct function_ends_a_chain<F, std::void_t<decltype(F::ends_a_chain)>>
    : std::integral_constant<bool, F::ends_a_chain> {};
template <::nico::chunked_var::call name, typename = void>
struct call_ends_a_chain : std::false_type {};
template <::nico::chunked_var::call name>
struct call_ends_a_chain<name, std::void_t<typename kernel_of<name>::function>>
    : std::integral_constant<bool, name != ::nico::chunked_var::call::of_an_index && name != ::nico::chunked_var::call::of_to_vector
                                       && function_ends_a_chain<typename kernel_of<name>::function>::value> {};
template <typename Function>
inline void values_of_a_function_of_a_chain(const double* x,
                                            double* y,
                                            const long n) {

      const column_t in(x, n);
      values_t out(y, n);
      Function::values(in, out);

}
template <typename Function>
inline void adjoint_of_a_function_of_a_chain(const double* x,
                                             const double* y,
                                             const double* a,
                                             double* d,
                                             const long n) {

      const column_t in(x, n);
      const column_t out(y, n);
      const column_t incoming(a, n);
      values_t into(d, n);
      Function::adjoint_into(in, out, incoming, into);

}
template <typename Function>
inline void adjoint_scaled_of_a_function_of_a_chain(const double* x,
                                                    const double* y,
                                                    const double* a,
                                                    double* d,
                                                    const long n,
                                                    const double scale) {

      const column_t in(x, n);
      const column_t out(y, n);
      const column_t incoming(a, n);
      values_t into(d, n);
      Function::adjoint_into(in, out, incoming * scale, into);

}
template <typename Function>
inline stan::math::var function_of_a_chain_of_a_var(const stan::math::var& x) {

      const double v = x.val();
      double y = 0.0;
      const column_t in(&v, 1);
      values_t out(&y, 1);
      Function::values(in, out);
      return stan::math::var(stan::math::make_callback_vari(y, [xvi = x.vi_](const auto& vi) mutable {

            xvi->adj_ += Function::scalar_adjoint(xvi->val_, vi.val_, vi.adj_);

      }));

}
template <::nico::chunked_var::call name>
inline void function_of_the_call(chain_of_arithmetic& c) {

      if constexpr (call_ends_a_chain<name>::value) {
            using F = typename kernel_of<name>::function;
            c.values_of_the_function = &values_of_a_function_of_a_chain<F>;
            c.adjoint_of_the_function = &adjoint_of_a_function_of_a_chain<F>;
            c.adjoint_scaled_of_the_function = &adjoint_scaled_of_a_function_of_a_chain<F>;
            c.function_of_a_var = &function_of_a_chain_of_a_var<F>;
            const int t = c.steps - 1;
            c.values_of_step[t] = c.values_of_the_function;
            c.adjoint_of_step[t] = c.adjoint_of_the_function;
            c.var_of_step[t] = c.function_of_a_var;
            if (!function_adjoint_uses_output<F>::value) {
                  c.adjoint_skips_output_mask |= (1u << t);
            }
            if (!function_adjoint_uses_input<F>::value) {
                  c.adjoint_skips_input_mask |= (1u << t);
            }
      }

}
//// (the kind of step a call of arithmetic is with that many operands; -1 for any other call)
constexpr int step_of_the_call(const ::nico::chunked_var::call name,
                               const int count) {

      return (name == ::nico::chunked_var::call::of_add && count == 2) ? chain_add
           : (name == ::nico::chunked_var::call::of_subtract && count == 2) ? chain_subtract
           : (name == ::nico::chunked_var::call::of_minus && count == 1) ? chain_minus
           : (name == ::nico::chunked_var::call::of_fma && count == 3) ? chain_fma
           : ((name == ::nico::chunked_var::call::of_elt_multiply || name == ::nico::chunked_var::call::of_multiply) && count == 2) ? chain_multiply
#ifdef NICO_HAND_WRITTEN_SIMD
           : ((name == ::nico::chunked_var::call::of_elt_divide || name == ::nico::chunked_var::call::of_divide) && count == 2) ? chain_divide
#endif
           //// (cut QD1 (ii'): outside a hand-written-SIMD build a division is never a step of a chain; it stays its own
           ////  operation, kernel_of_two_operands with stock's forms of each division)
           : (name == ::nico::chunked_var::call::of_square && count == 1) ? chain_square
           : -1;

}
//// (the steps of an operation of arithmetic: its chain, or its one step; false for any other operation)
inline bool steps_of_an_operation(const operation& m,
                                  chain_of_arithmetic& steps) {

      if (m.forward == &kernel_of_a_chain_of_arithmetic::forward && m.chain != nullptr) {
            steps = *m.chain;
            return true;
      }
      int kind = -1;
      if (m.forward == &kernel_of_two_operands<values_of_sum_of_two>::forward) kind = chain_add;
      else if (m.forward == &kernel_of_two_operands<values_of_difference_of_two>::forward) kind = chain_subtract;
      else if (m.forward == &kernel_of_one_operand<values_of_minus>::forward) kind = chain_minus;
      else if (m.forward == &kernel_of_fma::forward) kind = chain_fma;
      else if (m.forward == &kernel_of_two_operands<values_of_product_of_two>::forward) kind = chain_multiply;
#ifdef NICO_HAND_WRITTEN_SIMD
      else if (m.forward == &kernel_of_two_operands<values_of_quotient_of_two>::forward) kind = chain_divide;
#endif
      //// (cut QD1 (ii'): outside a hand-written-SIMD build a division is no step of a chain)
      else if (m.forward == &kernel_of_one_operand<values_of_square>::forward) kind = chain_square;
      if (kind < 0) return false;
      const int count = kind == chain_fma ? 3 : (kind == chain_minus || kind == chain_square) ? 1 : 2;
      if (m.n_operands != count) return false;
      steps.steps = 1;
      steps.step[0].kind = kind;
      for (int k = 0; k < 3; k++) steps.step[0].in[k] = k < count ? k : 0;
      return true;

}
struct chain_being_made {

      operand leaf[max_operands];
      int leaves = 0;
      long fused_ops[most_steps_of_a_chain];
      int n_fused_ops = 0;
      chain_of_arithmetic steps{chain_of_arithmetic::lightweight_tag{}};

};
inline bool same_operand_of_a_chain(const operand& a,
                                    const operand& b) {

      if (a.kind != b.kind) return false;
      if (a.kind == one_number) return std::memcmp(&a.number, &b.number, sizeof(double)) == 0;
      if (a.kind == one_integer) return a.number == b.number;
      if (a.kind == one_var) return a.node == b.node;
      return a.operation == b.operation && a.vars == b.vars && a.numbers == b.numbers
             && a.integers == b.integers && a.node == b.node && a.number == b.number && a.stride == b.stride
             && a.rows == b.rows && a.cols == b.cols && a.leading == b.leading && a.adjoints == b.adjoints
             && a.object == b.object;

}
//// (a column of R rows or one value)
inline bool column_or_one_of_the_rows(const operand& u,
                                      const long R) {

      if (is_one(u)) return true;
      if (!is_cut(u) || u.cols != 1 || u.kind == held_clone) return false;
      return (u.kind == held_operation ? state_of_this_thread().pool[u.operation].R : u.rows) == R;

}
//// (the input of the chain an operand is, a new one when the chain has none like it; -1 when it has 16)
inline int leaf_of_the_chain(chain_being_made& c,
                             const operand& u) {

      for (int j = 0; j < c.leaves; j++) {
            if (same_operand_of_a_chain(c.leaf[j], u)) return j;
      }
      if (c.leaves == max_operands) return -1;
      operand& v = c.leaf[c.leaves];
      v = u;
      //// (what a closing gives an operand while it runs, never kept by a new operation)
      v.positions = nullptr;
      v.column_in_the_plan = nullptr;
      v.held_in_the_plan = nullptr;
      return c.leaves++;

}
//// (an operand of a call as an input of the chain: the steps of the arithmetic it holds when that operation
////  was made for the same rows and no closing has run it yet, else the operand itself; -1 when the chain cannot
////  hold it)
inline bool plain_vari_cut_table(const operand& o) {

      if (o.cols != 1 || o.rows <= 0 || bigger_than_min_of_50_and_chunk_size(o.rows) || o.positions != nullptr) return false;
      if (o.kind == cut_numbers) return o.numbers != nullptr;
      if (o.kind != cut_vars || o.vars == nullptr) return false;
      for (long k = 0; k < o.rows; k++) {
            const std::uintptr_t raw = o.vars[k * o.stride].vi_.raw();
            if (raw == 0 || (raw & bit_of_a_handle) != 0) return false;
      }
      return true;

}
//// (the way before, kept as it was and called no more: each try made on a copy of the whole chain being made, and
////  the steps of the operation taken in copied into a chain of their own first)
inline int input_of_the_chain_tried_on_a_copy(chain_being_made& c,
                                              const operand& u,
                                              const long R,
                                              bool& took_steps) {

      if (u.kind == held_operation && u.stride == 1 && u.cols == 1 && u.positions == nullptr) {
            const operation& m = state_of_this_thread().pool[u.operation];
            //// (a small vector read at an index of the chain's rows, made for it and not run yet: a step that
            ////  reads the vector at the index; the vector and the index operands of the chain)
            const operand& vector = m.operands[0];
            const operand& index = m.operands[1];
            if (m.forward == &kernel_of_one_operand<values_of_an_index>::forward && m.n_operands == 2 && m.R == R
                && (vector.kind == small_vars || vector.kind == small_numbers || plain_vari_cut_table(vector))
                && vector.cols == 1
                && index.kind == cut_integers && index.rows == R && index.stride == 1 && index.positions == nullptr
                && !m.concatenates
                && m.multi_sources == 0 && m.recurrence < 0 && m.connected_closing == nullptr
                && m.run_in_evaluation != state_of_this_thread().evaluations
                && c.steps.steps + 1 < most_steps_of_a_chain) {
                  chain_being_made tried = c;
                  const int of_the_vector = leaf_of_the_chain(tried, vector);
                  const int of_the_index = of_the_vector < 0 ? -1 : leaf_of_the_chain(tried, index);
                  if (of_the_index >= 0) {
                        step_of_a_chain& step = tried.steps.step[tried.steps.steps++];
                        step.kind = chain_gather;
                        step.in[0] = of_the_vector;
                        step.in[1] = of_the_index;
                        step.in[2] = of_the_vector;
                        c = tried;
                        took_steps = true;
                        return first_step_of_a_chain + c.steps.steps - 1;
                  }
            }
            chain_of_arithmetic steps;
            if (m.R == R && m.source == 0 && !m.gathers && !m.concatenates && m.rows == nullptr && !m.one_piece
                && m.recurrence < 0 && m.connected_closing == nullptr && !m.reads_the_nuisance_block && !m.folds
                && !m.scans && !m.selects_one_row && m.multi_sources == 0
                && m.run_in_evaluation != state_of_this_thread().evaluations
                && steps_of_an_operation(m, steps)
                && c.steps.steps + steps.steps < most_steps_of_a_chain) {
                  bool has_fn = false;
                  for (int s = 0; s < steps.steps; s++) {
                        if (steps.step[s].kind == chain_function) { has_fn = true; break; }
                  }
                  const long max_age = has_fn
                      ? (steps.step[steps.steps - 1].kind == chain_function && m.chain_fusions == 0 ? 8L : 1L)
                      : (steps.steps == 1 ? 64L : (m.chain_fusions == 0 && steps.steps <= 12 ? 64L : 8L));
                  if (u.operation + max_age >= state_of_this_thread().taken) {
                        chain_being_made tried = c;
                        int input_of_its_operand[max_operands];
                        bool fits = true;
                        for (int j = 0; j < m.n_operands && fits; j++) {
                              //// (a small vector of a chain is read by its steps of a gather only)
                              fits = column_or_one_of_the_rows(m.operands[j], R)
                                  || (m.chain != nullptr
                                      && (m.operands[j].kind == small_vars || m.operands[j].kind == small_numbers
                                          || plain_vari_cut_table(m.operands[j])));
                              if (fits) {
                                    input_of_its_operand[j] = leaf_of_the_chain(tried, m.operands[j]);
                                    fits = input_of_its_operand[j] >= 0;
                              }
                        }
                        if (fits) {
                              const int first = tried.steps.steps;
                              for (int s = 0; s < steps.steps; s++) {
                                    step_of_a_chain step = steps.step[s];
                                    for (int k = 0; k < 3; k++) {
                                          const int i = step.in[k];
                                          step.in[k] = i >= first_step_of_a_chain ? i + first : input_of_its_operand[i];
                                    }
                                    tried.steps.step[first + s] = step;
                                    tried.steps.values_of_step[first + s] = steps.values_of_step[s];
                                    tried.steps.adjoint_of_step[first + s] = steps.adjoint_of_step[s];
                                    tried.steps.var_of_step[first + s] = steps.var_of_step[s];
                                    if (((steps.adjoint_skips_output_mask >> s) & 1u) != 0u) {
                                          tried.steps.adjoint_skips_output_mask |= (1u << (first + s));
                                    }
                                    if (((steps.adjoint_skips_input_mask >> s) & 1u) != 0u) {
                                          tried.steps.adjoint_skips_input_mask |= (1u << (first + s));
                                    }
                              }
                              tried.steps.steps = first + steps.steps;
                              if (tried.n_fused_ops < most_steps_of_a_chain) {
                                    tried.fused_ops[tried.n_fused_ops++] = u.operation;
                              }
                              c = tried;
                              took_steps = true;
                              return first_step_of_a_chain + c.steps.steps - 1;
                        }
                  }
            }
      }
      if (!column_or_one_of_the_rows(u, R)) return -1;
      return leaf_of_the_chain(c, u);

}
//// (the one step of an operation of arithmetic that is no chain, its kind and its inputs; false for any other)
inline bool one_step_of_an_operation(const operation& m,
                                     step_of_a_chain& step) {

      int kind = -1;
      if (m.forward == &kernel_of_two_operands<values_of_sum_of_two>::forward) kind = chain_add;
      else if (m.forward == &kernel_of_two_operands<values_of_difference_of_two>::forward) kind = chain_subtract;
      else if (m.forward == &kernel_of_one_operand<values_of_minus>::forward) kind = chain_minus;
      else if (m.forward == &kernel_of_fma::forward) kind = chain_fma;
      else if (m.forward == &kernel_of_two_operands<values_of_product_of_two>::forward) kind = chain_multiply;
#ifdef NICO_HAND_WRITTEN_SIMD
      else if (m.forward == &kernel_of_two_operands<values_of_quotient_of_two>::forward) kind = chain_divide;
#endif
      //// (cut QD1 (ii'): outside a hand-written-SIMD build a division is no step of a chain)
      else if (m.forward == &kernel_of_one_operand<values_of_square>::forward) kind = chain_square;
      if (kind < 0) return false;
      const int count = kind == chain_fma ? 3 : (kind == chain_minus || kind == chain_square) ? 1 : 2;
      if (m.n_operands != count) return false;
      step.kind = kind;
      for (int k = 0; k < 3; k++) step.in[k] = k < count ? k : 0;
      return true;

}
//// (as the way before, with each try made in the chain being made itself: a try adds leaves and steps at its end
////  only, so one that fails is taken back by its counts, and the steps of the operation taken in are read where
////  they are; no copy of the chain, of 4 kB, for each operand of each call of arithmetic of the evaluation)
inline int input_of_the_chain(chain_being_made& c,
                              const operand& u,
                              const long R,
                              bool& took_steps) {

      if (u.kind == held_operation && u.stride == 1 && u.cols == 1 && u.positions == nullptr) {
            const operation& m = state_of_this_thread().pool[u.operation];
            //// (a small vector read at an index of the chain's rows, made for it and not run yet: a step that
            ////  reads the vector at the index; the vector and the index operands of the chain)
            const operand& vector = m.operands[0];
            const operand& index = m.operands[1];
            if (m.forward == &kernel_of_one_operand<values_of_an_index>::forward && m.n_operands == 2 && m.R == R
                && (vector.kind == small_vars || vector.kind == small_numbers || plain_vari_cut_table(vector))
                && vector.cols == 1
                && index.kind == cut_integers && index.rows == R && index.stride == 1 && index.positions == nullptr
                && !m.concatenates
                && m.multi_sources == 0 && m.recurrence < 0 && m.connected_closing == nullptr
                && m.run_in_evaluation != state_of_this_thread().evaluations
                && c.steps.steps + 1 < most_steps_of_a_chain) {
                  const int leaves_before = c.leaves;
                  const int of_the_vector = leaf_of_the_chain(c, vector);
                  const int of_the_index = of_the_vector < 0 ? -1 : leaf_of_the_chain(c, index);
                  if (of_the_index >= 0) {
                        const int s_idx = c.steps.steps++;
                        step_of_a_chain& step = c.steps.step[s_idx];
                        step.kind = chain_gather;
                        step.in[0] = of_the_vector;
                        step.in[1] = of_the_index;
                        step.in[2] = of_the_vector;
                        c.steps.values_of_step[s_idx] = nullptr;
                        c.steps.adjoint_of_step[s_idx] = nullptr;
                        c.steps.var_of_step[s_idx] = nullptr;
                        took_steps = true;
                        return first_step_of_a_chain + s_idx;
                  }
                  c.leaves = leaves_before;
            }
            //// (its steps: those of its chain where they are, or the one step of its kernel)
            const chain_of_arithmetic* const chain_of_m
                = m.forward == &kernel_of_a_chain_of_arithmetic::forward && m.chain != nullptr ? m.chain : nullptr;
            step_of_a_chain its_one_step;
            int steps_of_m = 0;
            bool can_take = m.R == R && m.source == 0 && !m.gathers && !m.concatenates && m.rows == nullptr
                && !m.one_piece && m.recurrence < 0 && m.connected_closing == nullptr && !m.reads_the_nuisance_block
                && !m.folds && !m.scans && !m.selects_one_row && m.multi_sources == 0
                && m.run_in_evaluation != state_of_this_thread().evaluations;
            if (can_take) {
                  if (chain_of_m != nullptr) {
                        steps_of_m = chain_of_m->steps;
                  } else if (one_step_of_an_operation(m, its_one_step)) {
                        steps_of_m = 1;
                  } else {
                        can_take = false;
                  }
            }
            if (can_take && c.steps.steps + steps_of_m < most_steps_of_a_chain) {
                  const auto step_of_m = [&](const int s) -> const step_of_a_chain& {

                        return chain_of_m != nullptr ? chain_of_m->step[s] : its_one_step;

                  };
                  bool has_fn = false;
                  for (int s = 0; s < steps_of_m; s++) {
                        if (step_of_m(s).kind == chain_function) { has_fn = true; break; }
                  }
                  const long max_age = has_fn
                      ? (step_of_m(steps_of_m - 1).kind == chain_function && m.chain_fusions == 0 ? 8L : 1L)
                      : (steps_of_m == 1 ? 64L : (m.chain_fusions == 0 && steps_of_m <= 12 ? 64L : 8L));
                  if (u.operation + max_age >= state_of_this_thread().taken) {
                        const int leaves_before = c.leaves;
                        int input_of_its_operand[max_operands];
                        bool fits = true;
                        for (int j = 0; j < m.n_operands && fits; j++) {
                              //// (a small vector of a chain is read by its steps of a gather only)
                              fits = column_or_one_of_the_rows(m.operands[j], R)
                                  || (m.chain != nullptr
                                      && (m.operands[j].kind == small_vars || m.operands[j].kind == small_numbers
                                          || plain_vari_cut_table(m.operands[j])));
                              if (fits) {
                                    input_of_its_operand[j] = leaf_of_the_chain(c, m.operands[j]);
                                    fits = input_of_its_operand[j] >= 0;
                              }
                        }
                        if (fits) {
                              const int first = c.steps.steps;
                              for (int s = 0; s < steps_of_m; s++) {
                                    step_of_a_chain step = step_of_m(s);
                                    for (int k = 0; k < 3; k++) {
                                          const int i = step.in[k];
                                          step.in[k] = i >= first_step_of_a_chain ? i + first : input_of_its_operand[i];
                                    }
                                    c.steps.step[first + s] = step;
                                    if (chain_of_m != nullptr) {
                                          c.steps.values_of_step[first + s] = chain_of_m->values_of_step[s];
                                          c.steps.adjoint_of_step[first + s] = chain_of_m->adjoint_of_step[s];
                                          c.steps.var_of_step[first + s] = chain_of_m->var_of_step[s];
                                          if (((chain_of_m->adjoint_skips_output_mask >> s) & 1u) != 0u) {
                                                c.steps.adjoint_skips_output_mask |= (1u << (first + s));
                                          }
                                          if (((chain_of_m->adjoint_skips_input_mask >> s) & 1u) != 0u) {
                                                c.steps.adjoint_skips_input_mask |= (1u << (first + s));
                                          }
                                    } else {
                                          c.steps.values_of_step[first + s] = nullptr;
                                          c.steps.adjoint_of_step[first + s] = nullptr;
                                          c.steps.var_of_step[first + s] = nullptr;
                                    }
                              }
                              c.steps.steps = first + steps_of_m;
                              if (c.n_fused_ops < most_steps_of_a_chain) {
                                    c.fused_ops[c.n_fused_ops++] = u.operation;
                              }
                              took_steps = true;
                              return first_step_of_a_chain + c.steps.steps - 1;
                        }
                        c.leaves = leaves_before;
                  }
            }
      }
      if (!column_or_one_of_the_rows(u, R)) return -1;
      return leaf_of_the_chain(c, u);

}
//// (the chain of arithmetic recorded in place of a call of arithmetic of the kind given on the operands given,
////  or -1 when none of them holds arithmetic it can take in)
inline long chain_in_one_operation(const int kind,
                                   const operand* given,
                                   const int count,
                                   void (*function_of_the_last_step)(chain_of_arithmetic&)) {

      if (stan_calls_chunking_only()) return -1;
      operand o[3];
      for (int j = 0; j < count; j++) o[j] = given[j];
      const long R = rows_of_the_cut(o, count);
      if (R == 0 || !rows_are_cut(R)) return -1;
      small_columns_of_the_rows_of_the_call<::nico::chunked_var::call::of_add>(o, count, R);
      {
            bool maybe_has_steps = false;
            const state_of_the_thread& st_chk = state_of_this_thread();
            for (int j = 0; j < count; j++) {
                  const operand& u = o[j];
                  if (u.kind == held_operation && u.stride == 1 && u.cols == 1 && u.positions == nullptr) {
                        const operation& m = st_chk.pool[u.operation];
                        if (m.R == R && m.recurrence < 0 && !m.concatenates && m.multi_sources == 0
                            && m.connected_closing == nullptr && m.run_in_evaluation != st_chk.evaluations) {
                              maybe_has_steps = true;
                              break;
                        }
                  }
            }
            if (!maybe_has_steps) return -1;
      }
      chain_being_made c;
      bool took_steps = false;
      int in[3] = {0, 0, 0};
      for (int j = 0; j < count; j++) {
            in[j] = input_of_the_chain(c, o[j], R, took_steps);
            if (in[j] < 0) return -1;
      }
      if (!took_steps || c.steps.steps >= most_steps_of_a_chain) return -1;
      const int last_idx = c.steps.steps++;
      step_of_a_chain& last = c.steps.step[last_idx];
      last.kind = kind;
      for (int k = 0; k < 3; k++) last.in[k] = in[k < count ? k : 0];
      c.steps.values_of_step[last_idx] = nullptr;
      c.steps.adjoint_of_step[last_idx] = nullptr;
      c.steps.var_of_step[last_idx] = nullptr;
      if (kind == chain_function) {
            if (function_of_the_last_step == nullptr) return -1;
            function_of_the_last_step(c.steps);
      }
      for (int s = 0; s < c.steps.steps; s++) {
            if (c.steps.step[s].kind != chain_gather) continue;
            const int tv = c.steps.step[s].in[0];
            if (c.leaf[tv].kind != cut_vars && c.leaf[tv].kind != cut_numbers) continue;
            if (tv >= 16) return -1;
            for (int q = 0; q < c.steps.steps; q++) {
                  const step_of_a_chain& sq = c.steps.step[q];
                  const int nin = kernel_of_a_chain_of_arithmetic::inputs_of_a_step(sq.kind);
                  for (int a = 0; a < nin; a++) {
                        if (sq.kind == chain_gather && a == 0) continue;
                        if (sq.in[a] == tv) return -1;
                  }
            }
      }
      chain_of_arithmetic* const program
          = new (bytes_on_the_arena(sizeof(chain_of_arithmetic))) chain_of_arithmetic(c.steps);
      for (int fi = 0; fi < c.n_fused_ops; fi++) {
            operation& fop = state_of_this_thread().pool[c.fused_ops[fi]];
            if (fop.chain_fusions < 255) ++fop.chain_fusions;
      }
      const long k = next_operation();
      operation& op = state_of_this_thread().pool[k];
      op.name = static_cast<int>(::nico::chunked_var::call::of_fma);
      op.propto = false;
      op.reads_the_nuisance_block = false;
      op.gathers = false;
      op.source = 0;
      op.source_rows_of = nullptr;
      op.folds = false;
      op.selects_one_row = false;
      op.scans = false;
      op.rows = nullptr;
      op.n_operands = c.leaves;
      for (int j = 0; j < c.leaves; j++) op.operands[j] = c.leaf[j];
      op.R = R;
      op.one_piece = false;
      op.whole = nullptr;
      op.part = nullptr;
      op.chain = program;
      {
            int middle = 0;
            for (int s = 0; s + 1 < program->steps; s++) {
                  program->column_of_step[s] = -1;
                  if (program->step[s].kind == chain_function
                      && ((program->adjoint_skips_output_mask >> s) & 1u) == 0u) {
                        program->column_of_step[s] = static_cast<signed char>(3 + middle++);
                  }
            }
            program->column_of_step[program->steps - 1] = -1;
            if (middle > 0) op.scratch_columns = 3 + middle;
            std::uint16_t gmask = 0;
            std::uint16_t tmask = 0;
            for (int j = 0; j < c.leaves && j < 16; j++) {
                  bool used_as_gather_idx = false;
                  bool used_as_gather_tbl = false;
                  bool used_elsewhere_idx = false;
                  bool used_elsewhere_tbl = false;
                  for (int s = 0; s < program->steps; s++) {
                        const step_of_a_chain& st = program->step[s];
                        const int nin = kernel_of_a_chain_of_arithmetic::inputs_of_a_step(st.kind);
                        for (int a = 0; a < nin; a++) {
                              if (st.in[a] != j) continue;
                              if (st.kind == chain_gather && a == 1) used_as_gather_idx = true;
                              else used_elsewhere_idx = true;
                              if (st.kind == chain_gather && a == 0) used_as_gather_tbl = true;
                              else used_elsewhere_tbl = true;
                        }
                  }
                  if (c.leaf[j].kind == cut_integers && c.leaf[j].stride == 1 && c.leaf[j].positions == nullptr
                      && used_as_gather_idx && !used_elsewhere_idx) {
                        gmask |= static_cast<std::uint16_t>(1u << j);
                  }
                  if ((c.leaf[j].kind == small_vars || c.leaf[j].kind == small_numbers
                       || c.leaf[j].kind == cut_vars || c.leaf[j].kind == cut_numbers)
                      && used_as_gather_tbl && !used_elsewhere_tbl) {
                        tmask |= static_cast<std::uint16_t>(1u << j);
                  }
            }
            program->gather_index_mask = gmask;
            program->gather_table_mask = tmask;
            bool has_adj_op[max_operands] = {};
            for (int j = 0; j < c.leaves; j++) has_adj_op[j] = has_adjoints(c.leaf[j]);
            const auto flows_op = [&](const int idx) {

                  return idx >= first_step_of_a_chain || has_adj_op[idx];

            };
            bool step_needed_any[most_steps_of_a_chain] = {};
            std::uint16_t rev_op_mask = 0;
            const auto mark_any = [&](const int idx) {

                  if (idx >= first_step_of_a_chain) {
                        step_needed_any[idx - first_step_of_a_chain] = true;
                  } else if (idx >= 0 && idx < 16) {
                        rev_op_mask |= static_cast<std::uint16_t>(1u << idx);
                  }

            };
            for (int s = 0; s < program->steps; s++) {
                  const step_of_a_chain& st = program->step[s];
                  const int nin = kernel_of_a_chain_of_arithmetic::inputs_of_a_step(st.kind);
                  for (int a = 0; a < nin; a++) {
                        if (st.in[a] >= 0 && st.in[a] < first_step_of_a_chain) ++program->uses[st.in[a]];
                  }
                  switch (st.kind) {
                  case chain_multiply:
                  case chain_fma:
                        if (flows_op(st.in[1])) mark_any(st.in[0]);
                        if (flows_op(st.in[0])) mark_any(st.in[1]);
                        break;
                  case chain_divide:
                        mark_any(st.in[1]);
                        if (flows_op(st.in[1]) && s + 1 < program->steps) step_needed_any[s] = true;
                        break;
                  case chain_square:
                        mark_any(st.in[0]);
                        break;
                  case chain_function:
                        if (flows_op(st.in[0])) {
                              if (((program->adjoint_skips_input_mask >> s) & 1u) == 0u) mark_any(st.in[0]);
                              if (((program->adjoint_skips_output_mask >> s) & 1u) == 0u
                                  && s + 1 < program->steps) {
                                    step_needed_any[s] = true;
                              }
                        }
                        break;
                  case chain_gather:
                        if (flows_op(st.in[0]) && ((gmask >> st.in[1]) & 1) == 0) mark_any(st.in[1]);
                        break;
                  default:
                        break;
                  }
            }
            for (int s = program->steps - 2; s >= 0; s--) {
                  if (!step_needed_any[s]) continue;
                  const step_of_a_chain& st = program->step[s];
                  const int nin = kernel_of_a_chain_of_arithmetic::inputs_of_a_step(st.kind);
                  for (int a = 0; a < nin; a++) {
                        if (st.kind == chain_gather && a == 1 && ((gmask >> st.in[1]) & 1) != 0) continue;
                        mark_any(st.in[a]);
                  }
            }
            program->rev_reads_operand_mask = rev_op_mask;
      }
      op.forward = &kernel_of_a_chain_of_arithmetic::forward;
      op.reverse = &kernel_of_a_chain_of_arithmetic::reverse;
      op.replay = &replay_of_a_chain;
      op.replay_at_rows = &replay_of_a_chain_at_rows;
      op.replay_at_rows_of = op.replay;
      size_the_workspace(op, 0, 0);
      return k;

}
//// (the operation x * y + z recorded in place of the sum of the two operands given, or -1 when neither is
////  a product of two columns or numbers of the sum's rows, made at those rows and read there)
inline long product_added_in_one_operation(const operand* given) {

      if (stan_calls_chunking_only()) return -1;
      operand o[2] = {given[0], given[1]};
      const long R = rows_of_the_cut(o, 2);
      if (R == 0 || !rows_are_cut(R)) return -1;
      small_columns_of_the_rows_of_the_call<::nico::chunked_var::call::of_add>(o, 2, R);
      const auto column_or_one = [R](const operand& u) {

            if (is_one(u)) return true;
            if (!is_cut(u) || u.cols != 1 || u.kind == held_clone) return false;
            return (u.kind == held_operation ? state_of_this_thread().pool[u.operation].R : u.rows) == R;

      };
      for (int q = 0; q < 2; q++) {
            const operand& product = o[q];
            const operand& z = o[1 - q];
            if (product.kind != held_operation || product.stride != 1 || product.cols != 1) continue;
            if (!column_or_one(z)) continue;
            const operation& m = state_of_this_thread().pool[product.operation];
            if (m.forward != &kernel_of_two_operands<values_of_product_of_two>::forward || m.n_operands != 2
                || m.R != R || m.source != 0 || m.gathers || m.concatenates || m.rows != nullptr || m.one_piece
                || m.recurrence >= 0 || m.connected_closing != nullptr || m.reads_the_nuisance_block || m.folds
                || m.scans || m.selects_one_row) {
                  continue;
            }
            if (!column_or_one(m.operands[0]) || !column_or_one(m.operands[1])) continue;
            operand fused[3] = {m.operands[0], m.operands[1], z};
            //// (what a closing gives an operand while it runs, never kept by a new operation)
            for (operand& u : fused) {
                  u.positions = nullptr;
                  u.column_in_the_plan = nullptr;
                  u.held_in_the_plan = nullptr;
            }
            const long k = next_operation();
            operation& op = state_of_this_thread().pool[k];
            op.name = static_cast<int>(::nico::chunked_var::call::of_fma);
            op.propto = false;
            op.reads_the_nuisance_block = false;
            op.gathers = false;
            op.source = 0;
            op.source_rows_of = nullptr;
            op.folds = false;
            op.selects_one_row = false;
            op.scans = false;
            op.rows = nullptr;
            op.n_operands = 3;
            for (int j = 0; j < 3; j++) op.operands[j] = fused[j];
            op.R = R;
            op.one_piece = false;
            op.whole = nullptr;
            op.part = nullptr;
            op.replay = &replay_of_a_product_added;
            op.replay_at_rows = &replay_of_a_product_added_at_rows;
            op.replay_at_rows_of = op.replay;
            kernel_of_fma::choose(op);
            size_the_workspace(op, 0, 0);
            return k;
      }
      return -1;

}


