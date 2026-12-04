#pragma once
//// ---- A few rows times a matrix made of one vector: one operation over the vector's stretches --------------
////
//// (k x P values times a P x C matrix whose row p reads one vector at rows base + p + c P: the product in
////  column-major order, column c from the stretch [base + c P, base + (c + 1) P) of the vector; a row that is no
////  such view is an operand of its own of C rows, read at the columns. The values are Stan's vars)
struct stretches_of_a_product {

      const stan::math::var* left = nullptr;
      long k = 0;
      long P = 0;
      long columns = 0;
      long base = 0;
      int operand_of_row[max_operands] = {};

};
inline const stretches_of_a_product& stretches_of(const operation& op) {

      const stretches_of_a_product* s = nullptr;
      std::memcpy(&s, op.call_object, sizeof(s));
      return *s;

}
//// (its scratch: the vector's rows as a list (P + 1 columns), their values and their adjoints (P + 1 each),
////  then the values of each other row, then their adjoints)
inline long* list_of_the_stretches(operation& op) {

      return reinterpret_cast<long*>(op.scratch.col(3).data());

}
inline double* values_of_the_stretches(operation& op) {

      return op.scratch.col(4 + stretches_of(op).P).data();

}
inline double* adjoints_of_the_stretches(operation& op) {

      return op.scratch.col(5 + 2 * stretches_of(op).P).data();

}
inline double* values_of_an_other_row(operation& op,
                                      const int m) {

      return op.scratch.col(6 + 3 * stretches_of(op).P + (m - 1)).data();

}
inline double* adjoints_of_an_other_row(operation& op,
                                        const int m) {

      return op.scratch.col(6 + 3 * stretches_of(op).P + (op.multi_sources - 1) + (m - 1)).data();

}
//// (the rows of its operands in this chunk: rows that follow one another read the columns c_lo to c_hi, the
////  vector at one slice of (c_hi - c_lo + 1) P rows and each other row at one slice of its columns, given as
////  slices in a chunk that follows a plan and as lists elsewhere; rows given as a list read P rows of the vector
////  and one row of each other for each row)
inline void rows_of_a_product_by_stretches(operation& op,
                                           const long b,
                                           const long n) {

      const stretches_of_a_product& s = stretches_of(op);
      const long P = s.P;
      const long k = s.k;
      const int B = op.multi_sources;
      long* const list = list_of_the_stretches(op);
      if (n <= 0) {
            for (int m = 0; m < B; m++) {
                  op.multi_rows[m] = nullptr;
                  op.multi_first[m] = 0;
                  op.multi_counts[m] = 0;
            }
            return;
      }
      if (op.rows == nullptr) {
            const long c_lo = b / k;
            const long c_count = (b + n - 1) / k - c_lo + 1;
            op.multi_counts[0] = c_count * P;
            for (int m = 1; m < B; m++) op.multi_counts[m] = c_count;
            if (rows_as_slices) {
                  op.multi_rows[0] = nullptr;
                  op.multi_first[0] = s.base + c_lo * P;
                  for (int m = 1; m < B; m++) {
                        op.multi_rows[m] = nullptr;
                        op.multi_first[m] = c_lo;
                  }
                  return;
            }
            for (long q = 0; q < c_count * P; q++) list[q] = s.base + c_lo * P + q;
            op.multi_rows[0] = list;
            for (int m = 1; m < B; m++) {
                  for (long q = 0; q < c_count; q++) op.multi_lists[m][q] = c_lo + q;
                  op.multi_rows[m] = op.multi_lists[m];
            }
            return;
      }
      for (long i = 0; i < n; i++) {
            const long c = op.rows[i] / k;
            for (long p = 0; p < P; p++) list[i * P + p] = s.base + c * P + p;
            for (int m = 1; m < B; m++) op.multi_lists[m][i] = c;
      }
      op.multi_rows[0] = list;
      op.multi_counts[0] = n * P;
      for (int m = 1; m < B; m++) {
            op.multi_rows[m] = op.multi_lists[m];
            op.multi_counts[m] = n;
      }

}
inline void forward_of_a_product_by_stretches(operation& op,
                                              const long b,
                                              const long n) {

      const stretches_of_a_product& s = stretches_of(op);
      const long P = s.P;
      const long k = s.k;
      const int B = op.multi_sources;
      //// (the values read kept in its scratch, which its reverse reads)
      double* const v = values_of_the_stretches(op);
      const long count = op.multi_counts[0];
      const double* const from = column_of_into(op, 0, b, count, true, v);
      if (from != v) std::copy(from, from + count, v);
      const double* other[max_operands] = {};
      for (int m = 1; m < B; m++) {
            double* const w = values_of_an_other_row(op, m);
            const long count_m = op.multi_counts[m];
            const double* const f = column_of_into(op, m, b, count_m, true, w);
            if (f != w) std::copy(f, f + count_m, w);
            other[m] = w;
      }
      double* const left = op.small_values.data();
      for (long q = 0; q < k * P; q++) left[q] = s.left[q].vi_->val_;
      double* const y = op.values.data();
      const bool slice = op.rows == nullptr;
      if (slice && n > 0 && k > 0 && P > 0) {
            const long c_lo = b / k;
            const long c_count = (b + n - 1) / k - c_lo + 1;
            for (long p = 0; p < P; p++) {
                  const int m = s.operand_of_row[p];
                  if (m != 0) {
                        const double* const om = other[m];
                        for (long c = 0; c < c_count; c++) v[c * P + p] = om[c];
                  }
            }
            const ::Eigen::Map<const ::Eigen::Matrix<double, -1, -1>> L_mat(left, k, P);
            const ::Eigen::Map<const ::Eigen::Matrix<double, -1, -1>> X_mat(v, P, c_count);
            const long c0_off = b % k;
            long y_pos = 0;
            long full_c = 0;
            if (c0_off != 0) {
                  const long len0 = std::min(n, k - c0_off);
                  ::Eigen::Map<::Eigen::Matrix<double, -1, 1>>(y, len0).noalias()
                      = L_mat.middleRows(c0_off, len0) * X_mat.col(0);
                  y_pos = len0;
                  full_c = 1;
            }
            const long n_full = (n - y_pos) / k;
            if (n_full > 0) {
                  ::Eigen::Map<::Eigen::Matrix<double, -1, -1>>(y + y_pos, k, n_full).noalias()
                      = L_mat * X_mat.middleCols(full_c, n_full);
                  y_pos += n_full * k;
                  full_c += n_full;
            }
            const long tail_len = n - y_pos;
            if (tail_len > 0) {
                  ::Eigen::Map<::Eigen::Matrix<double, -1, 1>>(y + y_pos, tail_len).noalias()
                      = L_mat.topRows(tail_len) * X_mat.col(full_c);
            }
            return;
      }
      const long c_lo = slice ? b / k : 0;
      for (long i = 0; i < n; i++) {
            const long r = slice ? b + i : op.rows[i];
            const long row = r % k;
            const long c = slice ? r / k - c_lo : i;
            double sum = 0.0;
            for (long p = 0; p < P; p++) {
                  const int m = s.operand_of_row[p];
                  sum += left[row + p * k] * (m == 0 ? v[c * P + p] : other[m][c]);
            }
            y[i] = sum;
      }

}
inline void reverse_of_a_product_by_stretches(operation& op,
                                              const long b,
                                              const long n) {

      const stretches_of_a_product& s = stretches_of(op);
      const long P = s.P;
      const long k = s.k;
      const int B = op.multi_sources;
      const double* const v = values_of_the_stretches(op);
      double* const g = adjoints_of_the_stretches(op);
      const long count = op.multi_counts[0];
      const double* other[max_operands] = {};
      double* g_other[max_operands] = {};
      for (int m = 1; m < B; m++) {
            other[m] = values_of_an_other_row(op, m);
            g_other[m] = adjoints_of_an_other_row(op, m);
      }
      const double* const left = op.small_values.data();
      double* const g_left = op.small_adjoints.data();
      std::fill(g_left, g_left + k * P, 0.0);
      const double* const a = op.adjoints.data();
      const bool slice = op.rows == nullptr;
      if (slice && n > 0 && k > 0 && P > 0) {
            const long c_lo = b / k;
            const long c_count = (b + n - 1) / k - c_lo + 1;
            const ::Eigen::Map<const ::Eigen::Matrix<double, -1, -1>> L_mat(left, k, P);
            const ::Eigen::Map<const ::Eigen::Matrix<double, -1, -1>> X_mat(v, P, c_count);
            ::Eigen::Map<::Eigen::Matrix<double, -1, -1>> G_left(g_left, k, P);
            const long c0_off = b % k;
            long y_pos = 0;
            long full_c = 0;
            if (c0_off != 0) {
                  const long len0 = std::min(n, k - c0_off);
                  const ::Eigen::Map<const ::Eigen::Matrix<double, -1, 1>> a0(a, len0);
                  G_left.middleRows(c0_off, len0).noalias() += a0 * X_mat.col(0).transpose();
                  ::Eigen::Map<::Eigen::Matrix<double, -1, 1>>(g, P).noalias()
                      = L_mat.middleRows(c0_off, len0).transpose() * a0;
                  y_pos = len0;
                  full_c = 1;
            }
            const long n_full = (n - y_pos) / k;
            if (n_full > 0) {
                  const ::Eigen::Map<const ::Eigen::Matrix<double, -1, -1>> A_mid(
                      a + y_pos, k, n_full);
                  const ::Eigen::Map<const ::Eigen::Matrix<double, -1, -1>> X_mid(
                      v + full_c * P, P, n_full);
                  G_left.noalias() += A_mid * X_mid.transpose();
                  ::Eigen::Map<::Eigen::Matrix<double, -1, -1>>(
                      g + full_c * P, P, n_full).noalias() = L_mat.transpose() * A_mid;
                  y_pos += n_full * k;
                  full_c += n_full;
            }
            const long tail_len = n - y_pos;
            if (tail_len > 0) {
                  const ::Eigen::Map<const ::Eigen::Matrix<double, -1, 1>> at(
                      a + y_pos, tail_len);
                  G_left.topRows(tail_len).noalias() += at * X_mat.col(full_c).transpose();
                  ::Eigen::Map<::Eigen::Matrix<double, -1, 1>>(g + full_c * P, P).noalias()
                      = L_mat.topRows(tail_len).transpose() * at;
            }
            for (long p = 0; p < P; p++) {
                  const int m = s.operand_of_row[p];
                  if (m != 0) {
                        double* const gom = g_other[m];
                        for (long c = 0; c < c_count; c++) {
                              gom[c] = g[c * P + p];
                              g[c * P + p] = 0.0;
                        }
                  }
            }
      } else {
            std::fill(g, g + count, 0.0);
            for (int m = 1; m < B; m++) {
                  std::fill(g_other[m], g_other[m] + op.multi_counts[m], 0.0);
            }
            const long c_lo = slice ? b / k : 0;
            for (long i = 0; i < n; i++) {
                  const long r = slice ? b + i : op.rows[i];
                  const long row = r % k;
                  const long c = slice ? r / k - c_lo : i;
                  const double adjoint = a[i];
                  for (long p = 0; p < P; p++) {
                        const int m = s.operand_of_row[p];
                        const double x = m == 0 ? v[c * P + p] : other[m][c];
                        g_left[row + p * k] += adjoint * x;
                        if (m == 0) {
                              g[c * P + p] += adjoint * left[row + p * k];
                        } else {
                              g_other[m][c] += adjoint * left[row + p * k];
                        }
                  }
            }
      }
      if (adjoints_go_to(op, 0)) add_into_the_operand(op, 0, b, count, column_t(g, count));
      for (int m = 1; m < B; m++) {
            if (!adjoints_go_to(op, m)) continue;
            add_into_the_operand(op, m, b, op.multi_counts[m], column_t(g_other[m], op.multi_counts[m]));
      }
      for (long q = 0; q < k * P; q++) s.left[q].vi_->adj_ += g_left[q];

}
//// (made whole: Stan's calls on the vars of the vector's stretches and of the other rows)
inline const stan::math::var* replay_of_a_product_by_stretches(operation& op) {

      inside_the_engine inside;
      const stretches_of_a_product& s = stretches_of(op);
      const long P = s.P;
      const long k = s.k;
      const long C = s.columns;
      long* const rows = rows_kept_for_a_read(C * P);
      for (long q = 0; q < C * P; q++) rows[q] = s.base + q;
      const stan::math::var* const stretches = vars_at_rows(op.operands[0], rows, C * P);
      const stan::math::var* other[max_operands] = {};
      for (int m = 1; m < op.n_operands; m++) other[m] = vars_at_rows(op.operands[m], nullptr, C);
      stan::math::var* const x = vars_kept_for_a_read(k * C);
      for (long c = 0; c < C; c++) {
            for (long i = 0; i < k; i++) {
                  stan::math::var sum = 0.0;
                  for (long p = 0; p < P; p++) {
                        const int m = s.operand_of_row[p];
                        sum += s.left[i + p * k] * (m == 0 ? stretches[c * P + p] : other[m][c]);
                  }
                  x[c * k + i] = sum;
            }
      }
      return x;

}
//// (the operation: the vector, then the other rows, each read at rows of its own; k C rows)
inline operand connect_a_product_by_stretches(const operand& source,
                                              const long* others,
                                              const int n_others,
                                              const stretches_of_a_product* made) {

      const long place = next_operation();
      operation& op = state_of_this_thread().pool[place];
      op.name = static_cast<int>(::nico::chunked_var::call::of_multiply);
      op.propto = false;
      op.reads_the_nuisance_block = false;
      op.gathers = true;
      op.concatenates = false;
      op.source = 0;
      op.multi_sources = 1 + n_others;
      op.source_rows_of = &rows_of_a_product_by_stretches;
      op.folds = false;
      op.selects_one_row = false;
      op.scans = false;
      op.rows = nullptr;
      op.n_operands = 1 + n_others;
      const auto held = [](const long operation,
                           const long rows) {

            operand o;
            o.kind = held_operation;
            o.operation = operation;
            o.rows = rows;
            o.leading = rows;
            operation_is_shared(static_cast<std::uintptr_t>(operation + 1));
            bind_a_read_of_the_nuisance_block(o);
            return o;

      };
      op.operands[0] = held(source.operation, state_of_this_thread().pool[source.operation].R);
      for (int m = 1; m <= n_others; m++) op.operands[m] = held(others[m - 1], made->columns);
      op.R = made->k * made->columns;
      op.one_piece = !rows_are_cut(op.R);
      op.whole = nullptr;
      op.part = nullptr;
      op.replay = &replay_of_a_product_by_stretches;
      op.forward = &forward_of_a_product_by_stretches;
      op.reverse = &reverse_of_a_product_by_stretches;
      op.scratch_columns = static_cast<int>(6 + 3 * made->P + 2 * n_others);
      std::memcpy(op.call_object, &made, sizeof(made));
      size_the_workspace(op, made->k * made->P, 0);
      operand out;
      out.kind = held_operation;
      out.operation = place;
      out.rows = op.R;
      return out;

}
//// (a handle added to an accumulator: a row of an operation whose rows are fixed in this evaluation, its
////  number and row; false for anything Stan's accumulator adds as it is)
inline bool row_of_an_operation_is_added(const std::uintptr_t handle,
                                         long& place,
                                         long& row_of_it) {

      if ((handle & 3) != 1) return false;
      const state_of_the_thread& s = state_of_this_thread();
      if (s.inside != 0 || s.reverse_ran || !chunking_is_on() || !evaluation_runs()) return false;
      const long k = operation_of_a_handle(handle);
      const long i = row_of_a_handle(handle);
      if (k < 0 || k >= s.taken) return false;
      const operation& h = s.pool[k];
      if (i < 0 || i >= h.R || h.recurrence >= 0 || h.scans || h.folds || h.selects_one_row
          || h.connected_closing != nullptr || h.original >= 0 || h.reads_the_nuisance_block) return false;
      place = k;
      row_of_it = i;
      return true;

}
//// (rows first, ..., first + count - 1 of operation k summed: one sum over them, a range of the operation when
////  they are not all of its rows)
inline stan::math::var sum_of_rows_of_an_operation(const long k,
                                                   const long first,
                                                   const long count) {

      const long R = state_of_this_thread().pool[k].R;
      var_vector whole;
      storage_of(whole).nico_hold(static_cast<std::uintptr_t>(k + 1), R);
      operation_is_shared(static_cast<std::uintptr_t>(k + 1));
      if (first == 0 && count == R) return stan::math::sum(whole);
      return stan::math::sum(range_of_a_vector(whole, first, count, 1));

}
//// -------------------------------------------------------------------------------------
//// Per-chunk autodiff tape and arena reclamation for scalar loops
//// (the bytes of one chunk of the loop engine: the calculator's, M_bytes_per_chain / N_chunks, set from R; never a
////  number of the engine's own. At one chunk it is M_bytes_per_chain / 1, the whole gradient (as when M itself is
////  found, in a process that sets only N and N_chunks = 1), and so it is when R gives Inf for a one-chunk call made
////  before M is known. c09_open_chunk stops by name when it was not set at more than one chunk)
inline std::size_t c09_chunk_budget_bytes() noexcept {

      const double bytes = chunks.bytes_of_one_chunk;
      if (chunks.N_chunks <= 1 || !(bytes < 1.8e19)) {
            return static_cast<std::size_t>(-1);
      }
      return static_cast<std::size_t>(bytes);

}
//// (a row of the open chunk begins (at the chunk's opening and at each cycle end): the arena checkpoint of the row
////  start, the chain's span of the row (from the row's start to the end of its block: a pointer inside it was made in
////  this row, read inline by var.hpp's get() and plain()), and no earlier row read yet)
__attribute__((always_inline)) inline void c09_note_the_row_start(off_tls_aux_tables& aux,
                                                                  stan::math::ChainableStack::AutodiffStackStorage* const tape) {

      aux.c09_earlier_row_read = false;
      //// (the cycle's start for the per-cycle parts of the flush: the noted reads' count is taken at the cycle's first
      ////  read, c09_note_outer_read, as no read comes between)
      aux.c09_cycle_reads_set = false;
      if (tape == nullptr) {
            c09_row_window_len_of_this_chain() = 0;
            return;
      }
      tape->memalloc_.c09_arena_save_into(aux.c09_row_cp);
      the_place_of_the_numbers_now_with_aux(aux, tape, aux.c09_row_cp.numbers_evaluation,
                                            aux.c09_row_cp.numbers_current, aux.c09_row_cp.numbers_used,
                                            aux.c09_row_cp.numbers_big_current);
      //// (cut R1: the row's window written through the tape held here, whose chain state is the object
      ////  state_of_this_chain() gives (chainablestack.hpp:33), with no second read of the thread's tape)
      ::nico::made_once_per_chain::state_of_a_chain& chain = tape->nico_state_of_the_chain_;
      //// (cut SR1c: every row after a flush that gave bytes back, up to the next cycle end: its inline span starts at the
      ////  old top, above them, so get() sends a read of them to the read note; the row's checkpoint stays the arena's
      ////  place, so the note still takes this row's own nodes as this row's. Cut SR1e: cleared only at a cycle end, in
      ////  c09_check_cycle_before_flush, as a row start of a full buffer or of an iteration point (IA1) can come inside
      ////  the expression of the flush's add)
      const char* span_lo = aux.c09_row_cp.next_loc;
      if (aux.c09_old_top.next_loc != nullptr && aux.c09_old_top.cur_block == aux.c09_row_cp.cur_block
          && aux.c09_old_top.next_loc > aux.c09_row_cp.next_loc && aux.c09_old_top.next_loc < aux.c09_row_cp.cur_block_end) {
            span_lo = aux.c09_old_top.next_loc;
      }
      chain.c09_row_window_lo = reinterpret_cast<std::uintptr_t>(span_lo);
      chain.c09_row_window_len = static_cast<std::uintptr_t>(aux.c09_row_cp.cur_block_end - span_lo);

}
__attribute__((always_inline)) inline void c09_note_the_row_start() {

      c09_note_the_row_start(off_tls_aux(), stan::math::ChainableStack::instance_);

}
struct c09_live_heap_entry {

      std::uintptr_t base = 0;
      std::uintptr_t end = 0;
      std::uintptr_t idx_ptr = 0;

};
struct c09_live_heap_ranges_store {

      c09_live_heap_entry* entries = nullptr;
      Eigen::Index cap = 0;
      Eigen::Index n_live = 0;
      std::uint64_t chunk_epoch = 0;
      bool flush_deferred = false;
      void (*deferred_flush_fn)(void*, std::uintptr_t, std::uintptr_t) = nullptr;
      void* deferred_flush_ctx = nullptr;
      std::uintptr_t deferred_anchor = 0;
      std::uintptr_t deferred_ra = 0;
      std::size_t deferred_vs = 0;
      std::size_t deferred_vn = 0;
      std::size_t deferrals_fired = 0;
      std::size_t deferrals_dropped = 0;
      bool escaped_this_eval = false;
      std::size_t escaped_mark_vs = 0;
      //// (cut GU1: the site that first gave a loop chunk up in this evaluation, named in the after-seal error)
      const char* escaped_where = nullptr;
      //// (cut GU1b: the code of the c09_chunk_escaped setter at that moment, 0 if none had fired: 1 var.hpp, a non-double
      ////  var; 2 piece_00, a freed element slot; 3 a write in a nested scope; 4 an unrecordable slot write)
      std::uint8_t escaped_code = 0;
      //// (cut GU1c: the first slot of a code-4 write in this evaluation: where it lies (1 the chain's workspace, 2 the
      ////  tape's arena, 4 the pool of the evaluation), its bytes from the stack anchor and from the evaluation frame,
      ////  and its writer's return address less the note's own address, for addr2line)
      bool escaped_slot_set = false;
      std::uint8_t escaped_slot_kind = 0;
      long escaped_slot_from_anchor = 0;
      long escaped_slot_from_frame = 0;
      long escaped_ra_minus_note = 0;
      const char* pending_error = nullptr;
      long evaluation = -1;
      //// (cut XE1: the buffers of vars made with no chunk open in this evaluation (a
      ////  std::vector of vars of the model, taken by buffer_of_vars, never the evaluation's pool), so an element written
      ////  in a window is a slot of its own; and the ranges of those freed while a loop chunk is open, whose element slots
      ////  the next flush retires before it writes any slot node)
      c09_live_heap_entry* pre_entries = nullptr;
      Eigen::Index pre_cap = 0;
      Eigen::Index n_pre = 0;
      c09_live_heap_entry* freed_entries = nullptr;
      Eigen::Index freed_cap = 0;
      Eigen::Index n_freed = 0;

      //// (cut XE1: the list to grow given, so one way serves the live, made-before and freed lists)
      void ensure(c09_live_heap_entry*& list,
                  Eigen::Index& list_cap,
                  const Eigen::Index count,
                  const Eigen::Index need) {
            if (need <= list_cap) return;
            const Eigen::Index next_cap = std::max<Eigen::Index>(64, std::max<Eigen::Index>(2 * list_cap, need));
            c09_live_heap_entry* const next = static_cast<c09_live_heap_entry*>(
                ::nico::made_once_per_chain::take(
                    64,
                    static_cast<std::size_t>(next_cap) * sizeof(c09_live_heap_entry),
                    "c09_live_heap_ranges"));
            if (list != nullptr && count > 0) {
                  std::memcpy(
                      next,
                      list,
                      static_cast<std::size_t>(count) * sizeof(c09_live_heap_entry));
            }
            if (list != nullptr) {
                  ::nico::made_once_per_chain::release(list);
            }
            list = next;
            list_cap = next_cap;
      }
      ~c09_live_heap_ranges_store() {
            for (c09_live_heap_entry** list : {&entries, &pre_entries, &freed_entries}) {
                  if (*list != nullptr) {
                        ::nico::made_once_per_chain::release(*list);
                        *list = nullptr;
                  }
            }
            cap = 0;
            pre_cap = 0;
            freed_cap = 0;
      }

};
struct the_c09_live_heap_ranges_of_the_chain {};
inline c09_live_heap_ranges_store& c09_live_heap_ranges_of_the_chain() {

      c09_live_heap_ranges_store& h = ::nico::made_once_per_chain::object_made_once<
          c09_live_heap_ranges_store,
          the_c09_live_heap_ranges_of_the_chain>();
      if (h.evaluation != state_of_this_thread().evaluations) {
            h.evaluation = state_of_this_thread().evaluations;
            h.chunk_epoch++;
            h.n_live = 0;
            //// (cut XE1: no buffer of this evaluation made yet, none freed)
            h.n_pre = 0;
            h.n_freed = 0;
            h.flush_deferred = false;
            h.deferred_flush_fn = nullptr;
            h.deferred_flush_ctx = nullptr;
            h.deferrals_fired = 0;
            h.deferrals_dropped = 0;
            h.escaped_this_eval = false;
            h.escaped_mark_vs = 0;
            h.escaped_where = nullptr;
            h.escaped_code = 0;
            h.escaped_slot_set = false;
            h.escaped_slot_kind = 0;
            h.escaped_slot_from_anchor = 0;
            h.escaped_slot_from_frame = 0;
            h.escaped_ra_minus_note = 0;
            h.pending_error = nullptr;
            ::nico::made_once_per_chain::state_of_this_chain().c09_heap_attention = 0;
      }
      return h;

}
__attribute__((always_inline)) inline void c09_check_pending_heap_error() {

      //// (cut H1: the chain's attention byte read through its tape first, the same object state_of_this_chain() gives;
      ////  a clear byte returns as before, and only a set one tests the thread's engine state)
      stan::math::ChainableStack::AutodiffStackStorage* const tape = stan::math::ChainableStack::instance_;
      if (tape == nullptr) {
            return;
      }
      //// (run on every push; no pending error is the same answer before or after the store's evaluation reset, so the
      ////  reset is left to the next accessor call)
      //// (a clear byte: no pending error and no deferred flush is held, so the store is not looked up)
      if (__builtin_expect(tape->nico_state_of_the_chain_.c09_heap_attention == 0, 1)) {
            return;
      }
      if (pointer_to_the_state_of_this_chain() == nullptr) {
            return;
      }
      if (__builtin_expect(::nico::made_once_per_chain::object_made_once<
                               c09_live_heap_ranges_store, the_c09_live_heap_ranges_of_the_chain>().pending_error
                               == nullptr, 1)) {
            return;
      }
      c09_live_heap_ranges_store& h = c09_live_heap_ranges_of_the_chain();
      if (h.pending_error != nullptr) {
            const char* const msg = h.pending_error;
            h.pending_error = nullptr;
            ::nico::made_once_per_chain::state_of_this_chain().c09_heap_attention = h.flush_deferred ? 1 : 0;
            throw std::runtime_error(msg);
      }

}
inline void c09_clear_deferred_flush() noexcept {

      if (!::nico::made_once_per_chain::this_thread_has_a_chain()
          || pointer_to_the_state_of_this_chain() == nullptr) {
            return;
      }
      c09_live_heap_ranges_store& h = c09_live_heap_ranges_of_the_chain();
      if (h.flush_deferred) {
            h.deferrals_dropped++;
      }
      h.flush_deferred = false;
      ::nico::made_once_per_chain::state_of_this_chain().c09_heap_attention = h.pending_error != nullptr ? 1 : 0;
      h.deferred_flush_fn = nullptr;
      h.deferred_flush_ctx = nullptr;

}
//// (cut G2S-1: the one test that the open window can be flushed now, shared by a deferred flush and a flush at a slot's
////  write: no live heap vector of the window (n_live), and no live vector holding an operation of the window (F1 d))
inline bool c09_nothing_holds_the_window(const c09_live_heap_ranges_store& h) noexcept {

      return h.n_live == 0 && off_tls_aux().c09_window_op_holders == 0;

}
inline void c09_maybe_fire_deferred_flush() {

      if (!::nico::made_once_per_chain::this_thread_has_a_chain()
          || pointer_to_the_state_of_this_chain() == nullptr
          || !evaluation_runs()) {
            return;
      }
      c09_live_heap_ranges_store& h = c09_live_heap_ranges_of_the_chain();
      if (h.pending_error != nullptr) {
            c09_check_pending_heap_error();
      }
      //// (cut F1 d: and no live vector holds an operation of the open window; cut G2S-1: those two tests, of n_live and
      ////  of c09_window_op_holders, are now the shared c09_nothing_holds_the_window)
      if (!h.flush_deferred
          || h.deferred_flush_fn == nullptr
          || !c09_nothing_holds_the_window(h)) {
            return;
      }
      stan::math::ChainableStack::AutodiffStackStorage* const tape = stan::math::ChainableStack::instance_;
      if (tape == nullptr
          || tape->var_stack_.size() != h.deferred_vs
          || tape->var_nochain_stack_.size() != h.deferred_vn) {
            return;
      }
      void (*const fn)(void*, std::uintptr_t, std::uintptr_t) = h.deferred_flush_fn;
      void* const ctx = h.deferred_flush_ctx;
      const std::uintptr_t anchor = h.deferred_anchor;
      const std::uintptr_t ra = h.deferred_ra;
      h.flush_deferred = false;
      ::nico::made_once_per_chain::state_of_this_chain().c09_heap_attention = h.pending_error != nullptr ? 1 : 0;
      h.deferred_flush_fn = nullptr;
      h.deferred_flush_ctx = nullptr;
      h.deferrals_fired++;
      fn(ctx, anchor, ra);

}
//// (cut G2S-1: a write of a local of the model's frame, summed into past the bytes of one chunk, may end the cycle there
////  when the open chunk's accumulator is recorded (accumulator.hpp, at each open), no flush is deferred and nothing holds
////  the window; else the G2S stop stays)
inline bool c09_a_slot_write_can_end_the_cycle() {

      const off_tls_aux_tables& aux = off_tls_aux();
      if (aux.c09_open_chunk_flush_fn == nullptr || aux.c09_open_chunk_flush_ctx == nullptr) {
            return false;
      }
      const c09_live_heap_ranges_store& h = c09_live_heap_ranges_of_the_chain();
      return !h.flush_deferred && c09_nothing_holds_the_window(h);

}
//// (cut G2S-1: the cycle ended at a slot's write: the slot holds the write first, as the flush reads it (its harvest of
////  held, *slot), the open chunk's accumulator flushes and opens the next chunk with the chunk's own anchor (never the
////  slot's: a local of the frame below the slot would be taken for a callee's), and the note gives back what the flush
////  left in the slot, its node, or the write itself when the flush gave the chunk up)
inline const void* c09_end_the_cycle_at_a_slot_write(const std::uintptr_t self_addr,
                                                     const void* const new_ptr,
                                                     const std::uintptr_t stack_anchor) {

      const off_tls_aux_tables& aux = off_tls_aux();
      void (*const fn)(void*, std::uintptr_t, std::uintptr_t) = aux.c09_open_chunk_flush_fn;
      void* const ctx = aux.c09_open_chunk_flush_ctx;
      const std::uintptr_t ra = aux.c09_open_chunk_flush_ra;
      reinterpret_cast<::nico::auto_chunking::pointer_to_a_vari<stan::math::vari_value<double>>*>(self_addr)
          ->hold_a_handle(reinterpret_cast<std::uintptr_t>(new_ptr), false);
      fn(ctx, stack_anchor, ra);
      //// (cut G2S-1, cdb946f3's 08:1x: only a flush that gave the slot its node and opened the next chunk ends the
      ////  cycle; a flush refused or given up leaves the loop summing with no add to test it, so it stops by name as G2S
      ////  did (B03 / G04))
      const std::uintptr_t left_in_the_slot = *reinterpret_cast<const std::uintptr_t*>(self_addr);
      if (left_in_the_slot == reinterpret_cast<std::uintptr_t>(new_ptr)
          || (c09_chunk_active_of_this_chain() & 1) == 0) {
            never_run_unchunked("one iteration of a loop summing into a local, past the bytes of one chunk (the flush "
                                "at its write was refused)",
                                0);
      }
      return reinterpret_cast<const void*>(left_in_the_slot);

}
inline void c09_note_heap_alloc(
    const void* const base,
    const std::size_t bytes,
    std::uint64_t* const out_epoch,
    std::uint64_t* const out_idx) {

      *out_epoch = 0ULL;
      *out_idx = 0ULL;
      if (base == nullptr
          || !::nico::made_once_per_chain::this_thread_has_a_chain()
          || pointer_to_the_state_of_this_chain() == nullptr) {
            return;
      }
      if (!evaluation_runs()) {
            stan::math::ChainableStack::AutodiffStackStorage* const tape = stan::math::ChainableStack::instance_;
            const state_of_the_thread& st = state_of_this_thread();
            if (tape == nullptr || st.open == false || st.tape != tape || st.inside <= 0
                || (c09_chunk_active_of_this_chain() & 1) == 0) {
                  return;
            }
      }
      //// (cut XE1: a buffer of vars made with no chunk open goes on the list of the
      ////  evaluation's buffers made before a chunk, its header marked with the evaluation (the top bit set, so it is
      ////  never a chunk's epoch), so its elements written in a later window are slots of their own)
      if ((c09_chunk_active_of_this_chain() & 1) == 0) {
            c09_live_heap_ranges_store& h = c09_live_heap_ranges_of_the_chain();
            if (h.n_pre == h.pre_cap) {
                  h.ensure(h.pre_entries, h.pre_cap, h.n_pre, h.n_pre + 1);
            }
            const Eigen::Index place = h.n_pre;
            const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(base);
            h.pre_entries[place].base = lo;
            h.pre_entries[place].end = lo + static_cast<std::uintptr_t>(bytes);
            h.pre_entries[place].idx_ptr = reinterpret_cast<std::uintptr_t>(out_idx);
            h.n_pre = place + 1;
            *out_epoch = (1ULL << 63) | static_cast<std::uint64_t>(h.evaluation + 1);
            *out_idx = static_cast<std::uint64_t>(place);
            return;
      }
      c09_live_heap_ranges_store& h = c09_live_heap_ranges_of_the_chain();
      if (h.n_live == h.cap) {
            h.ensure(h.entries, h.cap, h.n_live, h.n_live + 1);
      }
      const Eigen::Index slot = h.n_live;
      const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(base);
      h.entries[slot].base = lo;
      h.entries[slot].end = lo + static_cast<std::uintptr_t>(bytes);
      h.entries[slot].idx_ptr = reinterpret_cast<std::uintptr_t>(out_idx);
      h.n_live = slot + 1;
      *out_epoch = h.chunk_epoch;
      *out_idx = static_cast<std::uint64_t>(slot);

}
inline void c09_note_heap_free(
    const void* const base,
    const std::uint64_t epoch,
    const std::uint64_t idx) noexcept {

      if (base == nullptr
          || epoch == 0ULL
          || !::nico::made_once_per_chain::this_thread_has_a_chain()
          || pointer_to_the_state_of_this_chain() == nullptr) {
            return;
      }
      if (!evaluation_runs()) {
            stan::math::ChainableStack::AutodiffStackStorage* const tape = stan::math::ChainableStack::instance_;
            const state_of_the_thread& st = state_of_this_thread();
            if (tape == nullptr || !st.open || st.tape != tape || st.inside <= 0) {
                  return;
            }
      }
      c09_live_heap_ranges_store& h = c09_live_heap_ranges_of_the_chain();
      //// (cut XE1: a buffer made before a chunk in this evaluation leaves its list; freed while a loop chunk is open,
      ////  its range is kept for the next flush, which retires the element slots in it before it writes any slot node)
      if ((epoch >> 63) != 0ULL) {
            if (epoch != ((1ULL << 63) | static_cast<std::uint64_t>(h.evaluation + 1))) {
                  return;
            }
            const std::uintptr_t lo_of_the_buffer = reinterpret_cast<std::uintptr_t>(base);
            const Eigen::Index p = static_cast<Eigen::Index>(idx);
            if (p < 0 || p >= h.n_pre || h.pre_entries[p].base != lo_of_the_buffer) {
                  return;
            }
            if ((c09_chunk_active_of_this_chain() & 1) != 0) {
                  if (h.n_freed == h.freed_cap) {
                        try {
                              h.ensure(h.freed_entries, h.freed_cap, h.n_freed, h.n_freed + 1);
                        } catch (...) {
                              //// (no room after the seal: named at the next note, as a free missing from the table is)
                              h.pending_error = "auto-chunking: a buffer of vars made before the loop chunk was freed in it "
                                                "past the room of the list made once for such frees";
                              ::nico::made_once_per_chain::state_of_this_chain().c09_heap_attention = 1;
                              return;
                        }
                  }
                  h.freed_entries[h.n_freed] = h.pre_entries[p];
                  h.n_freed++;
            }
            const Eigen::Index last_of_the_list = h.n_pre - 1;
            if (p != last_of_the_list) {
                  h.pre_entries[p] = h.pre_entries[last_of_the_list];
                  *reinterpret_cast<std::uint64_t*>(h.pre_entries[p].idx_ptr) = static_cast<std::uint64_t>(p);
            }
            h.n_pre = last_of_the_list;
            return;
      }
      if (epoch != h.chunk_epoch) {
            return;
      }
      const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(base);
      const Eigen::Index i = static_cast<Eigen::Index>(idx);
      if (i < 0 || i >= h.n_live || h.entries[i].base != lo) {
            h.pending_error
                = "auto-chunking: c09_live_heap_writes saw a free of a current-epoch var buffer missing from the chunk table";
            ::nico::made_once_per_chain::state_of_this_chain().c09_heap_attention = 1;
            return;
      }
      const Eigen::Index last = h.n_live - 1;
      if (i != last) {
            h.entries[i] = h.entries[last];
            *reinterpret_cast<std::uint64_t*>(h.entries[i].idx_ptr) = static_cast<std::uint64_t>(i);
      }
      h.n_live = last;

}
//// (cut LB2: a storage that lent its own buffer of the pool lets go of it. Only a buffer of the pool of this evaluation,
////  its header as vars_of_a_storage wrote it and not yet let go (the parameters' vars, a read kept in the storage made
////  once, and a view into the middle of a buffer all fail the test), is noted free, once, as a_storage_lets_go_of_its_vars
////  notes it; it is never put on a free list, as the operation that bound it may still read it through the evaluation)
inline void a_storage_lets_go_of_its_lent_vars(stan::math::var_value<double>* const p,
                                               const Eigen::Index n) noexcept {

      if (p == nullptr || n <= 0 || pool_of_buffers_of_this_thread == nullptr) return;
      if (!vars_are_in_the_pool_of_the_evaluation(static_cast<const void*>(p))) return;
      std::uintptr_t* const buffer = reinterpret_cast<std::uintptr_t*>(p);
      if (buffer[-2] != pool_of_buffers_of_this_thread->evaluation || (buffer[-1] & 1) == 0) return;
      if (pointer_to_the_state_of_this_chain() != nullptr && off_tls_aux().own_vec_clean_buf == static_cast<const void*>(p)) {
            off_tls_aux().own_vec_clean_buf = nullptr;
      }
      const std::uint64_t* const pool_hdr = reinterpret_cast<const std::uint64_t*>(p) - 4;
      c09_note_heap_free(static_cast<const void*>(p), pool_hdr[0], pool_hdr[1]);
      buffer[-1] &= ~static_cast<std::uintptr_t>(1);

}
inline bool c09_slot_in_live_heap_range(const std::uintptr_t addr) noexcept {

      if (!::nico::made_once_per_chain::this_thread_has_a_chain()
          || pointer_to_the_state_of_this_chain() == nullptr) {
            return false;
      }
      const c09_live_heap_ranges_store& h = c09_live_heap_ranges_of_the_chain();
      if (h.n_live <= 0) {
            return false;
      }
      for (Eigen::Index i = h.n_live; i-- > 0;) {
            if (addr >= h.entries[i].base && addr < h.entries[i].end) {
                  return true;
            }
      }
      return false;

}
inline Eigen::Index c09_live_in_chunk_heap_count() noexcept {

      if (!::nico::made_once_per_chain::this_thread_has_a_chain()
          || pointer_to_the_state_of_this_chain() == nullptr) {
            return 0;
      }
      //// (cut XR1-P (4): in the probe no flush waits for a live buffer, so a read of its
      ////  element after a flush meets the poison: N1c's case, seen directly)
      if (c09_the_probe_of_the_process.load(std::memory_order_relaxed)) {
            return 0;
      }
      return c09_live_heap_ranges_of_the_chain().n_live;

}
inline void c09_defer_flush(void (*const fn)(void*, std::uintptr_t, std::uintptr_t),
                            void* const ctx,
                            const std::uintptr_t anchor,
                            const std::uintptr_t ra) noexcept {

      if (!::nico::made_once_per_chain::this_thread_has_a_chain()
          || pointer_to_the_state_of_this_chain() == nullptr) {
            return;
      }
      c09_live_heap_ranges_store& h = c09_live_heap_ranges_of_the_chain();
      stan::math::ChainableStack::AutodiffStackStorage* const tape = stan::math::ChainableStack::instance_;
      if (h.flush_deferred) {
            h.deferrals_dropped++;
      }
      h.flush_deferred = true;
      ::nico::made_once_per_chain::state_of_this_chain().c09_heap_attention = 1;
      h.deferred_flush_fn = fn;
      h.deferred_flush_ctx = ctx;
      h.deferred_anchor = anchor;
      h.deferred_ra = ra;
      h.deferred_vs = tape != nullptr ? tape->var_stack_.size() : 0U;
      h.deferred_vn = tape != nullptr ? tape->var_nochain_stack_.size() : 0U;

}
__attribute__((always_inline)) inline bool c09_has_deferred_flush() noexcept {

      //// (cut H1: the attention byte through the tape first, as in c09_check_pending_heap_error)
      stan::math::ChainableStack::AutodiffStackStorage* const tape = stan::math::ChainableStack::instance_;
      if (tape == nullptr) {
            return false;
      }
      //// (run at every cycle end of a loop chunk; no flush deferred is the same answer before or after the store's
      ////  evaluation reset)
      //// (a clear byte: no deferred flush is held, so the store is not looked up)
      if (__builtin_expect(tape->nico_state_of_the_chain_.c09_heap_attention == 0, 1)) {
            return false;
      }
      if (pointer_to_the_state_of_this_chain() == nullptr) {
            return false;
      }
      if (__builtin_expect(!::nico::made_once_per_chain::object_made_once<
                               c09_live_heap_ranges_store, the_c09_live_heap_ranges_of_the_chain>().flush_deferred, 1)) {
            return false;
      }
      return c09_live_heap_ranges_of_the_chain().flush_deferred;

}
inline std::size_t c09_deferrals_fired_this_eval() noexcept {

      if (!::nico::made_once_per_chain::this_thread_has_a_chain()
          || pointer_to_the_state_of_this_chain() == nullptr) {
            return 0U;
      }
      return c09_live_heap_ranges_of_the_chain().deferrals_fired;

}
inline std::size_t c09_deferrals_dropped_this_eval() noexcept {

      if (!::nico::made_once_per_chain::this_thread_has_a_chain()
          || pointer_to_the_state_of_this_chain() == nullptr) {
            return 0U;
      }
      return c09_live_heap_ranges_of_the_chain().deferrals_dropped;

}
//// (the loop engine's flushes in the process, by the way each went: the pass over the writes (v4), the way below
////  (v2), or given up (the chunk left on the tape, a named stop after the seal); one relaxed add a flush, read from R
////  by nico_loop_engine_flush_counts after a run, so a run shows which loops chunk and which do not)
inline std::atomic<long>& c09_flushes_by_v4() noexcept {

      static std::atomic<long> n(0);
      return n;

}
inline std::atomic<long>& c09_flushes_by_v2() noexcept {

      static std::atomic<long> n(0);
      return n;

}
inline std::atomic<long>& c09_chunks_given_up() noexcept {

      static std::atomic<long> n(0);
      return n;

}
//// (cut GU1: where, the site that gives the chunk up, kept for the first of the evaluation and named in the after-seal
////  error)
inline void c09_note_escaped_for_seal_check(const char* const where) noexcept {

      c09_chunks_given_up().fetch_add(1, std::memory_order_relaxed);
      if (!::nico::made_once_per_chain::this_thread_has_a_chain()
          || pointer_to_the_state_of_this_chain() == nullptr) {
            return;
      }
      c09_live_heap_ranges_store& h = c09_live_heap_ranges_of_the_chain();
      if (!h.escaped_this_eval) {
            h.escaped_this_eval = true;
            h.escaped_mark_vs = off_tls_aux().c09_mark_vs;
            h.escaped_where = where;
            h.escaped_code = c09_chunk_escaped_of_this_chain();
      }

}
inline void c09_check_loop_end_after_seal() {

      c09_check_pending_heap_error();
      if (!::nico::made_once_per_chain::this_thread_has_a_chain()
          || pointer_to_the_state_of_this_chain() == nullptr
          || !::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
            return;
      }
      const c09_live_heap_ranges_store& h = c09_live_heap_ranges_of_the_chain();
      stan::math::ChainableStack::AutodiffStackStorage* const tape = stan::math::ChainableStack::instance_;
      if (h.n_live > 0) {
            throw std::runtime_error(
                "auto-chunking: loop ended after seal with "
                + std::to_string(h.n_live)
                + " live in-chunk var heap buffer(s)");
      }
      if (h.flush_deferred) {
            const bool tape_moved = (tape == nullptr)
                || (tape->var_stack_.size() != h.deferred_vs)
                || (tape->var_nochain_stack_.size() != h.deferred_vn);
            if (tape_moved) {
                  throw std::runtime_error(
                      "auto-chunking: deferred loop flush stayed pending while tape grew after seal");
            }
      }
      if (h.escaped_this_eval && tape != nullptr) {
            const std::size_t cur_vs = tape->var_stack_.size();
            const std::size_t grew = (cur_vs > h.escaped_mark_vs) ? (cur_vs - h.escaped_mark_vs) : 0U;
            if (bigger_than_min_of_50_and_chunk_size(static_cast<long>(grew))) {
                  throw std::runtime_error(
                      "auto-chunking: a loop chunk was given up after seal (a write escaped outside the chunk; or "
                      "the chunk could not be flushed, such as a read carried across rows not through a recorded "
                      "slot; or the chunk wrote elements of a buffer made before it and one kept node per element "
                      "would take more than half the chunk's bytes, as a recurrence of one operation a row does), "
                      "so the rest of the loop would run unchunked (var_stack grew by "
                      + std::to_string(grew) + "; given up at: "
                      + std::string(h.escaped_where != nullptr ? h.escaped_where : "a site with no name")
                      + "; escaped_code=" + std::to_string(static_cast<int>(h.escaped_code))
                      + "; slot_kind=" + std::to_string(static_cast<int>(h.escaped_slot_kind))
                      + "; from_anchor=" + std::to_string(h.escaped_slot_from_anchor)
                      + "; from_frame=" + std::to_string(h.escaped_slot_from_frame)
                      + "; ra_minus_note=" + std::to_string(h.escaped_ra_minus_note) + ")");
            }
      }

}
//// (the slots of the model's own frames, between the c09 anchor and the frame of the evaluation, that a c09 chunk
////  wrote with a vari of its own (a local real assigned in each row, a scalar declared before the loop): for each, the
////  vari it held at its last write, its node for the loop (made at each flush: its value and its partials onto the nodes
////  outside the chunk), whether that node was copied into another var (then it keeps its value and the slot moves to a
////  fresh node), and its table of partials, double-buffered (one flush writes the tables into the buffer that is not
////  the current one); every store from the one workspace of the chain, grown only before the seal; emptied at each
////  evaluation)
struct slots_written_by_the_flushed_chunks {
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> slot;
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> held;
      //// (the size of the chain's stack of varis when the slot was given its held vari: every node that carries that
      ////  vari's adjoint back to its inputs, a callback of the call that made it included, was pushed before the call
      ////  returned, so before this write)
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> stack_at_the_write;
      //// (per slot: what the slot held when the open cycle began, kept at its first write in that cycle (the write's old
      ////  pointer), with write_cycle the cycle count then; a slot not written in the open cycle holds now what it held
      ////  then, so no slot is walked at a cycle end)
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> held_at_the_cycle_start;
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> write_cycle;
      //// (the varis the open chunk's writes held, by address: open addressing, two entries a place (the vari, 1 + the
      ////  slot that wrote it last), a power of two of places, at least twice the entries; emptied when the write log is)
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> vari_table;
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> vari_unlogged_keys;
      Eigen::Index vari_places = 0;
      Eigen::Index vari_backing_places = 0;
      int vari_shift = 63;
      Eigen::Index n_vari = 0;
      std::uint32_t vari_gen = 1;
      bool vari_has_unlogged = false;
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> node;
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> shared;
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> made;
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> first;
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> count;
      ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1, 1> value;
      ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1, 1> expand_by;
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> old_first;
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> old_count;
      Eigen::Index n_slots = 0;
      std::uintptr_t last_slot_addr = 0;
      Eigen::Index last_slot_idx = -1;
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> merged_nodes[2];
      ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1, 1> merged_partials[2];
      //// (cut NB2 a: one seed's adds into fixed adjoint elements (nuisance_row_vari, soa_element_vari) as pairs, the
      ////  element's address | 4 then the bits of its partial; emptied at each seed, merged into the seed's table)
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> captured;
      Eigen::Index n_captured = 0;
      //// (cut NB2 b: pre-chunk held parents newly captured by a seeded pass in this flush, each once per evaluation)
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> deferred_parents;
      Eigen::Index n_deferred_parents = 0;
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> table_nodes[2];
      ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1, 1> table_partials[2];
      Eigen::Index n_table[2] = {0, 0};
      int current = 0;
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> kept_nodes;
      ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1, 1> kept_partials;
      Eigen::Index n_kept = 0;
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> chunk_nodes;
      ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1, 1> outer_adjoints;
      //// (for each read node of a flush: 1 + the slot whose node it is, when that node is not shared (its partial goes
      ////  through the node's old table), else 0; found once a flush, read by every written slot)
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> slot_of_the_read;
      //// (the places in the model's frames where a slot's node was copied since the last flush, each place once: at the
      ////  flush a place that still holds the node makes it shared; a copy made in a row and overwritten by a later row
      ////  holds it no more)
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> copy_where;
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> copy_of;
      Eigen::Index n_copies = 0;
      //// (the slots the open chunk has written, each once (in_active marks them), walked at a cycle end, by the probe's
      ////  test and at a chunk's start in place of every slot of the evaluation)
      //// (per slot: 1 when it is an element of a buffer of vars of the evaluation made before the chunk (y[i] written in
      ////  a loop), else a frame local; 1 when such an element's node is made and its slot has left (its partials kept
      ////  where no flush writes), taken out of every store at the next chunk's start)
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> element;
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> retired;
      //// (the open chunk's cycles, one entry each from its start: the sizes of the two stacks of nodes, and the first
      ////  places of its noted outer reads and of its carried reads, set at its first read of each kind (all ones when
      ////  it has none))
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> cycle_vs;
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> cycle_vn;
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> cycle_reads_lo;
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> cycle_carried_lo;
      //// (at a flush: the place after each cycle's part of the two lists, filled by one pass over the cycles from the
      ////  last, so each part is read in O(1))
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> cycle_reads_hi;
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> cycle_carried_hi;
      //// (cut NB1 b: the chunk's list count at each cycle's start (piece_02's leaves of the nuisance block made in the open
      ////  loop chunk), kept as cycle_reads_lo is, so v3 / v4 walk the leaves a write's own cycle made; read through the
      ////  list's own count, set once where this object is first made in the chain)
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> cycle_leaves;
      const Eigen::Index* count_of_the_leaves_of_the_chunk = nullptr;
      Eigen::Index n_cycles = 0;
      //// (the reads of a vari of the open chunk made in an earlier cycle of it, in order)
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> carried_reads;
      Eigen::Index n_carried = 0;
      //// (the last node whose read was noted in the open cycle of a loop chunk: each copy Stan's code makes of one of
      ////  its vars goes through get(), so one read is often noted two or three times running; 0 at each cycle's start)
      std::uintptr_t last_read_noted = 0;
      //// (cut D2: open cycle's leaf count kept as a scalar while slots.n_log == 0, materialized at the first slot write)
      std::uintptr_t open_cycle_leaves = 0;
      //// (the outer node this chunk appended last to its list of outer reads: while no slot is written in the chunk, no
      ////  cycle's own part of that list is read (the cycle log keeps one entry), so a read of it again in a later cycle
      ////  is not appended again; 0 at each chunk's open and give-up)
      std::uintptr_t last_outer_noted = 0;
      //// (every write of a slot in the open chunk, in order: its slot, the vari written, the cycle it was written in)
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> log_slot;
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> log_held;
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> log_cycle;
      //// (v4: the size of the chain's stack of varis at each write, so each write's own-cycle reverse ends at its own
      ////  write)
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> log_stack;
      //// (1 when the write's vari was the newest on the stack of varis with no chain: a constant, with no inputs, so a
      ////  copy of it needs no entry)
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> log_constant;
      //// (v4, at a flush, one entry per write: its part of the next table (first, count), its vari's value, 1 when its
      ////  node is needed (a slot's last write, or named by a later write's entry), and its node once made)
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> write_first;
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> write_count;
      ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1, 1> write_value;
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> write_needed;
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> write_node;
      //// (v4, per slot: 1 when its node from an earlier flush keeps its table in the kept stores, never rebuilt)
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> kept_old;
      Eigen::Index n_log = 0;
      bool duplicate_vari_in_log = false;
      //// (at a flush: the place in the write log of each slot's last write, and the log's places in the order of their
      ////  held addresses, for the search of the write a carried read came from)
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> last_log_of_slot;
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> log_order;
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> in_active;
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> active;
      Eigen::Index n_active = 0;
      //// (the slots by their address: open addressing, two entries a place (the address, 1 + the slot's index; 0 is an
      ////  empty place), a power of two of places, at least twice the slots, so a write finds its slot in O(1))
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> address_table;
      Eigen::Index table_places = 0;
      int table_shift = 64;
      std::uint32_t address_gen = 1;
      //// (the lowest and the highest address of a node of a slot made in this evaluation: a copy or an assignment of a
      ////  pointer outside them holds no node of a slot, so the walk of the slots is not needed)
      std::uintptr_t lowest_node = ~static_cast<std::uintptr_t>(0);
      std::uintptr_t highest_node = 0;
      //// (v4: true when this flush's partials took the pass over the writes, so a tagged entry names a write, not a
      ////  slot; set by c09_partials_of_the_slots at every flush; v4_n_needed tracks exact unique needed write count)
      bool v4_ran = false;
      Eigen::Index v4_n_needed = 0;
      //// (v4: true when the bytes gate of this flush found the kept nodes at most half the chunk's bytes; the pass over
      ////  the writes is taken only then, and otherwise the way below flushes the chunk (#3))
      bool v4_pays = false;
      //// (GEN-5a: persistent per-chain 128-slot open-addressed vptr -> vari_value<double> offset cache,
      ////  256 uintptr_t = 2 KB, allocated and zero-filled once pre-seal; C++ vtables and base offsets are
      ////  process-constant so this table is never cleared across flushes or evaluations)
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> vptr_cache;
      Eigen::Index vptr_cache_count = 0;
      long evaluation = -1;
};
//// (a write of the open chunk: its vari into the table of the varis written, with the write's place in the write log
////  (its slot is log_slot of it), the last write kept; past half its places, the table is made the smallest power of
////  two of at least four times the entries, its store grown with grow_keeping, and filled again from the chunk's write
////  log, then this vari put in)
//// (defined after c09_note_outer_read: at the chunk's first slot write, the outer node the dedupe skipped in this cycle
////  goes back into the cycle's own part of the outer reads)
inline void c09_put_back_the_outer_read_skipped_in_this_cycle(slots_written_by_the_flushed_chunks& slots);
//// (defined below, after c09_note_the_vari_written: the place after the last entry of a store of the workspace, read
////  here first by the vari table's growth)
template <typename Scalar>
__attribute__((always_inline)) inline Scalar& place_at_the_end(::nico::made_once_per_chain::matrix_of_the_workspace<Scalar, -1, 1>& numbers,
                                                               Eigen::Index& n);
__attribute__((always_inline)) inline void c09_note_the_vari_written(slots_written_by_the_flushed_chunks& slots,
                                                                     const std::uintptr_t vari,
                                                                     const Eigen::Index w) {

      static_assert(sizeof(std::uintptr_t) >= sizeof(std::uint64_t),
                    "c09 32-bit generation-stamped vari_table requires 64-bit uintptr_t");
      if (__builtin_expect(w < -1 || static_cast<std::uint64_t>(w + 1) > 0xFFFFFFFFULL, 0)) {
            throw std::logic_error("auto-chunking: c09 vari write index exceeds 32-bit generation table");
      }
      const bool promote_for_xr1
          = w < 0 && !slots.vari_has_unlogged
            && (slots.vari_places == 0 || slots.vari_places < slots.vari_backing_places);
      if (__builtin_expect(2 * (slots.n_vari + 1) > slots.vari_places || promote_for_xr1, 0)) {
            [](slots_written_by_the_flushed_chunks& st, const bool promote) __attribute__((noinline, cold)) {
                  //// (Active hash window starts at 64 and doubles in-place for L1/L2 cache locality; backing storage is
                  ////  pre-allocated once before seal to >= 2 * entries_of_a_chunk so post-seal doubling never allocates.
                  ////  On the first w < 0 (XR1 c live-heap) write in a chunk, promote directly to vari_backing_places so
                  ////  no budgeted chunk ever resizes after w < 0 entries exist; unbudgeted fallback preserves live w < 0 keys.)
                  const std::size_t bytes_of_a_chunk = c09_chunk_budget_bytes();
                  const Eigen::Index entries_of_a_chunk = bytes_of_a_chunk == static_cast<std::size_t>(-1)
                                                              ? 0
                                                              : static_cast<Eigen::Index>(bytes_of_a_chunk / sizeof(stan::math::vari));
                  const Eigen::Index old_places = st.vari_places;
                  const std::uintptr_t old_gen_u = static_cast<std::uintptr_t>(st.vari_gen);
                  Eigen::Index places = old_places > 0 ? old_places : 64;
                  int shift = old_places > 0 ? st.vari_shift : 58;
                  while (places < 2 * (st.n_vari + 1)) {
                        places *= 2;
                        shift--;
                  }
                  Eigen::Index backing_places = places;
                  int backing_shift = shift;
                  while (backing_places < 2 * entries_of_a_chunk || backing_places < st.vari_backing_places) {
                        backing_places *= 2;
                        backing_shift--;
                  }
                  if (promote && places < backing_places) {
                        places = backing_places;
                        shift = backing_shift;
                  }
                  Eigen::Index n_saved_unlogged = 0;
                  if (st.vari_has_unlogged && old_places > 0) {
                        const std::uintptr_t* const vt_old = st.vari_table.data();
                        for (Eigen::Index k = 0; k < old_places; k++) {
                              const std::uintptr_t raw = vt_old[2 * k + 1];
                              if ((raw >> 32) == old_gen_u && (raw & 0xFFFFFFFFULL) == 0) {
                                    place_at_the_end(st.vari_unlogged_keys, n_saved_unlogged) = vt_old[2 * k];
                              }
                        }
                  }
                  if (2 * backing_places > st.vari_table.size()) {
                        st.vari_table.grow_keeping(2 * backing_places);
                  }
                  st.vari_backing_places = backing_places;
                  std::uintptr_t* const vt = st.vari_table.data();
                  for (Eigen::Index k = 0; k < 2 * places; k++) {
                        vt[k] = 0;
                  }
                  st.vari_places = places;
                  st.vari_shift = shift;
                  st.vari_gen = 1;
                  st.n_vari = 0;
                  const std::uint64_t mask = static_cast<std::uint64_t>(places) - 1U;
                  const std::uintptr_t gen_u = 1U;
                  const std::uintptr_t gen_hi = gen_u << 32;
                  const std::uintptr_t* const held_ptr = st.log_held.data();
                  for (Eigen::Index e = 0; e < st.n_log; e++) {
                        if (__builtin_expect(static_cast<std::uint64_t>(e + 1) > 0xFFFFFFFFULL, 0)) {
                              throw std::logic_error("auto-chunking: c09 vari log index exceeds 32-bit generation table");
                        }
                        const std::uintptr_t v = held_ptr[e];
                        std::uint64_t place = (static_cast<std::uint64_t>(v >> 3) * 0x9E3779B97F4A7C15ULL) >> shift;
                        while ((vt[2 * place + 1] >> 32) == gen_u && vt[2 * place] != v) {
                              place = (place + 1U) & mask;
                        }
                        if ((vt[2 * place + 1] >> 32) != gen_u) {
                              vt[2 * place] = v;
                              st.n_vari++;
                        }
                        vt[2 * place + 1] = gen_hi | static_cast<std::uintptr_t>(static_cast<std::uint32_t>(e + 1));
                  }
                  if (n_saved_unlogged > 0) {
                        const std::uintptr_t* const saved_ptr = st.vari_unlogged_keys.data();
                        for (Eigen::Index u = 0; u < n_saved_unlogged; u++) {
                              const std::uintptr_t v = saved_ptr[u];
                              std::uint64_t place = (static_cast<std::uint64_t>(v >> 3) * 0x9E3779B97F4A7C15ULL) >> shift;
                              while ((vt[2 * place + 1] >> 32) == gen_u && vt[2 * place] != v) {
                                    place = (place + 1U) & mask;
                              }
                              if ((vt[2 * place + 1] >> 32) != gen_u) {
                                    vt[2 * place] = v;
                                    st.n_vari++;
                              } else if ((vt[2 * place + 1] & 0xFFFFFFFFULL) != 0) {
                                    st.duplicate_vari_in_log = true;
                              }
                              vt[2 * place + 1] = gen_hi;
                        }
                  }
            }(slots, promote_for_xr1);
      }
      if (__builtin_expect(w < 0, 0)) {
            slots.vari_has_unlogged = true;
      }
      std::uintptr_t* const vt = slots.vari_table.data();
      const std::uint64_t mask = static_cast<std::uint64_t>(slots.vari_places) - 1U;
      const std::uintptr_t gen_u = static_cast<std::uintptr_t>(slots.vari_gen);
      const std::uintptr_t gen_hi = gen_u << 32;
      const std::uintptr_t val_lo = static_cast<std::uintptr_t>(static_cast<std::uint32_t>(w + 1));
      std::uint64_t place = (static_cast<std::uint64_t>(vari >> 3) * 0x9E3779B97F4A7C15ULL) >> slots.vari_shift;
      while ((vt[2 * place + 1] >> 32) == gen_u && vt[2 * place] != vari) {
            place = (place + 1U) & mask;
      }
      if ((vt[2 * place + 1] >> 32) != gen_u) {
            vt[2 * place] = vari;
            slots.n_vari++;
      } else if ((vt[2 * place + 1] & 0xFFFFFFFFULL) != val_lo) {
            slots.duplicate_vari_in_log = true;
      }
      vt[2 * place + 1] = gen_hi | val_lo;

}
//// (the vari table emptied with the write log: O(1) 32-bit generation bump, full zero only on 32-bit wrap)
inline void c09_forget_the_varis_written(slots_written_by_the_flushed_chunks& slots) {

      slots.duplicate_vari_in_log = false;
      slots.vari_has_unlogged = false;
      if (slots.n_vari == 0) return;
      if (slots.vari_gen < 0xFFFFFFFFU) {
            slots.vari_gen++;
      } else {
            std::uintptr_t* const places_of_the_vari_table = slots.vari_table.data();
            for (Eigen::Index k = 0; k < 2 * slots.vari_places; k++) {
                  places_of_the_vari_table[k] = 0;
            }
            slots.vari_gen = 1;
      }
      slots.n_vari = 0;

}
//// (the address table emptied at evaluation reset or slot retirement: O(1) 32-bit generation bump, full zero on wrap)
inline void c09_forget_the_address_table(slots_written_by_the_flushed_chunks& slots) {

      slots.last_slot_addr = 0;
      slots.last_slot_idx = -1;
      if (slots.table_places == 0) return;
      if (slots.address_gen < 0xFFFFFFFFU) {
            slots.address_gen++;
      } else {
            std::uintptr_t* const places_of_the_address_table = slots.address_table.data();
            for (Eigen::Index k = 0; k < 2 * slots.table_places; k++) {
                  places_of_the_address_table[k] = 0;
            }
            slots.address_gen = 1;
      }

}
//// (at a flush: the place after each cycle's part of the outer reads and of the carried reads, from the last cycle
////  back: the next cycle's first place, or the list's end; one pass, so each part is then read in O(1))
inline void c09_ends_of_the_parts_of_the_cycles(slots_written_by_the_flushed_chunks& slots, const Eigen::Index n_reads) {

      //// (their first growth is to the entries one chunk can hold, so each grows once, in the set-up gradient)
      if (slots.cycle_reads_hi.size() < slots.n_cycles || slots.cycle_carried_hi.size() < slots.n_cycles) {
            const std::size_t bytes_of_a_chunk = c09_chunk_budget_bytes();
            const Eigen::Index entries_of_a_chunk = bytes_of_a_chunk == static_cast<std::size_t>(-1)
                                                        ? 0
                                                        : static_cast<Eigen::Index>(bytes_of_a_chunk / sizeof(stan::math::vari));
            const Eigen::Index need = std::max<Eigen::Index>(slots.n_cycles, entries_of_a_chunk);
            if (slots.cycle_reads_hi.size() < slots.n_cycles) slots.cycle_reads_hi.grow_keeping(need);
            if (slots.cycle_carried_hi.size() < slots.n_cycles) slots.cycle_carried_hi.grow_keeping(need);
      }
      const std::uintptr_t none = ~static_cast<std::uintptr_t>(0);
      std::uintptr_t end_of_reads = static_cast<std::uintptr_t>(n_reads);
      std::uintptr_t end_of_carried = static_cast<std::uintptr_t>(slots.n_carried);
      const std::uintptr_t* const reads_lo = slots.cycle_reads_lo.data();
      std::uintptr_t* const reads_hi = slots.cycle_reads_hi.data();
      const std::uintptr_t* const carried_lo = slots.cycle_carried_lo.data();
      std::uintptr_t* const carried_hi = slots.cycle_carried_hi.data();
      for (Eigen::Index c = slots.n_cycles; c-- > 0;) {
            reads_hi[c] = end_of_reads;
            if (reads_lo[c] != none) end_of_reads = reads_lo[c];
            carried_hi[c] = end_of_carried;
            if (carried_lo[c] != none) end_of_carried = carried_lo[c];
      }

}
//// (the place after the last entry of a store of the workspace, grown first when it is full)
template <typename Scalar>
__attribute__((always_inline)) inline Scalar& place_at_the_end(::nico::made_once_per_chain::matrix_of_the_workspace<Scalar, -1, 1>& numbers,
                                                               Eigen::Index& n) {

      //// (its first growth is to the entries one chunk can hold, the calculator's bytes of one chunk over a vari, so a
      ////  store of one chunk grows once, in the set-up gradient; at one chunk the bytes have no bound and the set-up
      ////  gradient's own count is the size)
      if (__builtin_expect(n == numbers.size(), 0)) {
            [](::nico::made_once_per_chain::matrix_of_the_workspace<Scalar, -1, 1>& buf, const Eigen::Index need)
                __attribute__((noinline, cold)) {
                  const std::size_t bytes = c09_chunk_budget_bytes();
                  const Eigen::Index entries_of_a_chunk
                      = bytes == static_cast<std::size_t>(-1) ? 0 : static_cast<Eigen::Index>(bytes / sizeof(stan::math::vari));
                  buf.grow_keeping(std::max<Eigen::Index>(std::max<Eigen::Index>(2 * buf.size(), need), entries_of_a_chunk));
            }(numbers, n + 1);
      }
      const Eigen::Index pos = n;
      n = pos + 1;
      return numbers.data()[pos];

}
inline void c09_pre_grow_slot_vectors_before_seal(slots_written_by_the_flushed_chunks& slots);
struct the_slots_written_by_the_flushed_chunks_of_the_chain {};
__attribute__((always_inline)) inline slots_written_by_the_flushed_chunks& slots_written_by_the_flushed_chunks_of_the_chain() {

      //// (the object made once, by the chain's own pointer: object_made_once only at its first use in the chain)
      ::nico::made_once_per_chain::state_of_a_chain& chain = ::nico::made_once_per_chain::state_of_this_chain();
      if (__builtin_expect(chain.c09_slots_object == nullptr, 0)) {
            slots_written_by_the_flushed_chunks& made
                = ::nico::made_once_per_chain::object_made_once<slots_written_by_the_flushed_chunks,
                                                                the_slots_written_by_the_flushed_chunks_of_the_chain>();
            //// (cut NB1 b: the list's own count, read at each cycle's start; the list is made once per chain, so its
            ////  address never moves)
            made.count_of_the_leaves_of_the_chunk
                = &::nico::made_once_per_chain::object_made_once<nuisance_values_made_in_the_open_loop_chunk,
                                                                 the_nuisance_values_made_in_the_open_loop_chunk>()
                       .n_values;
            chain.c09_slots_object = static_cast<void*>(&made);
      }
      slots_written_by_the_flushed_chunks& slots
          = *static_cast<slots_written_by_the_flushed_chunks*>(chain.c09_slots_object);
      if (slots.evaluation != state_of_this_thread().evaluations) {
            slots.evaluation = state_of_this_thread().evaluations;
            slots.n_slots = 0;
            slots.n_table[0] = 0;
            slots.n_table[1] = 0;
            slots.current = 0;
            slots.n_kept = 0;
            slots.n_copies = 0;
            slots.n_deferred_parents = 0;
            slots.n_active = 0;
            slots.n_cycles = 0;
            slots.n_carried = 0;
            slots.n_log = 0;
            c09_forget_the_varis_written(slots);
            c09_forget_the_address_table(slots);
            slots.lowest_node = ~static_cast<std::uintptr_t>(0);
            slots.highest_node = 0;
            slots.v4_ran = false;
            slots.v4_n_needed = 0;
            c09_slot_nodes_live_of_this_chain() = 0;
      }
      return slots;

}
//// (cut FIX-7g: cold classifier for a pool buffer freed while a loop chunk is open and overlapping
////  [c09_element_lo, c09_element_hi]; called before c09_note_heap_free mutates h.entries / h.pre_entries)
inline bool c09_note_pool_free_during_open_chunk(const void* const base,
                                                 const std::size_t bytes,
                                                 const std::uint64_t epoch,
                                                 const std::uint64_t idx) noexcept {

      if (base == nullptr || bytes == 0
          || ::nico::made_once_per_chain::this_thread_has_a_chain() == false
          || pointer_to_the_state_of_this_chain() == nullptr) {
            return false;
      }
      const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(base);
      const std::uintptr_t hi = lo + static_cast<std::uintptr_t>(bytes);
      const c09_live_heap_ranges_store& h = c09_live_heap_ranges_of_the_chain();
      //// (Case 1: in-chunk h.entries buffer — c09_slot_in_live_heap_range prevented recording any element slots in it)
      if (epoch != 0ULL && (epoch >> 63) == 0ULL && epoch == h.chunk_epoch
          && h.n_live > 0 && idx < static_cast<std::uint64_t>(h.n_live)
          && h.entries[static_cast<Eigen::Index>(idx)].base == lo) {
            return false;
      }
      //// (Case 2: exact recorded-slot check using cached c09_slots_object directly so this helper stays strict noexcept)
      const ::nico::made_once_per_chain::state_of_a_chain& chain = ::nico::made_once_per_chain::state_of_this_chain();
      const slots_written_by_the_flushed_chunks* const cached
          = static_cast<const slots_written_by_the_flushed_chunks*>(chain.c09_slots_object);
      if (cached == nullptr) {
            c09_chunk_escaped_of_this_chain() = 2;
            return true;
      }
      const state_of_the_thread& st = state_of_this_thread();
      if (cached->evaluation != st.evaluations) {
            return false;
      }
      bool has_recorded_slot = false;
      const std::uintptr_t* const slot_ptr = cached->slot.data();
      const std::uintptr_t* const elem_ptr = cached->element.data();
      const std::uintptr_t* const ret_ptr = cached->retired.data();
      for (Eigen::Index i = 0; i < cached->n_slots; i++) {
            if (elem_ptr[i] != 0 && ret_ptr[i] == 0 && slot_ptr[i] >= lo && slot_ptr[i] < hi) {
                  has_recorded_slot = true;
                  break;
            }
      }
      if (has_recorded_slot == false) {
            return false;
      }
      //// (Case 3: genuine recorded slot in [lo, hi) — verify exact c09_note_heap_free parity before trusting XE1
      ////  h.freed_entries retirement; otherwise preserve conservative escaped_code = 2)
      stan::math::ChainableStack::AutodiffStackStorage* const tape = stan::math::ChainableStack::instance_;
      const bool heap_free_runs = evaluation_runs()
                                  || (tape != nullptr && st.open && st.tape == tape && st.inside > 0);
      if (heap_free_runs
          && (epoch >> 63) != 0ULL
          && epoch == ((1ULL << 63) | static_cast<std::uint64_t>(h.evaluation + 1))
          && h.n_pre > 0 && idx < static_cast<std::uint64_t>(h.n_pre)
          && h.pre_entries[static_cast<Eigen::Index>(idx)].base == lo
          && h.pre_entries[static_cast<Eigen::Index>(idx)].end >= hi) {
            return true;
      }
      c09_chunk_escaped_of_this_chain() = 2;
      return true;

}
//// (cut NB2 a: an add of a seeded pass into a fixed adjoint element, kept as the seed's partial onto it: the element's
////  address | 4 (a double is 8-aligned, so 4 mod 8 is no vari, no NL1 b entry and no NB1 block entry) then the bits of
////  the partial, into the slots' store of the workspace, whose growth after the seal stops by name)
inline void c09_capture_a_seeded_add(double* const address,
                                     const double partial) {

      static_assert(sizeof(std::uintptr_t) == sizeof(double), "the bits of a partial fit in one entry");
      //// (cut NB2 a c: an element inside the open chunk's window (the adjoints of an arena column made in the chunk) is
      ////  given back by the flush before the slot's chain could add into it: not captured, the flag of NL1 b as before)
      stan::math::ChainableStack::AutodiffStackStorage* const tape_of_the_capture = stan::math::ChainableStack::instance_;
      if (tape_of_the_capture == nullptr
          || tape_of_the_capture->memalloc_.c09_in_window(off_tls_aux().c09_mem_cp, static_cast<const void*>(address))) {
            off_tls_aux().c09_seeded_pass_reached_an_array = true;
            return;
      }
      slots_written_by_the_flushed_chunks& slots = slots_written_by_the_flushed_chunks_of_the_chain();
      Eigen::Index n = slots.n_captured;
      place_at_the_end(slots.captured, n) = reinterpret_cast<std::uintptr_t>(address) | static_cast<std::uintptr_t>(4);
      std::uintptr_t bits_of_the_partial = 0;
      std::memcpy(&bits_of_the_partial, &partial, sizeof(double));
      place_at_the_end(slots.captured, n) = bits_of_the_partial;
      slots.n_captured = n;

}
//// (cut NB2 b: a seeded pass reaching an element read of a pre-chunk held operation captures the add onto a
////  separate evaluation-scoped adjoint buffer in blocks_engine_num via NB2 a's | 4 path, and records the parent once
////  per evaluation so c09_nodes_of_the_slots emits one deferred closing vari below the flush's slot nodes)
inline void c09_capture_a_seeded_element_read(const long parent_op,
                                              const long row,
                                              const double partial) {

      state_of_the_thread& st = state_of_this_thread();
      off_tls_aux_tables& aux = off_tls_aux();
      const long live_pool_floor
          = aux.c09_held ? std::min(aux.c09_pool_at_open, aux.c09_held_pool_lo) : aux.c09_pool_at_open;
      if (parent_op < 0 || parent_op >= live_pool_floor || parent_op >= st.taken) {
            aux.c09_seeded_pass_reached_an_array = true;
            return;
      }
      operation& h = st.pool[parent_op];
      if (h.R <= 0 || row < 0 || row >= h.R || is_open_recurrence(h)) {
            aux.c09_seeded_pass_reached_an_array = true;
            return;
      }
      if (h.c09_deferred_element_adjoints_eval != st.evaluations) {
            double* const buf = numbers_kept_for_a_read(h.R);
            stan::math::ChainableStack::AutodiffStackStorage* const tape_now = stan::math::ChainableStack::instance_;
            if (tape_now == nullptr
                || tape_now->memalloc_.c09_in_window(aux.c09_mem_cp, static_cast<const void*>(buf))) {
                  aux.c09_seeded_pass_reached_an_array = true;
                  return;
            }
            std::fill(buf, buf + h.R, 0.0);
            h.c09_deferred_element_adjoints = buf;
            h.c09_deferred_element_adjoints_eval = st.evaluations;
            slots_written_by_the_flushed_chunks& slots = slots_written_by_the_flushed_chunks_of_the_chain();
            place_at_the_end(slots.deferred_parents, slots.n_deferred_parents)
                = static_cast<std::uintptr_t>(parent_op);
      }
      c09_capture_a_seeded_add(h.c09_deferred_element_adjoints + row, partial);

}
//// (a var at a place other than the slot now holds a slot's node: a place in the model's frames (below the frame of the
////  evaluation) is noted, once, and read again at the next flush; any other place (the heap, the arena) makes the node
////  shared at once, so it keeps its value and its table, and the slot moves to a fresh node)
inline void c09_note_a_holder_of_a_slot_node(slots_written_by_the_flushed_chunks& slots,
                                             const std::uintptr_t place,
                                             const std::uintptr_t bits) {

      //// (cut IA1: a note since the last add, as every holder or copy of a slot node is)
      off_tls_aux().c09_events_since_add++;
      //// (a pointer outside the addresses of the slots' nodes is no node of a slot: nothing to note)
      if (bits < slots.lowest_node || bits > slots.highest_node) {
            return;
      }
      const std::uintptr_t evaluation_frame
          = reinterpret_cast<std::uintptr_t>(state_of_this_thread().evaluation_frame);
      const bool in_the_frames_of_the_model
          = place < evaluation_frame && (evaluation_frame - place) < (1ULL << 20);
      for (Eigen::Index i = 0; i < slots.n_slots; i++) {
            if (slots.node[i] != bits || slots.slot[i] == place) continue;
            if (!in_the_frames_of_the_model) {
                  slots.shared[i] = 1;
                  continue;
            }
            bool noted = false;
            for (Eigen::Index c = 0; c < slots.n_copies && !noted; c++) {
                  noted = slots.copy_where[c] == place && slots.copy_of[c] == static_cast<std::uintptr_t>(i);
            }
            if (noted) continue;
            Eigen::Index n = slots.n_copies;
            place_at_the_end(slots.copy_where, n) = place;
            n = slots.n_copies;
            place_at_the_end(slots.copy_of, n) = static_cast<std::uintptr_t>(i);
            slots.n_copies = n;
      }

}
//// (a var copied or assigned while a slot of a flushed loop has its node: if the var now holds that node and is not the
////  slot itself, its place is noted (above))
__attribute__((cold)) inline void c09_note_a_copy_of_a_slot_node(const void* const where,
                                                                 const void* const p) {

      slots_written_by_the_flushed_chunks& slots = slots_written_by_the_flushed_chunks_of_the_chain();
      c09_note_a_holder_of_a_slot_node(slots,
                                       reinterpret_cast<std::uintptr_t>(where),
                                       reinterpret_cast<std::uintptr_t>(p));

}
//// (at a flush, before any table is moved: a node still held at a place where it was copied is shared)
inline void c09_settle_the_copies_of_the_slot_nodes(slots_written_by_the_flushed_chunks& slots) {

      for (Eigen::Index c = 0; c < slots.n_copies; c++) {
            const Eigen::Index i = static_cast<Eigen::Index>(slots.copy_of[c]);
            if (*reinterpret_cast<const std::uintptr_t*>(slots.copy_where[c]) == slots.node[i]) {
                  slots.shared[i] = 1;
            }
      }
      slots.n_copies = 0;

}
//// (a node made at a flush for a slot: the slot's value, and its partials onto the nodes outside the chunk, read from
////  the slot's table in the workspace)
//// (cut NL1 b: the entry a slot's table carries when a seed of the slot reached a value of the nuisance block or an
////  array of adjoints, whose partial has no place in the table: 2 is never the address of a vari and never a tag of
////  the v3 route (odd); a later adjoint of the slot's node reaching it stops by name, a dead local's node never does)
constexpr std::uintptr_t c09_entry_of_a_partial_with_no_node = 2;
//// (cut NB2 a: a slot's share onto a fixed adjoint element its seed captured (entry address | 4): added into it; when
////  the element lies in the nuisance block's gradient [gradient, gradient + size) it is zeroed first where first
////  written, as every writer of that gradient is; an arena column's adjoints are added into as they are)
inline void c09_add_into_a_captured_element(double* const element,
                                            const double share) {

      stan::math::internal::nicostan_nuisance_block_t* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
      if (block != nullptr && block->gradient != nullptr && element >= block->gradient
          && element < block->gradient + block->size) {
            zero_the_nuisance_gradient_first_written(element, 1);
      }
      *element += share;

}
class c09_node_of_a_slot_vari final : public stan::math::vari {

 public:
      //// (the stores of its table and its first entry in them, read when it is used: a store of the workspace may
      ////  move when it grows before the seal, the store itself (a member of a struct made once) never does)
      const ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1>* node_store_;
      const ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1, 1>* partial_store_;
      Eigen::Index first_;
      Eigen::Index count_;

      c09_node_of_a_slot_vari(const double val,
                              const ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1>* const node_store,
                              const ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1, 1>* const partial_store,
                              const Eigen::Index first,
                              const Eigen::Index count)
          : stan::math::vari(val),
            node_store_(node_store),
            partial_store_(partial_store),
            first_(first),
            count_(count) {}
      void chain() final {

            if (adj_ == 0.0) {
                  return;
            }
            const std::uintptr_t* const nodes = node_store_->data() + first_;
            const double* const partials = partial_store_->data() + first_;
            for (Eigen::Index k = 0; k < count_; k++) {
                  //// (cut NL1 b: a partial with no node in the table: the slot was read after its chunk, so it stops)
                  if (__builtin_expect(nodes[k] == c09_entry_of_a_partial_with_no_node, 0)) {
                        never_run_unchunked("a slot read after its loop chunk depends on a value of the nuisance block or an"
                                            " array of adjoints (its partial has no node in the slot's table)",
                                            static_cast<long>(k));
                        continue;
                  }
                  //// (cut NB2 a: an entry of a fixed adjoint element its seed captured: the share added into it)
                  if (__builtin_expect((nodes[k] & 7U) == 4U, 0)) {
                        c09_add_into_a_captured_element(reinterpret_cast<double*>(nodes[k] & ~static_cast<std::uintptr_t>(7)),
                                                        adj_ * partials[k]);
                        continue;
                  }
                  //// (cut NB1: an entry of a value of the nuisance block, ((pos + 1) << 3) | 2, 2 mod 8: its share added into
                  ////  the block's gradient at pos, zeroed first where first written, as every writer of it is)
                  if (__builtin_expect((nodes[k] & 7U) == 2U, 0)) {
                        stan::math::internal::nicostan_nuisance_block_t* const block
                            = stan::math::internal::nicostan_nuisance_block_of_this_chain();
                        if (block == nullptr || block->gradient == nullptr) {
                              never_run_unchunked("a slot's partial onto a value of the nuisance block, reversed with no block",
                                                  static_cast<long>(k));
                              continue;
                        }
                        const std::size_t position = static_cast<std::size_t>(nodes[k] >> 3) - 1;
                        zero_the_nuisance_gradient_first_written(block->gradient + position, 1);
                        block->gradient[position] += adj_ * partials[k];
                        continue;
                  }
                  reinterpret_cast<stan::math::vari_value<double>*>(nodes[k])->adj_ += adj_ * partials[k];
            }

      }

};
//// (cut NB2 b: outer-tape vari emitted once per evaluation per pre-chunk parent reached by a loop chunk's carried
////  slot, placed below the flush's slot nodes so reverse runs it after every slot has added into
////  c09_deferred_element_adjoints)
class c09_deferred_element_reads_vari final : public stan::math::vari {

      const long parent_op_;
      const long evaluation_;

 public:
      c09_deferred_element_reads_vari(const long parent_op,
                                      const long evaluation) noexcept
          : stan::math::vari(0.0),
            parent_op_(parent_op),
            evaluation_(evaluation) {}
      void chain() final {

            state_of_the_thread& st = state_of_this_thread();
            if (evaluation_ != st.evaluations || parent_op_ < 0 || parent_op_ >= st.taken) {
                  return;
            }
            if (__builtin_expect(off_tls_aux().c09_seeded_pass_of_the_evaluation == st.evaluations, 0)) {
                  return;
            }
            operation& h = st.pool[parent_op_];
            if (h.c09_deferred_element_adjoints == nullptr
                || h.c09_deferred_element_adjoints_eval != st.evaluations) {
                  return;
            }
            before_the_first_reverse();
            vec_collapse_check_handed_owners_after_seal(stan::math::ChainableStack::instance_);
            st.reverse_ran = true;
            reverse_gathered_scan(parent_op_, h.c09_deferred_element_adjoints);
            std::fill(h.c09_deferred_element_adjoints,
                      h.c09_deferred_element_adjoints + h.R,
                      0.0);

      }

};
static_assert(sizeof(c09_deferred_element_reads_vari) <= sizeof(c09_node_of_a_slot_vari),
              "c09_deferred_element_reads_vari fits in the slot-node SR1c byte bound");
//// (cut NSP2: the build's stack protector is off for this one note, run at each assignment while a chunk is open:
////  it has no local array to overrun, its canary came only from Eigen::Index locals passed by reference to
////  place_at_the_end; as NSP did for the scalar add and its hook)
//// (cut TH2: the note gives back the pointer the slot is to hold: the pointer written, or,
////  for a handle of the open chunk's window written to a slot that outlives the statement, the vari it resolves to)
__attribute__((noinline, no_stack_protector)) inline const void* c09_note_var_assign(const void* slot_addr,
                                                                                     const void* old_ptr,
                                                                                     const void* new_ptr,
                                                                                     const bool a_read_resolving_its_handle) {

      //// (cut NR2: tape, chain state, thread state, and aux tables each loaded once from ChainableStack::instance_)
      stan::math::ChainableStack::AutodiffStackStorage* const tape = stan::math::ChainableStack::instance_;
      if (tape == nullptr || new_ptr == nullptr) {
            return new_ptr;
      }
      ::nico::made_once_per_chain::state_of_a_chain& chain_of_the_write = tape->nico_state_of_the_chain_;
      if (chain_of_the_write.c09_chunk_active == 0 || chain_of_the_write.c09_chunk_escaped != 0) {
            return new_ptr;
      }
      state_of_the_thread& thread_of_the_write
          = chain_of_the_write.state_of_the_engine != nullptr
                ? *chain_of_the_write.state_of_the_engine
                : state_of_this_thread();
      if (__builtin_expect(thread_of_the_write.inside > 0
                           && tape->nested_var_stack_sizes_.size() > thread_of_the_write.depth, 0)) {
            return new_ptr;
      }
      off_tls_aux_tables& aux = static_cast<heap_state_of_the_thread&>(thread_of_the_write).aux;
      //// (cut IA1: a note since the last add)
      aux.c09_events_since_add++;
      //// (cut RC1: counted with the report on)
      if (__builtin_expect(reports(), 0)) ++aux.reported_notes_of_assigns;
      std::uintptr_t new_bits = reinterpret_cast<std::uintptr_t>(new_ptr);
      const std::uintptr_t self_addr = reinterpret_cast<std::uintptr_t>(slot_addr);
      const std::uintptr_t stack_anchor = chain_of_the_write.c09_stack_anchor;
      //// (cut FIX-7c-b: align callee boundary with XR1 exempt_below when an _lp callee owns the cold add)
      const std::uintptr_t place_of_the_cold_add = aux.c09_place_of_the_last_cold_add;
      const std::uintptr_t active_anchor
          = (place_of_the_cold_add != 0 && place_of_the_cold_add < stack_anchor
             && (stack_anchor - place_of_the_cold_add) < (1ULL << 20))
                ? place_of_the_cold_add
                : stack_anchor;
      const bool is_callee_stack_local
          = (self_addr <= active_anchor
             && (active_anchor - self_addr) < (1ULL << 20));
      //// (cut SV3 b: a slot kept by SV3 written again: its count as a holder ends, as a_vector_lets_go_of_the_operation
      ////  ends a vector's, but without firing the deferred flush in the middle of this note; the cycle end's own test
      ////  (accumulator.hpp :775, :845) flushes once the count is 0)
      if (__builtin_expect(chain_of_the_write.c09_n_kept_row_slots > 0, 0)) {
            for (int q = 0; q < chain_of_the_write.c09_n_kept_row_slots; q++) {
                  if (chain_of_the_write.c09_kept_row_slots[q] != self_addr) continue;
                  const long k_kept = chain_of_the_write.c09_kept_row_ops[q];
                  if (k_kept >= 0 && k_kept < thread_of_the_write.taken && thread_of_the_write.pool[k_kept].holders > 0) {
                        --thread_of_the_write.pool[k_kept].holders;
                  }
                  if (k_kept >= aux.c09_pool_at_open && aux.c09_window_op_holders > 0) {
                        --aux.c09_window_op_holders;
                  }
                  const int last = --chain_of_the_write.c09_n_kept_row_slots;
                  chain_of_the_write.c09_kept_row_slots[q] = chain_of_the_write.c09_kept_row_slots[last];
                  chain_of_the_write.c09_kept_row_ops[q] = chain_of_the_write.c09_kept_row_ops[last];
                  break;
            }
      }
      if ((new_bits & 1U) != 0) {
            //// (cut TH2: a handle of the open chunk's window (a row of an operation taken at or
            ////  past the pool's place at the open, or a node) written to a slot that outlives the statement: the flush
            ////  gives its operation back, and the pool, taken past it again, would give the handle another operation's
            ////  row. It is resolved here, whilst its operation is live, and its vari goes on through the note as any
            ////  write does. A handle of an operation before the window, or one written to a callee's local, is kept)
            const bool of_the_window = (new_bits & bit_of_a_node) != 0
                                       || operation_of_a_handle(new_bits) >= aux.c09_pool_at_open;
            //// (cut SV3: a row of an operation whose recurrence is still being written, in a frame slot of the model,
            ////  is kept as with no chunk open. Cut SV3 b: the slot is then a holder of the operation, counted as a vector
            ////  is (a_vector_holds_the_operation, F1 d) until it is next written (above), so no flush gives the
            ////  operation back under it, whichever of the slot and the vector lives longer; with the 32 places full, it
            ////  is resolved as before)
            //// (cut SV4: and a node of the ring written while the scalar loop is armed, whose vector holds an operation:
            ////  the slot is then a holder of that operation, the one those nodes are folded into; a vector that holds
            ////  none yet, at the loop's first steps, has its nodes resolved as before)
            bool of_an_open_recurrence = false;
            if (of_the_window && (chain_of_the_write.c09_chunk_active & 1) != 0
                && is_callee_stack_local == false
                && self_addr > active_anchor
                && self_addr < reinterpret_cast<std::uintptr_t>(thread_of_the_write.evaluation_frame)
                && chain_of_the_write.c09_n_kept_row_slots < 32) {
                  long k = -1;
                  if ((new_bits & bit_of_a_node) == 0) {
                        const long k_of_the_row = operation_of_a_handle(new_bits);
                        if (k_of_the_row >= 0 && k_of_the_row < thread_of_the_write.taken
                            && is_open_recurrence(thread_of_the_write.pool[k_of_the_row])) {
                              k = k_of_the_row;
                        }
                  } else if (chain_of_the_write.scalar_vec_loop_armed != 0 && aux.scalar_vec_loop_target != nullptr) {
                        //// (cut SV4 b: a column holds ((F + 1) << 3) | 1, a row ((F + 1) << 3) | 4, and a bare 1 or 4 holds
                        ////  nothing yet; the armed target is never a read of the nuisance block (plain_write arms only a
                        ////  plain vector), and a pointer gives a number past taken, refused below)
                        const std::uintptr_t vector_bits = *reinterpret_cast<const std::uintptr_t*>(aux.scalar_vec_loop_target);
                        if ((((vector_bits & 7) == 1) || ((vector_bits & 7) == 4)) && vector_bits != 1 && vector_bits != 4) {
                              const long k_of_the_vector = static_cast<long>(vector_bits >> 3) - 1;
                              if (k_of_the_vector >= 0 && k_of_the_vector < thread_of_the_write.taken) k = k_of_the_vector;
                        }
                  }
                  if (k >= 0) {
                        of_an_open_recurrence = true;
                        const int place = chain_of_the_write.c09_n_kept_row_slots++;
                        chain_of_the_write.c09_kept_row_slots[place] = self_addr;
                        chain_of_the_write.c09_kept_row_ops[place] = k;
                        a_vector_holds_the_operation(static_cast<std::uintptr_t>(k + 1));
                  }
            }
            if (!of_the_window || is_callee_stack_local || of_an_open_recurrence) {
                  return new_ptr;
            }
            new_ptr = static_cast<const void*>(var_of_a_handle(new_bits));
            new_bits = reinterpret_cast<std::uintptr_t>(new_ptr);
            if (new_ptr == nullptr || (new_bits & 1U) != 0) {
                  return new_ptr;
            }
      }
      if (!(tape->memalloc_.c09_arena_in_window(aux.c09_mem_cp, new_ptr)
            || lies_in_the_numbers_since_with_aux(aux, aux.c09_mem_cp.numbers_evaluation, aux.c09_mem_cp.numbers_current,
                                                  aux.c09_mem_cp.numbers_used, aux.c09_mem_cp.numbers_big_current,
                                                  new_ptr))) {
            //// (a slot's node assigned to another var: its place noted, as for a copy)
            c09_note_a_holder_of_a_slot_node(slots_written_by_the_flushed_chunks_of_the_chain(),
                                             self_addr,
                                             new_bits);
            return new_ptr;
      }
      (void)old_ptr;
      if (is_callee_stack_local) {
            return new_ptr;
      }
      //// (a slot of the model's own frames, above the anchor and below the frame of the evaluation: recorded, so the
      ////  flush gives it its node; any other slot (the heap, a frame above the evaluation) still escapes)
      const std::uintptr_t evaluation_frame
          = reinterpret_cast<std::uintptr_t>(thread_of_the_write.evaluation_frame);
      const bool a_frame_slot = self_addr > active_anchor && self_addr < evaluation_frame;
      //// (an element of a buffer of vars of the evaluation's pool made before the chunk (not in the chunk's window,
      ////  not a buffer the chunk made): a slot of its own, so its value outlives the chunk through its node)
      //// (cut XE1: or an element of a buffer of vars made before the chunk in this
      ////  evaluation (a std::vector of vars of the model, taken by buffer_of_vars, not the pool), found in the store's
      ////  list)
      bool an_element_slot = false;
      bool an_element_slot_in_pool = false;
      if (a_frame_slot == false
          && (tape->memalloc_.c09_arena_in_window(aux.c09_mem_cp, slot_addr)
              || lies_in_the_numbers_since_with_aux(aux, aux.c09_mem_cp.numbers_evaluation,
                                                    aux.c09_mem_cp.numbers_current, aux.c09_mem_cp.numbers_used,
                                                    aux.c09_mem_cp.numbers_big_current, slot_addr))
                 == false
          && c09_slot_in_live_heap_range(self_addr) == false) {
            if (vars_are_in_the_pool_of_the_evaluation(slot_addr)) {
                  an_element_slot = true;
                  an_element_slot_in_pool = true;
            } else {
                  const c09_live_heap_ranges_store& h = c09_live_heap_ranges_of_the_chain();
                  for (Eigen::Index q = h.n_pre; q-- > 0;) {
                        if (self_addr >= h.pre_entries[q].base && self_addr < h.pre_entries[q].end) {
                              an_element_slot = true;
                              break;
                        }
                  }
                  if (an_element_slot == false && thread_of_the_write.inside == 0) {
                        const auto in_active_blocks = [](const blocks_of_the_thread& st_blk,
                                                         const std::uintptr_t target) noexcept -> bool {
                              if (target >= st_blk.min_addr && target < st_blk.max_addr) {
                                    if (st_blk.current >= 0 && st_blk.current < st_blk.n) {
                                          const std::uintptr_t lo
                                              = reinterpret_cast<std::uintptr_t>(st_blk.block[st_blk.current]);
                                          const std::uintptr_t hi
                                              = reinterpret_cast<std::uintptr_t>(st_blk.block[st_blk.current] + st_blk.used);
                                          if (target >= lo && target < hi) {
                                                return true;
                                          }
                                    }
                                    for (int blk = std::min(st_blk.current, st_blk.n); blk-- > 0;) {
                                          const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(st_blk.block[blk]);
                                          const std::uintptr_t hi
                                              = reinterpret_cast<std::uintptr_t>(st_blk.block[blk] + st_blk.capacity[blk]);
                                          if (target >= lo && target < hi) {
                                                return true;
                                          }
                                    }
                              }
                              if (st_blk.big_requests != nullptr) {
                                    const blocks_of_the_thread& big = *st_blk.big_requests;
                                    if (target >= big.min_addr && target < big.max_addr) {
                                          for (int blk = std::min(big.current, big.n); blk-- > 0;) {
                                                const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(big.block[blk]);
                                                const std::uintptr_t hi
                                                    = reinterpret_cast<std::uintptr_t>(big.block[blk] + big.capacity[blk]);
                                                if (target >= lo && target < hi) {
                                                      return true;
                                                }
                                          }
                                    }
                              }
                              return false;
                        };
                        if ((aux.blocks_engine_num != nullptr
                             && aux.eval_of_engine_blocks == thread_of_the_write.evaluations
                             && in_active_blocks(*aux.blocks_engine_num, self_addr))
                            || (aux.blocks_eval_num != nullptr
                                && aux.eval_of_num_blocks == thread_of_the_write.evaluations
                                && in_active_blocks(*aux.blocks_eval_num, self_addr))) {
                              an_element_slot = true;
                        }
                  }
            }
      }
      //// (a slot written inside a nested scope opened in the chunk: its vari goes when the scope is recovered, and the
      ////  stack shrinks under the log, so the chunk is given up rather than the write logged)
      if ((a_frame_slot || an_element_slot)
          && tape->nested_var_stack_sizes_.size() != thread_of_the_write.depth) {
            chain_of_the_write.c09_chunk_escaped = 3;
            return new_ptr;
      }
      if (a_frame_slot || an_element_slot) {
            //// (cut G2S-3: the budget test at every write of a frame or element slot, once here for both branches below
            ////  (a slot already recorded, a slot new to the table), so a fill (an inner loop writing different elements
            ////  once each) ends its cycle too: the arena bytes since the row's start against the calculator's bytes of
            ////  one chunk; past them the cycle ends at this write once it is logged (G2S-1's route), or, where it cannot,
            ////  the iteration would run unchunked, so it stops by name (B03 / G04))
            bool the_cycle_ends_at_this_write = false;
            {
                  const std::size_t budget_now = aux.c09_open_chunk_budget;
                  if (budget_now != static_cast<std::size_t>(-1)) {
                        const std::size_t grown_in_the_row
                            = tape->memalloc_.c09_arena_bytes_since(aux.c09_row_cp)
                              + bytes_of_the_numbers_since_with_aux(aux, aux.c09_row_cp.numbers_evaluation,
                                                                    aux.c09_row_cp.numbers_current,
                                                                    aux.c09_row_cp.numbers_used,
                                                                    aux.c09_row_cp.numbers_big_current);
                        if (__builtin_expect(grown_in_the_row > budget_now, 0) && the_workspace_is_sealed()
                            && chunking_is_on() && evaluation_runs()) {
                              if (c09_a_slot_write_can_end_the_cycle()) {
                                    the_cycle_ends_at_this_write = true;
                              } else {
                                    never_run_unchunked("one iteration of a loop writing a local or an element, past the bytes of one chunk",
                                                        static_cast<long>(grown_in_the_row / 8));
                              }
                        }
                  }
            }
            if (an_element_slot_in_pool) {
                  off_tls_aux_tables& range = aux;
                  range.c09_element_lo = std::min(range.c09_element_lo, self_addr);
                  range.c09_element_hi = std::max(range.c09_element_hi, self_addr);
            } else if (an_element_slot) {
                  aux.c09_has_non_pool_element_slot = true;
            }
            slots_written_by_the_flushed_chunks* const cached_slots
                = static_cast<slots_written_by_the_flushed_chunks*>(chain_of_the_write.c09_slots_object);
            slots_written_by_the_flushed_chunks& slots
                = (cached_slots != nullptr && cached_slots->evaluation == thread_of_the_write.evaluations)
                      ? *cached_slots
                      : slots_written_by_the_flushed_chunks_of_the_chain();
            //// (the slot of this address, checked first against the 1-entry MRU cache then in the address table)
            Eigen::Index found_slot_idx = -1;
            if (slots.last_slot_idx >= 0 && slots.last_slot_idx < slots.n_slots && slots.last_slot_addr == self_addr) {
                  found_slot_idx = slots.last_slot_idx;
            } else if (slots.n_slots > 0 && slots.table_places > 0) {
                  const std::uintptr_t* const addr_tbl = slots.address_table.data();
                  const std::uint64_t mask = static_cast<std::uint64_t>(slots.table_places) - 1U;
                  const std::uintptr_t addr_gen_u = static_cast<std::uintptr_t>(slots.address_gen);
                  for (std::uint64_t place = (static_cast<std::uint64_t>(self_addr >> 3) * 0x9E3779B97F4A7C15ULL) >> slots.table_shift;
                       (addr_tbl[2 * place + 1] >> 32) == addr_gen_u;
                       place = (place + 1U) & mask) {
                        if (addr_tbl[2 * place] == self_addr) {
                              found_slot_idx = static_cast<Eigen::Index>(addr_tbl[2 * place + 1] & 0xFFFFFFFFULL) - 1;
                              slots.last_slot_addr = self_addr;
                              slots.last_slot_idx = found_slot_idx;
                              break;
                        }
                  }
            }
            if (found_slot_idx >= 0) {
                  const Eigen::Index i = found_slot_idx;
                  //// (the slot's first write of the open cycle: what it held as the cycle began is the
                  ////  write's old pointer; cut G2S-3: the budget test of every write, a second one in the
                  ////  cycle too (G2S, G2S-1, G2S-2), is the one above the branches)
                  std::uintptr_t* const write_cycle_ptr = slots.write_cycle.data();
                  if (write_cycle_ptr[i] != static_cast<std::uintptr_t>(slots.n_cycles)) {
                        slots.held_at_the_cycle_start.data()[i] = reinterpret_cast<std::uintptr_t>(old_ptr);
                        write_cycle_ptr[i] = static_cast<std::uintptr_t>(slots.n_cycles);
                  }
                  const std::size_t vs_now = tape->var_stack_.size();
                  slots.held.data()[i] = new_bits;
                  slots.stack_at_the_write.data()[i] = static_cast<std::uintptr_t>(vs_now);
                  std::uintptr_t* const in_active_ptr = slots.in_active.data();
                  if (in_active_ptr[i] == 0) {
                        in_active_ptr[i] = 1;
                        place_at_the_end(slots.active, slots.n_active) = static_cast<std::uintptr_t>(i);
                  }
                  //// (the write in the write log: its slot, the vari written, its cycle)
                  if (slots.n_log == 0) {
                        //// (cut D2: materialize the open cycle's lazy metadata before the chunk's first slot write)
                        if (slots.n_cycles > 0) {
                              const Eigen::Index open = slots.n_cycles - 1;
                              const std::uintptr_t none = ~static_cast<std::uintptr_t>(0);
                              slots.cycle_vs.data()[open]
                                  = static_cast<std::uintptr_t>(aux.c09_prev_cycle_vs);
                              slots.cycle_vn.data()[open]
                                  = static_cast<std::uintptr_t>(aux.c09_prev_cycle_vn);
                              slots.cycle_reads_lo.data()[open]
                                  = aux.c09_cycle_reads_set
                                        ? static_cast<std::uintptr_t>(aux.c09_cycle_reads)
                                        : none;
                              if (slots.n_carried == 0) slots.cycle_carried_lo.data()[open] = none;
                              slots.cycle_leaves.data()[open] = slots.open_cycle_leaves;
                        }
                        c09_put_back_the_outer_read_skipped_in_this_cycle(slots);
                  }
                  const Eigen::Index w_pos = slots.n_log;
                  if (__builtin_expect(w_pos >= slots.log_slot.size()
                                           || w_pos >= slots.log_held.size()
                                           || w_pos >= slots.log_cycle.size()
                                           || w_pos >= slots.log_stack.size()
                                           || w_pos >= slots.log_constant.size(),
                                       0)) {
                        [](slots_written_by_the_flushed_chunks& st, const Eigen::Index need)
                            __attribute__((noinline, cold)) {
                              const std::size_t bytes = c09_chunk_budget_bytes();
                              const Eigen::Index entries_of_a_chunk
                                  = bytes == static_cast<std::size_t>(-1) ? 0
                                                                          : static_cast<Eigen::Index>(bytes / sizeof(stan::math::vari));
                              auto grow_one = [need, entries_of_a_chunk](::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1>& buf) {
                                    if (need > buf.size()) {
                                          buf.grow_keeping(std::max<Eigen::Index>(std::max<Eigen::Index>(2 * buf.size(), need), entries_of_a_chunk));
                                    }
                              };
                              grow_one(st.log_slot);
                              grow_one(st.log_held);
                              grow_one(st.log_cycle);
                              grow_one(st.log_stack);
                              grow_one(st.log_constant);
                        }(slots, w_pos + 1);
                  }
                  slots.log_slot.data()[w_pos] = static_cast<std::uintptr_t>(i);
                  slots.log_held.data()[w_pos] = new_bits;
                  slots.log_cycle.data()[w_pos]
                      = static_cast<std::uintptr_t>(slots.n_cycles > 0 ? slots.n_cycles - 1 : 0);
                  slots.log_stack.data()[w_pos] = static_cast<std::uintptr_t>(vs_now);
                  //// (a constant made in the open cycle: the newest no-chain vari, at or past the cycle's
                  ////  first no-chain place; a copy of an earlier one is not)
                  slots.log_constant.data()[w_pos]
                      = (!tape->var_nochain_stack_.empty()
                         && reinterpret_cast<std::uintptr_t>(tape->var_nochain_stack_.back()) == new_bits
                         && tape->var_nochain_stack_.size() - 1
                                >= (slots.n_cycles > 0
                                        ? static_cast<std::size_t>(slots.cycle_vn.data()[slots.n_cycles - 1])
                                        : aux.c09_mark_vn))
                            ? 1U
                            : 0U;
                  slots.n_log = w_pos + 1;
                  c09_note_the_vari_written(slots, new_bits, w_pos);
                  //// (cut G2S-1: the write logged, the cycle ends here: the flush, then the slot's node)
                  if (the_cycle_ends_at_this_write) {
                        return c09_end_the_cycle_at_a_slot_write(self_addr, new_ptr, stack_anchor);
                  }
                  return new_ptr;
            }
            Eigen::Index n = slots.n_slots;
            place_at_the_end(slots.slot, n) = self_addr;
            n = slots.n_slots;
            place_at_the_end(slots.held, n) = new_bits;
            n = slots.n_slots;
            place_at_the_end(slots.stack_at_the_write, n) = static_cast<std::uintptr_t>(tape->var_stack_.size());
            n = slots.n_slots;
            place_at_the_end(slots.held_at_the_cycle_start, n) = reinterpret_cast<std::uintptr_t>(old_ptr);
            n = slots.n_slots;
            place_at_the_end(slots.write_cycle, n) = static_cast<std::uintptr_t>(slots.n_cycles);
            n = slots.n_slots;
            place_at_the_end(slots.kept_old, n) = 0;
            n = slots.n_slots;
            place_at_the_end(slots.node, n) = 0;
            n = slots.n_slots;
            place_at_the_end(slots.shared, n) = 0;
            n = slots.n_slots;
            place_at_the_end(slots.made, n) = 0;
            n = slots.n_slots;
            place_at_the_end(slots.first, n) = 0;
            n = slots.n_slots;
            place_at_the_end(slots.count, n) = 0;
            n = slots.n_slots;
            place_at_the_end(slots.value, n) = 0.0;
            n = slots.n_slots;
            place_at_the_end(slots.expand_by, n) = 0.0;
            n = slots.n_slots;
            place_at_the_end(slots.old_first, n) = 0;
            n = slots.n_slots;
            place_at_the_end(slots.old_count, n) = 0;
            n = slots.n_slots;
            place_at_the_end(slots.element, n) = an_element_slot ? 1 : 0;
            n = slots.n_slots;
            place_at_the_end(slots.retired, n) = 0;
            n = slots.n_slots;
            place_at_the_end(slots.in_active, n) = 1;
            slots.n_slots = n;
            slots.last_slot_addr = self_addr;
            slots.last_slot_idx = n - 1;
            place_at_the_end(slots.active, slots.n_active) = static_cast<std::uintptr_t>(n - 1);
            if (the_workspace_is_sealed() == false) {
                  c09_pre_grow_slot_vectors_before_seal(slots);
            }
            {
                  //// (the write in the write log: its slot, the vari written, its cycle)
                  if (slots.n_log == 0) {
                        //// (cut D2: materialize the open cycle's lazy metadata before the chunk's first slot write)
                        if (slots.n_cycles > 0) {
                              const Eigen::Index open = slots.n_cycles - 1;
                              const std::uintptr_t none = ~static_cast<std::uintptr_t>(0);
                              slots.cycle_vs.data()[open]
                                  = static_cast<std::uintptr_t>(aux.c09_prev_cycle_vs);
                              slots.cycle_vn.data()[open]
                                  = static_cast<std::uintptr_t>(aux.c09_prev_cycle_vn);
                              slots.cycle_reads_lo.data()[open]
                                  = aux.c09_cycle_reads_set
                                        ? static_cast<std::uintptr_t>(aux.c09_cycle_reads)
                                        : none;
                              if (slots.n_carried == 0) slots.cycle_carried_lo.data()[open] = none;
                              slots.cycle_leaves.data()[open] = slots.open_cycle_leaves;
                        }
                        c09_put_back_the_outer_read_skipped_in_this_cycle(slots);
                  }
                  Eigen::Index n_entry = slots.n_log;
                  place_at_the_end(slots.log_slot, n_entry) = static_cast<std::uintptr_t>(n - 1);
                  n_entry = slots.n_log;
                  place_at_the_end(slots.log_held, n_entry) = new_bits;
                  n_entry = slots.n_log;
                  place_at_the_end(slots.log_cycle, n_entry)
                      = static_cast<std::uintptr_t>(slots.n_cycles > 0 ? slots.n_cycles - 1 : 0);
                  n_entry = slots.n_log;
                  place_at_the_end(slots.log_stack, n_entry) = static_cast<std::uintptr_t>(tape->var_stack_.size());
                  n_entry = slots.n_log;
                  place_at_the_end(slots.log_constant, n_entry)
                      = (!tape->var_nochain_stack_.empty()
                         && reinterpret_cast<std::uintptr_t>(tape->var_nochain_stack_.back()) == new_bits
                         && tape->var_nochain_stack_.size() - 1
                                >= (slots.n_cycles > 0 ? static_cast<std::size_t>(slots.cycle_vn[slots.n_cycles - 1])
                                                       : aux.c09_mark_vn))
                            ? 1U
                            : 0U;
                  slots.n_log = n_entry;
            }
            c09_note_the_vari_written(slots, new_bits, slots.n_log - 1);
            //// (the new slot into the address table; past half its places, the table is made the smallest power of two of
            ////  at least four times the slots, so at least twice them, its store grown with grow_keeping, and every slot
            ////  put in again)
            const bool regrown = 2 * slots.n_slots > slots.table_places;
            if (regrown) {
                  Eigen::Index places = 2;
                  int shift = 63;
                  while (places < 4 * slots.n_slots) {
                        places *= 2;
                        shift--;
                  }
                  slots.address_table.grow_keeping(2 * places);
                  std::uintptr_t* const at_zero = slots.address_table.data();
                  for (Eigen::Index k = 0; k < 2 * places; k++) {
                        at_zero[k] = 0;
                  }
                  slots.table_places = places;
                  slots.table_shift = shift;
                  slots.address_gen = 1;
            }
            std::uintptr_t* const at = slots.address_table.data();
            const std::uintptr_t* const sl_ptr = slots.slot.data();
            const std::uint64_t mask = static_cast<std::uint64_t>(slots.table_places) - 1U;
            const std::uintptr_t addr_gen_u = static_cast<std::uintptr_t>(slots.address_gen);
            const std::uintptr_t addr_gen_hi = addr_gen_u << 32;
            const Eigen::Index first_to_put = regrown ? 0 : slots.n_slots - 1;
            for (Eigen::Index i = first_to_put; i < slots.n_slots; i++) {
                  if (__builtin_expect(i < 0 || static_cast<std::uint64_t>(i + 1) > 0xFFFFFFFFULL, 0)) {
                        throw std::logic_error("auto-chunking: c09 slot index exceeds 32-bit generation table");
                  }
                  const std::uintptr_t sl_i = sl_ptr[i];
                  std::uint64_t place = (static_cast<std::uint64_t>(sl_i >> 3) * 0x9E3779B97F4A7C15ULL) >> slots.table_shift;
                  while ((at[2 * place + 1] >> 32) == addr_gen_u && at[2 * place] != sl_i) {
                        place = (place + 1U) & mask;
                  }
                  at[2 * place] = sl_i;
                  at[2 * place + 1] = addr_gen_hi | static_cast<std::uintptr_t>(static_cast<std::uint32_t>(i + 1));
            }
            //// (cut G2S-3: the new slot fully recorded (every store, its log entry, its place in the table), the cycle
            ////  ends here when the test above found the row past the budget)
            if (the_cycle_ends_at_this_write) {
                  return c09_end_the_cycle_at_a_slot_write(self_addr, new_ptr, stack_anchor);
            }
            return new_ptr;
      }
      if (tape->memalloc_.c09_in_window(aux.c09_mem_cp, slot_addr)) {
            return new_ptr;
      }
      if (c09_slot_in_live_heap_range(self_addr)) {
            //// (cut XR1 c: a write into a live heap buffer of the chunk, which N1b keeps safe
            ////  until it is freed: its vari goes into the vari table, with no write-log entry (-1), so XR1 knows a copy of
            ////  it read after an add is of a live node; the table is emptied at every flush and open, as for any write)
            if (tape->nested_var_stack_sizes_.size() == thread_of_the_write.depth) {
                  c09_note_the_vari_written(slots_written_by_the_flushed_chunks_of_the_chain(), new_bits, -1);
            }
            return new_ptr;
      }
      if (thread_of_the_write.inside > 0 && aux.blocks_engine_num != nullptr) {
            const blocks_of_the_thread& est = *aux.blocks_engine_num;
            if (self_addr >= est.min_addr && self_addr < est.max_addr) {
                  if (est.current >= 0 && est.current < est.n) {
                        const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(est.block[est.current]);
                        const std::uintptr_t hi = reinterpret_cast<std::uintptr_t>(est.block[est.current] + est.used);
                        if (self_addr >= lo && self_addr < hi) {
                              return new_ptr;
                        }
                  }
                  for (int blk = std::min(est.current, est.n); blk-- > 0;) {
                        const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(est.block[blk]);
                        const std::uintptr_t hi = reinterpret_cast<std::uintptr_t>(est.block[blk] + est.capacity[blk]);
                        if (self_addr >= lo && self_addr < hi) {
                              return new_ptr;
                        }
                  }
            }
            if (est.big_requests != nullptr) {
                  const blocks_of_the_thread& big = *est.big_requests;
                  if (self_addr >= big.min_addr && self_addr < big.max_addr) {
                        for (int blk = std::min(big.current, big.n); blk-- > 0;) {
                              const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(big.block[blk]);
                              const std::uintptr_t hi = reinterpret_cast<std::uintptr_t>(big.block[blk] + big.capacity[blk]);
                              if (self_addr >= lo && self_addr < hi) {
                                    return new_ptr;
                              }
                        }
                  }
            }
      }
      //// (cut TH1b: a read resolving a row handle of an operation made before the chunk (TH1 in var.hpp's get()), its
      ////  holder none the chunk can record: the holder keeps that handle, given back here, and only this read takes
      ////  the vari, so nothing outside the chunk holds the chunk's vari; a write of the model still escapes, below)
      if (a_read_resolving_its_handle) {
            const std::uintptr_t old_bits = reinterpret_cast<std::uintptr_t>(old_ptr);
            if ((old_bits & 1U) != 0 && (old_bits & bit_of_a_node) == 0
                && operation_of_a_handle(old_bits) < aux.c09_pool_at_open) {
                  return old_ptr;
            }
      }
      chain_of_the_write.c09_chunk_escaped = 4;
      {
            //// (cut GU1c: the first code-4 slot of the evaluation, for the after-seal error)
            c09_live_heap_ranges_store& hs = c09_live_heap_ranges_of_the_chain();
            if (!hs.escaped_slot_set) {
                  hs.escaped_slot_set = true;
                  const char* const at = static_cast<const char*>(slot_addr);
                  const bool in_the_workspace = chain_of_the_write.is_allocated && at >= chain_of_the_write.workspace
                                                && at < chain_of_the_write.workspace + chain_of_the_write.allocated_bytes;
                  const auto in_any_blocks = [](const blocks_of_the_thread* const st_ptr,
                                                const std::uintptr_t target) noexcept -> bool {
                        if (st_ptr == nullptr) return false;
                        const auto scan = [](const blocks_of_the_thread& st_blk,
                                             const std::uintptr_t addr) noexcept -> bool {
                              if (addr < st_blk.min_addr || addr >= st_blk.max_addr) return false;
                              for (int b = 0; b < st_blk.n; b++) {
                                    const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(st_blk.block[b]);
                                    const std::uintptr_t hi
                                        = reinterpret_cast<std::uintptr_t>(st_blk.block[b] + st_blk.capacity[b]);
                                    if (addr >= lo && addr < hi) return true;
                              }
                              return false;
                        };
                        if (scan(*st_ptr, target)) return true;
                        if (st_ptr->big_requests != nullptr && scan(*st_ptr->big_requests, target)) return true;
                        return false;
                  };
                  bool in_other_pool = false;
                  if (pool_of_buffers_of_this_thread != nullptr && slot_addr != nullptr) {
                        const std::uintptr_t* const q = static_cast<const std::uintptr_t*>(slot_addr);
                        const one_pool_of_buffers_of_vars& other_pool
                            = pool_of_buffers_of_this_thread->pools[(pool_of_buffers_of_this_thread->evaluation & 1) ^ 1];
                        for (const std::uintptr_t* block = other_pool.first_block; block != nullptr;
                             block = next_block_of_vars(block)) {
                              if (q >= block + slots_of_the_header_of_a_block_of_vars + 4
                                  && q < block + slots_of_a_block_of_vars(block)) {
                                    in_other_pool = true;
                                    break;
                              }
                        }
                  }
                  hs.escaped_slot_kind
                      = static_cast<std::uint8_t>((in_the_workspace ? 1 : 0)
                                                  | (tape->memalloc_.in_stack(slot_addr) ? 2 : 0)
                                                  | (vars_are_in_the_pool_of_the_evaluation(slot_addr) ? 4 : 0)
                                                  | (in_any_blocks(aux.blocks_eval_num, self_addr) ? 8 : 0)
                                                  | (in_any_blocks(aux.blocks_engine_num, self_addr) ? 16 : 0)
                                                  | (in_other_pool ? 32 : 0)
                                                  | (thread_of_the_write.inside > 0 ? 64 : 0)
                                                  | (a_read_resolving_its_handle ? 128 : 0));
                  hs.escaped_slot_from_anchor = static_cast<long>(static_cast<std::intptr_t>(self_addr)
                                                                  - static_cast<std::intptr_t>(stack_anchor));
                  hs.escaped_slot_from_frame = static_cast<long>(static_cast<std::intptr_t>(self_addr)
                                                                 - static_cast<std::intptr_t>(evaluation_frame));
                  const std::uintptr_t ra = reinterpret_cast<std::uintptr_t>(__builtin_return_address(0));
                  const std::uintptr_t note = reinterpret_cast<std::uintptr_t>(&c09_note_var_assign);
                  hs.escaped_ra_minus_note = static_cast<long>(static_cast<std::intptr_t>(ra) - static_cast<std::intptr_t>(note));
            }
      }
      return new_ptr;

}
inline void c09_clear_outer_mirror(::nico::made_once_per_chain::state_of_a_chain& chain_for_mirror) noexcept;
//// (at the end of a cycle of the loop (a row): the vari each recorded slot holds, so the probe of the next cycle can
////  tell a read of a carried value through a slot from any other read of an earlier row)
//// (vs, vn: the two stack sizes the caller read, with nothing pushed since; used only when the tape is there)
__attribute__((always_inline)) inline void c09_note_the_slots_at_a_cycle_end(stan::math::ChainableStack::AutodiffStackStorage* const tape,
                                                                             const std::size_t vs,
                                                                             const std::size_t vn) {

      //// (cut N2: this note runs only inside a chunk open in this evaluation, and every open has called the slots
      ////  accessor first (c09_open_chunk), so the object is set and current: read straight from the tape's chain state,
      ////  with no evaluation check; a null tape keeps the accessor)
      slots_written_by_the_flushed_chunks& slots
          = tape != nullptr
                ? *static_cast<slots_written_by_the_flushed_chunks*>(tape->nico_state_of_the_chain_.c09_slots_object)
                : slots_written_by_the_flushed_chunks_of_the_chain();
      slots.last_read_noted = 0;
      //// (no slot is walked: the cycle count below moves on, so a slot's first write of the new cycle keeps what it
      ////  held as the cycle began, and a slot not written in it holds that still)
      //// (a new cycle begins: its entry in the cycle log, with the two stack sizes now; its first reads are set at the
      ////  reads themselves)
      if (tape != nullptr) {
            const std::uintptr_t none = ~static_cast<std::uintptr_t>(0);
            //// (no slot written yet in this chunk: no write refers to a cycle already ended (each write takes its own
            ////  cycle's entry, n_cycles - 1), so the log keeps one entry, the open cycle's, written again in place; it
            ////  grows from the chunk's first write on, so a loop that writes no slot never grows it)
            //// (the steady state of a loop that writes no slot: the one entry rewritten by two plain stores; its two stack
            ////  sizes are the caller's aux.c09_prev_cycle_vs / vn, copied into it at the chunk's first slot write
            ////  (cut D2), the only point from which the entry's stack sizes are read)
            if (slots.n_log == 0 && slots.n_cycles > 0) {
                  if (slots.n_carried != 0) {
                        slots.cycle_carried_lo.data()[slots.n_cycles - 1] = none;
                  }
                  //// (cut D2: cycle_reads_lo is tracked by aux.c09_cycle_reads_set and cycle_leaves in open_cycle_leaves
                  ////  until the chunk's first slot write)
                  slots.open_cycle_leaves = static_cast<std::uintptr_t>(*slots.count_of_the_leaves_of_the_chunk);
                  return;
            }
            //// (GEN-4a: when slots were written in this chunk, clear the touched entries of c09_outer_mirror at each
            ////  cycle boundary so the next cycle records each outer node it reads once in its own cycle slice while
            ////  skipping all repeat reads inline in var.hpp)
            if (slots.n_log > 0) {
                  c09_clear_outer_mirror(tape->nico_state_of_the_chain_);
            }
            //// (GEN-7b: inline fast path when all 5 pre-seal cycle vectors have room; zero address-taken locals so
            ////  no stack-protector canary is emitted, falling back to the cold grow lambda only when growth is needed)
            const Eigen::Index place = slots.n_cycles;
            if (__builtin_expect(place < slots.cycle_vs.size()
                                     && place < slots.cycle_vn.size()
                                     && place < slots.cycle_reads_lo.size()
                                     && place < slots.cycle_carried_lo.size()
                                     && place < slots.cycle_leaves.size(),
                                 1)) {
                  slots.cycle_vs.data()[place] = static_cast<std::uintptr_t>(vs);
                  slots.cycle_vn.data()[place] = static_cast<std::uintptr_t>(vn);
                  slots.cycle_reads_lo.data()[place] = none;
                  slots.cycle_carried_lo.data()[place] = none;
                  const std::uintptr_t leaves_now = static_cast<std::uintptr_t>(*slots.count_of_the_leaves_of_the_chunk);
                  slots.cycle_leaves.data()[place] = leaves_now;
                  slots.open_cycle_leaves = leaves_now;
                  slots.n_cycles = place + 1;
                  return;
            }
            //// (a new entry of the log: out of line and cold, so its index passed by reference is in its own frame and
            ////  the hook that inlines this note keeps no address-taken local, and no stack-protector canary)
            [](slots_written_by_the_flushed_chunks& logs, const std::size_t vs_now, const std::size_t vn_now)
                __attribute__((noinline, cold)) {
                  const std::uintptr_t none_read = ~static_cast<std::uintptr_t>(0);
                  const Eigen::Index place = logs.n_cycles;
                  Eigen::Index n = place;
                  place_at_the_end(logs.cycle_vs, n) = static_cast<std::uintptr_t>(vs_now);
                  n = place;
                  place_at_the_end(logs.cycle_vn, n) = static_cast<std::uintptr_t>(vn_now);
                  n = place;
                  place_at_the_end(logs.cycle_reads_lo, n) = none_read;
                  n = place;
                  place_at_the_end(logs.cycle_carried_lo, n) = none_read;
                  //// (cut NB1 b: the new cycle's first place in the chunk's list of leaves of the block)
                  n = place;
                  const std::uintptr_t leaves_now = static_cast<std::uintptr_t>(*logs.count_of_the_leaves_of_the_chunk);
                  place_at_the_end(logs.cycle_leaves, n) = leaves_now;
                  logs.open_cycle_leaves = leaves_now;
                  logs.n_cycles = n;
            }(slots, vs, vn);
      }

}
__attribute__((always_inline)) inline void c09_note_the_slots_at_a_cycle_end(const std::size_t vs, const std::size_t vn) {

      c09_note_the_slots_at_a_cycle_end(stan::math::ChainableStack::instance_, vs, vn);

}
//// (a vari of an earlier row read by the last row: carried through a recorded slot when it is the vari that slot held
////  when the last row began)
__attribute__((always_inline)) inline bool c09_is_held_by_a_slot_at_the_cycle_start_with_slots(const slots_written_by_the_flushed_chunks& slots,
                                                                                               const void* const p,
                                                                                               const Eigen::Index known_vari_w) noexcept {

      const std::uintptr_t bits = reinterpret_cast<std::uintptr_t>(p);
      //// (p is a vari of this chunk, which only a slot this chunk has written can have held: its last writer, found in
      ////  the table of the varis written; that slot holds p as the open cycle began when its first write of the cycle
      ////  replaced p, or when it was not written in the cycle and holds p now. Another slot that may hold p too is not
      ////  looked at: a false no only lets the probe run)
      Eigen::Index w = -1;
      if (known_vari_w >= -1) {
            if (known_vari_w < 0) return false;
            w = known_vari_w;
      } else {
            if (slots.n_vari == 0) return false;
            const std::uintptr_t* const vt = slots.vari_table.data();
            const std::uint64_t mask = static_cast<std::uint64_t>(slots.vari_places) - 1U;
            const std::uintptr_t gen_u = static_cast<std::uintptr_t>(slots.vari_gen);
            bool found = false;
            for (std::uint64_t place = (static_cast<std::uint64_t>(bits >> 3) * 0x9E3779B97F4A7C15ULL) >> slots.vari_shift;
                 (vt[2 * place + 1] >> 32) == gen_u;
                 place = (place + 1U) & mask) {
                  if (vt[2 * place] != bits) continue;
                  w = static_cast<Eigen::Index>(vt[2 * place + 1] & 0xFFFFFFFFULL) - 1;
                  found = true;
                  break;
            }
            //// (cut XR1 c: a vari written into a live heap buffer of the chunk is in the table with no write-log entry,
            ////  only so XR1 knows it is alive; no slot carries it)
            if (!found || w < 0) return false;
      }
      const Eigen::Index i = static_cast<Eigen::Index>(slots.log_slot.data()[w]);
      //// (cut D1: a slot of a frame that has returned, not retired until the next flush, may still hold its last
      ////  bits here, so the answer may be a false yes; a carried read of a dead slot's vari can come only through a
      ////  live copy, an assignment (a recorded live slot, read at its own place) or an add (buf), so a false yes
      ////  changes no flush that matters)
      const std::uintptr_t at_the_start
          = slots.write_cycle.data()[i] == static_cast<std::uintptr_t>(slots.n_cycles)
                ? slots.held_at_the_cycle_start.data()[i]
                : *reinterpret_cast<const std::uintptr_t*>(slots.slot.data()[i]);
      return at_the_start == bits;

}
inline bool c09_is_held_by_a_slot_at_the_cycle_start(const void* const p) {

      return c09_is_held_by_a_slot_at_the_cycle_start_with_slots(slots_written_by_the_flushed_chunks_of_the_chain(), p, -2);

}
//// (a chunk opened or abandoned: no slot holds a vari of a flushed chunk any more)
inline void c09_forget_the_held_varis_of_the_slots() {

      slots_written_by_the_flushed_chunks& slots = slots_written_by_the_flushed_chunks_of_the_chain();
      //// (only the slots the last chunk wrote hold a vari of it or a made mark; the list is emptied for the next chunk)
      for (Eigen::Index a = 0; a < slots.n_active; a++) {
            const Eigen::Index i = static_cast<Eigen::Index>(slots.active[a]);
            slots.held[i] = 0;
            slots.made[i] = 0;
            slots.in_active[i] = 0;
            slots.write_cycle[i] = ~static_cast<std::uintptr_t>(0);
      }
      slots.n_active = 0;
      slots.n_cycles = 0;
      slots.n_carried = 0;
      slots.n_log = 0;
      c09_forget_the_varis_written(slots);
      off_tls_aux().c09_element_lo = ~static_cast<std::uintptr_t>(0);
      off_tls_aux().c09_element_hi = 0;
      off_tls_aux().c09_has_non_pool_element_slot = false;

}
inline bool c09_try_claim_accumulator(
    const void* accum_ptr,
    long& out_eval_id) noexcept {

      //// (the loop engine follows the on switch alone, set from R whatever the model's N is; with it on and no bytes
      ////  set, c09_open_chunk stops by name)
      if (!chunking_is_on()) {
            return false;
      }
      const state_of_the_thread& st = state_of_this_thread();
      if (st.inside != 0 || !evaluation_runs()) {
            return false;
      }
      off_tls_aux_tables& aux = off_tls_aux();
      if (aux.c09_owner != nullptr && aux.c09_eval_id == st.evaluations) {
            return false;
      }
      aux.c09_owner = accum_ptr;
      aux.c09_eval_id = st.evaluations;
      out_eval_id = st.evaluations;
      return true;

}
inline void c09_release_accumulator(
    const void* accum_ptr,
    const bool nested_open) noexcept {

      //// (cut SR1h: the accumulator's end leaves no limit for a later loop's first cycle end)
      if (::nico::made_once_per_chain::this_thread_has_a_chain()) {
            off_tls_aux().c09_ce1_limit_after_both_back = static_cast<std::size_t>(-1);
      }
      if (nested_open) {
            c09_chunk_active_of_this_chain() = 0;
            c09_chunk_escaped_of_this_chain() = 0;
            c09_stack_anchor_of_this_chain() = 0;
            if (::nico::made_once_per_chain::this_thread_has_a_chain()
                && pointer_to_the_state_of_this_chain() != nullptr) {
                  c09_live_heap_ranges_store& h = c09_live_heap_ranges_of_the_chain();
                  h.chunk_epoch++;
                  h.n_live = 0;
                  c09_clear_deferred_flush();
            }
      } else if (::nico::made_once_per_chain::this_thread_has_a_chain()
                 && pointer_to_the_state_of_this_chain() != nullptr) {
            c09_live_heap_ranges_store& h = c09_live_heap_ranges_of_the_chain();
            if (h.deferred_flush_ctx == accum_ptr) {
                  c09_clear_deferred_flush();
            }
      }
      off_tls_aux_tables& aux = off_tls_aux();
      if (aux.c09_owner == accum_ptr) {
            aux.c09_owner = nullptr;
      }

}
inline void c09_clear_outer_mirror(::nico::made_once_per_chain::state_of_a_chain& chain_for_mirror) noexcept {

      std::uintptr_t* const mirror = chain_for_mirror.c09_outer_mirror;
      const std::uint16_t* const touched = chain_for_mirror.c09_outer_mirror_touched;
      if (mirror != nullptr && touched != nullptr) {
            const std::uint32_t n_t = chain_for_mirror.c09_outer_mirror_n_touched;
            for (std::uint32_t k = 0; k < n_t; k++) {
                  const std::uint32_t q = touched[k];
                  mirror[2 * q] = 0;
                  mirror[2 * q + 1] = 0;
                  mirror[4096 + q] = 0;
            }
            chain_for_mirror.c09_outer_mirror_n_touched = 0;
      }

}
inline void c09_prepare_outer_mirror(::nico::made_once_per_chain::state_of_a_chain& chain_for_mirror) {

      std::uintptr_t* const mirror
          = ::nico::made_once_per_chain::vector_of_the_chain<std::uintptr_t, std::integral_constant<long, 2811281622L>>(6144).data();
      std::uint16_t* const touched
          = ::nico::made_once_per_chain::vector_of_the_chain<std::uint16_t, std::integral_constant<long, 2811281623L>>(2048).data();
      if (chain_for_mirror.c09_outer_mirror != mirror || chain_for_mirror.c09_outer_mirror_touched != touched) {
            std::memset(mirror, 0, 6144 * sizeof(std::uintptr_t));
            chain_for_mirror.c09_outer_mirror = mirror;
            chain_for_mirror.c09_outer_mirror_touched = touched;
            chain_for_mirror.c09_outer_mirror_n_touched = 0;
      } else {
            c09_clear_outer_mirror(chain_for_mirror);
      }

}
inline bool c09_open_chunk(
    const std::uintptr_t stack_anchor,
    long& out_pool_mark) {

      if (!chunking_is_on()) {
            return false;
      }
      if (chunks.N_chunks > 1 && !the_bytes_of_one_chunk_are_set()) {
            throw std::runtime_error(
                "auto-chunking: the loop engine's bytes of one chunk were not set (nicostan_set_chunk_budget_bytes, "
                "M_bytes_per_chain / N_chunks of NicoStan's calculator); a chunk is never opened at a size of its own");
      }
      const state_of_the_thread& st = state_of_this_thread();
      if (st.inside != 0 || st.reverse_ran || !evaluation_runs()) {
            return false;
      }
      stan::math::ChainableStack::AutodiffStackStorage* const tape = stan::math::ChainableStack::instance_;
      if (tape == nullptr) {
            return false;
      }
      if (tape->nested_var_stack_sizes_.size() != st.depth) {
            //// (cut NS1: a cycle end of the accumulator in a nested scope (start_nested) is refused a chunk, so its rows
            ////  stay on Stan's tape. The first refusal keeps the size of var_stack_, the depth and the scope's start; a
            ////  later one in the same scope stops by name once the stack grew past min(48, chunk_size - 1) since then,
            ////  the measure of the seal check, so no loop of adds runs unchunked there in silence. A chunked function's
            ////  own nested tape never comes here: inside the engine it is refused above (inside), and Stan's own body
            ////  is left as it is (stan_bodies). From the Stan language target += does not reach start_nested today;
            ////  the stop is there as no fallback is allowed)
            off_tls_aux_tables& refused = off_tls_aux();
            const std::size_t depth_now = tape->nested_var_stack_sizes_.size();
            const std::size_t scope_now = tape->nested_var_stack_sizes_.empty() ? 0U : tape->nested_var_stack_sizes_.back();
            const std::size_t vs_now = tape->var_stack_.size();
            if (refused.c09_refused_set && refused.c09_refused_depth == depth_now && refused.c09_refused_scope == scope_now
                && vs_now >= refused.c09_refused_vs) {
                  const long grown = static_cast<long>(vs_now - refused.c09_refused_vs);
                  if (st.stan_bodies == 0 && the_workspace_is_sealed() && bigger_than_min_of_50_and_chunk_size(grown)) {
                        never_run_unchunked("a loop of adds inside nested autodiff (start_nested), not chunked yet", grown);
                  }
            } else {
                  refused.c09_refused_vs = vs_now;
                  refused.c09_refused_depth = depth_now;
                  refused.c09_refused_scope = scope_now;
                  refused.c09_refused_set = true;
            }
            return false;
      }
      off_tls_aux_tables& aux = off_tls_aux();
      //// (cut NS1: a chunk opens, so no earlier refusal is measured against)
      aux.c09_refused_set = false;
      aux.c09_mark_vs = tape->var_stack_.size();
      aux.c09_mark_vn = tape->var_nochain_stack_.size();
      aux.c09_mark_va = tape->var_alloc_stack_.size();
      aux.c09_mem_cp = tape->memalloc_.c09_save();
      //// (cut BC1: no column of the nuisance block read by a function run by chunks in this chunk yet)
      aux.c09_block_column_in_the_open_chunk = false;
      c09_note_the_row_start();
      aux.c09_window_rows = 0;
      aux.c09_window_adds_seen = 0;
      aux.c09_prev_cycle_vs = aux.c09_mark_vs;
      aux.c09_prev_cycle_vn = aux.c09_mark_vn;
      aux.c09_prev_cycle_buf = 0;
      aux.c09_min_cycle_dvs = static_cast<std::size_t>(-1);
      aux.c09_defer_count = 0;
      //// (cut IA1: no entry steps yet in this chunk, and no point of an iteration noted)
      aux.c09_ia_entry = 8;
      aux.c09_iteration_point_noted = false;
      aux.c09_open_chunk_budget = c09_chunk_budget_bytes();
      out_pool_mark = st.taken;
      //// (cut G11s: the pool's place at the open, for the flush's seeded passes)
      aux.c09_pool_at_open = st.taken;
      //// (cut F1 d: no vector holds an operation of the window just opened; cut SV3 c: a slot kept in an earlier
      ////  window stays recorded, its operation below this window, until it is written again or the evaluation ends)
      aux.c09_window_op_holders = 0;
      //// (cut G12c: and the clones' place, apart from the pool's)
      aux.c09_clones_at_open = st.clones_taken;
      //// (cut C2a part A R1: the place of the numbers of the evaluation at the open, so the
      ////  flush gives back the window's carves of them, as the arena's bytes are given back)
      {
            const place_of_the_store store_at_open = place_of_the_store_of_the_evaluation();
            aux.c09_store_at_open_evaluation = store_at_open.evaluation;
            aux.c09_store_at_open_current = store_at_open.current;
            aux.c09_store_at_open_used = store_at_open.used;
            aux.c09_store_at_open_given_back = store_at_open.n_given_back;
            //// (cut BS2 b: and the big requests' cursor)
            aux.c09_store_at_open_big_current = store_at_open.big_current;
      }
      aux.c09_replay_record_in_the_open_chunk = false;
      //// (the windows of rows made before this chunk: the flush forgets every one made after, by index)
      {
            piece04_walk_workspace_of_the_chain& ws = piece04_walk_workspace();
            ws.chunk_windows_at_the_chunk_open = ws.chunk_windows_eval == st.evaluations ? ws.chunk_windows_count : 0;
      }
      //// (no nuisance value has a node made in this chunk yet: piece 02, nuisance_value)
      {
            nuisance_values_made_in_the_open_loop_chunk& made
                = ::nico::made_once_per_chain::object_made_once<nuisance_values_made_in_the_open_loop_chunk,
                                                                the_nuisance_values_made_in_the_open_loop_chunk>();
            made.lo = std::numeric_limits<int>::max();
            made.hi = 0;
            made.n_values = 0;
      }
      slots_written_by_the_flushed_chunks_of_the_chain().last_outer_noted = 0;
      //// (cut D6: c09_last_outer_read is no longer zeroed here: nothing reads it)
      //// (cut W1: the chunk's mirror of the outer nodes it appends, the chain's sixteen numbers of the workspace made
      ////  once, fetched at every open so a workspace made again is never read through an old pointer, and zeroed;
      ////  set before c09_chunk_active is 1 below, so var.hpp's read test never sees it null; cut W1e: 32 numbers, the
      ////  sixteen nodes at 0 to 15 and at 16 + q the place in the outer list (plus 1, 0 none) of node q's last append;
      ////  cut W1h: 48 numbers, at 32 + q the row (its window's start) of the last read of node q the mirror skipped)
      {
            c09_prepare_outer_mirror(::nico::made_once_per_chain::state_of_this_chain());
      }
      disarm_scalar_vec_loop();
      c09_stack_anchor_of_this_chain() = stack_anchor;
      c09_chunk_escaped_of_this_chain() = 0;
      c09_forget_the_held_varis_of_the_slots();
      c09_note_the_slots_at_a_cycle_end(tape->var_stack_.size(), tape->var_nochain_stack_.size());
      {
            c09_live_heap_ranges_store& h = c09_live_heap_ranges_of_the_chain();
            h.chunk_epoch++;
            h.n_live = 0;
            //// (cut XE1: a chunk ended with no flush of it writes no slot node, so no freed range waits for it)
            h.n_freed = 0;
            c09_clear_deferred_flush();
      }
      c09_chunk_active_of_this_chain() = 1;
      return true;

}
inline void c09_abort_chunk() {

      c09_chunk_active_of_this_chain() = 0;
      c09_chunk_escaped_of_this_chain() = 0;
      c09_row_window_len_of_this_chain() = 0;
      c09_forget_the_held_varis_of_the_slots();
      c09_stack_anchor_of_this_chain() = 0;
      //// (cut SR1h: a chunk given up leaves no limit for a later loop's first cycle end)
      off_tls_aux().c09_ce1_limit_after_both_back = static_cast<std::size_t>(-1);
      //// (cut F1 d: and no count of holders of its window; cut SV3 c: its kept slots stay recorded, as at an open)
      off_tls_aux().c09_window_op_holders = 0;
      //// (cut FIX-7c-a: an aborted chunk leaves no cold-add frame place for a later chunk)
      off_tls_aux().c09_place_of_the_last_cold_add = 0;
      if (::nico::made_once_per_chain::this_thread_has_a_chain()
          && pointer_to_the_state_of_this_chain() != nullptr) {
            c09_live_heap_ranges_store& h = c09_live_heap_ranges_of_the_chain();
            //// (cut XE1 b: a buffer live in the chunk given up lives on outside any chunk, as one made before the next
            ////  chunk: it goes on the made-before list, its header marked so (the epoch word just before the index word,
            ////  at every alloc note), so its elements written in a later window are slots of their own, never an escape)
            for (Eigen::Index q = 0; q < h.n_live; q++) {
                  if (h.n_pre == h.pre_cap) {
                        try {
                              h.ensure(h.pre_entries, h.pre_cap, h.n_pre, h.n_pre + 1);
                        } catch (...) {
                              h.pending_error = "auto-chunking: a buffer of vars live in a loop chunk given up found no room "
                                                "in the list made once for buffers made before a chunk";
                              ::nico::made_once_per_chain::state_of_this_chain().c09_heap_attention = 1;
                              break;
                        }
                  }
                  h.pre_entries[h.n_pre] = h.entries[q];
                  std::uint64_t* const index_word = reinterpret_cast<std::uint64_t*>(h.entries[q].idx_ptr);
                  *(index_word - 1) = (1ULL << 63) | static_cast<std::uint64_t>(h.evaluation + 1);
                  *index_word = static_cast<std::uint64_t>(h.n_pre);
                  h.pre_entries[h.n_pre].idx_ptr = h.entries[q].idx_ptr;
                  h.n_pre++;
            }
            h.chunk_epoch++;
            h.n_live = 0;
            //// (cut XE1: a chunk ended with no flush of it writes no slot node, so no freed range waits for it)
            h.n_freed = 0;
            c09_clear_deferred_flush();
      }
      off_tls_aux_tables& aux = off_tls_aux();
      aux.c09_window_rows = 0;
      aux.c09_window_adds_seen = 0;
      aux.c09_prev_cycle_vs = 0;
      aux.c09_prev_cycle_vn = 0;
      aux.c09_prev_cycle_buf = 0;
      aux.c09_min_cycle_dvs = static_cast<std::size_t>(-1);
      aux.c09_defer_count = 0;
      //// (a chunk given up keeps its arena: its nuisance nodes stay where they are, read by BridgeStan's gradient call)
      if (::nico::made_once_per_chain::this_thread_has_a_chain()) {
            nuisance_values_made_in_the_open_loop_chunk& made
                = ::nico::made_once_per_chain::object_made_once<nuisance_values_made_in_the_open_loop_chunk,
                                                                the_nuisance_values_made_in_the_open_loop_chunk>();
            made.lo = std::numeric_limits<int>::max();
            made.hi = 0;
            made.n_values = 0;
            slots_written_by_the_flushed_chunks_of_the_chain().last_outer_noted = 0;
            //// (cut D6: c09_last_outer_read is no longer zeroed here: nothing reads it)
            //// (cut W1: the mirror of the chunk given up, emptied; cut W1e: its stamps with it; cut W1h: and its rows)
            c09_clear_outer_mirror(::nico::made_once_per_chain::state_of_this_chain());
      }

}
__attribute__((always_inline))
inline bool c09_check_cycle_before_flush(
    off_tls_aux_tables& aux,
    stan::math::ChainableStack::AutodiffStackStorage* const tape,
    const std::size_t buf_mark,
    const std::size_t buf_size,
    const bool want_flush,
    const bool under_the_budget) {

      //// (cut F12 F2: the chain's loop tables and the tape given by the caller, read once there)
      if (tape == nullptr) {
            return want_flush;
      }
      const std::size_t cur_vs = tape->var_stack_.size();
      const std::size_t cur_vn = tape->var_nochain_stack_.size();
      const std::size_t prev_vs = aux.c09_prev_cycle_vs;
      const std::size_t cur_dvs = (cur_vs >= prev_vs) ? (cur_vs - prev_vs) : 0;
      //// (cut CE1: the cycle that ends here against the bytes of one chunk, as G2S tests a local of the model's frame
      ////  written again in its cycle; here at the cycle end, so a cycle whose inner loop sums into any local (a user
      ////  function's own, which the assignment note drops as a callee's stack) is tested too. The arena bytes since the
      ////  row's start are the cycle's own: a chunked function gives its chunk's tape back by c09_restore, and any request
      ////  of 49 elements or more outside a chunk is stopped by the arena's own test, so past the budget the iteration ran
      ////  unchunked, and it stops by name (B03 / G04). At one chunk the budget has no bound and nothing is tested)
      //// (cut F12, F1: when should_flush has just found the chunk's bytes since its open, with the stacks', under the same
      ////  budget, and there is no window, the bytes since the row's start (a later place) are under it too: not again)
      const std::size_t budget_of_the_open_chunk = aux.c09_open_chunk_budget;
      if (budget_of_the_open_chunk != static_cast<std::size_t>(-1)
          && !(under_the_budget && aux.c09_window_rows == 0)) {
            const std::size_t grown_in_the_cycle
                = tape->memalloc_.c09_arena_bytes_since(aux.c09_row_cp)
                  + bytes_of_the_numbers_since_with_aux(aux, aux.c09_row_cp.numbers_evaluation,
                                                        aux.c09_row_cp.numbers_current, aux.c09_row_cp.numbers_used,
                                                        aux.c09_row_cp.numbers_big_current);
            if (__builtin_expect(grown_in_the_cycle > budget_of_the_open_chunk, 0) && the_workspace_is_sealed()
                && chunking_is_on() && evaluation_runs()) {
                  never_run_unchunked("one iteration of a loop past the bytes of one chunk (a loop inside the iteration)",
                                      static_cast<long>(grown_in_the_cycle / 8));
            }
      }
      //// (cut SR1h: the first cycle end after a both_back flush: the row against the bytes from the held window's low
      ////  place to the given-back window's last cycle, never skipped by F12's shortcut and before the seal too, so a
      ////  temporary of that cycle read after its bytes were made again stops by name; cleared here, once)
      if (__builtin_expect(aux.c09_ce1_limit_after_both_back != static_cast<std::size_t>(-1), 0)) {
            const std::size_t limit_after_both_back = aux.c09_ce1_limit_after_both_back;
            aux.c09_ce1_limit_after_both_back = static_cast<std::size_t>(-1);
            const std::size_t grown_after_both_back = tape->memalloc_.c09_arena_bytes_since(aux.c09_row_cp);
            if (grown_after_both_back > limit_after_both_back && chunking_is_on() && evaluation_runs()) {
                  never_run_unchunked("a row after two windows given back grew past the given-back window's last cycle "
                                      "(a temporary of the statement after its add may be read)",
                                      static_cast<long>(grown_after_both_back / 8));
            }
      }
      if (cur_dvs > 0 && cur_dvs < aux.c09_min_cycle_dvs) {
            aux.c09_min_cycle_dvs = cur_dvs;
      }
      if (want_flush) {
            if (aux.c09_window_rows == 0
                && aux.c09_prev_cycle_vs > aux.c09_mark_vs
                && cur_dvs > aux.c09_min_cycle_dvs
                && aux.c09_defer_count < 4) {
                  aux.c09_defer_count++;
                  aux.c09_prev_cycle_vs = cur_vs;
                  aux.c09_prev_cycle_vn = cur_vn;
                  aux.c09_prev_cycle_buf = buf_size;
                  c09_note_the_slots_at_a_cycle_end(tape, cur_vs, cur_vn);
                  //// (cut SR1e: a cycle end: the expression of the last flush's add has ended, so its old top is let go)
                  aux.c09_old_top.next_loc = nullptr;
                  c09_note_the_row_start(aux, tape);
                  return false;
            }
            if (aux.c09_prev_cycle_buf < buf_mark || aux.c09_prev_cycle_buf > buf_size) {
                  aux.c09_prev_cycle_buf = buf_mark;
            }
            return true;
      }
      aux.c09_prev_cycle_vs = cur_vs;
      aux.c09_prev_cycle_vn = cur_vn;
      aux.c09_prev_cycle_buf = buf_size;
      c09_note_the_slots_at_a_cycle_end(tape, cur_vs, cur_vn);
      //// (cut SR1e: a cycle end: the expression of the last flush's add has ended, so its old top is let go)
      aux.c09_old_top.next_loc = nullptr;
      c09_note_the_row_start(aux, tape);
      return false;

}
inline void c09_note_buf_collapsed(const std::size_t new_buf_size) {

      off_tls_aux_tables& aux = off_tls_aux();
      stan::math::ChainableStack::AutodiffStackStorage* const tape
          = stan::math::ChainableStack::instance_;
      //// (a null tape: 0 and 0, which neither note uses, as each tests the tape first)
      std::size_t vs = 0;
      std::size_t vn = 0;
      if (tape != nullptr) {
            vs = tape->var_stack_.size();
            vn = tape->var_nochain_stack_.size();
            aux.c09_prev_cycle_vs = vs;
            aux.c09_prev_cycle_vn = vn;
      }
      aux.c09_prev_cycle_buf = new_buf_size;
      c09_note_the_slots_at_a_cycle_end(vs, vn);
      c09_note_the_row_start();

}
inline bool c09_last_flush_had_cross_iter() noexcept {

      return off_tls_aux().c09_last_flush_cross_iter;

}
//// (cut F12: the chain's loop tables given by the caller)
__attribute__((always_inline)) inline bool c09_has_active_window(const off_tls_aux_tables& aux) noexcept {

      return aux.c09_window_rows > 0;

}
class c09_buf_sum_vari final : public stan::math::vari {

      stan::math::vari_value<double>** const vis_;
      const std::size_t count_;

 public:
      c09_buf_sum_vari(
          const double val,
          stan::math::vari_value<double>** const vis,
          const std::size_t count)
          : stan::math::vari(val),
            vis_(vis),
            count_(count) {}
      void chain() final {

            const double seed = adj_;
            if (seed == 0.0) {
                  return;
            }
            for (std::size_t i = 0; i < count_; i++) {
                  vis_[i]->adj_ += seed;
            }

      }

};
inline stan::math::var_value<double> c09_collapse_buf_range(
    const stan::math::var_value<double>* buf_data,
    const std::size_t count) noexcept {

      if (count == 0) {
            return stan::math::var_value<double>(0.0);
      }
      if (count == 1) {
            return buf_data[0];
      }
      stan::math::vari_value<double>** const vis_arena = pointers_kept_for_a_read<stan::math::vari_value<double>*>(static_cast<long>(count));
      double total = 0.0;
      std::size_t out_i = 0;
      //// (cut XR1 b0: the buffer's terms are nodes of earlier cycles of the open chunk, read by
      ////  the engine's own buffer, never a holder a flush must repoint, so the reads are made with the chunk flag off, as
      ////  the accumulator's sum does (accumulator :984-989), and the flag put back after)
      std::uint8_t& chunk_flag = c09_chunk_active_of_this_chain();
      const std::uint8_t saved_chunk_flag = chunk_flag;
      chunk_flag = 0;
      for (std::size_t i = 0; i < count; i++) {
            stan::math::vari_value<double>* const vi = buf_data[i].vi_.get();
            if (vi != nullptr) {
                  vis_arena[out_i] = vi;
                  total += vi->val_;
                  out_i++;
            }
      }
      chunk_flag = saved_chunk_flag;
      if (out_i == 0) {
            return stan::math::var_value<double>(0.0);
      }
      return stan::math::var_value<double>(
          new c09_buf_sum_vari(
              total,
              vis_arena,
              out_i));

}
//// (cut F12: F2, the chain's loop tables and the tape given by the caller; F1, under_the_budget set
////  true only where the open chunk's bytes have just been measured under its budget, and left as the caller set it
////  (false) on every other path)
__attribute__((always_inline)) inline bool c09_should_flush_chunk(off_tls_aux_tables& aux,
                                                                  stan::math::ChainableStack::AutodiffStackStorage* const tape,
                                                                  bool& under_the_budget) noexcept {

      if (tape == nullptr) {
            return false;
      }
      const ::nico::made_once_per_chain::state_of_a_chain& chain = tape->nico_state_of_the_chain_;
      if (chain.c09_chunk_active == 0 || chain.c09_chunk_escaped != 0) {
            return false;
      }
      if (aux.c09_window_rows > 0) {
            aux.c09_window_adds_seen++;
            return aux.c09_window_adds_seen >= aux.c09_window_rows;
      }
      if (tape->var_stack_.size() < aux.c09_mark_vs
          || tape->var_nochain_stack_.size() < aux.c09_mark_vn) {
            return false;
      }
      //// (the budget first: at one chunk it has no bound and nothing flushes on bytes; the stack's bytes alone at the
      ////  budget flush without the arena's count; else the arena's count, O(1) inside one block, as before)
      //// (cut B1: the budget c09_open_chunk worked out for this chunk; should_flush is reached only under c09_nested_open_,
      ////  after c09_open_chunk, and the bytes of one chunk are set from R between gradients, so it is the same number
      ////  c09_chunk_budget_bytes() would give)
      const std::size_t budget = aux.c09_open_chunk_budget;
      if (budget == static_cast<std::size_t>(-1)) {
            return false;
      }
      const std::size_t stack_bytes
          = ((tape->var_stack_.size() - aux.c09_mark_vs)
             + (tape->var_nochain_stack_.size() - aux.c09_mark_vn))
            * sizeof(stan::math::vari_base*);
      if (stack_bytes >= budget) {
            return true;
      }
      const bool past_the_budget
          = tape->memalloc_.c09_arena_bytes_since(aux.c09_mem_cp)
                + bytes_of_the_numbers_since_with_aux(aux, aux.c09_mem_cp.numbers_evaluation,
                                                      aux.c09_mem_cp.numbers_current, aux.c09_mem_cp.numbers_used,
                                                      aux.c09_mem_cp.numbers_big_current)
                + stack_bytes
            >= budget;
      under_the_budget = !past_the_budget;
      return past_the_budget;

}
//// (the nodes outside the chunk that the flushed chunks of a loop read: recorded by the read hook whilst a chunk is
////  open, cut at each flush to those given an adjoint, with no repeats, and read by c09_finalize_flushed_var in place of
////  a walk of the whole tape; kept for one evaluation)
struct outer_nodes_read_by_the_flushed_chunks {
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> nodes;
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> scratch;
      Eigen::Index count = 0;
      Eigen::Index first_of_the_chunk = 0;
      //// (the distinct outer nodes the loop's chunks kept, by address: open addressing, one entry a place (the node,
      ////  0 an empty place), a power of two of places at least twice the entries; so each flush drops a node an
      ////  earlier chunk kept in O(1), with no sorted list to merge into; emptied with the list)
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1> table;
      Eigen::Index table_places = 0;
      int table_shift = 61;
      Eigen::Index n_in_table = 0;
      long evaluation = -1;
      //// (cut OT2: the table's generation, 1 to 7, in the 3 low bits of each entry (a vari pointer is 8-aligned): a
      ////  place is live only when its bits equal it, so the table is emptied by a step of it, all places zeroed only
      ////  when it would reach 8)
      std::uintptr_t generation = 1;
};
//// (the outer table emptied: every place zeroed, so a later loop's search never meets an earlier one's)
inline void c09_forget_the_outer_table(outer_nodes_read_by_the_flushed_chunks& outer) {

      if (outer.n_in_table == 0) return;
      //// (cut OT2: a step of the generation leaves every place of the old one not live, as 0 is; only when it would
      ////  reach 8 are the places zeroed, before generation 1 is used again, so no old entry is ever taken for a live one)
      if (outer.generation < 7) {
            outer.generation++;
      } else {
            for (Eigen::Index k = 0; k < outer.table_places; k++) {
                  outer.table[k] = 0;
            }
            outer.generation = 1;
      }
      outer.n_in_table = 0;

}
//// (true when the node is in the table already; else it is put in and false is given. Past half its places, the
////  table is made the smallest power of two of at least four times the entries, its store grown with grow_keeping,
////  and filled again from the list's kept part up to kept_to (the earlier chunks' nodes and those the cut of this
////  chunk has kept so far), every node of which is in it)
inline bool c09_outer_table_has_or_puts(outer_nodes_read_by_the_flushed_chunks& outer,
                                        const std::uintptr_t node,
                                        const Eigen::Index kept_to) {

      //// (cut OT1: the first place is the hash of the node's 64-byte address line, its top bits as before, with the
      ////  node's word within that line kept as the low 3 bits (64 bytes, 8 words of 8: the cache line, a fact of the
      ////  machine), so the varis that share an address line share one line of the table and a loop reading a vector's
      ////  nodes in order costs one table line per address line, not one per node; masked by the places)
      const auto find_or_put = [&outer](const std::uintptr_t v) {
            const std::uint64_t mask = static_cast<std::uint64_t>(outer.table_places) - 1U;
            const int line_shift = outer.table_shift + 3;
            const std::uint64_t line
                = line_shift >= 64 ? 0U : (static_cast<std::uint64_t>(v >> 6) * 0x9E3779B97F4A7C15ULL) >> line_shift;
            std::uint64_t place = ((line << 3) | static_cast<std::uint64_t>((v >> 3) & 7U)) & mask;
            //// (cut OT2: a place is live when its low 3 bits are the generation; one of an older generation is as 0. Within
            ////  a generation nothing is taken out, so v, once put in, is met before any place not live)
            if ((v & 7U) != 0) {
                  throw std::logic_error("auto-chunking: an outer node is not 8-aligned");
            }
            const std::uintptr_t gen = outer.generation;
            std::uintptr_t* const tbl = outer.table.data();
            while ((tbl[place] & 7U) == gen) {
                  if ((tbl[place] & ~static_cast<std::uintptr_t>(7)) == v) return true;
                  place = (place + 1U) & mask;
            }
            tbl[place] = v | gen;
            outer.n_in_table++;
            return false;
      };
      if (2 * (outer.n_in_table + 1) > outer.table_places) {
            Eigen::Index places = 8;
            int shift = 61;
            while (places < 4 * (outer.n_in_table + 1)) {
                  places *= 2;
                  shift--;
            }
            outer.table.grow_keeping(places);
            std::uintptr_t* const tbl_zero = outer.table.data();
            for (Eigen::Index k = 0; k < places; k++) {
                  tbl_zero[k] = 0;
            }
            outer.table_places = places;
            outer.table_shift = shift;
            outer.n_in_table = 0;
            const std::uintptr_t* const kept_nodes = outer.nodes.data();
            for (Eigen::Index k = 0; k < kept_to; k++) {
                  find_or_put(kept_nodes[k]);
            }
      }
      return find_or_put(node);

}
struct the_outer_nodes_read_by_the_flushed_chunks_of_the_chain {};
__attribute__((always_inline)) inline outer_nodes_read_by_the_flushed_chunks& outer_nodes_read_by_the_flushed_chunks_of_the_chain(::nico::made_once_per_chain::state_of_a_chain& chain,
                                                                                                                                  const long eval_id) {

      if (__builtin_expect(chain.c09_outer_nodes_object == nullptr, 0)) {
            outer_nodes_read_by_the_flushed_chunks& made
                = ::nico::made_once_per_chain::object_made_once<outer_nodes_read_by_the_flushed_chunks,
                                                                the_outer_nodes_read_by_the_flushed_chunks_of_the_chain>();
            chain.c09_outer_nodes_object = static_cast<void*>(&made);
      }
      outer_nodes_read_by_the_flushed_chunks& outer
          = *static_cast<outer_nodes_read_by_the_flushed_chunks*>(chain.c09_outer_nodes_object);
      if (__builtin_expect(outer.evaluation != eval_id, 0)) {
            outer.evaluation = eval_id;
            outer.count = 0;
            outer.first_of_the_chunk = 0;
            c09_forget_the_outer_table(outer);
      }
      return outer;

}
inline outer_nodes_read_by_the_flushed_chunks& outer_nodes_read_by_the_flushed_chunks_of_the_chain() {

      return outer_nodes_read_by_the_flushed_chunks_of_the_chain(::nico::made_once_per_chain::state_of_this_chain(),
                                                                 state_of_this_thread().evaluations);

}
inline void c09_pre_grow_slot_vectors_before_seal(slots_written_by_the_flushed_chunks& slots) {

      if (the_workspace_is_sealed()) {
            return;
      }
      {
            c09_live_heap_ranges_store& heap_ranges = c09_live_heap_ranges_of_the_chain();
            const Eigen::Index peak_pre_freed = std::max<Eigen::Index>(2 * heap_ranges.n_pre, 2 * heap_ranges.n_freed);
            const Eigen::Index peak_all = std::max<Eigen::Index>(2 * heap_ranges.n_live, peak_pre_freed);
            const Eigen::Index heap_cap = std::max<Eigen::Index>(256, peak_all);
            if (heap_ranges.cap < heap_cap) {
                  heap_ranges.ensure(heap_ranges.entries, heap_ranges.cap, heap_ranges.n_live, heap_cap);
            }
            if (heap_ranges.pre_cap < heap_cap) {
                  heap_ranges.ensure(heap_ranges.pre_entries, heap_ranges.pre_cap, heap_ranges.n_pre, heap_cap);
            }
            if (heap_ranges.freed_cap < heap_cap) {
                  heap_ranges.ensure(heap_ranges.freed_entries, heap_ranges.freed_cap, heap_ranges.n_freed, heap_cap);
            }
      }
      if (slots.vptr_cache.size() < 256) {
            slots.vptr_cache.grow_keeping(256);
            std::memset(slots.vptr_cache.data(), 0, 256U * sizeof(std::uintptr_t));
            slots.vptr_cache_count = 0;
      }
      const std::size_t bytes_of_a_chunk = c09_chunk_budget_bytes();
      if (bytes_of_a_chunk == static_cast<std::size_t>(-1)) {
            return;
      }
      const Eigen::Index entries_of_a_chunk
          = static_cast<Eigen::Index>(bytes_of_a_chunk / sizeof(stan::math::vari));
      if (entries_of_a_chunk <= 0) {
            return;
      }
      outer_nodes_read_by_the_flushed_chunks& outer = outer_nodes_read_by_the_flushed_chunks_of_the_chain();
      if (slots.table_nodes[1].size() >= entries_of_a_chunk
          && slots.merged_nodes[1].size() >= entries_of_a_chunk
          && slots.kept_nodes.size() >= entries_of_a_chunk
          && slots.kept_old.size() >= entries_of_a_chunk
          && slots.write_node.size() >= entries_of_a_chunk
          && slots.deferred_parents.size() >= entries_of_a_chunk
          && slots.vari_unlogged_keys.size() >= entries_of_a_chunk
          && outer.scratch.size() >= entries_of_a_chunk) {
            return;
      }
      auto ensure_cap = [entries_of_a_chunk](auto& buf) {
            if (buf.size() < entries_of_a_chunk) {
                  buf.grow_keeping(entries_of_a_chunk);
            }
      };
      ensure_cap(slots.table_nodes[0]);
      ensure_cap(slots.table_nodes[1]);
      ensure_cap(slots.table_partials[0]);
      ensure_cap(slots.table_partials[1]);
      ensure_cap(slots.merged_nodes[0]);
      ensure_cap(slots.merged_nodes[1]);
      ensure_cap(slots.merged_partials[0]);
      ensure_cap(slots.merged_partials[1]);
      ensure_cap(slots.kept_nodes);
      ensure_cap(slots.kept_partials);
      ensure_cap(slots.kept_old);
      ensure_cap(slots.chunk_nodes);
      ensure_cap(slots.outer_adjoints);
      ensure_cap(slots.slot_of_the_read);
      ensure_cap(slots.last_log_of_slot);
      ensure_cap(slots.log_order);
      ensure_cap(slots.write_first);
      ensure_cap(slots.write_count);
      ensure_cap(slots.write_value);
      ensure_cap(slots.write_needed);
      ensure_cap(slots.write_node);
      ensure_cap(slots.cycle_vs);
      ensure_cap(slots.cycle_vn);
      ensure_cap(slots.cycle_reads_lo);
      ensure_cap(slots.cycle_carried_lo);
      ensure_cap(slots.cycle_leaves);
      ensure_cap(slots.cycle_reads_hi);
      ensure_cap(slots.cycle_carried_hi);
      ensure_cap(slots.carried_reads);
      ensure_cap(slots.copy_where);
      ensure_cap(slots.copy_of);
      ensure_cap(slots.captured);
      ensure_cap(slots.deferred_parents);
      ensure_cap(slots.vari_unlogged_keys);
      ensure_cap(outer.nodes);
      ensure_cap(outer.scratch);

}
//// (a node read whilst a c09 chunk is open: kept when it lies outside the chunk; every pointer it gets is a
////  vari_value<double>: var.hpp's get() and plain() of pointer_to_a_vari<vari_value<double>>, and piece_05's
////  vari_of_the_bits of a scalar handle, so the cut and the finalize read adj_ of a vari_value<double>)
__attribute__((always_inline)) inline slots_written_by_the_flushed_chunks& c09_slots_for_outer_read(slots_written_by_the_flushed_chunks*& cached,
                                                                                                    ::nico::made_once_per_chain::state_of_a_chain& chain,
                                                                                                    const long eval_id) {

      if (cached == nullptr) {
            if (__builtin_expect(chain.c09_slots_object != nullptr, 1)) {
                  slots_written_by_the_flushed_chunks* const ptr
                      = static_cast<slots_written_by_the_flushed_chunks*>(chain.c09_slots_object);
                  if (__builtin_expect(ptr->evaluation == eval_id, 1)) {
                        cached = ptr;
                        return *cached;
                  }
            }
            cached = &slots_written_by_the_flushed_chunks_of_the_chain();
      }
      return *cached;

}
__attribute__((always_inline)) inline void c09_note_outer_read_with_state(const void* const p,
                                                                          stan::math::ChainableStack::AutodiffStackStorage* const tape,
                                                                          state_of_the_thread& st,
                                                                          off_tls_aux_tables& aux,
                                                                          const int known_in_chunk,
                                                                          const int known_in_row,
                                                                          const Eigen::Index known_vari_w) {

      if (p == nullptr) return;
      //// (cut IA1: a note since the last add)
      aux.c09_events_since_add++;
      if (tape == nullptr) return;
      ::nico::made_once_per_chain::state_of_a_chain& chain_of_the_read = tape->nico_state_of_the_chain_;
      const long eval_id = st.evaluations;
      //// (cut SR1c, SR1d on NR3's tape and aux: before every early out of this note, a read of a node a flush gave back,
      ////  in a window still held or in the arena's bytes at or above its top in its block, where nothing is made again
      ////  yet. Only a temporary of an expression made before an add inside it (an inlined _lp function) holds one: its
      ////  node was collapsed, so it stops by name (B03 / G04), never a wrong value or gradient)
      {
            const bool above_the_top = tape->memalloc_.c09_above_cur_top(p);
            const bool in_the_held
                = aux.c09_held
                  && (tape->memalloc_.c09_arena_in_window(aux.c09_held_lo, p)
                      || lies_in_the_numbers_since_with_aux(aux, aux.c09_held_lo.numbers_evaluation,
                                                            aux.c09_held_lo.numbers_current,
                                                            aux.c09_held_lo.numbers_used,
                                                            aux.c09_held_lo.numbers_big_current, p))
                  && !(tape->memalloc_.c09_arena_in_window(aux.c09_held_hi, p)
                       || lies_in_the_numbers_since_with_aux(aux, aux.c09_held_hi.numbers_evaluation,
                                                             aux.c09_held_hi.numbers_current,
                                                             aux.c09_held_hi.numbers_used,
                                                             aux.c09_held_hi.numbers_big_current, p));
            //// (cut XR1-P: in the probe, a read of a node a probe flush poisoned is the read
            ////  sampling would make of a node given back: seen, exactly, with no holder test; and SR1d's own stop is
            ////  seen too, so the probe's one gradient runs to its end and reports)
            if (__builtin_expect(c09_the_probe_of_the_process.load(std::memory_order_relaxed), 0)) {
                  if (*static_cast<const std::uintptr_t*>(p) == c09_poison_word || above_the_top || in_the_held) {
                        aux.c09_xr1_seen = true;
                  }
            } else if (__builtin_expect(above_the_top || in_the_held, 0) && chunking_is_on() && evaluation_runs()) {
                  never_run_unchunked("a value made before a target += inside a function was read after the chunk that add closed "
                                      "(an _lp function called inside an expression)",
                                      0);
            }
      }
      //// (cut VM1: a node that is not a scalar vari (a var_value of a matrix) takes the stop
      ////  tests above only: the outer table and the mirror hold scalar varis, which the finalize reads as such)
      if (aux.c09_note_reads_without_record) {
            return;
      }
      slots_written_by_the_flushed_chunks* slots_of_the_read = nullptr;
      //// (the same node as the last read noted in this cycle of a loop chunk: noted already, in whichever list it went
      ////  to, so nothing is noted again; the two window tests and the append are not paid a second time)
      if ((chain_of_the_read.c09_chunk_active & 1) != 0) {
            slots_written_by_the_flushed_chunks& seen = c09_slots_for_outer_read(slots_of_the_read, chain_of_the_read, eval_id);
            if (seen.last_read_noted == reinterpret_cast<std::uintptr_t>(p)) return;
            seen.last_read_noted = reinterpret_cast<std::uintptr_t>(p);
            //// (the outer node this chunk appended last, read again in a later cycle while no slot is written: in the
            ////  chunk's list already, and no cycle's part of the list is read, so nothing more is noted)
            if (seen.n_log == 0 && seen.last_outer_noted == reinterpret_cast<std::uintptr_t>(p)) return;
      }
      const bool in_chunk_window
          = known_in_chunk >= 0
                ? (known_in_chunk != 0)
                : (tape->memalloc_.c09_arena_in_window(aux.c09_mem_cp, p)
                   || lies_in_the_numbers_since_with_aux(aux, aux.c09_mem_cp.numbers_evaluation, aux.c09_mem_cp.numbers_current,
                                                         aux.c09_mem_cp.numbers_used, aux.c09_mem_cp.numbers_big_current, p));
      if (in_chunk_window) {
            //// (a node of this chunk made in an earlier row of it, and not the vari a recorded slot held as this row
            ////  began: a read carried across rows, so the flush runs its probe of the last row)
            //// (a read of a vari of an earlier cycle of this chunk: in the cycle's own part of the carried reads, for the
            ////  flush's own-cycle reverses; the first one of the cycle marks the cycle's first place)
            const bool in_this_row
                = known_in_row >= 0
                      ? (known_in_row != 0)
                      : (tape->memalloc_.c09_arena_in_window(aux.c09_row_cp, p)
                         || lies_in_the_numbers_since_with_aux(aux, aux.c09_row_cp.numbers_evaluation,
                                                               aux.c09_row_cp.numbers_current, aux.c09_row_cp.numbers_used,
                                                               aux.c09_row_cp.numbers_big_current, p));
            if (!in_this_row) {
                  slots_written_by_the_flushed_chunks& slots = c09_slots_for_outer_read(slots_of_the_read, chain_of_the_read, eval_id);
                  if (slots.n_cycles > 0
                      && slots.cycle_carried_lo.data()[slots.n_cycles - 1] == ~static_cast<std::uintptr_t>(0)) {
                        slots.cycle_carried_lo.data()[slots.n_cycles - 1] = static_cast<std::uintptr_t>(slots.n_carried);
                  }
                  place_at_the_end(slots.carried_reads, slots.n_carried) = reinterpret_cast<std::uintptr_t>(p);
                  //// (the held test is one search of the table of the varis written, whatever the number of slots, so it is
                  ////  made for every carried read; the probe runs only for a read that goes round the slots)
                  if (!aux.c09_earlier_row_read
                      && !c09_is_held_by_a_slot_at_the_cycle_start_with_slots(slots, p, known_vari_w)) {
                        aux.c09_earlier_row_read = true;
                  }
            }
            return;
      }
      outer_nodes_read_by_the_flushed_chunks& outer
          = outer_nodes_read_by_the_flushed_chunks_of_the_chain(chain_of_the_read, eval_id);
      //// (the cycle's first read: the count of the noted reads at the cycle's start, for the cycle's own part of the
      ////  list)
      off_tls_aux_tables& cycle = aux;
      if (!cycle.c09_cycle_reads_set) {
            cycle.c09_cycle_reads = outer.count;
            cycle.c09_cycle_reads_set = true;
            slots_written_by_the_flushed_chunks& slots = c09_slots_for_outer_read(slots_of_the_read, chain_of_the_read, eval_id);
            if (slots.n_log != 0 && slots.n_cycles > 0) {
                  slots.cycle_reads_lo.data()[slots.n_cycles - 1] = static_cast<std::uintptr_t>(outer.count);
            }
      } else if (outer.count > std::max(outer.first_of_the_chunk, cycle.c09_cycle_reads)
                 && outer.nodes.data()[outer.count - 1] == reinterpret_cast<std::uintptr_t>(p)) {
            //// (the same node as the last one this chunk noted: already in the chunk's list, which the flush sorts and keeps
            ////  each once, so it is not noted again; only within the current cycle's own part of the list, so a node is
            ////  never dropped from what this chunk, or this cycle, read)
            return;
      }
      if (__builtin_expect(outer.count == outer.nodes.size(), 0)) {
            outer.nodes.grow_keeping(std::max<Eigen::Index>(2 * outer.nodes.size(), outer.count + 1));
      }
      outer.nodes.data()[outer.count] = reinterpret_cast<std::uintptr_t>(p);
      outer.count++;
      slots_written_by_the_flushed_chunks& noted = c09_slots_for_outer_read(slots_of_the_read, chain_of_the_read, eval_id);
      noted.last_outer_noted = reinterpret_cast<std::uintptr_t>(p);
      //// (cut W1h: c09_last_outer_read is no longer written here, at every append: nothing reads it, var.hpp's read test
      ////  reads only the mirror)
      //// (cut W1: while no slot is written, the node goes into its place of the loop chunk's mirror, so var.hpp's read
      ////  test skips its later reads inline; a node it takes the place of may have had reads skipped in this cycle, so
      ////  it is put in the list again here (one node more in a part costs a partial of 0, never a wrong one), and no
      ////  skipped read is ever missing from the cycle's part when the first slot write reads it)
      //// (GEN-4a: mirror stays active per cycle even when slots were written in this chunk because
      ////  c09_note_the_slots_at_a_cycle_end clears its touched entries at each cycle boundary)
      if ((chain_of_the_read.c09_chunk_active & 3) != 0 && chain_of_the_read.c09_outer_mirror != nullptr) {
            //// (cut W1e: at 16 + q the stamp of node q, the place of its last append plus 1; p was appended just above,
            ////  at outer.count - 1. An evicted node whose last append lies in the current cycle's part of the list (from
            ////  max(first of the chunk, the cycle's first read), the bounds of the dedupe above) has every read skipped
            ////  in this cycle covered by that append, so it is not appended again; else it is, as before; cut W1h: and
            ////  only if a read of it was skipped in this cycle, its skipped row at 32 + q the current row's window start
            ////  (both are set at the cycle end, c09_note_the_row_start), as a node no read skipped in this cycle needs
            ////  nothing in this cycle's part; a row whose start repeats gives one node more, never one missing)
            const std::uintptr_t p_bits = reinterpret_cast<std::uintptr_t>(p);
            const std::uint32_t q = static_cast<std::uint32_t>((static_cast<std::uint64_t>(p_bits >> 3) * 0x9E3779B97F4A7C15ULL) >> 53);
            std::uintptr_t& place = chain_of_the_read.c09_outer_mirror[2 * q];
            std::uintptr_t& skipped_row = chain_of_the_read.c09_outer_mirror[2 * q + 1];
            std::uintptr_t& stamp = chain_of_the_read.c09_outer_mirror[4096 + q];
            const std::uintptr_t evicted = place;
            const std::uintptr_t evicted_stamp = stamp;
            const std::uintptr_t evicted_hit_row = skipped_row;
            if (evicted == 0 && chain_of_the_read.c09_outer_mirror_touched != nullptr
                && chain_of_the_read.c09_outer_mirror_n_touched < 2048U) {
                  chain_of_the_read.c09_outer_mirror_touched[chain_of_the_read.c09_outer_mirror_n_touched++] = static_cast<std::uint16_t>(q);
            }
            place = p_bits;
            stamp = static_cast<std::uintptr_t>(outer.count);
            skipped_row = 0;
            const Eigen::Index part_lo = std::max(outer.first_of_the_chunk, cycle.c09_cycle_reads);
            const bool evicted_appended_in_this_cycle
                = cycle.c09_cycle_reads_set && evicted_stamp != 0
                  && static_cast<Eigen::Index>(evicted_stamp - 1) >= part_lo;
            if (evicted != 0 && evicted != reinterpret_cast<std::uintptr_t>(p)
                && evicted_hit_row == chain_of_the_read.c09_row_window_lo && !evicted_appended_in_this_cycle) {
                  if (__builtin_expect(outer.count == outer.nodes.size(), 0)) {
                        outer.nodes.grow_keeping(std::max<Eigen::Index>(2 * outer.nodes.size(), outer.count + 1));
                  }
                  outer.nodes.data()[outer.count] = evicted;
                  outer.count++;
            }
      }

}
__attribute__((noinline)) inline void c09_note_outer_read(const void* const p) {

      if (p == nullptr) return;
      state_of_the_thread& st = state_of_this_thread();
      off_tls_aux_tables& aux = static_cast<heap_state_of_the_thread&>(st).aux;
      c09_note_outer_read_with_state(p, stan::math::ChainableStack::instance_, st, aux, -1, -1, -2);

}
//// (the chunk's first slot write (n_log 0): from here on the cycle's own part of the outer reads is read at the flush,
////  so the one node the dedupe of c09_note_outer_read skipped in this cycle (the node appended last, read again before
////  any other append of the cycle) goes into that part, unless the part holds it already)
inline void c09_put_back_the_outer_read_skipped_in_this_cycle(slots_written_by_the_flushed_chunks& slots) {

      //// (the node appended last: the reads var.hpp skipped inline (the mirror) are of it and leave no record, so it
      ////  is put back whether or not this cycle read it; one node more in a part costs a partial of 0, never a wrong
      ////  one. The mirror goes to 0 as the chunk's first write takes n_log off 0; cut D6: c09_last_outer_read, read by
      ////  nothing, is no longer zeroed here)
      //// (cut W1: every node of the chunk's mirror may have had reads skipped inline in this cycle, so each is put
      ////  back as the one node was, the node appended last first, then the mirror emptied: no read is skipped from now
      ////  on, as n_log is off 0 and the append sets no place)
      outer_nodes_read_by_the_flushed_chunks& outer = outer_nodes_read_by_the_flushed_chunks_of_the_chain();
      off_tls_aux_tables& cycle = off_tls_aux();
      const auto put_back = [&outer, &cycle, &slots](const std::uintptr_t p) {
            if (p == 0) return;
            if (!cycle.c09_cycle_reads_set) {
                  cycle.c09_cycle_reads = outer.count;
                  cycle.c09_cycle_reads_set = true;                  if (slots.n_cycles > 0) {
                        slots.cycle_reads_lo[slots.n_cycles - 1] = static_cast<std::uintptr_t>(outer.count);
                  }
            }
            for (Eigen::Index k = std::max(outer.first_of_the_chunk, cycle.c09_cycle_reads); k < outer.count; k++) {
                  if (outer.nodes[k] == p) return;
            }
            if (outer.count == outer.nodes.size()) {
                  outer.nodes.grow_keeping(std::max<Eigen::Index>(2 * outer.nodes.size(), outer.count + 1));
            }
            outer.nodes[outer.count] = p;
            outer.count++;
      };
      const std::uintptr_t last_appended = slots.last_outer_noted;
      put_back(last_appended);
      ::nico::made_once_per_chain::state_of_a_chain& chain_for_mirror = ::nico::made_once_per_chain::state_of_this_chain();
      std::uintptr_t* const mirror = chain_for_mirror.c09_outer_mirror;
      const std::uint16_t* const touched = chain_for_mirror.c09_outer_mirror_touched;
      if (mirror != nullptr && touched != nullptr) {
            const std::uint32_t n_t = chain_for_mirror.c09_outer_mirror_n_touched;
            for (std::uint32_t k = 0; k < n_t; k++) {
                  const std::uint32_t q = touched[k];
                  put_back(mirror[2 * q]);
                  mirror[2 * q] = 0;
                  mirror[2 * q + 1] = 0;
                  mirror[4096 + q] = 0;
            }
            chain_for_mirror.c09_outer_mirror_n_touched = 0;
      }
      if (last_appended != 0) slots.last_outer_noted = last_appended;

}
//// (at a flush, after the chunk's own reverse and before the cut of its outer nodes: (i) the adjoint the chunk gave the
////  node of a slot goes through that node's table onto the nodes it stands for, so no flushed var ever holds a partial
////  onto an old value of it; (ii) for each slot that still holds a vari of this chunk, one more reverse over the chunk,
////  the chunk's adjoints zeroed and seeded 1 at that vari, gives its partials onto the outer nodes the chunk read (their
////  adjoints read before and after, then restored); its new table is those partials plus (its partial onto the slot's
////  own node) times the node's old table, written into the buffer that is not the current one)
inline void c09_partials_of_the_slots(stan::math::ChainableStack::AutodiffStackStorage* const tape,
                                      const off_tls_aux_tables& aux) {

      slots_written_by_the_flushed_chunks& slots = slots_written_by_the_flushed_chunks_of_the_chain();
      if (slots.n_slots == 0) {
            slots.v4_ran = false;
            slots.v4_n_needed = 0;
            return;
      }
      if (the_workspace_is_sealed() == false) {
            c09_pre_grow_slot_vectors_before_seal(slots);
      }
      //// (cut G11s: the seeded passes below zero the vari stacks between them, not the adjoints of the
      ////  window's pool operations (kernels_on_numbers, closings) nor of replay records; so with pool operations in the
      ////  window, a second seed over the same cycle would read the first seed's adjoints there, a wrong row no test
      ////  sees. Until those are zeroed between passes, a second seed with pool operations stops by name.
      ////  Cut G11s v2: v3's pass reverses one cycle's part only, so a pool operation taken in an
      ////  earlier cycle and read in this one would be missed; such a window, or one with a replay record bound in it,
      ////  never takes v3, but the per-slot pass below, which spans the chunk, with its second-seed stop)
      const bool pool_operations_in_the_window = state_of_this_thread().taken > aux.c09_pool_at_open
                                                 || state_of_this_thread().clones_taken > aux.c09_clones_at_open
                                                 || aux.c09_replay_record_in_the_open_chunk;
      c09_settle_the_copies_of_the_slot_nodes(slots);
      //// (cut NL1 b: whether a seed reached an array of adjoints or an operation taken before the chunk (NL2's flag):
      ////  such a partial has no node for the slot's table, so the slot is marked and a later read of it stops by name.
      ////  Cut NB1: a seed's reach of a value of the nuisance block (a leaf of this chunk, harvested and set to 0 before
      ////  this pass) is no longer marked: each leaf the seed reached gives the slot's table the entry ((pos + 1) << 3) | 2
      ////  of its value, 2 mod 8, so never a vari's address, v3's odd tag or the marker, with the leaf's adjoint as its
      ////  partial, and the slot's node adds its share into the block's gradient at pos)
      nuisance_values_made_in_the_open_loop_chunk& leaves_of_the_chunk
          = ::nico::made_once_per_chain::object_made_once<nuisance_values_made_in_the_open_loop_chunk,
                                                          the_nuisance_values_made_in_the_open_loop_chunk>();
      stan::math::internal::nicostan_nuisance_block_t* const block_of_the_chunk
          = stan::math::internal::nicostan_nuisance_block_of_this_chain();
      const bool block_leaves_in_the_chunk = block_of_the_chunk != nullptr && block_of_the_chunk->gradient != nullptr
                                             && (leaves_of_the_chunk.n_values > 0 || leaves_of_the_chunk.lo < leaves_of_the_chunk.hi);
      stan::math::vari* const* const node_of_each_block_value
          = block_leaves_in_the_chunk ? block_of_the_chunk->nodes_by_value_on_the_main_tape.elements : nullptr;
      const int end_of_the_block_range
          = block_leaves_in_the_chunk
                ? std::min(leaves_of_the_chunk.hi, static_cast<int>(block_of_the_chunk->nodes_by_value_on_the_main_tape.count))
                : 0;
      for (Eigen::Index i = 0; i < slots.n_slots; i++) {
            if (slots.node[i] == 0) continue;
            c09_node_of_a_slot_vari* const n = reinterpret_cast<c09_node_of_a_slot_vari*>(slots.node[i]);
            //// (cut ZS1: a node of adjoint 0 is no longer skipped; stock adds 0 times each partial)
            for (Eigen::Index k = 0; k < n->count_; k++) {
                  const std::uintptr_t onto = n->node_store_->data()[n->first_ + k];
                  //// (cut NL1 b: a partial with no node in the table: the slot was read in a later chunk, so it stops)
                  if (__builtin_expect(onto == c09_entry_of_a_partial_with_no_node, 0)) {
                        never_run_unchunked("a slot read after its loop chunk depends on a value of the nuisance block or an"
                                            " array of adjoints (its partial has no node in the slot's table)",
                                            static_cast<long>(k));
                        continue;
                  }
                  //// (cut NB2 a: an entry of a fixed adjoint element its seed captured: the share added into it, as the slot
                  ////  node's chain adds it)
                  if (__builtin_expect((onto & 7U) == 4U, 0)) {
                        c09_add_into_a_captured_element(reinterpret_cast<double*>(onto & ~static_cast<std::uintptr_t>(7)),
                                                        n->adj_ * n->partial_store_->data()[n->first_ + k]);
                        continue;
                  }
                  //// (cut NB1: an entry of a value of the nuisance block: its share into the block's gradient at pos, zeroed
                  ////  first where first written, as the slot node's chain adds it)
                  if (__builtin_expect((onto & 7U) == 2U, 0)) {
                        if (block_of_the_chunk == nullptr || block_of_the_chunk->gradient == nullptr) {
                              never_run_unchunked("a slot's partial onto a value of the nuisance block, walked with no block",
                                                  static_cast<long>(k));
                              continue;
                        }
                        const std::size_t position = static_cast<std::size_t>(onto >> 3) - 1;
                        zero_the_nuisance_gradient_first_written(block_of_the_chunk->gradient + position, 1);
                        block_of_the_chunk->gradient[position] += n->adj_ * n->partial_store_->data()[n->first_ + k];
                        continue;
                  }
                  reinterpret_cast<stan::math::vari_value<double>*>(onto)->adj_
                      += n->adj_ * n->partial_store_->data()[n->first_ + k];
                  c09_note_outer_read(reinterpret_cast<const void*>(onto));
            }
            n->adj_ = 0.0;
      }
      //// (GEN-7b: once sealed, if v4 applies with zero carried reads, no duplicate written vari, BC1 clear, and no slot
      ////  still holds a vari in the open chunk window (union of c09_in_window and lies_in_the_numbers_since_with_aux),
      ////  zero slots need seeding and zero old tables are overwritten: keep slots.current intact and return in O(n_slots))
      if (the_workspace_is_sealed()
          && slots.n_log > 0 && slots.n_cycles > 0 && slots.v4_pays
          && (pool_operations_in_the_window == false)
          && ((block_leaves_in_the_chunk && leaves_of_the_chunk.lo < leaves_of_the_chunk.hi) == false)
          && slots.n_carried == 0
          && (slots.duplicate_vari_in_log == false)
          && (aux.c09_block_column_in_the_open_chunk == false)) {
            bool any_slot_live_in_window = false;
            const std::uintptr_t* const s_held_fast = slots.held.data();
            const std::uintptr_t* const s_slot_fast = slots.slot.data();
            for (Eigen::Index i = 0; i < slots.n_slots; i++) {
                  const std::uintptr_t h_i = s_held_fast[i];
                  if (h_i == 0) continue;
                  const std::uintptr_t now_i = *reinterpret_cast<const std::uintptr_t*>(s_slot_fast[i]);
                  if (now_i == h_i) {
                        const void* const ptr_i = reinterpret_cast<const void*>(now_i);
                        if (tape->memalloc_.c09_in_window(aux.c09_mem_cp, ptr_i)
                            || lies_in_the_numbers_since_with_aux(aux, aux.c09_mem_cp.numbers_evaluation,
                                                                  aux.c09_mem_cp.numbers_current,
                                                                  aux.c09_mem_cp.numbers_used,
                                                                  aux.c09_mem_cp.numbers_big_current,
                                                                  ptr_i)) {
                              any_slot_live_in_window = true;
                              break;
                        }
                  }
            }
            if (any_slot_live_in_window == false) {
                  std::uintptr_t* const s_made_fast = slots.made.data();
                  for (Eigen::Index i = 0; i < slots.n_slots; i++) {
                        s_made_fast[i] = 0;
                  }
                  slots.v4_ran = true;
                  slots.v4_n_needed = 0;
                  c09_flushes_by_v4().fetch_add(1, std::memory_order_relaxed);
                  return;
            }
      }
      //// (the outer nodes this chunk read, sorted, each once)
      outer_nodes_read_by_the_flushed_chunks& outer = outer_nodes_read_by_the_flushed_chunks_of_the_chain();
      Eigen::Index n_read = 0;
      for (Eigen::Index k = outer.first_of_the_chunk; k < outer.count; k++) {
            place_at_the_end(slots.chunk_nodes, n_read) = outer.nodes[k];
      }
      //// (cut SP3-WALK: a pool operation taken in the window may add straight into an operand node made
      ////  before the chunk (kernels_on_numbers' reverses, ~90 sites, not through add_into_the_operand*): each such node
      ////  is put in read[] here, so the seeded passes below save, harvest and put back its adjoint as any outer node's.
      ////  An array of adjoints with no node (cut_numbers_with_adjoints, SoA) has no place in the table: it stops by
      ////  name (B03 / G04). A held operation taken before the chunk stays G12s's stop. The last operand walked is kept
      ////  by its address, rows and stride (the walk covers o.vars[0, o.rows) whatever rows the operation reads of it), so
      ////  an operand every window operation reads in turn (a beta of a row loop) is walked once)
      //// (only when this chunk logged a write: a slot is seeded only when it holds a node of this window, which only a
      ////  write logged in this chunk gives it, so with none no seed runs and nothing is walked)
      if (pool_operations_in_the_window && slots.n_log > 0) {
            state_of_the_thread& st_of_the_walk = state_of_this_thread();
            const void* address_walked_last = nullptr;
            long rows_walked_last = -1;
            long stride_walked_last = -1;
            const auto walk_the_operands = [&](const operation& op_of_the_window) {
                  for (int j = 0; j < op_of_the_window.n_operands; j++) {
                        const operand& o = op_of_the_window.operands[j];
                        if (!has_adjoints(o) || o.kind == held_operation || o.kind == held_clone) continue;
                        if (o.kind == one_var) {
                              if (o.node != nullptr && !tape->memalloc_.c09_in_window(aux.c09_mem_cp, o.node)) {
                                    place_at_the_end(slots.chunk_nodes, n_read) = reinterpret_cast<std::uintptr_t>(o.node);
                              }
                              continue;
                        }
                        if ((o.kind == cut_vars || o.kind == small_vars) && o.vars != nullptr) {
                              //// (an operand whose rows are cut by chunks (a vector of N read whole or sliced) would make
                              ////  the walk N long at every flush. Cut SP3-SG: a gather by an
                              ////  index of one chunk's rows (theta[idx] in the loop) is walked at the rows its index
                              ////  names, the index operand's own integers as piece_04's kernel of an index reads them
                              ////  (never the per-call row lists); any other stops by name)
                              if (rows_are_cut(o.rows)) {
                                    const operand* const index_of_the_gather
                                        = op_of_the_window.n_operands == 2 ? &op_of_the_window.operands[1] : nullptr;
                                    const bool a_gather_by_an_index
                                        = j == 0 && index_of_the_gather != nullptr && !op_of_the_window.concatenates
                                          && op_of_the_window.multi_sources == 0
                                          && op_of_the_window.forward == &kernel_of_one_operand<values_of_an_index>::forward
                                          && !rows_are_cut(op_of_the_window.R)
                                          && (index_of_the_gather->kind == cut_integers || index_of_the_gather->kind == small_integers)
                                          && index_of_the_gather->integers != nullptr
                                          && index_of_the_gather->rows == op_of_the_window.R
                                          && index_of_the_gather->stride == 1 && index_of_the_gather->positions == nullptr;
                                    //// (cut SP3-SG2: or a one-chunk affine view (segment, head, tail, x[lo:hi]),
                                    ////  walked at first + r stride, its own operands[1].number and .stride, 0-based as
                                    ////  rows_of_an_affine_view reads them (piece_06))
                                    const bool a_view_of_a_range
                                        = !a_gather_by_an_index && j == 0 && index_of_the_gather != nullptr
                                          && op_of_the_window.gathers && op_of_the_window.source == 0
                                          && op_of_the_window.source_rows_of == &rows_of_an_affine_view
                                          && !op_of_the_window.concatenates && op_of_the_window.multi_sources == 0
                                          && !rows_are_cut(op_of_the_window.R);
                                    if (!a_gather_by_an_index && !a_view_of_a_range) {
                                          never_run_unchunked("a slot written in a loop chunk whose operation reads a vector made"
                                                              " before the chunk longer than a chunk (its nodes are not walked)",
                                                              o.rows);
                                          continue;
                                    }
                                    const long first_of_the_view
                                        = a_view_of_a_range ? static_cast<long>(index_of_the_gather->number) : 0;
                                    for (long r = 0; op_of_the_window.R > r; r++) {
                                          const long at = a_view_of_a_range
                                                              ? first_of_the_view + r * index_of_the_gather->stride + 1
                                                              : static_cast<long>(index_of_the_gather->integers[r]);
                                          if (at < 1 || at > o.rows) {
                                                never_run_unchunked("a slot written in a loop chunk whose gather reads an index out"
                                                                    " of its vector (its nodes are not walked)",
                                                                    at);
                                                continue;
                                          }
                                          const std::uintptr_t bits_of_the_row
                                              = o.vars[(at - 1) * o.stride].vi_.raw();
                                          if ((bits_of_the_row & 1U) != 0) {
                                                never_run_unchunked("a slot written in a loop chunk whose operation reads a value"
                                                                    " held as a handle (no node of it for the slot's table)",
                                                                    static_cast<long>(at));
                                                continue;
                                          }
                                          const void* const node_of_the_row = reinterpret_cast<const void*>(bits_of_the_row);
                                          if (node_of_the_row != nullptr
                                              && !tape->memalloc_.c09_in_window(aux.c09_mem_cp, node_of_the_row)) {
                                                place_at_the_end(slots.chunk_nodes, n_read) = bits_of_the_row;
                                          }
                                    }
                                    continue;
                              }
                              //// (the one-entry cache only for an operand walked whole: two gathers of the same long
                              ////  vector at different rows share its address, rows and stride)
                              const void* const address_of_the_operand = static_cast<const void*>(o.vars);
                              if (address_of_the_operand == address_walked_last && o.rows == rows_walked_last
                                  && o.stride == stride_walked_last) {
                                    continue;
                              }
                              address_walked_last = address_of_the_operand;
                              rows_walked_last = o.rows;
                              stride_walked_last = o.stride;
                              for (long row_of_the_operand = 0; o.rows > row_of_the_operand; row_of_the_operand++) {
                                    //// (the raw bits, so no handle is resolved here: a handle has no node yet and stops
                                    ////  by name)
                                    const std::uintptr_t bits_of_the_row = o.vars[row_of_the_operand * o.stride].vi_.raw();
                                    if ((bits_of_the_row & 1U) != 0) {
                                          never_run_unchunked("a slot written in a loop chunk whose operation reads a value"
                                                              " held as a handle (no node of it for the slot's table)",
                                                              row_of_the_operand);
                                    }
                                    const void* const node_of_the_row = reinterpret_cast<const void*>(bits_of_the_row);
                                    if (node_of_the_row != nullptr && !tape->memalloc_.c09_in_window(aux.c09_mem_cp, node_of_the_row)) {
                                          place_at_the_end(slots.chunk_nodes, n_read) = bits_of_the_row;
                                    }
                              }
                              continue;
                        }
                        if (o.kind == cut_numbers_with_adjoints || o.kind == cut_soa_vars || o.kind == small_soa_vars) {
                              continue;
                        }
                        never_run_unchunked("a slot written in a loop chunk whose operation adds into an array of adjoints"
                                            " made before the chunk (no node of it for the slot's table)",
                                            static_cast<long>(o.kind));
                  }
            };
            for (long p = aux.c09_pool_at_open; p < st_of_the_walk.taken; p++) {
                  walk_the_operands(st_of_the_walk.pool[p]);
            }
            for (long p = aux.c09_clones_at_open; p < st_of_the_walk.clones_taken; p++) {
                  walk_the_operands(st_of_the_walk.clones[p]);
            }
      }
      std::uintptr_t* const read = slots.chunk_nodes.data();
      if (n_read > 1) {
            int bad = 0;
            for (Eigen::Index k = 1; k < n_read; k++) {
                  if (read[k] <= read[k - 1]) {
                        bad++;
                        if (bad > 10) break;
                  }
            }
            if (bad == 0) {
                  //// (already strictly increasing and distinct)
            } else if (bad <= 10) {
                  //// (nearly sorted: bounded insertion sort keeps O(n) for 1..few out-of-order slot/scalar nodes
                  ////  and guarantees O(n log n) worst case via shift_limit fallback to std::sort)
                  bool sorted_in_budget = true;
                  Eigen::Index shifts = 0;
                  const Eigen::Index shift_limit = 6 * n_read;
                  for (Eigen::Index k = 1; k < n_read; k++) {
                        if (read[k] < read[k - 1]) {
                              const std::uintptr_t key = read[k];
                              Eigen::Index j = k;
                              while (j > 0 && read[j - 1] > key) {
                                    read[j] = read[j - 1];
                                    j--;
                                    shifts++;
                              }
                              read[j] = key;
                              if (shifts > shift_limit) {
                                    sorted_in_budget = false;
                                    break;
                              }
                        }
                  }
                  if (!sorted_in_budget) {
                        std::sort(read, read + n_read);
                  }
                  n_read = static_cast<Eigen::Index>(std::unique(read, read + n_read) - read);
            } else {
                  bool strict_dec = true;
                  for (Eigen::Index k = 1; k < n_read; k++) {
                        if (read[k] >= read[k - 1]) {
                              strict_dec = false;
                              break;
                        }
                  }
                  if (strict_dec) {
                        std::reverse(read, read + n_read);
                  } else {
                        std::sort(read, read + n_read);
                        n_read = static_cast<Eigen::Index>(std::unique(read, read + n_read) - read);
                  }
            }
      }
      //// (its first growth is to the entries one chunk can hold, so it grows once, in the set-up gradient)
      if (slots.outer_adjoints.size() < n_read) {
            const std::size_t bytes_of_a_chunk = c09_chunk_budget_bytes();
            slots.outer_adjoints.grow_keeping(std::max<Eigen::Index>(n_read,
                                                                     bytes_of_a_chunk == static_cast<std::size_t>(-1)
                                                                         ? 0
                                                                         : static_cast<Eigen::Index>(bytes_of_a_chunk / sizeof(stan::math::vari))));
      }
      //// (which read node is the node of a slot, not shared: the same for every written slot, as no node and no shared
      ////  mark changes in this function, so found once, at the first written slot, not once for each)
      bool slots_of_the_reads_found = false;
      const int next = 1 - slots.current;
      slots.n_table[next] = 0;
      //// (every slot's place in the current tables, before this flush moves any of them into the next ones)
      for (Eigen::Index i = 0; i < slots.n_slots; i++) {
            slots.old_first[i] = slots.first[i];
            slots.old_count[i] = slots.count[i];
      }
      const std::size_t cur_vs = tape->var_stack_.size();
      const std::size_t cur_vn = tape->var_nochain_stack_.size();
      //// (v3: a chunk that wrote elements of buffers made before it, and wrote no frame local: each written element's
      ////  partials from one reverse of its own cycle, onto the outer nodes its cycle read and, through one entry each,
      ////  onto the nodes of the earlier elements it read (a chain, never expanded); exact by the leak scan at the end,
      ////  and any case it does not cover (a frame local written, an unshared node of a slot read, a carried read that
      ////  is not an earlier element's last write, any adjoint left below a cycle) goes the way below, as today)
      bool done_by_v3 = false;
      slots.v4_ran = false;
      slots.v4_n_needed = 0;
      //// (v4: any chunk that wrote slots, element or frame, takes the pass over its writes; a written slot need only be
      ////  held by its last write)
      //// (cut G11s v2: never with pool operations or a replay record in the window)
      //// (cut NL1 b: and never with block leaves of this chunk: v3 zeroes one cycle's part between seeds, so a leaf of
      ////  another cycle keeps an adjoint and the leaf test could not tell this seed's reach; the per-slot pass tests it.
      ////  Cut NB1 b: now only while the chunk's bulk range is open: a bulk read's leaves are not in the list, so no cycle
      ////  could name them; the list's leaves are walked by their own cycle's writes below, and the leak scan sends a leaf
      ////  read again in a later cycle the way below)
      //// (GEN-5a: persistent per-chain 128-slot L1d-resident open-addressed vptr -> vari_value<double> offset cache,
      ////  backed by slots.vptr_cache (256 uintptr_t pre-allocated and zero-filled once pre-seal); falls back cleanly
      ////  to dynamic_cast if tbl == nullptr, vt == 0, or table reaches 96 entries)
      struct scalar_vptr_cache {
            static_assert(sizeof(std::uintptr_t) == sizeof(std::ptrdiff_t),
                          "c09 vptr_cache requires uintptr_t and ptrdiff_t to have equal size");
            enum : std::ptrdiff_t { k_non_scalar = std::numeric_limits<std::ptrdiff_t>::min() };
            std::uintptr_t* tbl;
            Eigen::Index* count_ptr;
            __attribute__((noinline, cold)) static std::ptrdiff_t resolve_dynamic(const stan::math::vari_base* const vb) noexcept {
                  const stan::math::vari_value<double>* const sv
                      = dynamic_cast<const stan::math::vari_value<double>*>(vb);
                  return sv != nullptr ? (reinterpret_cast<const char*>(sv) - reinterpret_cast<const char*>(vb))
                                       : k_non_scalar;
            }
            __attribute__((noinline, cold)) std::ptrdiff_t resolve_miss(const stan::math::vari_base* const vb,
                                                                        const std::uintptr_t vt,
                                                                        const std::size_t idx) noexcept {
                  for (std::uint32_t step = 0U; step < 128U; step++) {
                        const std::size_t place = (idx + static_cast<std::size_t>(step)) & 127U;
                        const std::uintptr_t key = tbl[2 * place];
                        if (key == vt) {
                              return static_cast<std::ptrdiff_t>(tbl[2 * place + 1]);
                        }
                        if (key == 0) {
                              const std::ptrdiff_t off = resolve_dynamic(vb);
                              if (*count_ptr < 96) {
                                    tbl[2 * place] = vt;
                                    tbl[2 * place + 1] = static_cast<std::uintptr_t>(off);
                                    (*count_ptr)++;
                              }
                              return off;
                        }
                  }
                  return resolve_dynamic(vb);
            }
            __attribute__((always_inline)) inline std::ptrdiff_t lookup_off(const stan::math::vari_base* const vb) noexcept {
                  const std::uintptr_t vt = reinterpret_cast<std::uintptr_t>(*reinterpret_cast<const void* const*>(vb));
                  if (__builtin_expect(tbl != nullptr && vt != 0, 1)) {
                        const std::size_t idx
                            = static_cast<std::size_t>((static_cast<std::uint64_t>(vt >> 3) * 0x9E3779B97F4A7C15ULL) >> 57);
                        if (__builtin_expect(tbl[2 * idx] == vt, 1)) {
                              return static_cast<std::ptrdiff_t>(tbl[2 * idx + 1]);
                        }
                        return resolve_miss(vb, vt, idx);
                  }
                  return resolve_dynamic(vb);
            }
            __attribute__((always_inline)) inline void zero_adjoint(stan::math::vari_base* const vb) noexcept {
                  const std::ptrdiff_t off = lookup_off(vb);
                  if (__builtin_expect(off != k_non_scalar, 1)) {
                        char* const sv_bytes = reinterpret_cast<char*>(vb) + off;
                        reinterpret_cast<stan::math::vari_value<double>*>(sv_bytes)->adj_ = 0.0;
                  } else {
                        vb->set_zero_adjoint();
                  }
            }
            __attribute__((always_inline)) inline bool has_nonzero_scalar_adj(const stan::math::vari_base* const vb) noexcept {
                  if (vb == nullptr) return false;
                  const std::ptrdiff_t off = lookup_off(vb);
                  if (__builtin_expect(off == k_non_scalar, 0)) return false;
                  const char* const sv_bytes = reinterpret_cast<const char*>(vb) + off;
                  return reinterpret_cast<const stan::math::vari_value<double>*>(sv_bytes)->adj_ != 0.0;
            }
      };
      scalar_vptr_cache vptr_cache{slots.vptr_cache.size() >= 256 ? slots.vptr_cache.data() : nullptr,
                                   &slots.vptr_cache_count};
      if (slots.n_log > 0 && slots.n_cycles > 0 && slots.v4_pays && !pool_operations_in_the_window
          && !(block_leaves_in_the_chunk && leaves_of_the_chunk.lo < leaves_of_the_chunk.hi)) {
            const std::uintptr_t none = ~static_cast<std::uintptr_t>(0);
            done_by_v3 = true;
            if (slots.last_log_of_slot.size() < slots.n_slots) {
                  slots.last_log_of_slot.grow_keeping(slots.n_slots);
            }
            for (Eigen::Index i = 0; i < slots.n_slots; i++) {
                  slots.last_log_of_slot[i] = none;
            }
            for (Eigen::Index w = 0; w < slots.n_log; w++) {
                  slots.last_log_of_slot[static_cast<Eigen::Index>(slots.log_slot[w])] = static_cast<std::uintptr_t>(w);
            }
            for (Eigen::Index i = 0; i < slots.n_slots && done_by_v3; i++) {
                  const std::uintptr_t now = slots.held[i] != 0 ? *reinterpret_cast<const std::uintptr_t*>(slots.slot[i]) : 0;
                  const bool written = slots.held[i] != 0 && now == slots.held[i]
                                       && tape->memalloc_.c09_in_window(aux.c09_mem_cp, reinterpret_cast<const void*>(now));
                  if (written
                      && (slots.last_log_of_slot[i] == none
                          || slots.log_held[static_cast<Eigen::Index>(slots.last_log_of_slot[i])] != now)) {
                        done_by_v3 = false;
                  }
            }
            if (done_by_v3) {
                  //// (each first grown to the entries one chunk can hold, so each grows once, in the set-up gradient)
                  const std::size_t bytes_of_a_chunk = c09_chunk_budget_bytes();
                  const Eigen::Index writes_to_hold = std::max<Eigen::Index>(slots.n_log,
                                                                             bytes_of_a_chunk == static_cast<std::size_t>(-1)
                                                                                 ? 0
                                                                                 : static_cast<Eigen::Index>(bytes_of_a_chunk / sizeof(stan::math::vari)));
                  if (slots.write_first.size() < slots.n_log) slots.write_first.grow_keeping(writes_to_hold);
                  if (slots.write_count.size() < slots.n_log) slots.write_count.grow_keeping(writes_to_hold);
                  if (slots.write_value.size() < slots.n_log) slots.write_value.grow_keeping(writes_to_hold);
                  if (slots.write_needed.size() < slots.n_log) slots.write_needed.grow_keeping(writes_to_hold);
                  if (slots.write_node.size() < slots.n_log) slots.write_node.grow_keeping(writes_to_hold);
                  std::uintptr_t* const write_needed_data = slots.write_needed.data();
                  std::uintptr_t* const write_first_data = slots.write_first.data();
                  std::uintptr_t* const write_count_data = slots.write_count.data();
                  double* const write_value_data = slots.write_value.data();
                  std::uintptr_t* const write_node_init = slots.write_node.data();
                  if (slots.n_log > 0) {
                        std::memset(write_needed_data, 0, static_cast<std::size_t>(slots.n_log) * sizeof(std::uintptr_t));
                        std::memset(write_node_init, 0, static_cast<std::size_t>(slots.n_log) * sizeof(std::uintptr_t));
                  }
                  //// (GEN-4b + GEN-5b + GEN-7b: with zero carried reads and no duplicate written vari in the log, no write
                  ////  can depend on an earlier write, so the exact set of needed writes is known up front; v4_needed_count
                  ////  counts exact 0 -> 1 transitions of write_needed_data[w] & 1U)
                  const bool skip_unneeded_writes = (slots.n_carried == 0) && (slots.duplicate_vari_in_log == false);
                  Eigen::Index n_live_writes = 0;
                  Eigen::Index v4_needed_count = 0;
                  if (skip_unneeded_writes) {
                        for (Eigen::Index i = 0; i < slots.n_slots; i++) {
                              const std::uintptr_t last_w = slots.last_log_of_slot[i];
                              if (last_w == none || slots.held[i] == 0) continue;
                              const std::uintptr_t now_i = *reinterpret_cast<const std::uintptr_t*>(slots.slot[i]);
                              if (now_i == slots.held[i]
                                  && (tape->memalloc_.c09_arena_in_window(aux.c09_mem_cp, reinterpret_cast<const void*>(now_i))
                                      || lies_in_the_numbers_since_with_aux(aux, aux.c09_mem_cp.numbers_evaluation,
                                                                            aux.c09_mem_cp.numbers_current,
                                                                            aux.c09_mem_cp.numbers_used,
                                                                            aux.c09_mem_cp.numbers_big_current,
                                                                            reinterpret_cast<const void*>(now_i)))) {
                                    const Eigen::Index lw = static_cast<Eigen::Index>(last_w);
                                    if ((write_needed_data[lw] & 1U) == 0) {
                                          write_needed_data[lw] |= 1U;
                                          v4_needed_count++;
                                    }
                                    n_live_writes++;
                              }
                        }
                  }
                  const bool zero_live_writes_fast_path
                      = skip_unneeded_writes && (n_live_writes == 0) && (aux.c09_block_column_in_the_open_chunk == false);
                  if (zero_live_writes_fast_path == false) {
                  const bool use_hash_maker = (slots.duplicate_vari_in_log == false) && (slots.vari_places > 0);
                  if (use_hash_maker == false) {
                        //// (its first growth is to the entries one chunk can hold, so it grows once, in the set-up gradient)
                        if (slots.log_order.size() < slots.n_log) {
                              slots.log_order.grow_keeping(writes_to_hold);
                        }
                        std::uintptr_t* const order = slots.log_order.data();
                        for (Eigen::Index w = 0; w < slots.n_log; w++) {
                              order[w] = static_cast<std::uintptr_t>(w);
                        }
                        const std::uintptr_t* const log_held_sort_ptr = slots.log_held.data();
                        std::sort(order, order + slots.n_log, [log_held_sort_ptr](const std::uintptr_t a, const std::uintptr_t b) {
                              return log_held_sort_ptr[static_cast<Eigen::Index>(a)] < log_held_sort_ptr[static_cast<Eigen::Index>(b)];
                        });
                  }
                  //// (the outer nodes' adjoints kept and set to zero, so each cycle's partials are read as they stand; the
                  ////  chunk's part of both stacks zeroed once)
                  for (Eigen::Index k = 0; k < n_read; k++) {
                        stan::math::vari_value<double>* const o = reinterpret_cast<stan::math::vari_value<double>*>(read[k]);
                        slots.outer_adjoints[k] = o->adj_;
                        o->adj_ = 0.0;
                  }
                  stan::math::vari_base* const* const init_vs_data = tape->var_stack_.data();
                  for (std::size_t r = aux.c09_mark_vs; r < cur_vs; r++) {
                        vptr_cache.zero_adjoint(init_vs_data[r]);
                  }
                  stan::math::vari_base* const* const init_vn_data = tape->var_nochain_stack_.data();
                  for (std::size_t r = aux.c09_mark_vn; r < cur_vn; r++) {
                        vptr_cache.zero_adjoint(init_vn_data[r]);
                  }
                  //// (the places of a cycle's part of a list: from its first place to the next cycle's first, or the end;
                  ////  the ends from one pass over the cycles, so each part is O(1))
                  c09_ends_of_the_parts_of_the_cycles(slots, outer.count);
                  const auto part_of = [none](const ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1>& lo,
                                              const ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1>& hi,
                                              const Eigen::Index c, Eigen::Index& from, Eigen::Index& to) {
                        from = 0;
                        to = 0;
                        if (lo[c] == none) return;
                        from = static_cast<Eigen::Index>(lo[c]);
                        to = static_cast<Eigen::Index>(hi[c]);
                  };
                  //// (v4: the pass over the writes, in log order, which is rising stack order (a write of a nested scope
                  ////  escapes the chunk, K8): a reverse only reaches below its write, so a leak lands in a cycle already
                  ////  reversed and zeroed, or outside every cycle, and the end scan sees it. Each write's own-cycle
                  ////  reverse, to its own stack size, gives its partials onto the outer nodes its cycle read and, one
                  ////  entry each tagged with a write's index ((e << 1) | 1), onto the writes that made the earlier varis
                  ////  it read or copied. Bit 2 of write_needed: the write's own reverse reached its vari; bit 1: needed)
                  //// (the write that made vari v, before write w: O(1) via log_held[w - 1] / vari_table when every
                  ////  written vari in the chunk is unique; else earliest e < w via sorted log_order)
                  struct maker_lookup {
                        const slots_written_by_the_flushed_chunks& slots_ref;
                        const std::uintptr_t* log_held_ptr;
                        const std::uintptr_t* write_needed_ptr;
                        const std::uintptr_t* vari_table_ptr;
                        const std::uint64_t vari_mask;
                        const int vari_shift;
                        const std::uintptr_t vari_gen_u;
                        const bool use_hash;
                        inline Eigen::Index operator()(const std::uintptr_t v, const Eigen::Index w) const noexcept {
                              if (use_hash) {
                                    if (w > 0 && log_held_ptr[w - 1] == v) {
                                          return (write_needed_ptr[w - 1] & 2U) != 0 ? (w - 1) : -1;
                                    }
                                    for (std::uint64_t place = (static_cast<std::uint64_t>(v >> 3) * 0x9E3779B97F4A7C15ULL) >> vari_shift;
                                         (vari_table_ptr[2 * place + 1] >> 32) == vari_gen_u;
                                         place = (place + 1U) & vari_mask) {
                                          if (vari_table_ptr[2 * place] == v) {
                                                const Eigen::Index e = static_cast<Eigen::Index>(vari_table_ptr[2 * place + 1] & 0xFFFFFFFFULL) - 1;
                                                if (e >= 0 && e < w && (write_needed_ptr[e] & 2U) != 0) return e;
                                                return -1;
                                          }
                                    }
                                    return -1;
                              }
                              const std::uintptr_t* const order = slots_ref.log_order.data();
                              const std::uintptr_t* lo = order;
                              const std::uintptr_t* hi = order + slots_ref.n_log;
                              while (lo < hi) {
                                    const std::uintptr_t* const mid = lo + (hi - lo) / 2;
                                    if (log_held_ptr[static_cast<Eigen::Index>(*mid)] < v) {
                                          lo = mid + 1;
                                    } else {
                                          hi = mid;
                                    }
                              }
                              Eigen::Index earliest = -1;
                              for (const std::uintptr_t* e = lo;
                                   e < order + slots_ref.n_log && log_held_ptr[static_cast<Eigen::Index>(*e)] == v;
                                   e++) {
                                    const Eigen::Index at = static_cast<Eigen::Index>(*e);
                                    if (at < w && (earliest < 0 || at < earliest)) earliest = at;
                              }
                              if (earliest >= 0 && (write_needed_ptr[earliest] & 2U) == 0) earliest = -1;
                              return earliest;
                        }
                  };
                  const maker_lookup maker_of{slots,
                                              slots.log_held.data(),
                                              slots.write_needed.data(),
                                              slots.vari_table.data(),
                                              slots.vari_places > 0 ? static_cast<std::uint64_t>(slots.vari_places) - 1U : 0U,
                                              slots.vari_shift,
                                              static_cast<std::uintptr_t>(slots.vari_gen),
                                              use_hash_maker};
                  if (slots.n_log > 0 && aux.c09_block_column_in_the_open_chunk) {
                        //// (cut BC1: a column of the nuisance block a function run by chunks read in this chunk has no
                        ////  node, and its record adds straight into the block's gradient: this reverse, seeded at a slot,
                        ////  would add there as well as the flush's own, and the slot's table would miss the column, a
                        ////  wrong gradient no test sees, so it stops by name (B03 / G04) before the seed)
                        never_run_unchunked("a slot written in a loop chunk whose function run by chunks reads a"
                                            " column of the nuisance block (the column has no node yet)",
                                            static_cast<long>(slots.n_log));
                  }
                  off_tls_aux_tables& mut_aux = off_tls_aux();
                  const long eval_id_now = state_of_this_thread().evaluations;
                  stan::math::vari_base* const* const vs_data = tape->var_stack_.data();
                  stan::math::vari_base* const* const vn_data = tape->var_nochain_stack_.data();
                  const std::uintptr_t* const log_held_data = slots.log_held.data();
                  const std::uintptr_t* const log_cycle_data = slots.log_cycle.data();
                  const std::uintptr_t* const log_stack_data = slots.log_stack.data();
                  const std::uintptr_t* const log_constant_data = slots.log_constant.data();
                  const std::uintptr_t* const cycle_vs_data = slots.cycle_vs.data();
                  const std::uintptr_t* const cycle_vn_data = slots.cycle_vn.data();
                  const std::uintptr_t* const cycle_reads_lo_data = slots.cycle_reads_lo.data();
                  const std::uintptr_t* const cycle_reads_hi_data = slots.cycle_reads_hi.data();
                  const std::uintptr_t* const cycle_carried_lo_data = slots.cycle_carried_lo.data();
                  const std::uintptr_t* const cycle_carried_hi_data = slots.cycle_carried_hi.data();
                  const std::uintptr_t* const cycle_leaves_data = slots.cycle_leaves.data();
                  const std::uintptr_t* const outer_nodes_data = outer.nodes.data();
                  const std::uintptr_t* const carried_reads_data = slots.carried_reads.data();
                  for (Eigen::Index w = 0; w < slots.n_log && done_by_v3; w++) {
                        if (skip_unneeded_writes && (write_needed_data[w] & 1U) == 0) {
                              write_first_data[w] = 0;
                              write_count_data[w] = 0;
                              write_value_data[w] = 0.0;
                              continue;
                        }
                        const std::uintptr_t now = log_held_data[w];
                        const Eigen::Index c = static_cast<Eigen::Index>(log_cycle_data[w]);
                        const std::size_t vs_lo = std::max(aux.c09_mark_vs, static_cast<std::size_t>(cycle_vs_data[c]));
                        const std::size_t vs_hi
                            = std::min(cur_vs, std::max(vs_lo, static_cast<std::size_t>(log_stack_data[w])));
                        const std::size_t vn_lo = std::max(aux.c09_mark_vn, static_cast<std::size_t>(cycle_vn_data[c]));
                        const std::size_t vn_hi
                            = c + 1 < slots.n_cycles ? std::min(cur_vn, static_cast<std::size_t>(cycle_vn_data[c + 1])) : cur_vn;
                        stan::math::vari_value<double>* const held = reinterpret_cast<stan::math::vari_value<double>*>(now);
                        //// (cut G12s: the pass marked by its evaluation, hoisted mut_aux and eval_id_now)
                        mut_aux.c09_seeded_pass_reached_an_array = false;
                        //// (cut NB2 a: this seed's captures start empty)
                        slots.n_captured = 0;
                        mut_aux.c09_seeded_pass_of_the_evaluation = eval_id_now;
                        held->adj_ = 1.0;
                        //// (whether the reverse reaches the held vari: it does not when the write was a copy of a vari
                        ////  made before its cycle (y[i] = y[i - 1], or an outer node), taken after the reads below)
                        bool held_reached = false;
                        const stan::math::vari_base* const held_base = static_cast<const stan::math::vari_base*>(held);
                        for (std::size_t r = vs_hi; r-- > vs_lo;) {
                              stan::math::vari_base* const vb = vs_data[r];
                              if (vb == held_base) held_reached = true;
                              vb->chain();
                        }
                        mut_aux.c09_seeded_pass_of_the_evaluation = -1;
                        if (held_reached) write_needed_data[w] |= 2U;
                        //// (cut NL1 b: a v3 seed that reached a row of the block or an array of adjoints has a partial
                        ////  with no node: the per-slot pass takes the chunk, which marks the slot)
                        //// (cut NB2 a: a seed that captured an add into a fixed adjoint element also goes to the per-slot
                        ////  pass, which merges the captures into the slot's table; v3's walk has no place for them)
                        if (mut_aux.c09_seeded_pass_reached_an_array || slots.n_captured > 0) done_by_v3 = false;
                        const Eigen::Index new_first = slots.n_table[next];
                        if (done_by_v3) {
                              const Eigen::Index reads_from
                                  = cycle_reads_lo_data[c] != none ? static_cast<Eigen::Index>(cycle_reads_lo_data[c]) : 0;
                              const Eigen::Index reads_to
                                  = cycle_reads_lo_data[c] != none ? static_cast<Eigen::Index>(cycle_reads_hi_data[c]) : 0;
                              const Eigen::Index carried_from
                                  = cycle_carried_lo_data[c] != none ? static_cast<Eigen::Index>(cycle_carried_lo_data[c]) : 0;
                              const Eigen::Index carried_to
                                  = cycle_carried_lo_data[c] != none ? static_cast<Eigen::Index>(cycle_carried_hi_data[c]) : 0;
                              const Eigen::Index leaves_from
                                  = block_leaves_in_the_chunk ? static_cast<Eigen::Index>(cycle_leaves_data[c]) : 0;
                              const Eigen::Index leaves_to
                                  = block_leaves_in_the_chunk
                                        ? (c + 1 < slots.n_cycles
                                               ? static_cast<Eigen::Index>(cycle_leaves_data[c + 1])
                                               : leaves_of_the_chunk.n_values)
                                        : 0;
                              const Eigen::Index max_add
                                  = (reads_to - reads_from) + (carried_to - carried_from) + 1 + (leaves_to - leaves_from);
                              const Eigen::Index need_cap = new_first + max_add;
                              if (__builtin_expect(need_cap > slots.table_nodes[next].size()
                                                       || need_cap > slots.table_partials[next].size(),
                                                   0)) {
                                    const Eigen::Index grow_to
                                        = std::max<Eigen::Index>(need_cap, 2 * std::max<Eigen::Index>(slots.table_nodes[next].size(), 1));
                                    if (need_cap > slots.table_nodes[next].size()) slots.table_nodes[next].grow_keeping(grow_to);
                                    if (need_cap > slots.table_partials[next].size()) slots.table_partials[next].grow_keeping(grow_to);
                              }
                              std::uintptr_t* const tn_ptr = slots.table_nodes[next].data();
                              double* const tp_ptr = slots.table_partials[next].data();
                              Eigen::Index pos = new_first;
                              //// (onto the outer nodes its cycle read: each once, its adjoint read then set back to zero; an
                              ////  unshared node of a live slot (rebuilt in place by a flush) is left to the way below)
                              for (Eigen::Index k = reads_from; k < reads_to; k++) {
                                    const std::uintptr_t node_bits = outer_nodes_data[k];
                                    stan::math::vari_value<double>* const o
                                        = reinterpret_cast<stan::math::vari_value<double>*>(node_bits);
                                    //// (cut ZS1: a read of adjoint 0 is no longer skipped)
                                    tn_ptr[pos] = node_bits;
                                    tp_ptr[pos] = o->adj_;
                                    pos++;
                                    o->adj_ = 0.0;
                              }
                              //// (onto the node of each earlier element its cycle read: the write whose held vari it is, found
                              ////  in the log by address, the last write of an element slot written before this one; one entry,
                              ////  its slot's index tagged, set to that slot's node when the nodes are made)
                              for (Eigen::Index k = carried_from; k < carried_to; k++) {
                                    const std::uintptr_t carried_bits = carried_reads_data[k];
                                    stan::math::vari_value<double>* const v
                                        = reinterpret_cast<stan::math::vari_value<double>*>(carried_bits);
                                    //// (cut ZS1: a carried read of adjoint 0 is no longer skipped)
                                    const Eigen::Index from_write = maker_of(carried_bits, w);
                                    if (from_write < 0) {
                                          done_by_v3 = false;
                                          break;
                                    }
                                    tn_ptr[pos] = (static_cast<std::uintptr_t>(from_write) << 1) | 1U;
                                    tp_ptr[pos] = v->adj_;
                                    pos++;
                                    v->adj_ = 0.0;
                              }
                              //// (a copy: the held vari was made before its cycle, so the reverse did not reach it and its seed
                              ////  is still on it (less what the reads above took, when it was also read). It is a vari of the
                              ////  chunk (a written slot's vari is in the window), so it is an earlier element's last write: one
                              ////  entry of what is left, tagged to that slot; a constant (no inputs) needs none; any other goes
                              ////  the way below. A copy of an outer node is not a write of the chunk and keeps that node)
                              if (done_by_v3 && !held_reached && held->adj_ != 0.0 && log_constant_data[w] == 0) {
                                    const Eigen::Index from_write = maker_of(now, w);
                                    if (from_write < 0) {
                                          done_by_v3 = false;
                                    } else {
                                          tn_ptr[pos] = (static_cast<std::uintptr_t>(from_write) << 1) | 1U;
                                          tp_ptr[pos] = held->adj_;
                                          pos++;
                                    }
                              }
                              //// (cut NB1 b: onto the values of the nuisance block this write's own cycle made leaves for, read
                              ////  alone (the chunk's list from the cycle's first place to the next cycle's, or the list's end): each
                              ////  leaf with an adjoint gives one entry of its value, ((v + 1) << 3) | 2, its adjoint the partial, in
                              ////  this write's run; the zeroing below clears the leaves as before. A leaf of an earlier cycle read
                              ////  again keeps its adjoint, walked by no cycle, and the leak scan sends the flush the way below)
                              if (done_by_v3 && leaves_from < leaves_to) {
                                    const std::uintptr_t* const leaf_vals_ptr = leaves_of_the_chunk.values.data();
                                    for (Eigen::Index k = leaves_from; k < leaves_to; k++) {
                                          const std::uintptr_t value = leaf_vals_ptr[k];
                                          const stan::math::vari* const leaf = node_of_each_block_value[static_cast<std::size_t>(value)];
                                          //// (cut ZS1: a leaf of adjoint 0 is no longer skipped; one with no node still is)
                                          if (leaf == nullptr) continue;
                                          tn_ptr[pos] = ((value + 1) << 3) | 2U;
                                          tp_ptr[pos] = leaf->adj_;
                                          pos++;
                                    }
                              }
                              slots.n_table[next] = pos;
                        }
                        //// (its own cycle zeroed again on both stacks, so only a true leak is left below a cycle)
                        held->adj_ = 0.0;
                        for (std::size_t r = vs_lo; r < vs_hi; r++) {
                              vptr_cache.zero_adjoint(vs_data[r]);
                        }
                        for (std::size_t r = vn_lo; r < vn_hi; r++) {
                              vptr_cache.zero_adjoint(vn_data[r]);
                        }
                        write_first_data[w] = static_cast<std::uintptr_t>(new_first);
                        write_count_data[w] = static_cast<std::uintptr_t>(slots.n_table[next] - new_first);
                        write_value_data[w] = held->val_;
                  }
                  //// (needed-ness, backward (#2): a written slot's last write is needed, and so is every write a needed
                  ////  write's entry names; from the last write down, so an entry is followed only from a write already
                  ////  known to be needed, and a write named only by unneeded ones gets no node; skipped under GEN-5b when
                  ////  skip_unneeded_writes already marked the exact final set and no tagged inter-write edges exist)
                  if (done_by_v3 && skip_unneeded_writes == false) {
                        std::uintptr_t* const write_needed_ptr = slots.write_needed.data();
                        const std::uintptr_t* const write_first_ptr = slots.write_first.data();
                        const std::uintptr_t* const write_count_ptr = slots.write_count.data();
                        const std::uintptr_t* const table_nodes_ptr = slots.table_nodes[next].data();
                        for (Eigen::Index i = 0; i < slots.n_slots; i++) {
                              const std::uintptr_t last_w = slots.last_log_of_slot[i];
                              if (last_w == none || slots.held[i] == 0) continue;
                              const std::uintptr_t now = *reinterpret_cast<const std::uintptr_t*>(slots.slot[i]);
                              if (now == slots.held[i]
                                  && (tape->memalloc_.c09_arena_in_window(aux.c09_mem_cp, reinterpret_cast<const void*>(now))
                                      || lies_in_the_numbers_since_with_aux(aux, aux.c09_mem_cp.numbers_evaluation,
                                                                            aux.c09_mem_cp.numbers_current,
                                                                            aux.c09_mem_cp.numbers_used,
                                                                            aux.c09_mem_cp.numbers_big_current,
                                                                            reinterpret_cast<const void*>(now)))) {
                                    const Eigen::Index lw = static_cast<Eigen::Index>(last_w);
                                    if ((write_needed_ptr[lw] & 1U) == 0) {
                                          write_needed_ptr[lw] |= 1U;
                                          v4_needed_count++;
                                    }
                              }
                        }
                        for (Eigen::Index w = slots.n_log; w-- > 0;) {
                              if ((write_needed_ptr[w] & 1U) == 0) continue;
                              const Eigen::Index first_of_w = static_cast<Eigen::Index>(write_first_ptr[w]);
                              const Eigen::Index count_of_w = static_cast<Eigen::Index>(write_count_ptr[w]);
                              for (Eigen::Index k = 0; k < count_of_w; k++) {
                                    const std::uintptr_t entry = table_nodes_ptr[first_of_w + k];
                                    if ((entry & 1U) != 0) {
                                          const Eigen::Index dep_w = static_cast<Eigen::Index>(entry >> 1);
                                          if ((write_needed_ptr[dep_w] & 1U) == 0) {
                                                write_needed_ptr[dep_w] |= 1U;
                                                v4_needed_count++;
                                          }
                                    }
                              }
                        }
                  }
                  }
                  //// (the slots: a written one takes its last write's part, value and made mark; any other carries its
                  ////  table into the next buffer as it is, its node pointed there after the flush)
                  if (done_by_v3) {
                        const std::uintptr_t* const s_held_ptr = slots.held.data();
                        const std::uintptr_t* const s_slot_ptr = slots.slot.data();
                        const std::uintptr_t* const s_last_log_ptr = slots.last_log_of_slot.data();
                        std::uintptr_t* const s_first_ptr = slots.first.data();
                        std::uintptr_t* const s_count_ptr = slots.count.data();
                        double* const s_value_ptr = slots.value.data();
                        std::uintptr_t* const s_made_ptr = slots.made.data();
                        for (Eigen::Index i = 0; i < slots.n_slots; i++) {
                              const std::uintptr_t h_i = s_held_ptr[i];
                              const std::uintptr_t now = h_i != 0 ? *reinterpret_cast<const std::uintptr_t*>(s_slot_ptr[i]) : 0;
                              const bool written = h_i != 0 && now == h_i
                                                   && tape->memalloc_.c09_in_window(aux.c09_mem_cp, reinterpret_cast<const void*>(now));
                              if (written == false) {
                                    const Eigen::Index old_first = static_cast<Eigen::Index>(s_first_ptr[i]);
                                    const Eigen::Index old_count = static_cast<Eigen::Index>(s_count_ptr[i]);
                                    const Eigen::Index new_first = slots.n_table[next];
                                    if (old_count > 0) {
                                          const Eigen::Index need_carry = new_first + old_count;
                                          if (__builtin_expect(need_carry > slots.table_nodes[next].size()
                                                                   || need_carry > slots.table_partials[next].size(),
                                                               0)) {
                                                const Eigen::Index grow_carry
                                                    = std::max<Eigen::Index>(need_carry,
                                                                             2 * std::max<Eigen::Index>(slots.table_nodes[next].size(), 1));
                                                if (need_carry > slots.table_nodes[next].size()) {
                                                      slots.table_nodes[next].grow_keeping(grow_carry);
                                                }
                                                if (need_carry > slots.table_partials[next].size()) {
                                                      slots.table_partials[next].grow_keeping(grow_carry);
                                                }
                                          }
                                          const std::uintptr_t* const old_nodes = slots.table_nodes[slots.current].data() + old_first;
                                          const double* const old_partials = slots.table_partials[slots.current].data() + old_first;
                                          std::memcpy(slots.table_nodes[next].data() + new_first,
                                                      old_nodes,
                                                      static_cast<std::size_t>(old_count) * sizeof(std::uintptr_t));
                                          std::memcpy(slots.table_partials[next].data() + new_first,
                                                      old_partials,
                                                      static_cast<std::size_t>(old_count) * sizeof(double));
                                          slots.n_table[next] = need_carry;
                                    }
                                    s_first_ptr[i] = static_cast<std::uintptr_t>(new_first);
                                    s_made_ptr[i] = 0;
                                    continue;
                              }
                              const Eigen::Index w = static_cast<Eigen::Index>(s_last_log_ptr[i]);
                              s_first_ptr[i] = write_first_data[w];
                              s_count_ptr[i] = write_count_data[w];
                              s_value_ptr[i] = write_value_data[w];
                              s_made_ptr[i] = 1;
                        }
                  }
                  //// (the leak scan: any adjoint left on the chunk's part of either stack is a read the chain did not
                  ////  carry; reuses persistent vptr_cache; skipped under GEN-5b when zero seeded passes ran)
                  if (done_by_v3 && zero_live_writes_fast_path == false) {
                        stan::math::vari_base* const* const vs_ptr = tape->var_stack_.data();
                        for (std::size_t r = aux.c09_mark_vs; r < cur_vs && done_by_v3; r++) {
                              if (vptr_cache.has_nonzero_scalar_adj(vs_ptr[r])) done_by_v3 = false;
                        }
                        stan::math::vari_base* const* const vn_ptr = tape->var_nochain_stack_.data();
                        for (std::size_t r = aux.c09_mark_vn; r < cur_vn && done_by_v3; r++) {
                              if (vptr_cache.has_nonzero_scalar_adj(vn_ptr[r])) done_by_v3 = false;
                        }
                  }
                  //// (the outer nodes' adjoints given back, symmetric with save/zero above)
                  if (zero_live_writes_fast_path == false) {
                        for (Eigen::Index k = 0; k < n_read; k++) {
                              reinterpret_cast<stan::math::vari_value<double>*>(read[k])->adj_ = slots.outer_adjoints[k];
                        }
                  }
                  if (done_by_v3 == false) {
                        //// (the way below from the start: the next buffer emptied, every slot's place and mark back,
                        ////  every per-write mark cleared)
                        slots.v4_ran = false;
                        slots.v4_n_needed = 0;
                        slots.n_table[next] = 0;
                        for (Eigen::Index i = 0; i < slots.n_slots; i++) {
                              slots.first[i] = slots.old_first[i];
                              slots.count[i] = slots.old_count[i];
                              slots.made[i] = 0;
                              slots.kept_old[i] = 0;
                        }
                        if (slots.n_log > 0) {
                              std::memset(slots.write_needed.data(), 0, static_cast<std::size_t>(slots.n_log) * sizeof(std::uintptr_t));
                              std::memset(slots.write_node.data(), 0, static_cast<std::size_t>(slots.n_log) * sizeof(std::uintptr_t));
                        }
                  } else {
                        slots.v4_ran = true;
                        slots.v4_n_needed = v4_needed_count;
                        c09_flushes_by_v4().fetch_add(1, std::memory_order_relaxed);
                  }
            }
      }
      if (!done_by_v3) c09_flushes_by_v2().fetch_add(1, std::memory_order_relaxed);
      //// (cut NB1, moved by NB1 b: the chunk's list in increasing value for the per-slot pass's walk, sorted in place
      ////  (std::sort, no buffer) only now and only when that pass runs: v3 / v4 above read it in the order made, cycle by
      ////  cycle, and after this pass it is only walked to forget its nodes, in any order)
      if (!done_by_v3 && block_leaves_in_the_chunk && leaves_of_the_chunk.n_values > 1) {
            std::sort(leaves_of_the_chunk.values.data(), leaves_of_the_chunk.values.data() + leaves_of_the_chunk.n_values);
      }
      if (!done_by_v3)
      for (Eigen::Index i = 0; i < slots.n_slots; i++) {
            const std::uintptr_t now = slots.held[i] != 0 ? *reinterpret_cast<const std::uintptr_t*>(slots.slot[i]) : 0;
            const bool written = slots.held[i] != 0 && now == slots.held[i]
                                 && tape->memalloc_.c09_in_window(aux.c09_mem_cp, reinterpret_cast<const void*>(now));
            const Eigen::Index old_first = static_cast<Eigen::Index>(slots.first[i]);
            const Eigen::Index old_count = static_cast<Eigen::Index>(slots.count[i]);
            const std::uintptr_t* const old_nodes = slots.table_nodes[slots.current].data() + old_first;
            const double* const old_partials = slots.table_partials[slots.current].data() + old_first;
            if (!written) {
                  //// (its table carried into the next buffer as it is, its node pointed there after the flush)
                  const Eigen::Index new_first = slots.n_table[next];
                  for (Eigen::Index k = 0; k < old_count; k++) {
                        Eigen::Index n_nodes = slots.n_table[next];
                        place_at_the_end(slots.table_nodes[next], n_nodes) = old_nodes[k];
                        place_at_the_end(slots.table_partials[next], slots.n_table[next]) = old_partials[k];
                  }
                  slots.first[i] = static_cast<std::uintptr_t>(new_first);
                  slots.made[i] = 0;
                  continue;
            }
            if (slots.shared[i] != 0 && slots.node[i] != 0) {
                  //// (the shared node keeps its value: its table copied where no later flush writes)
                  c09_node_of_a_slot_vari* const n = reinterpret_cast<c09_node_of_a_slot_vari*>(slots.node[i]);
                  const Eigen::Index kept_first = slots.n_kept;
                  for (Eigen::Index k = 0; k < old_count; k++) {
                        Eigen::Index n_nodes = slots.n_kept;
                        place_at_the_end(slots.kept_nodes, n_nodes) = old_nodes[k];
                        place_at_the_end(slots.kept_partials, slots.n_kept) = old_partials[k];
                  }
                  n->node_store_ = &slots.kept_nodes;
                  n->partial_store_ = &slots.kept_partials;
                  n->first_ = kept_first;
            }
            //// (the entries pushed after the slot was given its held vari: none of them carries that vari's adjoint to
            ////  its inputs (every such node, a callback of the call that made it included, was pushed before the call
            ////  returned its value, so before the write); a later entry only reads the vari, and with every other
            ////  adjoint zero it gives the slot nothing. So its zeroing and its reverse run from the stack size at the
            ////  write down, kept within the chunk's part)
            const std::size_t at_the_write = static_cast<std::size_t>(slots.stack_at_the_write.data()[i]);
            const std::size_t end_of_its_reverse = std::min(cur_vs, std::max(aux.c09_mark_vs, at_the_write));
            stan::math::vari_base* const* const v2_vs_data = tape->var_stack_.data();
            for (std::size_t rev_i = aux.c09_mark_vs; rev_i < end_of_its_reverse; rev_i++) {
                  vptr_cache.zero_adjoint(v2_vs_data[rev_i]);
            }
            stan::math::vari_base* const* const v2_vn_data = tape->var_nochain_stack_.data();
            for (std::size_t rev_i = aux.c09_mark_vn; rev_i < cur_vn; rev_i++) {
                  vptr_cache.zero_adjoint(v2_vn_data[rev_i]);
            }
            double* const outer_adj_ptr = slots.outer_adjoints.data();
            for (Eigen::Index k = 0; k < n_read; k++) {
                  outer_adj_ptr[k] = reinterpret_cast<stan::math::vari_value<double>*>(read[k])->adj_;
            }
            stan::math::vari_value<double>* const held = reinterpret_cast<stan::math::vari_value<double>*>(now);
            //// (cut BC1: the same stop before this slot's seeded reverse, as at the v3 path's seed above)
            if (aux.c09_block_column_in_the_open_chunk) {
                  never_run_unchunked("a slot written in a loop chunk whose function run by chunks reads a column of the"
                                      " nuisance block (the column has no node yet)",
                                      static_cast<long>(slots.n_slots));
            }
            //// (cut G11z, G11's real fix: this pass spans the chunk, so every pool operation taken in
            ////  the window starts it with its adjoints taken back, as its own reverse leaves them (piece_03 :4223) and
            ////  as a closing's reverse starts a scan (piece_03 :4761): written = false is an adjoint of zero to every
            ////  reader and writer (the first to arrive sets, the others add); in place on the pool's own records.
            ////  A replay record's adjoints are taken back by its own node at the end of its chain() (operands))
            if (pool_operations_in_the_window) {
                  state_of_the_thread& st_of_the_pool = state_of_this_thread();
                  for (long p = aux.c09_pool_at_open; p < st_of_the_pool.taken; p++) {
                        operation& op_of_the_window = st_of_the_pool.pool[p];
                        op_of_the_window.written = false;
                        if (op_of_the_window.scans) op_of_the_window.scan_adjoint = 0.0;
                  }
                  //// (cut G12c: the clones taken in the window too, their own adjoints apart)
                  for (long p = aux.c09_clones_at_open; p < st_of_the_pool.clones_taken; p++) {
                        operation& clone_of_the_window = st_of_the_pool.clones[p];
                        clone_of_the_window.written = false;
                        if (clone_of_the_window.scans) clone_of_the_window.scan_adjoint = 0.0;
                  }
            }
            //// (cut G12s: the pass marked by its evaluation, so an add into an operation taken before
            ////  the chunk stops by name (piece_01's add_into_the_operand*, kernels_on_numbers))
            off_tls_aux().c09_seeded_pass_reached_an_array = false;
            //// (cut NB2 a: this seed's captures start empty, so one seed's partials never go to another slot)
            slots.n_captured = 0;
            off_tls_aux().c09_seeded_pass_of_the_evaluation = state_of_this_thread().evaluations;
            held->adj_ = 1.0;
            for (std::size_t rev_i = end_of_its_reverse; rev_i-- > aux.c09_mark_vs;) {
                  v2_vs_data[rev_i]->chain();
            }
            off_tls_aux().c09_seeded_pass_of_the_evaluation = -1;
            //// (cut NL1 b: this seed's reach of an array of adjoints, read before anything below changes an adjoint; cut NB1:
            ////  the block's leaves it reached are read below, in the walk that gives their entries, which changes none)
            const bool the_seed_reached_an_array = off_tls_aux().c09_seeded_pass_reached_an_array;
            //// (this chunk's partials of the slot: onto an outer node directly, or onto the node of a slot that a flush may
            ////  rebuild in place (not shared), whose share goes on through that node's old table, so no table ever
            ////  names a node that can be rebuilt; the lists are sorted by node and merged one node table at a time)
            if (!slots_of_the_reads_found) {
                  if (slots.slot_of_the_read.size() < n_read) {
                        slots.slot_of_the_read.grow_keeping(n_read);
                  }
                  std::uintptr_t* const sor_ptr = slots.slot_of_the_read.data();
                  const std::uintptr_t* const s_node_ptr = slots.node.data();
                  const std::uintptr_t* const s_shared_ptr = slots.shared.data();
                  const std::uintptr_t lo_nd = slots.lowest_node;
                  const std::uintptr_t hi_nd = slots.highest_node;
                  const bool has_slot_nodes = lo_nd <= hi_nd;
                  for (Eigen::Index k = 0; k < n_read; k++) {
                        sor_ptr[k] = 0;
                        const std::uintptr_t rk = read[k];
                        if (!has_slot_nodes || rk < lo_nd || rk > hi_nd) continue;
                        for (Eigen::Index j = 0; j < slots.n_slots; j++) {
                              if (s_node_ptr[j] == rk && s_shared_ptr[j] == 0) {
                                    sor_ptr[k] = static_cast<std::uintptr_t>(j + 1);
                                    break;
                              }
                        }
                  }
                  slots_of_the_reads_found = true;
            }
            int merged = 0;
            Eigen::Index n_merged = 0;
            //// (cut NL1 b: a seed that reached an array of adjoints marks the slot's table with the entry of a partial with
            ////  no node; 2 is below every address and every entry of a block value, so the list stays sorted for the merge)
            if (the_seed_reached_an_array) {
                  Eigen::Index n_nodes = n_merged;
                  place_at_the_end(slots.merged_nodes[merged], n_nodes) = c09_entry_of_a_partial_with_no_node;
                  place_at_the_end(slots.merged_partials[merged], n_merged) = 1.0;
            }
            //// (cut NB1: the leaves of the block this seed reached, in increasing value, so in increasing entry, each placed
            ////  among read[]'s addresses by raw value, so the list stays sorted for the merge below: the chunk's list (sorted
            ////  at the head) and the range's nodes in the window, a value in both (one shared leaf) taken once; a leaf with
            ////  no adjoint gives none. The leaves' adjoints were zeroed before this seed (the nochain stack, above), so each
            ////  is this seed's partial alone)
            const std::uintptr_t no_entry_of_the_block = ~static_cast<std::uintptr_t>(0);
            Eigen::Index at_in_the_list = 0;
            const Eigen::Index n_in_the_list = block_leaves_in_the_chunk ? leaves_of_the_chunk.n_values : 0;
            int at_in_the_range = block_leaves_in_the_chunk ? std::max(leaves_of_the_chunk.lo, 0) : 0;
            std::uintptr_t entry_of_the_block = no_entry_of_the_block;
            double partial_of_the_block = 0.0;
            const auto next_entry_of_the_block = [&]() {
                  entry_of_the_block = no_entry_of_the_block;
                  while (at_in_the_list < n_in_the_list || at_in_the_range < end_of_the_block_range) {
                        while (at_in_the_range < end_of_the_block_range
                               && (node_of_each_block_value[at_in_the_range] == nullptr
                                   || !tape->memalloc_.c09_in_window(aux.c09_mem_cp,
                                                                     static_cast<const void*>(node_of_each_block_value[at_in_the_range])))) {
                              at_in_the_range++;
                        }
                        const int from_the_list = at_in_the_list < n_in_the_list
                                                      ? static_cast<int>(leaves_of_the_chunk.values.data()[at_in_the_list])
                                                      : std::numeric_limits<int>::max();
                        const int from_the_range
                            = at_in_the_range < end_of_the_block_range ? at_in_the_range : std::numeric_limits<int>::max();
                        const int value = std::min(from_the_list, from_the_range);
                        if (value == std::numeric_limits<int>::max()) return;
                        if (from_the_list == value) at_in_the_list++;
                        if (from_the_range == value) at_in_the_range++;
                        const stan::math::vari* const leaf = node_of_each_block_value[static_cast<std::size_t>(value)];
                        if (leaf == nullptr || leaf->adj_ == 0.0) continue;
                        entry_of_the_block = ((static_cast<std::uintptr_t>(value) + 1) << 3) | 2U;
                        partial_of_the_block = leaf->adj_;
                        return;
                  }
            };
            next_entry_of_the_block();
            //// (cut NB2 a: the seed's captures, pairs of an element's address | 4 and the bits of its partial, sorted in
            ////  place by entry (std::sort, no container), equal entries summed; each placed among the block's entries and
            ////  read[]'s addresses by raw value, so the list stays sorted for the merge below. 4 mod 8 is never equal to a
            ////  block entry (2 mod 8) or a vari (0 mod 8))
            struct c09_captured_add {
                  std::uintptr_t entry;
                  std::uintptr_t bits;
            };
            static_assert(sizeof(c09_captured_add) == 2 * sizeof(std::uintptr_t), "a capture is two entries of the store");
            c09_captured_add* const captured = reinterpret_cast<c09_captured_add*>(slots.captured.data());
            const Eigen::Index n_captures = slots.n_captured / 2;
            std::sort(captured, captured + n_captures, [](const c09_captured_add& a, const c09_captured_add& b) {
                  return a.entry < b.entry;
            });
            Eigen::Index at_the_capture = 0;
            for (Eigen::Index k = 0; k <= n_read; k++) {
                  //// (the block's entries and the captures below read[k], or all that are left after the last of read[],
                  ////  in increasing entry)
                  // while (entry_of_the_block != no_entry_of_the_block && (k == n_read || entry_of_the_block < read[k])) {
                  //       Eigen::Index n_nodes = n_merged;
                  //       place_at_the_end(slots.merged_nodes[merged], n_nodes) = entry_of_the_block;
                  //       place_at_the_end(slots.merged_partials[merged], n_merged) = partial_of_the_block;
                  //       next_entry_of_the_block();
                  // }
                  while (true) {
                        const bool a_block_entry_below
                            = entry_of_the_block != no_entry_of_the_block && (k == n_read || entry_of_the_block < read[k]);
                        const bool a_capture_below
                            = at_the_capture < n_captures && (k == n_read || captured[at_the_capture].entry < read[k]);
                        if (!a_block_entry_below && !a_capture_below) break;
                        if (a_block_entry_below && (!a_capture_below || entry_of_the_block < captured[at_the_capture].entry)) {
                              Eigen::Index n_nodes = n_merged;
                              place_at_the_end(slots.merged_nodes[merged], n_nodes) = entry_of_the_block;
                              place_at_the_end(slots.merged_partials[merged], n_merged) = partial_of_the_block;
                              next_entry_of_the_block();
                        } else {
                              const std::uintptr_t entry_of_the_capture = captured[at_the_capture].entry;
                              double partial_of_the_capture = 0.0;
                              while (at_the_capture < n_captures && captured[at_the_capture].entry == entry_of_the_capture) {
                                    double partial_of_one = 0.0;
                                    std::memcpy(&partial_of_one, &captured[at_the_capture].bits, sizeof(double));
                                    partial_of_the_capture += partial_of_one;
                                    at_the_capture++;
                              }
                              Eigen::Index n_nodes = n_merged;
                              place_at_the_end(slots.merged_nodes[merged], n_nodes) = entry_of_the_capture;
                              place_at_the_end(slots.merged_partials[merged], n_merged) = partial_of_the_capture;
                        }
                  }
                  if (k == n_read) break;
                  const double partial
                      = reinterpret_cast<stan::math::vari_value<double>*>(read[k])->adj_ - slots.outer_adjoints[k];
                  if (partial == 0.0) continue;
                  const Eigen::Index of_a_slot = static_cast<Eigen::Index>(slots.slot_of_the_read[k]) - 1;
                  if (of_a_slot >= 0) {
                        slots.expand_by[of_a_slot] += partial;
                        continue;
                  }
                  Eigen::Index n_nodes = n_merged;
                  place_at_the_end(slots.merged_nodes[merged], n_nodes) = read[k];
                  place_at_the_end(slots.merged_partials[merged], n_merged) = partial;
            }
            for (Eigen::Index j = 0; j < slots.n_slots; j++) {
                  const double factor = slots.expand_by[j];
                  if (factor == 0.0) continue;
                  slots.expand_by[j] = 0.0;
                  const std::uintptr_t* const j_nodes
                      = slots.table_nodes[slots.current].data() + static_cast<Eigen::Index>(slots.old_first[j]);
                  const double* const j_partials
                      = slots.table_partials[slots.current].data() + static_cast<Eigen::Index>(slots.old_first[j]);
                  const Eigen::Index j_count = static_cast<Eigen::Index>(slots.old_count[j]);
                  const int into = 1 - merged;
                  Eigen::Index n_into = 0;
                  Eigen::Index a = 0;
                  Eigen::Index b = 0;
                  while (a < n_merged || b < j_count) {
                        const std::uintptr_t* const m_nodes = slots.merged_nodes[merged].data();
                        const double* const m_partials = slots.merged_partials[merged].data();
                        const bool take_a = a < n_merged && (b >= j_count || m_nodes[a] <= j_nodes[b]);
                        const bool take_b = b < j_count && (a >= n_merged || j_nodes[b] <= m_nodes[a]);
                        std::uintptr_t at = 0;
                        double partial = 0.0;
                        if (take_a) {
                              at = m_nodes[a];
                              partial += m_partials[a];
                              a++;
                        }
                        if (take_b) {
                              at = j_nodes[b];
                              partial += factor * j_partials[b];
                              b++;
                        }
                        //// (cut NL1 b: the entry of a partial with no node keeps 1, so two of them never cancel to 0 and
                        ////  a slot carrying it never loses it)
                        if (at == c09_entry_of_a_partial_with_no_node) partial = 1.0;
                        Eigen::Index n_nodes = n_into;
                        place_at_the_end(slots.merged_nodes[into], n_nodes) = at;
                        place_at_the_end(slots.merged_partials[into], n_into) = partial;
                  }
                  merged = into;
                  n_merged = n_into;
            }
            const Eigen::Index new_first = slots.n_table[next];
            for (Eigen::Index k = 0; k < n_merged; k++) {
                  const double partial = slots.merged_partials[merged][k];
                  if (partial == 0.0) continue;
                  Eigen::Index n_nodes = slots.n_table[next];
                  place_at_the_end(slots.table_nodes[next], n_nodes) = slots.merged_nodes[merged][k];
                  place_at_the_end(slots.table_partials[next], slots.n_table[next]) = partial;
            }
            for (Eigen::Index k = 0; k < n_read; k++) {
                  reinterpret_cast<stan::math::vari_value<double>*>(read[k])->adj_ = slots.outer_adjoints[k];
            }
            slots.first[i] = static_cast<std::uintptr_t>(new_first);
            slots.count[i] = static_cast<std::uintptr_t>(slots.n_table[next] - new_first);
            slots.value[i] = held->val_;
            slots.made[i] = 1;
      }
      slots.current = next;

}
//// (after the chunk's arena is given back: each slot written by the chunk gets its node (its old one rebuilt in place
////  when it is not shared and is among the entries made at the last flush, so the tape keeps one entry per slot; else a
////  fresh one), the slot pointed at it; every other node of a slot pointed at its table in the current buffer)
inline void c09_nodes_of_the_slots(stan::math::ChainableStack::AutodiffStackStorage* const tape) {

      slots_written_by_the_flushed_chunks& slots = slots_written_by_the_flushed_chunks_of_the_chain();
      //// (cut NB2 b: emit each newly deferred pre-chunk parent BEFORE this flush's slot nodes so reverse runs it after
      ////  all carried slots of this and later flushes have added into c09_deferred_element_adjoints)
      if (slots.n_deferred_parents > 0) {
            const long cur_eval = state_of_this_thread().evaluations;
            for (Eigen::Index d = 0; d < slots.n_deferred_parents; d++) {
                  (void)new c09_deferred_element_reads_vari(static_cast<long>(slots.deferred_parents[d]), cur_eval);
            }
            slots.n_deferred_parents = 0;
      }
      //// (v4: the flush's partials were per write. First each written slot's old node (from an earlier flush) keeps
      ////  its table where no flush writes, copied only when it is not there already (#2), and stops being the slot's
      ////  node: never rebuilt in place, so it stays below every node made now. Then one node per needed write, in log
      ////  order (rising stack order): each is pushed above every node its entries name (#3 (a)); its tagged entries
      ////  are set to those writes' nodes, made before it as they come earlier, and its entries kept where no flush
      ////  writes)
      if (slots.v4_ran) {
            for (Eigen::Index i = 0; i < slots.n_slots; i++) {
                  if (slots.made[i] == 0 || slots.node[i] == 0) continue;
                  c09_node_of_a_slot_vari* const old = reinterpret_cast<c09_node_of_a_slot_vari*>(slots.node[i]);
                  if (old->node_store_ != &slots.kept_nodes) {
                        const std::uintptr_t* const old_nodes = old->node_store_->data() + old->first_;
                        const double* const old_partials = old->partial_store_->data() + old->first_;
                        const Eigen::Index kept_first = slots.n_kept;
                        for (Eigen::Index k = 0; k < old->count_; k++) {
                              Eigen::Index n_nodes = slots.n_kept;
                              place_at_the_end(slots.kept_nodes, n_nodes) = old_nodes[k];
                              place_at_the_end(slots.kept_partials, slots.n_kept) = old_partials[k];
                        }
                        old->node_store_ = &slots.kept_nodes;
                        old->partial_store_ = &slots.kept_partials;
                        old->first_ = kept_first;
                  }
                  slots.kept_old[i] = 1;
                  slots.node[i] = 0;
            }
            if (slots.v4_n_needed > 0) {
            const std::uintptr_t* const write_needed_ptr = slots.write_needed.data();
            const std::uintptr_t* const write_first_ptr = slots.write_first.data();
            const std::uintptr_t* const write_count_ptr = slots.write_count.data();
            const double* const write_value_ptr = slots.write_value.data();
            std::uintptr_t* const write_node_ptr = slots.write_node.data();
            const std::uintptr_t* const table_nodes_ptr = slots.table_nodes[slots.current].data();
            const double* const table_partials_ptr = slots.table_partials[slots.current].data();
            Eigen::Index needed_kept = 0;
            for (Eigen::Index w = 0; w < slots.n_log; w++) {
                  if ((write_needed_ptr[w] & 1U) != 0) {
                        needed_kept += static_cast<Eigen::Index>(write_count_ptr[w]);
                  }
            }
            const Eigen::Index kept_need = slots.n_kept + needed_kept;
            if (kept_need > slots.kept_nodes.size() || kept_need > slots.kept_partials.size()) {
                  const std::size_t bytes_of_a_chunk = c09_chunk_budget_bytes();
                  const Eigen::Index entries_of_a_chunk
                      = bytes_of_a_chunk == static_cast<std::size_t>(-1)
                            ? 0
                            : static_cast<Eigen::Index>(bytes_of_a_chunk / sizeof(stan::math::vari));
                  const Eigen::Index new_cap
                      = std::max<Eigen::Index>(std::max<Eigen::Index>(2 * slots.kept_nodes.size(), kept_need), entries_of_a_chunk);
                  if (kept_need > slots.kept_nodes.size()) slots.kept_nodes.grow_keeping(new_cap);
                  if (kept_need > slots.kept_partials.size()) slots.kept_partials.grow_keeping(new_cap);
            }
            std::uintptr_t* const kept_nodes_ptr = slots.kept_nodes.data();
            double* const kept_partials_ptr = slots.kept_partials.data();
            Eigen::Index kept_pos = slots.n_kept;
            for (Eigen::Index w = 0; w < slots.n_log; w++) {
                  if ((write_needed_ptr[w] & 1U) == 0) continue;
                  const Eigen::Index first_of_w = static_cast<Eigen::Index>(write_first_ptr[w]);
                  const Eigen::Index count_of_w = static_cast<Eigen::Index>(write_count_ptr[w]);
                  const Eigen::Index kept_first = kept_pos;
                  for (Eigen::Index k = 0; k < count_of_w; k++) {
                        std::uintptr_t entry = table_nodes_ptr[first_of_w + k];
                        if ((entry & 1U) != 0) {
                              entry = write_node_ptr[static_cast<Eigen::Index>(entry >> 1)];
                        }
                        kept_nodes_ptr[kept_pos] = entry;
                        kept_partials_ptr[kept_pos] = table_partials_ptr[first_of_w + k];
                        kept_pos++;
                  }
                  c09_node_of_a_slot_vari* const made = new c09_node_of_a_slot_vari(write_value_ptr[w],
                                                                                   &slots.kept_nodes,
                                                                                   &slots.kept_partials,
                                                                                   kept_first,
                                                                                   count_of_w);
                  write_node_ptr[w] = reinterpret_cast<std::uintptr_t>(made);
            }
            slots.n_kept = kept_pos;
            }
            //// (v4 nodes keep their tables in immutable kept_nodes/kept_partials and mark slots.shared[i] = 1 below,
            ////  so they never need c09_slot_nodes_live copy-tracking; v2/v3 unshared nodes still set it below)
      }
      for (Eigen::Index i = 0; i < slots.n_slots; i++) {
            const ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1>* const table_nodes
                = &slots.table_nodes[slots.current];
            const ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1, 1>* const table_partials
                = &slots.table_partials[slots.current];
            const Eigen::Index first = static_cast<Eigen::Index>(slots.first[i]);
            const Eigen::Index count = static_cast<Eigen::Index>(slots.count[i]);
            if (slots.made[i] == 0) {
                  if (slots.node[i] != 0) {
                        //// (a node that keeps its table where no flush writes (made by v4) stays there)
                        c09_node_of_a_slot_vari* const n = reinterpret_cast<c09_node_of_a_slot_vari*>(slots.node[i]);
                        if (n->node_store_ != &slots.kept_nodes) {
                              n->node_store_ = table_nodes;
                              n->partial_store_ = table_partials;
                              n->first_ = first;
                        }
                  } else if (slots.element[i] != 0) {
                        //// (an element recorded in this chunk but no longer holding its write at the flush (written over
                        ////  by a value made outside the chunk): it has no node and holds nothing of the chunk, so it
                        ////  leaves with the retired ones, never carried to the next flush)
                        slots.retired[i] = 1;
                  }
                  continue;
            }
            //// (v4: the slot points at its last write's node, made above; a frame slot keeps it as a shared node, so no
            ////  later flush rebuilds it in place; its table part is in the kept stores, so its part of the buffers is
            ////  emptied; an element leaves with the retired ones)
            if (slots.v4_ran) {
                  const Eigen::Index w = static_cast<Eigen::Index>(slots.last_log_of_slot[i]);
                  stan::math::vari_value<double>* const of_the_write
                      = reinterpret_cast<stan::math::vari_value<double>*>(slots.write_node[w]);
                  slots.node[i] = slots.write_node[w];
                  slots.shared[i] = 1;
                  slots.first[i] = 0;
                  slots.count[i] = 0;
                  reinterpret_cast<::nico::auto_chunking::pointer_to_a_vari<stan::math::vari_value<double>>*>(slots.slot[i])
                      ->hold_a_handle(reinterpret_cast<std::uintptr_t>(of_the_write), false);
                  slots.held[i] = 0;
                  slots.made[i] = 0;
                  if (slots.element[i] != 0) {
                        slots.retired[i] = 1;
                  }
                  continue;
            }
            //// (v3: an entry tagged with the low bit names an earlier slot of this flush, whose node is made before this
            ////  one (its slot comes first), so it is set to that node now, before the node reads it)
            for (Eigen::Index k = 0; k < count; k++) {
                  std::uintptr_t& entry = slots.table_nodes[slots.current][first + k];
                  if ((entry & 1U) != 0) {
                        entry = slots.node[static_cast<Eigen::Index>(entry >> 1)];
                  }
            }
            c09_node_of_a_slot_vari* made = nullptr;
            if (slots.node[i] != 0 && slots.shared[i] == 0) {
                  stan::math::vari_base* const old = reinterpret_cast<stan::math::vari_base*>(slots.node[i]);
                  const std::size_t size = tape->var_stack_.size();
                  const std::size_t looked = static_cast<std::size_t>(slots.n_slots) + 1U;
                  for (std::size_t back = 1; back <= looked && back <= size; back++) {
                        //// (only past entries that are nodes of slots themselves: a vari made after the node, outside
                        ////  a chunk, may read it, and then the node keeps its value and the slot gets a fresh one)
                        if (tape->var_stack_[size - back] != old) {
                              bool is_a_node_of_a_slot = false;
                              const std::uintptr_t entry = reinterpret_cast<std::uintptr_t>(tape->var_stack_[size - back]);
                              for (Eigen::Index j = 0; j < slots.n_slots && !is_a_node_of_a_slot; j++) {
                                    is_a_node_of_a_slot = slots.node[j] == entry;
                              }
                              if (!is_a_node_of_a_slot) break;
                              continue;
                        }
                        {
                              tape->var_stack_.erase(tape->var_stack_.begin() + static_cast<std::ptrdiff_t>(size - back));
                              made = ::new (static_cast<void*>(old)) c09_node_of_a_slot_vari(
                                  slots.value[i], table_nodes, table_partials, first, count);
                              break;
                        }
                  }
            }
            if (made == nullptr) {
                  made = new c09_node_of_a_slot_vari(slots.value[i], table_nodes, table_partials, first, count);
                  slots.node[i] = reinterpret_cast<std::uintptr_t>(made);
                  slots.shared[i] = 0;
            }
            slots.lowest_node = std::min(slots.lowest_node, reinterpret_cast<std::uintptr_t>(made));
            slots.highest_node = std::max(slots.highest_node, reinterpret_cast<std::uintptr_t>(made));
            c09_slot_nodes_live_of_this_chain() = 1;
            reinterpret_cast<::nico::auto_chunking::pointer_to_a_vari<stan::math::vari_value<double>>*>(slots.slot[i])
                ->hold_a_handle(reinterpret_cast<std::uintptr_t>(made), false);
            slots.held[i] = 0;
            slots.made[i] = 0;
            //// (an element's slot leaves once its node is made: its partials copied where no later flush writes, the
            ////  node pointed there, and the slot marked retired, taken out of the stores at the next chunk's start; a
            ////  later chunk that writes the same element records it again as a new slot)
            if (slots.element[i] != 0) {
                  const Eigen::Index kept_first = slots.n_kept;
                  for (Eigen::Index k = 0; k < count; k++) {
                        Eigen::Index n_nodes = slots.n_kept;
                        place_at_the_end(slots.kept_nodes, n_nodes) = (*table_nodes)[first + k];
                        place_at_the_end(slots.kept_partials, slots.n_kept) = (*table_partials)[first + k];
                  }
                  made->node_store_ = &slots.kept_nodes;
                  made->partial_store_ = &slots.kept_partials;
                  made->first_ = kept_first;
                  slots.retired[i] = 1;
            }
      }
      //// (the retired slots out of every per-slot store, in place, at the end of the flush: the copies were settled at
      ////  its start and every held and made mark is cleared, so no index is held anywhere; then the active list emptied
      ////  and the address table filled again, so a later write of the element finds no slot and records it anew)
      Eigen::Index kept_slots = 0;
      const std::uintptr_t* const retired_ptr = slots.retired.data();
      for (Eigen::Index i = 0; i < slots.n_slots; i++) {
            if (retired_ptr[i] != 0) continue;
            if (kept_slots != i) {
                  slots.slot.data()[kept_slots] = slots.slot.data()[i];
                  slots.held.data()[kept_slots] = slots.held.data()[i];
                  slots.stack_at_the_write.data()[kept_slots] = slots.stack_at_the_write.data()[i];
                  slots.held_at_the_cycle_start.data()[kept_slots] = slots.held_at_the_cycle_start.data()[i];
                  slots.write_cycle.data()[kept_slots] = slots.write_cycle.data()[i];
                  slots.kept_old.data()[kept_slots] = slots.kept_old.data()[i];
                  slots.node.data()[kept_slots] = slots.node.data()[i];
                  slots.shared.data()[kept_slots] = slots.shared.data()[i];
                  slots.made.data()[kept_slots] = slots.made.data()[i];
                  slots.first.data()[kept_slots] = slots.first.data()[i];
                  slots.count.data()[kept_slots] = slots.count.data()[i];
                  slots.value.data()[kept_slots] = slots.value.data()[i];
                  slots.expand_by.data()[kept_slots] = slots.expand_by.data()[i];
                  slots.old_first.data()[kept_slots] = slots.old_first.data()[i];
                  slots.old_count.data()[kept_slots] = slots.old_count.data()[i];
                  slots.element.data()[kept_slots] = slots.element.data()[i];
                  slots.retired.data()[kept_slots] = slots.retired.data()[i];
                  slots.in_active.data()[kept_slots] = slots.in_active.data()[i];
            }
            kept_slots++;
      }
      if (kept_slots != slots.n_slots) {
            slots.n_slots = kept_slots;
            c09_forget_the_address_table(slots);
            if (slots.n_slots > 0 && slots.table_places > 0) {
                  std::uintptr_t* const at = slots.address_table.data();
                  const std::uintptr_t* const sl_ptr = slots.slot.data();
                  const std::uint64_t mask = static_cast<std::uint64_t>(slots.table_places) - 1U;
                  const std::uintptr_t addr_gen_u = static_cast<std::uintptr_t>(slots.address_gen);
                  const std::uintptr_t addr_gen_hi = addr_gen_u << 32;
                  for (Eigen::Index i = 0; i < slots.n_slots; i++) {
                        if (__builtin_expect(static_cast<std::uint64_t>(i + 1) > 0xFFFFFFFFULL, 0)) {
                              throw std::logic_error("auto-chunking: c09 slot index exceeds 32-bit generation table");
                        }
                        const std::uintptr_t sl_i = sl_ptr[i];
                        std::uint64_t place = (static_cast<std::uint64_t>(sl_i >> 3) * 0x9E3779B97F4A7C15ULL)
                                              >> slots.table_shift;
                        while ((at[2 * place + 1] >> 32) == addr_gen_u) {
                              place = (place + 1U) & mask;
                        }
                        at[2 * place] = sl_i;
                        at[2 * place + 1] = addr_gen_hi | static_cast<std::uintptr_t>(static_cast<std::uint32_t>(i + 1));
                  }
            }
      }
      std::uintptr_t* const in_active_reset_ptr = slots.in_active.data();
      std::uintptr_t* const write_cycle_reset_ptr = slots.write_cycle.data();
      const std::uintptr_t no_cycle = ~static_cast<std::uintptr_t>(0);
      for (Eigen::Index i = 0; i < slots.n_slots; i++) {
            in_active_reset_ptr[i] = 0;
            write_cycle_reset_ptr[i] = no_cycle;
      }
      slots.n_active = 0;
      slots.n_cycles = 0;
      slots.n_carried = 0;
      slots.n_log = 0;
      c09_forget_the_varis_written(slots);
      off_tls_aux().c09_element_lo = ~static_cast<std::uintptr_t>(0);
      off_tls_aux().c09_element_hi = 0;
      off_tls_aux().c09_has_non_pool_element_slot = false;

}
//// (the kind of the chain's vector of numbers that holds the adjoints of the saved nodes before a flushed chunk)
struct the_adjoints_before_a_flushed_chunk_of_the_chain {};
//// (the nodes before the first flushed chunk of a loop and the adjoints the flushed chunks gave them: made once per
////  chain, so their blocks go with the chain's workspace and no other chain on the thread ever reads them; emptied
////  at each evaluation)
struct saved_nodes_of_the_flushed_chunks {
      ::nico::made_once_per_chain::list_of_the_workspace<stan::math::vari_value<double>*> vis;
      ::nico::made_once_per_chain::list_of_the_workspace<double> adjs;
      long evaluation = -1;
};
struct the_saved_nodes_of_the_flushed_chunks_of_the_chain {};
inline saved_nodes_of_the_flushed_chunks& saved_nodes_of_the_flushed_chunks_of_the_chain() {

      saved_nodes_of_the_flushed_chunks& saved
          = ::nico::made_once_per_chain::object_made_once<saved_nodes_of_the_flushed_chunks,
                                                          the_saved_nodes_of_the_flushed_chunks_of_the_chain>();
      if (saved.evaluation != state_of_this_thread().evaluations) {
            saved.evaluation = state_of_this_thread().evaluations;
            saved.vis.clear();
            saved.adjs.clear();
      }
      return saved;

}
//// (at the flush of a chunk: its own entries cut to the nodes given an adjoint, sorted, with no repeats)
inline void c09_cut_the_outer_nodes_of_the_chunk() {

      outer_nodes_read_by_the_flushed_chunks& outer = outer_nodes_read_by_the_flushed_chunks_of_the_chain();
      std::uintptr_t* const nodes = outer.nodes.data();
      Eigen::Index kept = outer.first_of_the_chunk;
      const Eigen::Index prefetch_ahead = 6;
      for (Eigen::Index k = outer.first_of_the_chunk; k < outer.count; k++) {
            if (k + prefetch_ahead < outer.count && outer.table_places > 0) {
                  const std::uintptr_t pf_node = nodes[k + prefetch_ahead];
                  __builtin_prefetch(reinterpret_cast<const void*>(pf_node), 0, 1);
                  const std::uint64_t pf_mask = static_cast<std::uint64_t>(outer.table_places) - 1U;
                  const int pf_shift = outer.table_shift + 3;
                  const std::uint64_t pf_line
                      = pf_shift >= 64 ? 0U : (static_cast<std::uint64_t>(pf_node >> 6) * 0x9E3779B97F4A7C15ULL) >> pf_shift;
                  const std::uint64_t pf_place = ((pf_line << 3) | static_cast<std::uint64_t>((pf_node >> 3) & 7U)) & pf_mask;
                  const std::uintptr_t* const pf_tbl = outer.table.data();
                  __builtin_prefetch(static_cast<const void*>(pf_tbl + pf_place), 1, 1);
            }
            const stan::math::vari_value<double>* const vi
                = reinterpret_cast<const stan::math::vari_value<double>*>(nodes[k]);
            //// (the list stays the distinct outer nodes of the loop, in the order first kept: a node given an adjoint
            ////  is kept unless the table has it already (kept by an earlier chunk, or earlier in this one), in O(1);
            ////  the finalize sorts the list once)
            if (vi->adj_ != 0.0 && !c09_outer_table_has_or_puts(outer, nodes[k], kept)) {
                  nodes[kept] = nodes[k];
                  kept++;
            }
      }
      outer.count = kept;
      outer.first_of_the_chunk = kept;

}
//// (cut FR1 + FR2, made one body by RP1 b (c3): the operations of
////  the numbers [first, end_of_the_pool) are given back and taken again at the same numbers in THIS evaluation, so
////  nothing that names one of [first, end_of_the_names) by number, for this evaluation, may outlive it: the fast
////  single-row cache, the range and gather CSEs, the direct row writes, the row slices and the column-array hints;
////  and each given-back operation's own marks of this evaluation go back to none, so a new operation there never
////  reads its kept values, rows or room. Marks of earlier evaluations, which carry from one evaluation to the next,
////  are left. The flush gives back everything above its cut (first = the cut, end_of_the_names = the largest long,
////  end_of_the_pool = taken before the cut); RP1 b's arm gives back one freed number (first, first + 1, first + 1))
inline void forget_every_name_of_the_operations_given_back(const long first,
                                                           const long end_of_the_names,
                                                           const long end_of_the_pool) {

      state_of_the_thread& st = state_of_this_thread();
      off_tls_aux_tables& aux = off_tls_aux();
      const long ev = st.evaluations;
      aux.fast_row_budget.used = 0;
      for (std::size_t rci = 0; rci < aux.range_cse.size(); rci++) {
            //// (cut FR3: by its source too, as gather_cse is below: the lookup (piece_06 :3721) is keyed by src_op, so a
            ////  reused number must never meet a view of the operation that held it before)
            if ((aux.range_cse[rci].out_op >= first && aux.range_cse[rci].out_op < end_of_the_names)
                || (aux.range_cse[rci].src_op >= first && aux.range_cse[rci].src_op < end_of_the_names)) {
                  aux.range_cse[rci].evaluation = -1;
                  aux.range_cse[rci].out_op = -1;
            }
      }
      //// (FR2 c: the fold caches only if they were made; tail_row_fold() would make them by new here)
      if (tail_row_fold_of_this_thread != nullptr) {
            tail_row_fold_state& folds = *tail_row_fold_of_this_thread;
            for (auto& gc : folds.gather_cse) {
                  if ((gc.gather_op >= first && gc.gather_op < end_of_the_names)
                      || (gc.src_op >= first && gc.src_op < end_of_the_names)) {
                        gc.evaluation = -1;
                        gc.gather_op = -1;
                  }
            }
            for (auto& dw : folds.direct_row_writes) {
                  const long written_op = static_cast<long>(dw.op_plus_1) - 1;
                  if (dw.evaluation == ev
                      && ((written_op >= first && written_op < end_of_the_names)
                          || (dw.src_op >= first && dw.src_op < end_of_the_names))) {
                        dw = tail_row_fold_state::direct_row_write_entry{};
                  }
            }
            for (std::size_t si = 0; si < folds.row_slices.size(); si++) {
                  auto& rs = folds.row_slices[si];
                  if (rs.evaluation != ev) continue;
                  bool names_a_given_back_op
                      = (rs.view_op >= first && rs.view_op < end_of_the_names)
                        || (rs.reduced_max_op >= first && rs.reduced_max_op < end_of_the_names)
                        || (rs.reduced_min_op >= first && rs.reduced_min_op < end_of_the_names)
                        || (rs.reduced_sum_op >= first && rs.reduced_sum_op < end_of_the_names)
                        || (rs.reduced_mean_op >= first && rs.reduced_mean_op < end_of_the_names)
                        || (rs.reduced_lse_op >= first && rs.reduced_lse_op < end_of_the_names);
                  for (long c = 0; !names_a_given_back_op && rs.col_ops != nullptr && c < rs.cols; c++) {
                        const long col_op = static_cast<long>(rs.col_ops[c]) - 1;
                        if (col_op >= first && col_op < end_of_the_names) names_a_given_back_op = true;
                  }
                  if (names_a_given_back_op) {
                        rs = tail_row_fold_state::matrix_row_slice_entry{};
                        if (folds.active_row_slice_slot == static_cast<int>(si)) folds.active_row_slice_slot = -1;
                  }
            }
            for (auto& ch : folds.column_array_hints) {
                  if (ch.evaluation != ev || ch.col_ops == nullptr) continue;
                  for (Eigen::Index c = 0; c < ch.cols; c++) {
                        const long col_op = static_cast<long>(ch.col_ops[c]) - 1;
                        if (col_op >= first && col_op < end_of_the_names) {
                              ch.kind = 0;
                              break;
                        }
                  }
            }
      }
      for (long k = first; k < end_of_the_pool && k < static_cast<long>(st.pool.size()); k++) {
            operation& given_back = st.pool[static_cast<std::size_t>(k)];
            if (given_back.evaluation_of_the_kept_rows == ev) given_back.evaluation_of_the_kept_rows = -1;
            if (given_back.evaluation_of_the_last_write == ev) given_back.evaluation_of_the_last_write = -1;
            if (given_back.run_in_evaluation == ev) given_back.run_in_evaluation = -1;
            if (given_back.run_all_rows_in_evaluation == ev) given_back.run_all_rows_in_evaluation = -1;
            if (given_back.evaluation_of_the_rows_run == ev) given_back.evaluation_of_the_rows_run = -1;
            if (given_back.evaluation_of_the_element_reads == ev) given_back.evaluation_of_the_element_reads = -1;
            if (given_back.evaluation_of_its_room == ev) given_back.evaluation_of_its_room = -1;
            if (given_back.evaluation_all_its_rows_were_kept_for_one_row == ev) {
                  given_back.evaluation_all_its_rows_were_kept_for_one_row = -1;
            }
            if (given_back.evaluation_its_kept_values_were_last_read == ev) {
                  given_back.evaluation_its_kept_values_were_last_read = -1;
            }
      }

}
inline bool c09_flush_chunk(
    const stan::math::var_value<double>* buf_data,
    const std::size_t buf_mark,
    const std::size_t buf_size,
    const long pool_mark,
    double& flushed_val) {

      c09_chunk_active_of_this_chain() = 0;
      //// (cut C2: no cross-iteration read noted for this flush until its passes find one, set
      ////  here before any refusal returns, so the caller's test of a refused flush never reads a flag left true by an
      ////  earlier flush)
      off_tls_aux().c09_last_flush_cross_iter = false;
      //// (cut F1: no clean refusal yet; set only by the refusal of a window holding a pool operation, below)
      off_tls_aux().c09_flush_refused_clean = false;
      //// (every return of false below gives the chunk up, its tape left as Stan made it: each first marks it for the
      ////  seal check, as an escape is, so that after the seal the loop's end stops by name when the tape grew past
      ////  min(48, chunk_size - 1) from here; nothing runs unchunked in silence)
      if (c09_chunk_escaped_of_this_chain() != 0) {
            c09_note_escaped_for_seal_check("the flush found the chunk escaped (a write outside it)");
            return false;
      }
      state_of_the_thread& st = state_of_this_thread();
      stan::math::ChainableStack::AutodiffStackStorage* const tape = stan::math::ChainableStack::instance_;
      if (tape == nullptr
          || st.inside != 0
          || st.reverse_ran
          || !evaluation_runs()
          || tape->nested_var_stack_sizes_.size() != st.depth) {
            c09_note_escaped_for_seal_check("the flush found the tape not the chunk's own (a reverse ran, no evaluation, or a nested tape open)");
            return false;
      }
      off_tls_aux_tables& aux = off_tls_aux();
      //// (cut D8: the saved nodes are no longer looked up at each flush: nothing in the flush reads them since D4)
      if (tape->var_stack_.size() < aux.c09_mark_vs
          || tape->var_nochain_stack_.size() < aux.c09_mark_vn
          || tape->var_alloc_stack_.size() < aux.c09_mark_va
          || st.taken < pool_mark) {
            c09_note_escaped_for_seal_check("the flush found the stacks or the pool below the chunk's marks");
            return false;
      }
      for (long op_i = pool_mark; op_i < st.taken; op_i++) {
            const operation& created = st.pool[static_cast<std::size_t>(op_i)];
            const bool is_chunk_win
                = (created.forward_of_the_closing == &forward_of_a_chunk_window
                   || created.forward_of_the_closing == &forward_of_a_chunk_window_batch);
            if (is_chunk_win) {
                  continue;
            }
            const bool is_chunk_win_slice
                = (created.forward_of_the_closing == nullptr
                   && created.source_rows_of == &rows_of_an_affine_view
                   && (op_i + 1) < st.taken
                   && (st.pool[static_cast<std::size_t>(op_i + 1)].forward_of_the_closing
                           == &forward_of_a_chunk_window
                       || st.pool[static_cast<std::size_t>(op_i + 1)].forward_of_the_closing
                              == &forward_of_a_chunk_window_batch)
                   && st.pool[static_cast<std::size_t>(op_i + 1)].n_operands == 1
                   && st.pool[static_cast<std::size_t>(op_i + 1)].operands[0].kind == held_operation
                   && st.pool[static_cast<std::size_t>(op_i + 1)].operands[0].operation == op_i);
            //// (cut F1 d: a pool operation of the window goes back with it when nothing can reach it after the flush: its
            ////  reverse is the window's own tape's (its closing's closing_node, run_the_closing, piece_04), no live
            ////  vector holds an operation of the window (the holders count of the window, aux.c09_window_op_holders, is 0:
            ////  the accumulator defers the flush until the last one lets go), it keeps no values for later closings, and
            ////  no closing of the window is held back to run later. And the flush runs no pass of its tape but the one
            ////  reverse with its real seeds: no seeded pass of the slots (the chunk wrote none) and no probe of the last
            ////  row (no earlier row read), as a closing_node there adds into a parameter's adjoints that those passes
            ////  never take back. Any other: F1's clean refusal)
            //// (cut SP3: a chunk that wrote slots goes back too, as its seeded passes now hold every node a window
            ////  operation adds into (SP3-WALK in c09_partials_of_the_slots, the block skipped in piece_01), and an array of
            ////  adjoints or a closing of an operation taken before the chunk stops by name there (G12s b, PS1); the probe
            ////  of the last row still refuses)
            //// (cut PR1: the probe goes back too, as its undo now starts and ends with the window's records taken back
            ////  and a site it cannot mirror stops by name (the flush's cross_iter_dep branch))
            bool goes_back_with_the_window = !is_chunk_win_slice && aux.c09_window_op_holders == 0
                                             && !created.kept_for_later_closings;
            if (goes_back_with_the_window) {
                  const off_tls_held_closings& held_back = aux.held_closings;
                  if (held_back.evaluation == st.evaluations) {
                        for (int h = 0; h < held_back.count; h++) {
                              if (held_back.held[h].k >= pool_mark) {
                                    goes_back_with_the_window = false;
                                    break;
                              }
                        }
                  }
            }
            if (!is_chunk_win_slice && !goes_back_with_the_window) {
                  //// (cut F1: a pool operation that is not a chunk window's, taken whilst the
                  ////  chunk was open (a vector call after the chunk's opening add): the window cannot be given back, and
                  ////  nothing of it has been, so the chunk is given up clean, with no seal mark; the accumulator reopens
                  ////  at its next cycle end above the operation, with CE4's mark left at this chunk's open, so a loop with
                  ////  such an operation in every iteration still stops by name past the bytes of one chunk)
                  aux.c09_flush_refused_clean = true;
                  return false;
            }
      }
      //// (v3's bytes gate, AGENTS.md's half rule: a chunk that wrote elements keeps, for each element's last write, its
      ////  node, its stack entry and at most one entry a read of its cycle; when the chunk's own tape (arena bytes and 8 B
      ////  a stack entry) is less than twice that, keeping them would grow storage by more than half of stock's, so the
      ////  chunk is given up, marked for the seal stop)
      //// (v4: before the flush, for any chunk that wrote slots: the kept bytes counted at most, every write's node with
      ////  the whole of its cycle's parts, and the table of each written slot's old node not yet in the kept stores;
      ////  the needed writes are known only after the pass, which comes after the chunk's reverse, so the gate counts
      ////  all of them and can only refuse a flush that would have paid, never let one through that would not)
      if (slots_written_by_the_flushed_chunks_of_the_chain().n_log > 0) {
            slots_written_by_the_flushed_chunks& slots = slots_written_by_the_flushed_chunks_of_the_chain();
            const outer_nodes_read_by_the_flushed_chunks& outer = outer_nodes_read_by_the_flushed_chunks_of_the_chain();
            const std::uintptr_t none = ~static_cast<std::uintptr_t>(0);
            c09_ends_of_the_parts_of_the_cycles(slots, outer.count);
            const auto size_of_part = [none](const ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1>& lo,
                                             const ::nico::made_once_per_chain::matrix_of_the_workspace<std::uintptr_t, -1, 1>& hi,
                                             const Eigen::Index c) -> std::size_t {
                  if (lo[c] == none) return 0;
                  return static_cast<std::size_t>(static_cast<Eigen::Index>(hi[c]) - static_cast<Eigen::Index>(lo[c]));
            };
            std::size_t kept_bytes = 0;
            if (the_workspace_is_sealed() == false && slots.last_log_of_slot.size() < slots.n_slots) {
                  slots.last_log_of_slot.grow_keeping(slots.n_slots);
            }
            //// (GEN-4b: with zero carried reads and no duplicate written vari in the log, only the last write of each
            ////  written slot can ever be marked needed by v4, so count at most one node and table per written slot)
            if (slots.n_carried == 0 && slots.duplicate_vari_in_log == false
                && slots.last_log_of_slot.size() >= slots.n_slots) {
                  for (Eigen::Index i = 0; i < slots.n_slots; i++) {
                        slots.last_log_of_slot[i] = none;
                  }
                  for (Eigen::Index w = 0; w < slots.n_log; w++) {
                        slots.last_log_of_slot[static_cast<Eigen::Index>(slots.log_slot[w])] = static_cast<std::uintptr_t>(w);
                  }
                  for (Eigen::Index i = 0; i < slots.n_slots; i++) {
                        if (slots.last_log_of_slot[i] == none) continue;
                        const Eigen::Index c = static_cast<Eigen::Index>(slots.log_cycle[static_cast<Eigen::Index>(slots.last_log_of_slot[i])]);
                        kept_bytes += sizeof(c09_node_of_a_slot_vari) + sizeof(void*)
                                      + (sizeof(std::uintptr_t) + sizeof(double))
                                            * (size_of_part(slots.cycle_reads_lo, slots.cycle_reads_hi, c)
                                               + size_of_part(slots.cycle_carried_lo, slots.cycle_carried_hi, c) + 1);
                  }
            } else {
                  for (Eigen::Index w = 0; w < slots.n_log; w++) {
                        const Eigen::Index c = static_cast<Eigen::Index>(slots.log_cycle[w]);
                        kept_bytes += sizeof(c09_node_of_a_slot_vari) + sizeof(void*)
                                      + (sizeof(std::uintptr_t) + sizeof(double))
                                            * (size_of_part(slots.cycle_reads_lo, slots.cycle_reads_hi, c)
                                               + size_of_part(slots.cycle_carried_lo, slots.cycle_carried_hi, c) + 1);
                  }
            }
            for (Eigen::Index a = 0; a < slots.n_active; a++) {
                  const Eigen::Index i = static_cast<Eigen::Index>(slots.active[a]);
                  if (slots.node[i] == 0) continue;
                  const c09_node_of_a_slot_vari* const old = reinterpret_cast<const c09_node_of_a_slot_vari*>(slots.node[i]);
                  if (old->node_store_ != &slots.kept_nodes) {
                        kept_bytes += (sizeof(std::uintptr_t) + sizeof(double)) * static_cast<std::size_t>(old->count_);
                  }
            }
            const std::size_t chunk_bytes
                = tape->memalloc_.c09_bytes_since(aux.c09_mem_cp)
                  + sizeof(void*) * ((tape->var_stack_.size() - aux.c09_mark_vs)
                                     + (tape->var_nochain_stack_.size() - aux.c09_mark_vn));
            //// (the gate picks the path (#3): v4 when it pays; else the way below, which flushes frame locals as before
            ////  v4; a chunk that wrote elements of buffers made before it, which only v4 can flush, is given up)
            slots.v4_pays = chunk_bytes >= 2 * kept_bytes;
            if (slots.v4_pays == false
                && (aux.c09_element_lo <= aux.c09_element_hi || aux.c09_has_non_pool_element_slot)) {
                  c09_note_escaped_for_seal_check("the flush: elements of a buffer made before the chunk were written and v4 does not pay");
                  return false;
            }
      }
      const bool saved_reverse_ran = st.reverse_ran;
      const fast_kept_read_slot* const saved_fast_kept = fast_kept_reads_of_this_chain();
      aux.c09_last_flush_cross_iter = false;
      //// (no walk of the nodes before the chunk: what the chunk gives them goes into their adjoints, and the finalize
      ////  takes it from the list of the outer nodes the chunks read, whatever the size of the tape before the loop)
      aux.c09_use_saved_adjs = false;
      aux.c09_saved_outer_total = 0;
      //// (cut D4: no adjoints of saved nodes are kept before the chunk: c09_use_saved_adjs is set false just above and
      ////  is set true nowhere, so the chain's vector of them was fetched at every flush only to be sized 0, and every
      ////  branch that read it was never taken; they are gone)
      const std::size_t cur_vs = tape->var_stack_.size();
      const std::size_t cur_vn = tape->var_nochain_stack_.size();
      double chunk_sum = 0.0;
      //// (the probe of the last row only when that row read a node of an earlier row of the chunk (noted by
      ////  c09_note_outer_read as the read was made); with no such read the last row's nodes point at no earlier row's
      ////  node, and the one reverse below over the whole chunk is the probe's own reverse order)
      const bool can_probe_cross_iter
          = (aux.c09_window_rows == 0
             && aux.c09_earlier_row_read
             && aux.c09_prev_cycle_vs > aux.c09_mark_vs
             && aux.c09_prev_cycle_vs < cur_vs
             && aux.c09_prev_cycle_buf > buf_mark
             && aux.c09_prev_cycle_buf < buf_size);
      if (can_probe_cross_iter) {
            for (std::size_t idx = aux.c09_prev_cycle_buf; idx < buf_size; idx++) {
                  stan::math::vari_value<double>* const vi = buf_data[idx].vi_.get();
                  if (vi != nullptr) {
                        chunk_sum += vi->val_;
                        vi->adj_ += 1.0;
                  }
            }
            //// (cut PR1: the probe's +1 pass marked by its evaluation, so a site its -1 undo would not mirror (a closing
            ////  of an operation taken before the chunk, a node that assigns) raises the flag; cleared first)
            aux.c09_probe_reached_an_unmirrored_site = false;
            aux.c09_probe_pass_of_the_evaluation = st.evaluations;
            for (std::size_t rev_i = cur_vs; rev_i-- > aux.c09_prev_cycle_vs;) {
                  tape->var_stack_[rev_i]->chain();
            }
            aux.c09_probe_pass_of_the_evaluation = -1;
            //// (only the last row's nodes were chained, so a node of an earlier row with an adjoint now is one the last
            ////  row read directly: a carried var. It is safe only when it is the vari a recorded slot held as the last
            ////  row began, which the flush points at its node; any other carried read keeps the chunk from flushing.
            ////  When every carried read is through a slot, the reverse of the whole chunk below stays exact: the later
            ////  rows' nodes are chained before the earlier rows' ones)
            bool cross_iter_dep = false;
            //// (cut P1: an earlier cycle's vari has an adjoint now only when a node of the last cycle points at it, and
            ////  every such pointer came through a read of it, which c09_note_outer_read put in the last cycle's own part
            ////  of the carried reads (:1944-1951); so that part is walked, each entry a vari_value<double> (:1921), in
            ////  place of a dynamic_cast of every earlier vari of the chunk. The probe runs only when earlier_row_read was
            ////  set from these same notes. With no cycle entry, today's scan)
            slots_written_by_the_flushed_chunks& probe_slots = slots_written_by_the_flushed_chunks_of_the_chain();
            const std::uintptr_t first_carried_of_the_last_cycle
                = probe_slots.n_cycles > 0 ? probe_slots.cycle_carried_lo[probe_slots.n_cycles - 1]
                                           : ~static_cast<std::uintptr_t>(0);
            if (probe_slots.n_cycles > 0) {
                  if (first_carried_of_the_last_cycle != ~static_cast<std::uintptr_t>(0)) {
                        for (Eigen::Index k = static_cast<Eigen::Index>(first_carried_of_the_last_cycle);
                             k < probe_slots.n_carried;
                             k++) {
                              const stan::math::vari_value<double>* const sv
                                  = reinterpret_cast<const stan::math::vari_value<double>*>(probe_slots.carried_reads[k]);
                              if (sv->adj_ != 0.0 && !c09_is_held_by_a_slot_at_the_cycle_start(sv)) {
                                    cross_iter_dep = true;
                                    break;
                              }
                        }
                  }
            } else {
                  for (std::size_t chk_i = aux.c09_mark_vs; chk_i < aux.c09_prev_cycle_vs; chk_i++) {
                        const stan::math::vari_value<double>* const sv
                            = dynamic_cast<const stan::math::vari_value<double>*>(tape->var_stack_[chk_i]);
                        if (sv != nullptr && sv->adj_ != 0.0 && !c09_is_held_by_a_slot_at_the_cycle_start(sv)) {
                              cross_iter_dep = true;
                              break;
                        }
                  }
                  if (!cross_iter_dep) {
                        for (std::size_t chk_i = aux.c09_mark_vn; chk_i < aux.c09_prev_cycle_vn; chk_i++) {
                              const stan::math::vari_value<double>* const sv
                                  = dynamic_cast<const stan::math::vari_value<double>*>(tape->var_nochain_stack_[chk_i]);
                              if (sv != nullptr && sv->adj_ != 0.0 && !c09_is_held_by_a_slot_at_the_cycle_start(sv)) {
                                    cross_iter_dep = true;
                                    break;
                              }
                        }
                  }
            }
            if (cross_iter_dep) {
                  //// (cut PR1: a site the -1 undo cannot mirror stops by name, never a wrong adjoint left behind)
                  if (aux.c09_probe_reached_an_unmirrored_site) {
                        never_run_unchunked("the probe of the last row reached a closing of an operation taken before the"
                                            " chunk or a node that sets its adjoints (the undo cannot mirror it)",
                                            0);
                  }
                  for (std::size_t z_i = aux.c09_mark_vs; z_i < cur_vs; z_i++) {
                        tape->var_stack_[z_i]->set_zero_adjoint();
                  }
                  for (std::size_t z_i = aux.c09_mark_vn; z_i < cur_vn; z_i++) {
                        tape->var_nochain_stack_[z_i]->set_zero_adjoint();
                  }
                  //// (cut PR1: the window's pool records and clones start the undo with their adjoints taken back, as
                  ////  G11z's seeded pass starts them; in place on the pool's own records)
                  for (long p = aux.c09_pool_at_open; p < st.taken; p++) {
                        st.pool[p].written = false;
                        if (st.pool[p].scans) st.pool[p].scan_adjoint = 0.0;
                  }
                  for (long p = aux.c09_clones_at_open; p < st.clones_taken; p++) {
                        st.clones[p].written = false;
                        if (st.clones[p].scans) st.clones[p].scan_adjoint = 0.0;
                  }
                  //// (cut D4: the branch for saved adjoints is gone, as c09_use_saved_adjs is never true)
                  for (std::size_t idx = aux.c09_prev_cycle_buf; idx < buf_size; idx++) {
                        stan::math::vari_value<double>* const vi = buf_data[idx].vi_.get();
                        if (vi != nullptr) {
                              vi->adj_ += -1.0;
                        }
                  }
                  //// (cut PU1: the undo marked by its evaluation, so a closing in it adds the exact negative of what the
                  ////  probe's pass added (piece_04's closing_node::chain), never -1 - seed)
                  aux.c09_undo_of_the_probe_of_the_evaluation = st.evaluations;
                  for (std::size_t rev_i = cur_vs; rev_i-- > aux.c09_prev_cycle_vs;) {
                        tape->var_stack_[rev_i]->chain();
                  }
                  aux.c09_undo_of_the_probe_of_the_evaluation = -1;
                  for (std::size_t z_i = aux.c09_mark_vs; z_i < cur_vs; z_i++) {
                        tape->var_stack_[z_i]->set_zero_adjoint();
                  }
                  for (std::size_t z_i = aux.c09_mark_vn; z_i < cur_vn; z_i++) {
                        tape->var_nochain_stack_[z_i]->set_zero_adjoint();
                  }
                  //// (cut PR1: and left taken back after the undo, so the flush that follows starts from zero)
                  for (long p = aux.c09_pool_at_open; p < st.taken; p++) {
                        st.pool[p].written = false;
                        if (st.pool[p].scans) st.pool[p].scan_adjoint = 0.0;
                  }
                  for (long p = aux.c09_clones_at_open; p < st.clones_taken; p++) {
                        st.clones[p].written = false;
                        if (st.clones[p].scans) st.clones[p].scan_adjoint = 0.0;
                  }
                  st.reverse_ran = saved_reverse_ran;
                  fast_kept_reads_of_this_chain() = saved_fast_kept;
                  aux.c09_last_flush_cross_iter = true;
                  c09_note_escaped_for_seal_check("the flush: a read carried across rows not through a recorded slot");
                  return false;
            }
            for (std::size_t idx = buf_mark; idx < aux.c09_prev_cycle_buf; idx++) {
                  stan::math::vari_value<double>* const vi = buf_data[idx].vi_.get();
                  if (vi != nullptr) {
                        chunk_sum += vi->val_;
                        vi->adj_ += 1.0;
                  }
            }
            for (std::size_t rev_i = aux.c09_prev_cycle_vs; rev_i-- > aux.c09_mark_vs;) {
                  tape->var_stack_[rev_i]->chain();
            }
      } else {
            for (std::size_t idx = buf_mark; idx < buf_size; idx++) {
                  stan::math::vari_value<double>* const vi = buf_data[idx].vi_.get();
                  if (vi != nullptr) {
                        chunk_sum += vi->val_;
                        vi->adj_ += 1.0;
                  }
            }
            for (std::size_t rev_i = cur_vs; rev_i-- > aux.c09_mark_vs;) {
                  tape->var_stack_[rev_i]->chain();
            }
      }
      //// (cut D4: no saved adjoints to move back, as c09_use_saved_adjs is never true)
      //// (cut D1: a frame slot at or below the frame of the hook, sum() or trampoline that called this flush lies in a
      ////  frame that has returned (the stack grows down; the 1 MiB window keeps it to the stack): its variable is never
      ////  read again, so it is retired, its held vari cleared, and neither pass below reads or writes its place; an
      ////  element slot (a buffer of the pool) is kept)
      {
            slots_written_by_the_flushed_chunks& slots_of_the_flush = slots_written_by_the_flushed_chunks_of_the_chain();
            const std::uintptr_t frame_of_the_flush = aux.c09_frame_of_the_flush;
            if (frame_of_the_flush != 0) {
                  for (Eigen::Index i = 0; i < slots_of_the_flush.n_slots; i++) {
                        const std::uintptr_t place = slots_of_the_flush.slot[i];
                        if (slots_of_the_flush.element[i] == 0 && place <= frame_of_the_flush
                            && (frame_of_the_flush - place) < (1ULL << 20)) {
                              slots_of_the_flush.held[i] = 0;
                              slots_of_the_flush.retired[i] = 1;
                        }
                  }
            }
            //// (cut XE1, ESSENTIAL: an element slot inside a buffer of vars made before
            ////  the chunk and freed in it is retired as a dead frame's slot is, so the flush never writes a slot node
            ////  into freed memory; the list of those ranges is then emptied for the next window)
            c09_live_heap_ranges_store& ranges_of_the_flush = c09_live_heap_ranges_of_the_chain();
            for (Eigen::Index f = 0; f < ranges_of_the_flush.n_freed; f++) {
                  const std::uintptr_t lo_of_the_freed = ranges_of_the_flush.freed_entries[f].base;
                  const std::uintptr_t end_of_the_freed = ranges_of_the_flush.freed_entries[f].end;
                  for (Eigen::Index i = 0; i < slots_of_the_flush.n_slots; i++) {
                        const std::uintptr_t place = slots_of_the_flush.slot[i];
                        if (slots_of_the_flush.element[i] != 0 && place >= lo_of_the_freed && place < end_of_the_freed) {
                              slots_of_the_flush.held[i] = 0;
                              slots_of_the_flush.retired[i] = 1;
                        }
                  }
            }
            ranges_of_the_flush.n_freed = 0;
      }
      //// (cut NL1 a: the slot partials run after the nuisance harvest below, not here)
      //// (the windows of rows this chunk made (lookup_chunk_window_entry's, piece 04): their arrays of vars or their nodes
      ////  may be in the chunk's arena, given back below, so every one is forgotten and made again if read later, whatever
      ////  it holds (a batch window may hold vars made before the chunk: forgetting it is always safe). The store keeps
      ////  them in the order they were made, so they are the windows above the count saved when the chunk opened: a
      ////  flush costs the windows it made, never every window of the evaluation)
      {
            piece04_walk_workspace_of_the_chain& ws = piece04_walk_workspace();
            if (ws.chunk_windows_eval == st.evaluations) {
                  for (std::size_t w = ws.chunk_windows_count; w-- > ws.chunk_windows_at_the_chunk_open;) {
                        ws.chunk_windows.data[w].vars = nullptr;
                  }
            }
      }
      //// (the shared nodes of nuisance values that nuisance_value made in this chunk (piece 02): on the chunk's arena,
      ////  given back below, while the block keeps them for BridgeStan's gradient call, which reads each node's adjoint
      ////  after the reverse. Each is given its adjoint now, the chunk's reverse having run, into the block's gradient
      ////  (zeroed first where first written, as every writer of it is), and forgotten, as the fused loop's flush does
      ////  (chunk_nuis_pos above), so a later read makes a node of its own and no value is read from a node given back.
      ////  Only the values of the range recorded while the chunk was open, and only nodes in the chunk's arena)
      {
            nuisance_values_made_in_the_open_loop_chunk& made
                = ::nico::made_once_per_chain::object_made_once<nuisance_values_made_in_the_open_loop_chunk,
                                                                the_nuisance_values_made_in_the_open_loop_chunk>();
            stan::math::internal::nicostan_nuisance_block_t* const blk
                = stan::math::internal::nicostan_nuisance_block_of_this_chain();
            if ((made.n_values > 0 || made.lo < made.hi) && blk != nullptr && blk->gradient != nullptr) {
                  //// (cut F2e: the walk, unchanged, in a frame of its own, called once a flush, so its loops' pointers
                  ////  and counts stay in registers, not spilled by c09_flush_chunk's own)
                  [](nuisance_values_made_in_the_open_loop_chunk& made,
                     stan::math::internal::nicostan_nuisance_block_t* const blk,
                     stan::math::ChainableStack::AutodiffStackStorage* const tape,
                     off_tls_aux_tables& aux) __attribute__((noinline)) {
                  auto& nodes = blk->nodes_by_value_on_the_main_tape;
                  //// (cut F2b: the walks' pointers and counts read once here, not through made, nodes and blk at every
                  ////  leaf; nothing in the walks changes them (the zeroing touches only the gradient and its record), so
                  ////  each leaf reads the same values, tests the same and writes the same as before)
                  const auto* const values_of_the_list = made.values.data();
                  const Eigen::Index n_values = made.n_values;
                  const int lo = made.lo;
                  stan::math::vari** const node_of_each_value = nodes.elements;
                  const int n_nodes = static_cast<int>(nodes.count);
                  double* const gradient = blk->gradient;
                  //// (the chunk's leaf list first, then fill_nuisance_vars_bulk's range: one walk, k < n_values the list)
                  const int end = std::min(made.hi, n_nodes);
                  const Eigen::Index n_walk = n_values + (lo < end ? static_cast<Eigen::Index>(end - lo) : 0);
                  //// (pass 1: the values that will be added to, the same ones as below, zeroed where first written by one
                  ////  call per run of consecutive values, so a loop's leaves of mu[1], mu[2], ... take one call a chunk
                  ////  in place of one a leaf; zeroing a value touches only it and the record, so zeroing all before any
                  ////  is added gives the same gradient; a value walked twice is zeroed twice, the second a no-op)
                  //// (cut F2c: each walk is two loops, the chunk's own list (k < n_values) and then the bulk range
                  ////  (k >= n_values), the same entries in the same order as one walk; cut F1 already left the list's
                  ////  entries without the bounds test and the window call, so the list's loop has no out-of-line call
                  ////  in pass 2 and keeps its pointers in registers; pass 1's run is carried from one loop to the next)
                  int run_first = 0;
                  int run_end = 0;
                  //// (cut FL1: each run written into the block's gradient as it closes, in place of pass 1's zeroing
                  ////  and pass 2's second walk. The engine's one zeroing, told that this run is assigned, gives true
                  ////  only when the run lies in no range of the record: its rows are then assigned their node's
                  ////  adjoint, with no zeros written. Otherwise it has zeroed them where first written and each is added,
                  ////  only when not 0, as pass 2 added. Then each node's adjoint is set to 0, as pass 2 set it (NL1 b).
                  ////  A run holds only nodes that passed every test above, so it writes the nodes pass 2 wrote; each
                  ////  adjoint is read again here at the close, never carried from the visit (a value named twice))
                  const auto write_the_run = [&](const int first, const int last) {
                        if (stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(blk, gradient + first,
                                                                                                          last - first)) {
                              for (int u = first; u < last; u++) {
                                    stan::math::vari* const node_u = node_of_each_value[static_cast<std::size_t>(u)];
                                    gradient[u] = node_u->adj_;
                                    node_u->adj_ = 0.0;
                              }
                        } else {
                              for (int u = first; u < last; u++) {
                                    stan::math::vari* const node_u = node_of_each_value[static_cast<std::size_t>(u)];
                                    const double d = node_u->adj_;
                                    if (d != 0.0) {
                                          gradient[u] += d;
                                    }
                                    node_u->adj_ = 0.0;
                              }
                        }
                  };
                  //// (cut F1: an entry of the chunk's own list, k < n_values, was added only where nuisance_value made
                  ////  nodes[v] on this chunk's arena with v inside the block, so only the bulk range is tested)
                  for (Eigen::Index k = 0; k < n_values; k++) {
                        const int v = static_cast<int>(values_of_the_list[k]);
                        stan::math::vari* const node = node_of_each_value[static_cast<std::size_t>(v)];
                        if (node == nullptr) continue;
                        if (node->adj_ == 0.0) continue;
                        if (v == run_end && run_end > run_first) {
                              run_end++;
                              continue;
                        }
                        if (run_end > run_first) {
                              write_the_run(run_first, run_end);
                        }
                        run_first = v;
                        run_end = v + 1;
                  }
                  for (Eigen::Index k = n_values; k < n_walk; k++) {
                        const int v = lo + static_cast<int>(k - n_values);
                        if (v < 0 || v >= n_nodes) continue;
                        stan::math::vari* const node = node_of_each_value[static_cast<std::size_t>(v)];
                        if (node == nullptr) continue;
                        if (!tape->memalloc_.c09_in_window(aux.c09_mem_cp, static_cast<const void*>(node))) {
                              continue;
                        }
                        if (node->adj_ == 0.0) continue;
                        if (v == run_end && run_end > run_first) {
                              run_end++;
                              continue;
                        }
                        if (run_end > run_first) {
                              write_the_run(run_first, run_end);
                        }
                        run_first = v;
                        run_end = v + 1;
                  }
                  if (run_end > run_first) {
                        write_the_run(run_first, run_end);
                  }
                  //// (pass 2 before cut FL1, kept, never compiled: each run now writes its nodes as it closes, above)
#if 0
                  //// (pass 2: each value's adjoint added, as before, and its node forgotten; the list, then the bulk range)
                  for (Eigen::Index k = 0; k < n_values; k++) {
                        const int v = static_cast<int>(values_of_the_list[k]);
                        stan::math::vari* const node = node_of_each_value[static_cast<std::size_t>(v)];
                        if (node == nullptr) continue;
                        const double d = node->adj_;
                        if (d != 0.0) {
                              gradient[v] += d;
                        }
                        //// (cut NL1 b: the adjoint taken and set to 0, the node kept until the slot partials have read it)
                        node->adj_ = 0.0;
                  }
                  for (Eigen::Index k = n_values; k < n_walk; k++) {
                        const int v = lo + static_cast<int>(k - n_values);
                        if (v < 0 || v >= n_nodes) continue;
                        stan::math::vari* const node = node_of_each_value[static_cast<std::size_t>(v)];
                        if (node == nullptr) continue;
                        if (!tape->memalloc_.c09_in_window(aux.c09_mem_cp, static_cast<const void*>(node))) {
                              continue;
                        }
                        const double d = node->adj_;
                        if (d != 0.0) {
                              gradient[v] += d;
                        }
                        //// (cut NL1 b: the adjoint taken and set to 0, the node kept until the slot partials have read it)
                        node->adj_ = 0.0;
                  }
#endif  //// (end of pass 2 before cut FL1)
                  }(made, blk, tape, aux);
            }
      }
      //// (cut NL1 a: the slot partials after the harvest above: their seeded passes zero the window's nochain stack,
      ////  where nuisance_value's leaves are (piece_02), so run before it they gave each leaf of the block the last
      ////  seed's partial in place of the chunk's real adjoint, a wrong gradient with no stop. Nothing between the
      ////  chunk's reverse and here returns, and nothing above reads what the partials or the restores change)
      c09_partials_of_the_slots(tape, aux);
      //// (cut NL1 b: the chunk's leaves forgotten only now, after the slot partials tested them after each seed, the
      ////  same nodes the harvest walked (the chunk's own list, then the bulk range's nodes in the window), and the list
      ////  emptied for the next chunk)
      {
            nuisance_values_made_in_the_open_loop_chunk& made_of_the_chunk
                = ::nico::made_once_per_chain::object_made_once<nuisance_values_made_in_the_open_loop_chunk,
                                                                the_nuisance_values_made_in_the_open_loop_chunk>();
            stan::math::internal::nicostan_nuisance_block_t* const block_of_the_leaves
                = stan::math::internal::nicostan_nuisance_block_of_this_chain();
            if ((made_of_the_chunk.n_values > 0 || made_of_the_chunk.lo < made_of_the_chunk.hi)
                && block_of_the_leaves != nullptr && block_of_the_leaves->gradient != nullptr) {
                  auto& nodes_of_the_block = block_of_the_leaves->nodes_by_value_on_the_main_tape;
                  stan::math::vari** const node_of_each_value = nodes_of_the_block.elements;
                  const int n_nodes = static_cast<int>(nodes_of_the_block.count);
                  for (Eigen::Index k = 0; k < made_of_the_chunk.n_values; k++) {
                        node_of_each_value[static_cast<std::size_t>(made_of_the_chunk.values.data()[k])] = nullptr;
                  }
                  const int end_of_the_range = std::min(made_of_the_chunk.hi, n_nodes);
                  for (int v = std::max(made_of_the_chunk.lo, 0); v < end_of_the_range; v++) {
                        stan::math::vari* const node = node_of_each_value[static_cast<std::size_t>(v)];
                        if (node != nullptr && tape->memalloc_.c09_in_window(aux.c09_mem_cp, static_cast<const void*>(node))) {
                              node_of_each_value[static_cast<std::size_t>(v)] = nullptr;
                        }
                  }
            }
            made_of_the_chunk.lo = std::numeric_limits<int>::max();
            made_of_the_chunk.hi = 0;
            made_of_the_chunk.n_values = 0;
      }
      c09_cut_the_outer_nodes_of_the_chunk();
      st.reverse_ran = saved_reverse_ran;
      fast_kept_reads_of_this_chain() = saved_fast_kept;
      //// (cut SR1c: a node this flush gives back may still be held by a temporary of an expression of log_prob around the
      ////  add of an inlined _lp function, and read after the flush; nothing at the add tells it from a dead operand, so the
      ////  bytes and the pool entries of every other window are held for one more chunk, and a read of them stops by name
      ////  (the read note and the handle resolver). The window and the pool are given back with the held ones, a top
      ////  segment, only when the chunk opened exactly at the held top; else as before, and the held ones stay unused)
      const stan::math::stack_alloc::c09_checkpoint top_of_the_window = tape->memalloc_.c09_save();
      const long taken_of_the_window = st.taken;
      //// (cut XR1-P: in the probe the flush gives nothing back, so no window is given back
      ////  with another)
      const bool the_probe = c09_the_probe_of_the_process.load(std::memory_order_relaxed);
      //// (cut SR1c, 4a: the slot nodes this flush makes, counted from its own flags (one a needed write for v4, one a slot
      ////  made for v3); made at the window's bottom they must stay below its last cycle, where a temporary of the add's
      ////  expression lives, or they would write over it and a read of it would look like a slot node's. When they would
      ////  reach it, the window is held whole and its slot nodes made above it, as a window that crossed a block)
      std::size_t slot_nodes_of_the_flush = 0;
      {
            const slots_written_by_the_flushed_chunks& slots_of_the_count = slots_written_by_the_flushed_chunks_of_the_chain();
            if (slots_of_the_count.v4_ran) {
                  slot_nodes_of_the_flush += static_cast<std::size_t>(slots_of_the_count.v4_n_needed);
            }
            for (Eigen::Index i = 0; i < slots_of_the_count.n_slots; i++) {
                  if (slots_of_the_count.made[i] != 0) slot_nodes_of_the_flush++;
            }
            slot_nodes_of_the_flush += static_cast<std::size_t>(slots_of_the_count.n_deferred_parents);
      }
      //// (cut NW1 e: the arena's own bytes, where the slot nodes are made, never the numbers of the evaluation's)
      const std::size_t bytes_before_the_last_cycle
          = tape->memalloc_.c09_arena_bytes_since(aux.c09_mem_cp) - tape->memalloc_.c09_arena_bytes_since(aux.c09_row_cp);
      const bool slot_nodes_reach_the_last_cycle
          = sizeof(c09_node_of_a_slot_vari) * (slot_nodes_of_the_flush + 1) > bytes_before_the_last_cycle;
      //// (cut XR1-P: in the probe every window is held as one that crossed a block: nothing restored, its slot nodes
      ////  made above it, the store not set back, and its operations kept taken (st.taken = taken_of_the_window below))
      const bool crossed_a_block
          = the_probe || aux.c09_mem_cp.cur_block != top_of_the_window.cur_block || slot_nodes_reach_the_last_cycle;
      //// (cut SR1f: the held window and this one go back together only when this one did not cross a block: a window
      ////  that crossed a block (or whose slot nodes would reach its last cycle) is held, never given back in this
      ////  evaluation, so a temporary of its last cycle in the new block stays under the read test)
      const bool both_back = !crossed_a_block && aux.c09_held && pool_mark == aux.c09_held_pool_hi
                             && aux.c09_mem_cp.cur_block == aux.c09_held_hi.cur_block
                             && aux.c09_mem_cp.next_loc == aux.c09_held_hi.next_loc;
      const long taken_before_the_cut = st.taken;
      if (st.taken > pool_mark) {
            st.taken = pool_mark;
      }
      if (both_back) {
            st.taken = aux.c09_held_pool_lo;
            //// (cut SR1h: both windows go back, so the next row makes its nodes from the held window's low place up;
            ////  a temporary of the statement still running after its add points into this window's last cycle, so the
            ////  next cycle end's CE1 tests that row against the bytes from the held low place to that cycle's start)
            const std::size_t from_the_held_low = tape->memalloc_.c09_arena_bytes_since(aux.c09_held_lo);
            const std::size_t from_the_last_cycle = tape->memalloc_.c09_arena_bytes_since(aux.c09_row_cp);
            aux.c09_ce1_limit_after_both_back
                = from_the_held_low > from_the_last_cycle ? from_the_held_low - from_the_last_cycle : 0;
      } else {
            //// (cut SR1h b: any other flush, after its cycle end's CE1 has run, leaves no limit of an earlier loop)
            aux.c09_ce1_limit_after_both_back = static_cast<std::size_t>(-1);
      }
      aux.c09_window_rows = 0;
      aux.c09_window_adds_seen = 0;
      c09_row_window_len_of_this_chain() = 0;
      //// (cut XR1-P: in the probe, every vari this flush would give back gets the POISON word
      ////  in its first word (its vtable), its value and adjoint kept, so the forward stays right; cut from the stacks
      ////  below, no virtual call ever reaches it, a reverse included. Every operation it would give back is marked and
      ////  kept taken. A later read of either is the read sampling would make of a node or row given back)
      if (the_probe) {
            for (std::size_t q = aux.c09_mark_vs; q < tape->var_stack_.size(); q++) {
                  *reinterpret_cast<std::uintptr_t*>(tape->var_stack_[q]) = c09_poison_word;
            }
            for (std::size_t q = aux.c09_mark_vn; q < tape->var_nochain_stack_.size(); q++) {
                  *reinterpret_cast<std::uintptr_t*>(tape->var_nochain_stack_[q]) = c09_poison_word;
            }
            for (long k = pool_mark; k < taken_of_the_window; k++) {
                  st.pool[static_cast<std::size_t>(k)].given_back_in_the_probe = true;
            }
      }
      tape->var_stack_.resize(aux.c09_mark_vs);
      tape->var_nochain_stack_.resize(aux.c09_mark_vn);
      //// (cut XR1-P b: in the probe nothing is freed, so a chainable_alloc read after the flush
      ////  is the read it was, never a use-after-free; the probe's one gradient frees them at its end as Stan does)
      if (!the_probe) {
            for (std::size_t a = aux.c09_mark_va; a < tape->var_alloc_stack_.size(); a++) {
                  delete tape->var_alloc_stack_[a];
            }
            tape->var_alloc_stack_.resize(aux.c09_mark_va);
      }
      //// (cut SR1c: a window that crossed a block is never given back in this evaluation, its slot nodes made above it,
      ////  and it is held for the read test until the next flush; at most once a block)
      if (!crossed_a_block || both_back) {
            tape->memalloc_.c09_restore(both_back ? aux.c09_held_lo : aux.c09_mem_cp);
      }
      c09_nodes_of_the_slots(tape);
      //// (cut SR1h c: the slot nodes are made from the held window's low place up, before the next row's start is
      ////  noted at the reopen, so their bytes come off the limit; the held low place is still the restored place here)
      if (both_back) {
            const std::size_t made_by_the_slot_nodes = tape->memalloc_.c09_arena_bytes_since(aux.c09_held_lo);
            const std::size_t limit = aux.c09_ce1_limit_after_both_back;
            aux.c09_ce1_limit_after_both_back = limit > made_by_the_slot_nodes ? limit - made_by_the_slot_nodes : 0;
      }
      const stan::math::stack_alloc::c09_checkpoint end_of_the_slot_nodes = tape->memalloc_.c09_save();
      const bool hold_in_place = !both_back && !crossed_a_block
                                 && end_of_the_slot_nodes.cur_block == top_of_the_window.cur_block
                                 && end_of_the_slot_nodes.next_loc < top_of_the_window.next_loc;
      aux.c09_held = !both_back && (hold_in_place || crossed_a_block);
      if (aux.c09_held) {
            aux.c09_held_lo = crossed_a_block ? aux.c09_mem_cp : end_of_the_slot_nodes;
            aux.c09_held_hi = top_of_the_window;
            aux.c09_held_pool_lo = pool_mark;
            aux.c09_held_pool_hi = taken_of_the_window;
            st.taken = taken_of_the_window;
            if (hold_in_place) {
                  //// (the arena's top moved over the window's old bytes, left as they were: the next chunk opens above)
                  tape->memalloc_.c09_restore(top_of_the_window);
            }
      }
      //// (cut FR1 + FR2: the operations at or above the FINAL taken (a held window,
      ////  kept taken, is not given back) are taken again at the same numbers in THIS evaluation, so nothing that names
      ////  one of them by number, for this evaluation, may outlive the cut: the fast single-row cache, the range and
      ////  gather CSEs, the direct row writes, the row slices and the column-array hints; and each given-back
      ////  operation's own marks of this evaluation go back to none, so a new operation there never reads its kept
      ////  values, rows or room. Marks of earlier evaluations, which carry from one evaluation to the next, are left)
      //// (cut K2: every entry of the workspace key set to none, as the one key was; cut K3: its eight entries. Once,
      ////  here: when this window took operations (K2's own rule) or taken went down below them (FR2 d: a both_back
      ////  whose window above pool_mark took nothing))
      if ((taken_before_the_cut > pool_mark || st.taken < taken_before_the_cut) && aux.l2_keys != nullptr) {
            for (int q = 0; q < 8; q++) aux.l2_keys[q] = 0;
      }
      if (st.taken < taken_before_the_cut) {
            forget_every_name_of_the_operations_given_back(st.taken,
                                                           std::numeric_limits<long>::max(),
                                                           taken_before_the_cut);
      }
      //// (cut C2a part A R2: the numbers of the evaluation follow the arena exactly, after the
      ////  seeded passes and the slot nodes. A plain give-back (no window held now, none given back with it): back to the
      ////  place at the open. both_back: back to the held window's open place, so both windows' carves go. A window held
      ////  (in place, or crossed a block): no set-back, and its open place kept for the both_back that gives it back. A
      ////  held place of another evaluation of the store is never put back: the open place instead. back_to_the_place's
      ////  "already below" throw stays (G-c). An abort, escape or stop never comes here (R3))
      {
            const bool plain_give_back = !both_back && !aux.c09_held;
            if (both_back || plain_give_back) {
                  place_of_the_store back_to;
                  const bool the_held_place = both_back
                                              && (aux.c09_store_of_the_held_evaluation == aux.c09_store_at_open_evaluation
                                                  || aux.c09_store_of_the_held_evaluation < 0);
                  back_to.evaluation = the_held_place ? aux.c09_store_of_the_held_evaluation : aux.c09_store_at_open_evaluation;
                  back_to.current = the_held_place ? aux.c09_store_of_the_held_current : aux.c09_store_at_open_current;
                  back_to.used = the_held_place ? aux.c09_store_of_the_held_used : aux.c09_store_at_open_used;
                  back_to.n_given_back
                      = the_held_place ? aux.c09_store_of_the_held_given_back : aux.c09_store_at_open_given_back;
                  //// (cut BS2 b: and the big requests' cursor)
                  back_to.big_current = the_held_place ? aux.c09_store_of_the_held_big_current : aux.c09_store_at_open_big_current;
                  back_to_the_place(back_to);
            }
            if (aux.c09_held) {
                  aux.c09_store_of_the_held_evaluation = aux.c09_store_at_open_evaluation;
                  aux.c09_store_of_the_held_current = aux.c09_store_at_open_current;
                  aux.c09_store_of_the_held_used = aux.c09_store_at_open_used;
                  aux.c09_store_of_the_held_given_back = aux.c09_store_at_open_given_back;
                  aux.c09_store_of_the_held_big_current = aux.c09_store_at_open_big_current;
            }
      }
      //// (cut R4, with TH2 b: the 4 fast kept-read slots emptied, as at the evaluation's start
      ////  (piece_00 :2952-2954), so a handle of an operation this flush gave back or holds misses them and its val()
      ////  takes value_of_a_row_of_an_operation, whose held-pool test sends it to var_of_a_handle's named stop)
      for (int e = 0; e < 4; e++) {
            st.fast_kept_slots[e].op_tag = 0u;
      }
      //// (cut SR1c: the next row's inline span starts at the old top, so a read of the bytes given back reaches the note)
      aux.c09_old_top = top_of_the_window;
      if (aux.nan_vari_raw != 0 && aux.nan_vari_nochain_idx >= aux.c09_mark_vn) {
            aux.nan_vari_raw = 0;
      }
      flushed_val += chunk_sum;
      aux.c09_chunks_flushed++;
      return true;

}
class c09_flushed_grad_vari final : public stan::math::vari {

      stan::math::vari_value<double>** const vis_;
      const double* const partials_;
      const std::size_t count_;

 public:
      c09_flushed_grad_vari(
          const double val,
          stan::math::vari_value<double>** const vis,
          const double* const partials,
          const std::size_t count)
          : stan::math::vari(val),
            vis_(vis),
            partials_(partials),
            count_(count) {}
      void chain() final {

            const double seed = adj_;
            if (seed == 0.0) {
                  return;
            }
            for (std::size_t i = 0; i < count_; i++) {
                  vis_[i]->adj_ += seed * partials_[i];
            }

      }

};
inline stan::math::var_value<double> c09_finalize_flushed_var(
    const double flushed_val) noexcept {

      off_tls_aux_tables& aux = off_tls_aux();
      //// (cut D7: c09_use_saved_adjs is never true (D4), so its test here always held: the saved nodes are no longer
      ////  looked up, and the path that read them after this block is gone)
      {
            if (aux.c09_chunks_flushed == 0) {
                  return stan::math::var_value<double>(flushed_val);
            }
            stan::math::ChainableStack::AutodiffStackStorage* const tape
                = stan::math::ChainableStack::instance_;
            if (tape == nullptr) {
                  return stan::math::var_value<double>(flushed_val);
            }
            //// (only the nodes outside the chunks that the chunks read, recorded by the read hook and cut at each
            ////  flush; with no repeats across the chunks, so each node is counted and taken once)
            outer_nodes_read_by_the_flushed_chunks& outer = outer_nodes_read_by_the_flushed_chunks_of_the_chain();
            //// (cut S1: every cut entry [0, first_of_the_chunk) is distinct and already in outer.table; deduplicate
            ////  any uncut tail [first_of_the_chunk, count) in O(tail) via c09_cut_the_outer_nodes_of_the_chunk instead
            ////  of sorting all outer.count entries)
            if (outer.first_of_the_chunk != outer.count) {
                  c09_cut_the_outer_nodes_of_the_chunk();
            }
            std::uintptr_t* const nodes = outer.nodes.data();
            const Eigen::Index n_distinct = outer.count;
            std::size_t n_nz = 0;
            for (Eigen::Index k = 0; k < n_distinct; k++) {
                  if (reinterpret_cast<const stan::math::vari_value<double>*>(nodes[k])->adj_ != 0.0) {
                        n_nz++;
                  }
            }
            if (reports()) {
                  std::fprintf(
                      stderr,
                      "FLUSHED LOOP FINISHED: %ld outer nodes read by its chunks, %zu given an adjoint\n",
                      static_cast<long>(n_distinct),
                      n_nz);
            }
            if (n_nz == 0) {
                  outer.count = 0;
                  outer.first_of_the_chunk = 0;
                  c09_forget_the_outer_table(outer);
                  return stan::math::var_value<double>(flushed_val);
            }
            stan::math::vari_value<double>** const vis_arena
                = pointers_kept_for_a_read<stan::math::vari_value<double>*>(static_cast<long>(n_nz));
            double* const partials_arena = numbers_kept_for_a_read(static_cast<long>(n_nz));
            std::size_t out_i = 0;
            for (Eigen::Index k = 0; k < n_distinct; k++) {
                  stan::math::vari_value<double>* const sv
                      = reinterpret_cast<stan::math::vari_value<double>*>(nodes[k]);
                  if (sv->adj_ != 0.0) {
                        vis_arena[out_i] = sv;
                        partials_arena[out_i] = sv->adj_;
                        sv->adj_ = 0.0;
                        out_i++;
                  }
            }
            outer.count = 0;
            outer.first_of_the_chunk = 0;
            c09_forget_the_outer_table(outer);
            return stan::math::var_value<double>(
                new c09_flushed_grad_vari(
                    flushed_val,
                    vis_arena,
                    partials_arena,
                    out_i));
      }

}
//// (chunk-by-chunk CSR Jacobian collapse for opaque sequential vector-fill loops: mu[i] = f(...))
template <typename T>
struct vec_collapse_carved_buf {

      T* data = nullptr;
      std::size_t size = 0;
      std::size_t cap = 0;
      const char* store_name = "";

      void ensure(const std::size_t need) {
            if (need <= cap) return;
            const std::size_t base_cap = (cap == 0) ? need : (cap * 2);
            const std::size_t new_cap = (base_cap >= need) ? base_cap : need;
            T* const next = static_cast<T*>(::nico::made_once_per_chain::take(
                64,
                new_cap * sizeof(T),
                store_name));
            if (data != nullptr && size > 0) {
                  std::memcpy(next, data, size * sizeof(T));
            }
            ::nico::made_once_per_chain::release(data);
            data = next;
            cap = new_cap;
      }
      void push(const T& v) {
            ensure(size + 1);
            data[size++] = v;
      }
      bool try_push_no_throw(const T& v, const char*& err_out) noexcept {
            if (size >= cap) {
                  if (::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
                        if (err_out == nullptr) err_out = store_name;
                        return false;
                  }
                  try {
                        ensure(size + 1);
                  } catch (...) {
                        if (err_out == nullptr) err_out = store_name;
                        return false;
                  }
            }
            data[size++] = v;
            return true;
      }
      ~vec_collapse_carved_buf() {
            ::nico::made_once_per_chain::release(data);
            data = nullptr;
            size = 0;
            cap = 0;
      }

};
//// (structural-only consumer plan kept across gradients: zero values, zero lp, zero derivatives)
struct fused_operand_desc {

      int kind = 0;
      const double* data_ptr = nullptr;
      const int* int_ptr = nullptr;
      long rows = 0;
      long cols = 0;
      long leading = 0;
      long stride = 1;
      double const_number = 0.0;
      int const_integer = 0;
      std::intptr_t var_slot_offset = 0;
      bool has_var_slot_offset = false;

};
//// (cut SP1: what every fill of one statement shares, kept once for all its fills: the
////  consumer and, per operand, its kind and layout. The per-i parts of an operand (where its numbers or integers
////  are, its number, its var-slot offset from the filled vector) are the plan's own, so each descriptor here
////  keeps them at their defaults)
struct fused_loop_shape {

      long R = 0;
      int consumer_name = -1;
      bool consumer_propto = false;
      int consumer_slot = -1;
      int consumer_n_operands = 0;
      double (*consumer_forward)(operation&, long, long) = nullptr;
      void (*consumer_reverse)(operation&, long, long, double) = nullptr;
      int consumer_scratch_columns = 0;
      //// (fixed count of consumer operand slots: a closing consumer with more than 8 operands is not fused;
      ////  one_var operands are bound to their pre-loop model frame slot relative to vec_obj and verified on
      ////  the live tape before arming and again at the closing check)
      fused_operand_desc other_ops[8]{};

};
//// (cut SP1: one per-i value of an operand, read by its kind: its numbers, its integers, its number, or its var
////  slot's offset from the filled vector)
struct fused_operand_value {

      const double* data_ptr = nullptr;
      const int* int_ptr = nullptr;
      double const_number = 0.0;
      std::intptr_t var_slot_offset = 0;
      //// (cut SC1 c1: where this fill's own one_var operand was last found on the tape: an
      ////  index of var_stack_ when at least 0, of var_nochain_stack_ as -2 - index, -1 none; tested first by the arm,
      ////  which walks the stacks as before only when it misses)
      long vari_index_hint = -1;

};
struct fused_loop_plan {

      bool has_plan = false;
      bool owned_by_other_path = false;
      bool owned_by_range = false;
      const void* handed_vec_this_eval = nullptr;
      std::size_t handed_start_vs_this_eval = 0;
      long handed_R_this_eval = 0;
      const char* reject_reason = nullptr;
      //// (cut SP1: its statement's shape in the store's shapes, and its first operand value in the store's
      ////  plan_values, one value per operand of the consumer; both set with has_plan)
      std::size_t shape = 0;
      std::size_t first_value = 0;

};
struct fused_loop_probe {

      const void* vec_obj = nullptr;
      const void* vec_data = nullptr;
      //// (cut IF1 d: where the fill's last row lives, when it is not vec_data + R - 1 (an
      ////  array of vectors, x[n - 1][J - 1], set by its arm in sizing); read by the add's probe check)
      const void* last_element = nullptr;
      //// (cut NF1: the raw word of the last row when the probe began, only row 0 written then;
      ////  the row is unwritten whilst its word is that word, a written NaN included, with no NaN sentinel)
      std::uintptr_t raw_of_the_last_at_its_start = 0;
      std::uintptr_t raw_of_row_one_at_its_start = 0;
      bool knows_the_last_at_its_start = false;
      stan::math::vari_value<double>* first_vi = nullptr;
      long held_op = -1;
      long R = 0;
      std::size_t loop_start_vs = 0;
      std::size_t loop_start_vn = 0;
      std::size_t last_rec_vs = 0;
      std::size_t loop_seq = 0;
      int readers_seen = 0;
      bool closed_by_rewrite = false;
      bool recurrence_so_far = false;
      bool recurrence_failed_once = false;
      bool written_by_range = false;

};
struct fused_held_read {

      long dep_op = -1;
      long local_row = 0;
      stan::math::vari_value<double>* vi = nullptr;

};
struct fused_loop_completed {

      std::size_t loop_seq = 0;
      long target_op = -1;
      const void* vec_obj = nullptr;
      double lp_sum = 0.0;
      std::size_t outer_off = 0;
      std::size_t outer_count = 0;
      stan::math::vari_value<double>* used_nonloop_vis[8]{};
      bool consumed = false;

};
//// (cut SC2: a place of the table of the completed fills by their vector: the vector's
////  address (0 an empty place) and its newest entry's index in the completed list)
struct fused_loop_vector_key {

      std::uintptr_t address = 0;
      long index = -1;

};
//// (cut RP1 b: a fill's F and its consumer C, freed at its completion in that evaluation, for the next arm)
struct fused_loop_freed_pair {

      long F = -1;
      long C = -1;
      long evaluation = -1;
      //// (cut RP2: the block's numbers, F first, in order: 2 for a vector's pair, F, C and
      ////  its views for a matrix; and the matrix's rows and columns, so a matrix arm reuses only an exact fit (p1))
      long count = 2;
      long rows = 0;
      long cols = 0;

};
class fused_loop_closing_vari final : public stan::math::vari {

      std::size_t n_;
      stan::math::vari_value<double>** vis_;
      double* adjs_;

 public:
      fused_loop_closing_vari(
          const double val,
          const std::size_t n,
          stan::math::vari_value<double>** vis,
          double* adjs)
          : stan::math::vari(val), n_(n), vis_(vis), adjs_(adjs) {}
      void chain() final {
            const double s = adj_;
            if (s == 0.0) return;
            for (std::size_t j = 0; j < n_; j++) {
                  vis_[j]->adj_ += s * adjs_[j];
            }
      }

};
//// (strictly O(n_loops) + O(chunk_size) + O(n_scalar_leaves) fused loop store: zero O(N) arrays)
struct collapsed_vec_store {

      //// (per-loop structural plans — never reset per evaluation; zero values or derivatives kept)
      vec_collapse_carved_buf<fused_loop_plan> plans{nullptr, 0, 0, "fused_loop plans"};
      //// (cut SP1: the plans' shapes, one per statement, matched against the last 8 made so
      ////  that statements alternating in a loop share theirs; and every plan's per-operand values, in order; both
      ////  made with the plans in sizing and wiped with them)
      vec_collapse_carved_buf<fused_loop_shape> shapes{nullptr, 0, 0, "fused_loop shapes"};
      vec_collapse_carved_buf<fused_operand_value> plan_values{nullptr, 0, 0, "fused_loop plan values"};
      //// (cut SP1: how many plans hold a handed vector in this evaluation, so the walks over all plans for one run
      ////  only when one does)
      std::size_t plans_handed_this_eval = 0;

      //// (sizing eval 1 per-loop probes: O(n_loops) metadata only, reset per eval)
      vec_collapse_carved_buf<fused_loop_probe> probes{nullptr, 0, 0, "fused_loop probes"};

      //// (per-loop completed results within one evaluation: O(n_loops), reset per eval)
      vec_collapse_carved_buf<fused_loop_completed> completed{nullptr, 0, 0, "fused_loop completed"};
      //// (cut SC2: the completed fills held by the mark, by their vector's address: open
      ////  addressing, a power of two of places at least four times the completed list's own carved room (c1), so a
      ////  closing, a free and a fold each find their entry in O(1); emptied at each evaluation. And how many entries
      ////  still hold their F, the only ones the closing's walk still looks at)
      vec_collapse_carved_buf<fused_loop_vector_key> vector_keys{nullptr, 0, 0, "fused_loop vector keys"};
      std::size_t vector_keys_used = 0;
      std::size_t completed_with_an_F = 0;

      //// (chunk-local scratch: O(chunk_size) only, dropped by c09_restore after each chunk)
      vec_collapse_carved_buf<stan::math::vari_value<double>*> chunk_ys{nullptr, 0, 0, "fused_loop chunk_ys"};
      vec_collapse_carved_buf<stan::math::vari_value<double>*> chunk_nuis_vis{nullptr, 0, 0, "fused_loop chunk_nuis_vis"};
      vec_collapse_carved_buf<int> chunk_nuis_pos{nullptr, 0, 0, "fused_loop chunk_nuis_pos"};
      vec_collapse_carved_buf<long> chunk_held_deps{nullptr, 0, 0, "fused_loop chunk_held_deps"};
      vec_collapse_carved_buf<fused_held_read> chunk_held_reads{nullptr, 0, 0, "fused_loop chunk_held_reads"};
      vec_collapse_carved_buf<long> single_row_dag{nullptr, 0, 0, "fused_loop single_row_dag"};

      stan::math::vari_value<double>* active_used_nonloop_vis[8]{};

      const void* rec_start_vec = nullptr;
      long rec_start_R = 0;
      std::size_t rec_start_vs = 0;
      std::size_t loops_seen_this_eval = 0;
      std::size_t active_loop_seq = 0;
      bool active = false;
      bool pending = false;
      const void* target_vec = nullptr;
      //// (cut AF1 c: true while the engine itself holds or waits on the fill's target, whose storage then lets go of
      ////  its old buffer through r1; r1 forgets the target only when this is false)
      bool engine_holds_its_target = false;
      //// (cut RV2 (b): the fill's target is a row vector, held through the row storage)
      bool target_is_a_row = false;
      //// (cut RD2 (1): the operation the target held before the arm, 0 for none, kept alive by one holder of the
      ////  fill's own until the fill ends, so a read of a row the fill has not yet written can take it from there;
      ////  its rows)
      std::uintptr_t operation_of_before = 0;
      long rows_of_before = 0;
      //// (cut TP1c: a matrix filled element by element is the collapse's R * C rows; its
      ////  matrix, shape and order (0 not known yet, 1 columns: k = i + j R, 2 rows: k = i C + j), set at the arm and
      ////  at its second write)
      const void* matrix_of_the_fill = nullptr;
      long rows_of_the_fill = 0;
      long columns_of_the_fill = 0;
      int order_of_the_fill = 0;
      //// (cut RP1 b: the armed fill's form, 1 for a fill of one column vector of the
      ////  model, the only form whose F and C are freed at completion; the evaluation's completed-fill mark, an
      ////  operation set up as a finished F, made at the first such arm of the evaluation, below every loop chunk's
      ////  pool_mark; and the freed (F, C) pairs, carved as the store's other lists are, reused by the next arm)
      int form_of_the_fill = 0;
      //// (cut RP2: a matrix fill's block of numbers: the cursor over a reused block's view numbers and its end (-1 when
      ////  no block was reused), one past the fill's last number, and whether F, C and its views are that block whole)
      long next_reused_view = -1;
      long end_of_the_reused_block = -1;
      long end_of_the_block = -1;
      bool block_is_whole = false;
      long mark_op = -1;
      long mark_evaluation = -1;
      vec_collapse_carved_buf<fused_loop_freed_pair> freed_pairs{nullptr, 0, 0, "fused_loop freed pairs"};
      long target_op = -1;
      long consumer_op = -1;
      long R = 0;
      long chunk_W = 0;
      long last_row = -1;
      long chunk_start = 0;
      double active_lp_sum = 0.0;
      const char* pending_hook_error = nullptr;
      std::size_t chunk_mark_vs = 0;
      std::size_t chunk_mark_vn = 0;
      std::size_t chunk_mark_va = 0;
      stan::math::stack_alloc::c09_checkpoint chunk_mem_cp{};
      long chunk_pool_mark = 0;
      bool cb_saved = false;
      int cb_saved_current = 0;
      long cb_saved_used = 0;
      int cb_after_fc_current = 0;
      long cb_after_fc_used = 0;
      //// (the bytes of one chunk the plans were made at: never the model's N)
      double plan_chunks_bytes = 0.0;
      long plan_chunks_N_chunks = 0;
      std::uintptr_t caller_anchor = 0;

      void reset_chunk_scratch() noexcept {
            chunk_ys.size = 0;
            chunk_nuis_vis.size = 0;
            chunk_nuis_pos.size = 0;
            chunk_held_deps.size = 0;
            chunk_held_reads.size = 0;
            single_row_dag.size = 0;
      }

};
inline collapsed_vec_store& collapsed_vec_store_of_this_chain() {

      struct the_collapsed_vec_store_of_the_chain {};
      return ::nico::made_once_per_chain::object_made_once<
          collapsed_vec_store,
          the_collapsed_vec_store_of_the_chain>();

}
//// (cut SC2: the table of the completed fills held by the mark, by their vector's address.
////  The place of an address: its multiplicative hash, masked to the places, a power of two)
inline std::size_t place_of_a_vector_key(const std::uintptr_t address,
                                         const std::size_t places) noexcept {

      const std::uintptr_t h = (address >> 3) * static_cast<std::uintptr_t>(0x9E3779B97F4A7C15ULL);
      return static_cast<std::size_t>(h ^ (h >> 29)) & (places - 1);

}
//// (SC2 c1: places a power of two at least four times the completed list's own carved room, at least 16, so the table
////  is never full before the list is; made again, from the live entries, only when that room grew, which is before
////  the seal, as the list's own growth is)
inline void vec_collapse_fit_the_vector_keys(collapsed_vec_store& st) {

      std::size_t places = 16;
      while (places < 4 * st.completed.cap) places *= 2;
      if (st.vector_keys.size >= places) return;
      st.vector_keys.ensure(places);
      st.vector_keys.size = places;
      for (std::size_t q = 0; q < places; q++) st.vector_keys.data[q] = fused_loop_vector_key{};
      st.vector_keys_used = 0;
      for (std::size_t ci = 0; ci < st.completed.size; ci++) {
            const fused_loop_completed& comp = st.completed.data[ci];
            if (comp.target_op >= 0 || comp.vec_obj == nullptr) continue;
            const std::uintptr_t a = reinterpret_cast<std::uintptr_t>(comp.vec_obj);
            std::size_t q = place_of_a_vector_key(a, places);
            for (std::size_t probe = 0; probe < places; probe++, q = (q + 1) & (places - 1)) {
                  if (st.vector_keys.data[q].address == 0) {
                        st.vector_keys.data[q].address = a;
                        st.vector_keys.data[q].index = static_cast<long>(ci);
                        st.vector_keys_used++;
                        break;
                  }
                  if (st.vector_keys.data[q].address == a) {
                        st.vector_keys.data[q].index = static_cast<long>(ci);
                        break;
                  }
            }
      }

}
//// (SC2: the place of this address in the table, or the table's size when it is not there; every probe bounded by the
////  places, c2)
inline std::size_t vec_collapse_place_of_a_vector_key(const collapsed_vec_store& st,
                                                      const std::uintptr_t address) {

      const std::size_t places = st.vector_keys.size;
      if (places == 0 || address == 0) return places;
      std::size_t q = place_of_a_vector_key(address, places);
      for (std::size_t probe = 0; probe < places; probe++, q = (q + 1) & (places - 1)) {
            if (st.vector_keys.data[q].address == address) return q;
            if (st.vector_keys.data[q].address == 0) return places;
      }
      throw std::logic_error("auto-chunking: the table of the completed fills by their vector is full (SC2)");

}
//// (SC2: the newest entry of this vector, or -1)
inline long vec_collapse_find_a_vector_key(const collapsed_vec_store& st,
                                           const void* const vector) {

      const std::size_t q = vec_collapse_place_of_a_vector_key(st, reinterpret_cast<std::uintptr_t>(vector));
      return q < st.vector_keys.size ? st.vector_keys.data[q].index : -1;

}
//// (SC2 c4: this vector's newest entry is index; an older entry of it that still names it is set to none, so each
////  address has one live entry, as r1's walk made it)
inline void vec_collapse_put_a_vector_key(collapsed_vec_store& st,
                                          const void* const vector,
                                          const long index) {

      vec_collapse_fit_the_vector_keys(st);
      const std::uintptr_t a = reinterpret_cast<std::uintptr_t>(vector);
      const std::size_t places = st.vector_keys.size;
      std::size_t q = place_of_a_vector_key(a, places);
      for (std::size_t probe = 0; probe < places; probe++, q = (q + 1) & (places - 1)) {
            fused_loop_vector_key& place = st.vector_keys.data[q];
            if (place.address == a) {
                  if (place.index >= 0 && place.index != index
                      && static_cast<std::size_t>(place.index) < st.completed.size
                      && st.completed.data[place.index].vec_obj == vector) {
                        st.completed.data[place.index].vec_obj = nullptr;
                  }
                  place.index = index;
                  return;
            }
            if (place.address == 0) {
                  place.address = a;
                  place.index = index;
                  st.vector_keys_used++;
                  return;
            }
      }
      throw std::logic_error("auto-chunking: the table of the completed fills by their vector is full (SC2)");

}
//// (SC2 c2: this vector's key taken out by backward-shift deletion, so every later key stays reachable from its place)
inline void vec_collapse_take_a_vector_key(collapsed_vec_store& st,
                                           const void* const vector) {

      const std::size_t places = st.vector_keys.size;
      std::size_t hole = vec_collapse_place_of_a_vector_key(st, reinterpret_cast<std::uintptr_t>(vector));
      if (hole >= places) return;
      st.vector_keys.data[hole] = fused_loop_vector_key{};
      st.vector_keys_used--;
      std::size_t q = (hole + 1) & (places - 1);
      for (std::size_t probe = 0; probe < places && st.vector_keys.data[q].address != 0;
           probe++, q = (q + 1) & (places - 1)) {
            const std::size_t home = place_of_a_vector_key(st.vector_keys.data[q].address, places);
            //// (the key at q moves into the hole when its home is not in (hole, q], cyclically)
            const bool home_after_hole = hole <= q ? (home > hole && home <= q) : (home > hole || home <= q);
            if (!home_after_hole) {
                  st.vector_keys.data[hole] = st.vector_keys.data[q];
                  st.vector_keys.data[q] = fused_loop_vector_key{};
                  hole = q;
            }
      }

}
//// (cut SP1: operand j's descriptor as every reader has always read it, its layout from the
////  plan's shape and its per-i parts from the plan's values, joined in this one place)
inline fused_operand_desc desc_of_the_plan(const collapsed_vec_store& st,
                                           const fused_loop_plan& plan,
                                           const int j) {

      fused_operand_desc d = st.shapes.data[plan.shape].other_ops[j];
      const fused_operand_value& v = st.plan_values.data[plan.first_value + static_cast<std::size_t>(j)];
      d.data_ptr = v.data_ptr;
      d.int_ptr = v.int_ptr;
      d.const_number = v.const_number;
      d.var_slot_offset = v.var_slot_offset;
      return d;

}
//// (cut RP2 p3, declared in operations_piece_03.hpp: a matrix every view word of which holds
////  this evaluation's mark gives its newest unconsumed fill entry to the vector made of all of it; the mark's number
////  + 1, else 0, and then the fold goes on as before)
inline std::uintptr_t vec_collapse_vector_takes_a_completed_matrix_fill(const var_matrix_storage& storage,
                                                                        const long rows,
                                                                        const long cols,
                                                                        const void* matrix,
                                                                        const void* out) {

      if (!::nico::made_once_per_chain::this_thread_has_a_chain()) return 0;
      collapsed_vec_store& st = collapsed_vec_store_of_this_chain();
      if (st.mark_op < 0 || st.mark_evaluation != state_of_this_thread().evaluations) return 0;
      const bool in_rows = storage.nico_in_rows();
      if (!in_rows && !storage.nico_in_columns()) return 0;
      const std::uintptr_t mark_number = static_cast<std::uintptr_t>(st.mark_op + 1);
      const long words = in_rows ? rows : cols;
      if (words <= 0) return 0;
      for (long w = 0; w < words; w++) {
            const std::uintptr_t number = in_rows ? storage.nico_operation_of_the_row(w)
                                                  : storage.nico_operation_of_the_column(w);
            if (number != mark_number) return 0;
      }
      //// (cut SC2 c5: one lookup of the matrix's key, not a walk; the entry moves to out, and so does its key)
      const long idx = vec_collapse_find_a_vector_key(st, matrix);
      if (idx < 0 || static_cast<std::size_t>(idx) >= st.completed.size) return 0;
      fused_loop_completed& comp = st.completed.data[idx];
      if (comp.target_op >= 0 || comp.vec_obj != matrix || comp.consumed) return 0;
      comp.vec_obj = out;
      vec_collapse_take_a_vector_key(st, matrix);
      vec_collapse_put_a_vector_key(st, out, idx);
      return mark_number;

}
//// (cut RP1 b r1: a vector that let go of the evaluation's mark, by a free, a move, a swap
////  or a resize, takes its fill's entry with it: the entry's vector becomes none and nothing matches it again)
inline void a_vector_lets_go_of_the_completed_fill_mark(const void* const address,
                                                        const std::uintptr_t number) noexcept {

      if (!::nico::made_once_per_chain::this_thread_has_a_chain()) return;
      collapsed_vec_store& st = collapsed_vec_store_of_this_chain();
      //// (cut AF1 c: the active fill's target let go of by the model (a free, a move, a swap, a resize, a copy-assign
      ////  through its swap): the fill forgets the address, so no later object there is taken as its next row; the fill
      ////  stays held, and IF1 stops it by name at the next add or sum)
      if (st.active && !st.engine_holds_its_target
          && (st.target_vec == address || st.matrix_of_the_fill == address)) {
            st.target_vec = nullptr;
            st.matrix_of_the_fill = nullptr;
      }
      if (st.mark_op < 0 || number != static_cast<std::uintptr_t>(st.mark_op + 1)) return;
      //// (cut SC2: one lookup, not a walk of every entry; the table holds this address's one live entry, c4)
      const long idx = vec_collapse_find_a_vector_key(st, address);
      if (idx < 0 || static_cast<std::size_t>(idx) >= st.completed.size) return;
      fused_loop_completed& comp = st.completed.data[idx];
      if (comp.target_op < 0 && comp.vec_obj == address) comp.vec_obj = nullptr;
      vec_collapse_take_a_vector_key(st, address);

}
inline void vec_collapse_set_row_window(::nico::made_once_per_chain::state_of_a_chain& chain,
                                        const off_tls_aux_tables& aux,
                                        const stan::math::stack_alloc::c09_checkpoint& cp) noexcept {

      if (cp.next_loc != nullptr && cp.cur_block_end >= cp.next_loc) {
            const char* span_lo = cp.next_loc;
            if (aux.c09_old_top.next_loc != nullptr && aux.c09_old_top.cur_block == cp.cur_block
                && aux.c09_old_top.next_loc > cp.next_loc && aux.c09_old_top.next_loc < cp.cur_block_end) {
                  span_lo = aux.c09_old_top.next_loc;
            }
            chain.c09_row_window_lo = reinterpret_cast<std::uintptr_t>(span_lo);
            chain.c09_row_window_len = static_cast<std::uintptr_t>(cp.cur_block_end - span_lo);
      } else {
            chain.c09_row_window_lo = 0;
            chain.c09_row_window_len = 0;
      }

}
inline void vec_collapse_disarm_clean() noexcept {

      if (!::nico::made_once_per_chain::this_thread_has_a_chain()) return;
      ::nico::made_once_per_chain::state_of_a_chain& chain_for_disarm = ::nico::made_once_per_chain::state_of_this_chain();
      chain_for_disarm.c09_chunk_active &= ~static_cast<std::uint8_t>(2);
      chain_for_disarm.c09_row_window_len = 0;
      c09_clear_outer_mirror(chain_for_disarm);
      collapsed_vec_store& st = collapsed_vec_store_of_this_chain();
      if (st.cb_saved) {
            blocks_of_the_thread& cb = connected_blocks();
            cb.current = st.cb_saved_current;
            cb.used = st.cb_saved_used;
            st.cb_saved = false;
      }
      st.active = false;
      st.pending = false;
      st.target_vec = nullptr;
      st.engine_holds_its_target = false;
      st.target_is_a_row = false;
      //// (cut RD2 (1): the fill's own holder of the target's operation of before let go of; the completion and every
      ////  stop's disarm come here)
      if (st.operation_of_before != 0) {
            a_vector_lets_go_of_the_operation(st.operation_of_before);
            st.operation_of_before = 0;
            st.rows_of_before = 0;
      }
      //// (cut TP1c: no matrix fill is collapsed any more)
      st.matrix_of_the_fill = nullptr;
      st.order_of_the_fill = 0;
      st.form_of_the_fill = 0;
      st.next_reused_view = -1;
      st.end_of_the_reused_block = -1;
      st.end_of_the_block = -1;
      st.block_is_whole = false;
      st.reset_chunk_scratch();

}
inline bool vec_collapse_recurrence_kept_tape_small(
    const std::size_t start_vs,
    const std::size_t cur_vs) noexcept {

      return cur_vs >= start_vs
             && !bigger_than_min_of_50_and_chunk_size(static_cast<long>(cur_vs - start_vs));

}
inline void vec_collapse_check_handed_owners_after_seal(
    const stan::math::ChainableStack::AutodiffStackStorage* const tape) {

      if (tape == nullptr) return;
      if (!::nico::made_once_per_chain::this_thread_has_a_chain()) return;
      if (!::nico::made_once_per_chain::state_of_this_chain().is_sealed) return;
      collapsed_vec_store& st = collapsed_vec_store_of_this_chain();
      //// (cut SP1: no plan holds a handed vector, so there is nothing to check; this is called at every arm and every
      ////  closing after the seal, and walking all N plans each time was N x N per evaluation)
      if (st.plans_handed_this_eval == 0) return;
      const std::size_t cur_vs = tape->var_stack_.size();
      for (std::size_t seq = 0; seq < st.plans.size; seq++) {
            fused_loop_plan& pl = st.plans.data[seq];
            if (pl.owned_by_other_path && pl.handed_vec_this_eval != nullptr) {
                  if (!vec_collapse_recurrence_kept_tape_small(pl.handed_start_vs_this_eval, cur_vs)) {
                        const std::size_t leaked = cur_vs > pl.handed_start_vs_this_eval
                            ? (cur_vs - pl.handed_start_vs_this_eval)
                            : 0U;
                        const long rows = pl.handed_R_this_eval;
                        pl.handed_vec_this_eval = nullptr;
                        st.plans_handed_this_eval--;
                        throw std::runtime_error(
                            "auto-chunking: cut vector loop #"
                            + std::to_string(seq)
                            + " of " + std::to_string(rows)
                            + " rows was owned by the recurrence in sizing but left "
                            + std::to_string(leaked)
                            + " vari on the tape after seal");
                  }
                  pl.handed_vec_this_eval = nullptr;
                  st.plans_handed_this_eval--;
            }
      }

}
inline void vec_collapse_reset_for_evaluation() noexcept {

      if (!::nico::made_once_per_chain::this_thread_has_a_chain()) return;
      collapsed_vec_store& st = collapsed_vec_store_of_this_chain();
      if (st.cb_saved) {
            blocks_of_the_thread& cb = connected_blocks();
            cb.current = st.cb_saved_current;
            cb.used = st.cb_saved_used;
            st.cb_saved = false;
      }
      st.engine_holds_its_target = false;
      st.target_is_a_row = false;
      //// (cut RD2 (1): forgotten, not let go of: the pool starts again at each evaluation, so its number is the last one's)
      st.operation_of_before = 0;
      st.rows_of_before = 0;
      //// (keep st.plans across evaluations of the same chain; wipe before seal if the bytes of one chunk change or
      ////  N_chunks resets downward; never the model's N)
      //// (cut OW1: the plans wiped or kept, and each probe's ownership, with the report on)
      if (reports()) {
            std::fprintf(stderr, "RECURRENCE OWNER AT START: plans %zu, probes %zu, wiped %d\n", st.plans.size, st.probes.size,
                         (!::nico::made_once_per_chain::state_of_this_chain().is_sealed
                          && (st.plan_chunks_bytes != chunks.bytes_of_one_chunk || chunks.N_chunks < st.plan_chunks_N_chunks))
                             ? 1 : 0);
            for (std::size_t pi = 0; pi < st.probes.size; pi++) {
                  const fused_loop_probe& pr = st.probes.data[pi];
                  const bool has_pl_slot = pr.loop_seq < st.plans.size;
                  const char* const rej_str = (has_pl_slot && st.plans.data[pr.loop_seq].reject_reason != nullptr)
                      ? st.plans.data[pr.loop_seq].reject_reason
                      : "none";
                  std::fprintf(stderr,
                               "  probe %zu: loop %zu, R %ld, recurrence so far %d, failed once %d, tape growth %ld, small %d, "
                               "vec %p, held_op %ld, readers %d, closed %d, by_range %d, start_vs %zu, "
                               "plan_ok %d, own_other %d, own_range %d, reject %s\n",
                               pi, pr.loop_seq, pr.R, pr.recurrence_so_far ? 1 : 0, pr.recurrence_failed_once ? 1 : 0,
                               static_cast<long>(pr.last_rec_vs) - static_cast<long>(pr.loop_start_vs),
                               vec_collapse_recurrence_kept_tape_small(pr.loop_start_vs, pr.last_rec_vs) ? 1 : 0,
                               pr.vec_obj, pr.held_op, pr.readers_seen, pr.closed_by_rewrite ? 1 : 0,
                               pr.written_by_range ? 1 : 0, pr.loop_start_vs,
                               (has_pl_slot && st.plans.data[pr.loop_seq].has_plan) ? 1 : 0,
                               (has_pl_slot && st.plans.data[pr.loop_seq].owned_by_other_path) ? 1 : 0,
                               (has_pl_slot && st.plans.data[pr.loop_seq].owned_by_range) ? 1 : 0,
                               rej_str);
            }
      }
      if (!::nico::made_once_per_chain::state_of_this_chain().is_sealed
          && (st.plan_chunks_bytes != chunks.bytes_of_one_chunk || chunks.N_chunks < st.plan_chunks_N_chunks)) {
            st.plans.size = 0;
            st.shapes.size = 0;
            st.plan_values.size = 0;
      } else {
            for (std::size_t pi = 0; pi < st.probes.size; pi++) {
                  const fused_loop_probe& pr = st.probes.data[pi];
                  if (pr.recurrence_so_far
                      && !pr.recurrence_failed_once
                      && vec_collapse_recurrence_kept_tape_small(pr.loop_start_vs, pr.last_rec_vs)
                      && pr.loop_seq < st.plans.size) {
                        st.plans.data[pr.loop_seq].owned_by_other_path = true;
                  }
                  if (pr.written_by_range && pr.loop_seq < st.plans.size) {
                        st.plans.data[pr.loop_seq].owned_by_range = true;
                  }
            }
      }
      st.plan_chunks_bytes = chunks.bytes_of_one_chunk;
      st.plan_chunks_N_chunks = chunks.N_chunks;
      st.probes.size = 0;
      st.completed.size = 0;
      //// (cut SC2: the table of the completed fills by their vector is this evaluation's, as the list is)
      if (st.vector_keys_used != 0) {
            for (std::size_t q = 0; q < st.vector_keys.size; q++) st.vector_keys.data[q] = fused_loop_vector_key{};
            st.vector_keys_used = 0;
      }
      st.completed_with_an_F = 0;
      //// (RP1 b: the pool starts again at each evaluation, so the mark and the freed pairs are this evaluation's)
      st.mark_op = -1;
      st.mark_evaluation = -1;
      st.freed_pairs.size = 0;
      for (int j = 0; j < 8; j++) st.active_used_nonloop_vis[j] = nullptr;
      st.loops_seen_this_eval = 0;
      st.rec_start_vec = nullptr;
      st.rec_start_R = 0;
      st.rec_start_vs = 0;
      //// (cut SP1: only when a plan holds a handed vector; the fields of the others are already none)
      for (std::size_t pi = 0; st.plans_handed_this_eval != 0 && pi < st.plans.size; pi++) {
            st.plans.data[pi].handed_vec_this_eval = nullptr;
            st.plans.data[pi].handed_start_vs_this_eval = 0;
            st.plans.data[pi].handed_R_this_eval = 0;
      }
      st.plans_handed_this_eval = 0;
      st.active_loop_seq = 0;
      st.active = false;
      st.pending = false;
      st.target_vec = nullptr;
      st.engine_holds_its_target = false;
      st.target_is_a_row = false;
      //// (cut TP1c: no matrix fill is collapsed any more)
      st.matrix_of_the_fill = nullptr;
      st.order_of_the_fill = 0;
      st.form_of_the_fill = 0;
      st.next_reused_view = -1;
      st.end_of_the_reused_block = -1;
      st.end_of_the_block = -1;
      st.block_is_whole = false;
      st.target_op = -1;
      st.consumer_op = -1;
      st.active_lp_sum = 0.0;
      st.pending_hook_error = nullptr;
      st.reset_chunk_scratch();

}
//// (cut IF1 c: only_the_probes, from the add's cold path before the seal, runs the probe
////  check alone, so a fill whose loop body also adds gets no plan in sizing even when no fill was armed (bit 2 down);
////  it then returns before the disarm, which would reset the loop engine's escape and anchor)
__attribute__((cold)) inline void vec_collapse_disarm_for_accumulator(const bool only_the_probes) {

      if (::nico::made_once_per_chain::this_thread_has_a_chain()
          && !::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
            collapsed_vec_store& st = collapsed_vec_store_of_this_chain();
            for (std::size_t pi = 0; pi < st.probes.size; pi++) {
                  fused_loop_probe& pr = st.probes.data[pi];
                  if (pr.closed_by_rewrite || pr.readers_seen != 0 || pr.R <= 1) continue;
                  //// (IF1 d: the last row where the probe says it lives, else at vec_data + R - 1)
                  const stan::math::var_value<double>* const last
                      = pr.last_element != nullptr
                          ? static_cast<const stan::math::var_value<double>*>(pr.last_element)
                          : (pr.vec_data != nullptr
                                 ? static_cast<const stan::math::var_value<double>*>(pr.vec_data) + (pr.R - 1)
                                 : nullptr);
                  if (last == nullptr) continue;
                  const std::uintptr_t last_raw = last->vi_.raw();
                  //// (NF1: unwritten whilst its word is the one it had when the probe began, a written NaN included;
                  ////  the NaN test only where that word was not recorded)
                  const bool last_unwritten = pr.knows_the_last_at_its_start
                      ? last_raw == pr.raw_of_the_last_at_its_start
                      : ((last_raw == 0) || ((last_raw & bit_of_a_handle) == 0 && std::isnan(last->val())));
                  if (last_unwritten) {
                        if (pr.loop_seq < st.plans.size) {
                              st.plans.data[pr.loop_seq].reject_reason
                                  = "loop body writes to target accumulator";
                        }
                        pr.closed_by_rewrite = true;
                  }
            }
      }
      if (only_the_probes) return;
      const bool was_held = ::nico::made_once_per_chain::this_thread_has_a_chain()
          && collapsed_vec_store_of_this_chain().active
          && !collapsed_vec_store_of_this_chain().pending;
      vec_collapse_disarm_clean();
      c09_chunk_escaped_of_this_chain() = 0;
      c09_stack_anchor_of_this_chain() = 0;
      //// (cut IF1: a fill still held here ended before its last row (a decline, a break,
      ////  a loop that stops early); the arm has already given row 0, and each flushed chunk its rows, to the
      ////  consumer (:5426-5432), so it is never dropped with nothing said: it stops by name, before or after
      ////  the seal, as TP1c c + d and TP1c g do. Called from the accumulator's add and sum())
      if (was_held) {
            throw std::runtime_error(
                "auto-chunking: fused vector-fill loop was interrupted before filling all rows"
                " (the fill was still held at an add to, or the sum of, the target)");
      }

}
__attribute__((noinline)) inline void vec_collapse_note_read(const void* p, const void* holder, const bool a_scalar_node) {

      if (p == nullptr) return;
      stan::math::ChainableStack::AutodiffStackStorage* const tape = stan::math::ChainableStack::instance_;
      if (tape == nullptr) return;
      const ::nico::made_once_per_chain::state_of_a_chain& chain = tape->nico_state_of_the_chain_;
      state_of_the_thread& thread_of_the_read
          = chain.state_of_the_engine != nullptr
                ? *chain.state_of_the_engine
                : state_of_this_thread();
      off_tls_aux_tables& aux = static_cast<heap_state_of_the_thread&>(thread_of_the_read).aux;
      if (__builtin_expect(tape->nested_var_stack_sizes_.size() > thread_of_the_read.depth, 0)) {
            if ((chain.c09_chunk_active & 1) != 0 && tape->memalloc_.c09_arena_in_window(aux.c09_row_cp, p)) {
                  return;
            }
            if (thread_of_the_read.inside > 0 && aux.blocks_engine_num != nullptr) {
                  const blocks_of_the_thread& est = *aux.blocks_engine_num;
                  const std::uintptr_t p_addr = reinterpret_cast<std::uintptr_t>(p);
                  if (p_addr >= est.min_addr && p_addr < est.max_addr) {
                        if (est.current >= 0 && est.current < est.n) {
                              const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(est.block[est.current]);
                              const std::uintptr_t hi = reinterpret_cast<std::uintptr_t>(est.block[est.current] + est.used);
                              if (p_addr >= lo && p_addr < hi) {
                                    return;
                              }
                        }
                        for (int blk = std::min(est.current, est.n); blk-- > 0;) {
                              const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(est.block[blk]);
                              const std::uintptr_t hi = reinterpret_cast<std::uintptr_t>(est.block[blk] + est.capacity[blk]);
                              if (p_addr >= lo && p_addr < hi) {
                                    return;
                              }
                        }
                  }
                  if (est.big_requests != nullptr) {
                        const blocks_of_the_thread& big = *est.big_requests;
                        if (p_addr >= big.min_addr && p_addr < big.max_addr) {
                              for (int blk = std::min(big.current, big.n); blk-- > 0;) {
                                    const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(big.block[blk]);
                                    const std::uintptr_t hi = reinterpret_cast<std::uintptr_t>(big.block[blk] + big.capacity[blk]);
                                    if (p_addr >= lo && p_addr < hi) {
                                          return;
                                    }
                              }
                        }
                  }
            }
      }
      //// (cut XR1, the belt: a read of a node made in an EARLIER cycle of the open loop chunk,
      ////  by a holder no flush repoints, is r3's read: a temporary of a statement of log_prob around an _lp function's
      ////  adds. A flush between the make and the read gives the node back, so it stops by name after the seal. Holders
      ////  never tested: a callee's local (below log_prob's frame: it dies before log_prob resumes, and a callee's adds
      ////  never flush, ADD1), a recorded slot (the flush repoints it), and an arena holder made in this cycle (Stan's own
      ////  copy inside a function, which no add falls inside). An element of a live heap buffer of the chunk is seen
      ////  apart and never stopped, as N1b defers the flush whilst the buffer lives)
      int known_in_chunk = -1;
      int known_in_row = -1;
      Eigen::Index known_vari_w = -2;
      if (holder != nullptr && (chain.c09_chunk_active & 1) != 0 && chain.c09_chunk_escaped == 0
          && chain.c09_lr_frame_bottom != 0) {
            const std::uintptr_t h = reinterpret_cast<std::uintptr_t>(holder);
            const std::uintptr_t frame_bottom = chain.c09_lr_frame_bottom;
            //// (cut LP1: a callee's add takes the cycle path, so a frame at or above the last cold add was
            ////  live at that add: only a holder below both it and log_prob's frame bottom is exempt)
            const std::uintptr_t place_of_the_cold_add = aux.c09_place_of_the_last_cold_add;
            const std::uintptr_t exempt_below = place_of_the_cold_add != 0 && place_of_the_cold_add < frame_bottom
                                                ? place_of_the_cold_add : frame_bottom;
            const bool a_callee_local = h < exempt_below && frame_bottom - h < (1ULL << 20);
            if (!a_callee_local) {
                  const bool p_in_chunk
                      = tape->memalloc_.c09_arena_in_window(aux.c09_mem_cp, p)
                        || lies_in_the_numbers_since_with_aux(aux, aux.c09_mem_cp.numbers_evaluation,
                                                              aux.c09_mem_cp.numbers_current,
                                                              aux.c09_mem_cp.numbers_used,
                                                              aux.c09_mem_cp.numbers_big_current, p);
                  known_in_chunk = p_in_chunk ? 1 : 0;
                  if (p_in_chunk) {
                        const bool p_in_row
                            = tape->memalloc_.c09_arena_in_window(aux.c09_row_cp, p)
                              || lies_in_the_numbers_since_with_aux(aux, aux.c09_row_cp.numbers_evaluation,
                                                                    aux.c09_row_cp.numbers_current,
                                                                    aux.c09_row_cp.numbers_used,
                                                                    aux.c09_row_cp.numbers_big_current, p);
                        known_in_row = p_in_row ? 1 : 0;
                        if (!p_in_row
                            && !(tape->memalloc_.c09_arena_in_window(aux.c09_row_cp, holder)
                                 || lies_in_the_numbers_since_with_aux(aux, aux.c09_row_cp.numbers_evaluation,
                                                                       aux.c09_row_cp.numbers_current,
                                                                       aux.c09_row_cp.numbers_used,
                                                                       aux.c09_row_cp.numbers_big_current, holder))) {
                              //// (the address table of the slots, read in place: the chain's kept object when it is
                              ////  this evaluation's; none recorded otherwise)
                              bool a_recorded_slot = false;
                              known_vari_w = -1;
                              const slots_written_by_the_flushed_chunks* const slots
                                  = static_cast<const slots_written_by_the_flushed_chunks*>(chain.c09_slots_object);
                              //// (cut XR1 c: p written into a recorded slot or a live heap buffer of
                              ////  the open chunk, the vari table emptied at every flush and open, so p is alive and a
                              ////  copy of it is no hazard (an AR(1) x[t-1] read through rvalue's temporary))
                              if (slots != nullptr && slots->evaluation == thread_of_the_read.evaluations
                                  && slots->n_vari > 0) {
                                    const std::uintptr_t bits = reinterpret_cast<std::uintptr_t>(p);
                                    if (!slots->vari_has_unlogged && slots->n_log > 0
                                        && slots->log_held.data()[slots->n_log - 1] == bits) {
                                          a_recorded_slot = true;
                                          known_vari_w = slots->n_log - 1;
                                    } else {
                                          const std::uintptr_t* const vt = slots->vari_table.data();
                                          const std::uint64_t mask = static_cast<std::uint64_t>(slots->vari_places) - 1U;
                                          const std::uintptr_t gen_u = static_cast<std::uintptr_t>(slots->vari_gen);
                                          for (std::uint64_t place
                                               = (static_cast<std::uint64_t>(bits >> 3) * 0x9E3779B97F4A7C15ULL) >> slots->vari_shift;
                                               (vt[2 * place + 1] >> 32) == gen_u; place = (place + 1U) & mask) {
                                                if (vt[2 * place] == bits) {
                                                      a_recorded_slot = true;
                                                      const Eigen::Index w_found
                                                          = static_cast<Eigen::Index>(vt[2 * place + 1] & 0xFFFFFFFFULL) - 1;
                                                      known_vari_w = w_found >= 0 ? w_found : -1;
                                                      break;
                                                }
                                          }
                                    }
                              }
                              if (!a_recorded_slot && slots != nullptr && slots->evaluation == thread_of_the_read.evaluations
                                  && slots->n_slots > 0 && slots->table_places > 0) {
                                    const std::uintptr_t* const at = slots->address_table.data();
                                    const std::uint64_t mask = static_cast<std::uint64_t>(slots->table_places) - 1U;
                                    const std::uintptr_t addr_gen_u = static_cast<std::uintptr_t>(slots->address_gen);
                                    for (std::uint64_t place
                                         = (static_cast<std::uint64_t>(h >> 3) * 0x9E3779B97F4A7C15ULL) >> slots->table_shift;
                                         (at[2 * place + 1] >> 32) == addr_gen_u; place = (place + 1U) & mask) {
                                          if (at[2 * place] == h) {
                                                a_recorded_slot = true;
                                                break;
                                          }
                                    }
                              }
                              if (!a_recorded_slot) {
                                    if (c09_slot_in_live_heap_range(h)) {
                                          aux.c09_xr1_seen_in_a_buffer = true;
                                    } else {
                                          aux.c09_xr1_seen = true;
                                          if (the_workspace_is_sealed() && chunking_is_on() && evaluation_runs()) {
                                                if (__builtin_expect(reports(), 0)) {
                                                      const c09_live_heap_ranges_store& hr_diag = c09_live_heap_ranges_of_the_chain();
                                                      std::fprintf(stderr,
                                                                   "XR1 DIAG: holder %#lx, frame_bottom %#lx, cold_add %#lx, exempt_below %#lx, "
                                                                   "anchor %#lx, node %p, scalar %d, n_slots %ld, n_vari %ld, "
                                                                   "n_live %ld, n_pre %ld, flushed %ld, wlen %ld\n",
                                                                   static_cast<unsigned long>(h),
                                                                   static_cast<unsigned long>(frame_bottom),
                                                                   static_cast<unsigned long>(place_of_the_cold_add),
                                                                   static_cast<unsigned long>(exempt_below),
                                                                   static_cast<unsigned long>(chain.c09_stack_anchor),
                                                                   p, a_scalar_node ? 1 : 0,
                                                                   slots != nullptr ? static_cast<long>(slots->n_slots) : -1L,
                                                                   slots != nullptr ? static_cast<long>(slots->n_vari) : -1L,
                                                                   static_cast<long>(hr_diag.n_live),
                                                                   static_cast<long>(hr_diag.n_pre),
                                                                   static_cast<long>(aux.c09_chunks_flushed),
                                                                   static_cast<long>(aux.c09_window_rows));
                                                }
                                                never_run_unchunked("a value made before a target += was read after it by a holder no "
                                                                    "flush repoints (an _lp function called inside an expression)",
                                                                    0);
                                          }
                                    }
                              }
                        }
                  }
            }
      }
      //// (cut VM1 + VM2: a node that is not a scalar vari (a var_value of a matrix) takes the
      ////  stop tests only (the XR1 belt above, SR1d and the probe's poison in c09_note_outer_read), never a record: the
      ////  outer table holds scalar varis the finalize reads as such. VM2: its views' reverse callbacks add straight into
      ////  the outer matrix's adjoint, which the per-slot seeded passes would run once per slot, so a read of one outside
      ////  the open loop chunk's window is marked for BC1, whose stops name it when slots are written)
      if (!a_scalar_node) {
            if ((chain.c09_chunk_active & 1) != 0) {
                  const bool p_in_chunk
                      = known_in_chunk >= 0
                            ? (known_in_chunk != 0)
                            : (tape->memalloc_.c09_arena_in_window(aux.c09_mem_cp, p)
                               || lies_in_the_numbers_since_with_aux(aux, aux.c09_mem_cp.numbers_evaluation,
                                                                     aux.c09_mem_cp.numbers_current,
                                                                     aux.c09_mem_cp.numbers_used,
                                                                     aux.c09_mem_cp.numbers_big_current, p));
                  if (!p_in_chunk) {
                        aux.c09_block_column_in_the_open_chunk = true;
                  }
            }
            aux.c09_note_reads_without_record = true;
            c09_note_outer_read_with_state(p, tape, thread_of_the_read, aux, known_in_chunk, known_in_row, known_vari_w);
            aux.c09_note_reads_without_record = false;
            return;
      }
      c09_note_outer_read_with_state(p, tape, thread_of_the_read, aux, known_in_chunk, known_in_row, known_vari_w);

}
inline void vec_collapse_note_nuisance(stan::math::vari_value<double>* vi, int pos) noexcept {

      if (vi == nullptr) return;
      collapsed_vec_store& st = collapsed_vec_store_of_this_chain();
      if (!st.active) return;
      if (st.chunk_nuis_vis.try_push_no_throw(vi, st.pending_hook_error)) {
            if (!st.chunk_nuis_pos.try_push_no_throw(pos, st.pending_hook_error)) {
                  --st.chunk_nuis_vis.size;
            }
      }

}
inline void forward_of_a_collapsed_vec(operation& op,
                                       const long,
                                       const long) {

      (void)op;
      throw std::runtime_error(
          "auto-chunking: fused loop vector read by an unplanned or second consumer (no O(N) store kept)");

}
inline void reverse_of_a_collapsed_vec(operation& op,
                                       const long,
                                       const long) {

      (void)op;
      throw std::runtime_error(
          "auto-chunking: fused loop vector reversed by an unplanned or second consumer (no O(N) store kept)");

}
inline const stan::math::var* replay_of_a_collapsed_vec(operation& op) {

      throw std::runtime_error(
          "auto-chunking: fused loop vector of "
          + std::to_string(op.R)
          + " rows cannot be materialized whole during sampling");

}
inline void vec_collapse_set_caller_anchor(const std::uintptr_t anchor) noexcept {

      if (!::nico::made_once_per_chain::this_thread_has_a_chain()) return;
      collapsed_vec_store_of_this_chain().caller_anchor = anchor;

}
inline bool vec_collapse_has_probe_for(const void* const vec_data,
                                       const long R) noexcept {

      if (!::nico::made_once_per_chain::this_thread_has_a_chain()) return false;
      if (::nico::made_once_per_chain::state_of_this_chain().is_sealed) return false;
      const collapsed_vec_store& st = collapsed_vec_store_of_this_chain();
      const std::size_t cur_vs = (stan::math::ChainableStack::instance_ != nullptr)
          ? stan::math::ChainableStack::instance_->var_stack_.size()
          : 0U;
      for (std::size_t pi = 0; pi < st.probes.size; pi++) {
            const fused_loop_probe& pr = st.probes.data[pi];
            if (!pr.closed_by_rewrite
                && !(pr.recurrence_so_far && vec_collapse_recurrence_kept_tape_small(pr.loop_start_vs, cur_vs))
                && pr.readers_seen == 0
                && pr.vec_data == vec_data
                && pr.R == R
                && pr.loop_seq < st.plans.size
                && !st.plans.data[pr.loop_seq].owned_by_other_path
                && st.plans.data[pr.loop_seq].reject_reason == nullptr) {
                  return true;
            }
      }
      return false;

}
inline bool vec_collapse_is_pending_target(const void* vec_addr, long i) noexcept {

      if (!::nico::made_once_per_chain::this_thread_has_a_chain()) return false;
      if ((c09_chunk_active_of_this_chain() & 2) == 0) return false;
      const collapsed_vec_store& st = collapsed_vec_store_of_this_chain();
      return st.active && st.pending && st.target_vec == vec_addr && i == st.last_row + 1;

}
inline bool vec_collapse_is_held_target(const Eigen::Matrix<stan::math::var_value<double>, -1, 1>& x) noexcept {

      if (!::nico::made_once_per_chain::this_thread_has_a_chain()) return false;
      const collapsed_vec_store& st = collapsed_vec_store_of_this_chain();
      if (!st.active || st.pending || st.target_op < 0) return false;
      const long op_idx = static_cast<long>(storage_of(x).nico_operation()) - 1;
      //// (cut RV2 d: the fill's own target only: a copy of it carries F + 1 but sits elsewhere)
      return op_idx == st.target_op && st.target_vec == static_cast<const void*>(&x);

}
//// (cut RV2 (a): a row vector held by the fill, through the row storage's own bits; never its target unless it holds)
inline bool vec_collapse_is_held_target(const Eigen::Matrix<stan::math::var_value<double>, 1, -1>& x) noexcept {

      if (!::nico::made_once_per_chain::this_thread_has_a_chain()) return false;
      const collapsed_vec_store& st = collapsed_vec_store_of_this_chain();
      if (!st.active || st.pending || st.target_op < 0 || !st.target_is_a_row) return false;
      const auto& s = reinterpret_cast<const Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>&>(x);
      if (!s.nico_holds_an_operation()) return false;
      return static_cast<long>(s.nico_operation()) - 1 == st.target_op && st.target_vec == static_cast<const void*>(&x);

}
inline bool vec_collapse_is_held_array_target(const std::vector<stan::math::var_value<double>>& x) noexcept {

      if (!::nico::made_once_per_chain::this_thread_has_a_chain()) return false;
      const collapsed_vec_store& st = collapsed_vec_store_of_this_chain();
      if (!st.active || st.pending || st.target_op < 0) return false;
      if (!is_a_held_op_array(x)) return false;
      const long op_idx = static_cast<long>(operation_of_a_held_array(x)) - 1;
      //// (cut RV2 d: the fill's own target only: a copy of it carries F + 1 but sits elsewhere)
      return op_idx == st.target_op && st.target_vec == static_cast<const void*>(&x);

}
inline void vec_collapse_flush_param_block() {

      block_of_the_parameters* const blk_p = live_block();
      if (blk_p == nullptr || blk_p->written_to <= blk_p->written_from) return;
      const long p_from = blk_p->written_from;
      const long p_to = std::min(blk_p->written_to, blk_p->size);
      for (long pt = p_from; pt < p_to; pt++) {
            const double d = blk_p->adjoints[pt];
            if (d != 0.0) {
                  stan::math::vari_value<double>* const pvi = blk_p->vars[pt].vi_.get();
                  pvi->adj_ += d;
                  blk_p->adjoints[pt] = 0.0;
                  c09_note_outer_read(pvi);
            }
      }
      if (blk_p->written_to <= blk_p->size) {
            blk_p->written_from = blk_p->capacity;
            blk_p->written_to = 0;
      } else {
            blk_p->written_from = blk_p->size;
      }

}
inline void vec_collapse_run_consumer_chunk(
    operation& cop,
    operation& fop,
    const long b,
    const long n) {

      collapsed_vec_store& st = collapsed_vec_store_of_this_chain();
      std::memset(fop.adjoints.data(), 0, static_cast<std::size_t>(n) * sizeof(double));
      fop.written = true;
      const bool prev_adj_flag = closing_has_adjoints_now_of_this_chain();
      closing_has_adjoints_now_of_this_chain() = true;
      double lp_chunk = 0.0;
      {
            inside_the_engine inside;
            cop.first_row_of_the_chunk = b;
            cop.check_ordinal_of_the_chunk = 0;
            clear_the_kept_failure_of_a_check(cop);
            //// (cut MF1 (iii): stock's loop calls the function row by row, so the chunk's failure is its first failing
            ////  row, then its first argument there, with the scalar text; thrown after the chunk, an earlier row than any
            ////  later chunk's)
            cop.its_checks_are_a_loops_rows = true;
            (void)forward_of_the_closing_in_stocks_order(cop, b, n, lp_chunk);
            cop.its_checks_are_a_loops_rows = false;
            throw_the_kept_failure_of_a_check(cop);
            cop.reverse_of_the_closing(cop, b, n, 1.0);
      }
      closing_has_adjoints_now_of_this_chain() = prev_adj_flag;
      vec_collapse_flush_param_block();
      st.active_lp_sum += lp_chunk;

}
inline bool vec_collapse_has_planned_next_loop(const long R) noexcept {

      if (!::nico::made_once_per_chain::this_thread_has_a_chain()) return false;
      const collapsed_vec_store& st = collapsed_vec_store_of_this_chain();
      const std::size_t seq = st.loops_seen_this_eval;
      //// (cut OW2: a plan the recurrence owns is not the fill path's, as :6446 already says)
      return seq < st.plans.size && st.plans.data[seq].has_plan && !st.plans.data[seq].owned_by_other_path
             && st.shapes.data[st.plans.data[seq].shape].R == R;

}
inline void vec_collapse_note_rec_start(const void* const vec_data,
                                        const long R) noexcept {

      if (!::nico::made_once_per_chain::this_thread_has_a_chain()) return;
      stan::math::ChainableStack::AutodiffStackStorage* const tape = stan::math::ChainableStack::instance_;
      if (tape == nullptr) return;
      collapsed_vec_store& st = collapsed_vec_store_of_this_chain();
      st.rec_start_vec = vec_data;
      st.rec_start_R = R;
      st.rec_start_vs = tape->var_stack_.size();

}
inline void vec_collapse_update_probe_held_op(const void* const vec_obj,
                                              const long held_op) noexcept {

      if (held_op < 0 || !::nico::made_once_per_chain::this_thread_has_a_chain()) return;
      collapsed_vec_store& st = collapsed_vec_store_of_this_chain();
      for (std::size_t pi = st.probes.size; pi-- > 0;) {
            if (!st.probes.data[pi].closed_by_rewrite && st.probes.data[pi].vec_obj == vec_obj) {
                  st.probes.data[pi].held_op = held_op;
                  return;
            }
      }

}
inline void vec_collapse_note_owned_by_other_path(const void* const vec_obj,
                                                  const long R,
                                                  const long held_op,
                                                  const bool is_row_zero) {

      if (!::nico::made_once_per_chain::this_thread_has_a_chain()) return;
      if (::nico::made_once_per_chain::state_of_this_chain().is_sealed) return;
      collapsed_vec_store& st = collapsed_vec_store_of_this_chain();
      const std::size_t cur_vs = (stan::math::ChainableStack::instance_ != nullptr)
          ? stan::math::ChainableStack::instance_->var_stack_.size()
          : 0U;
      for (std::size_t pi = st.probes.size; pi-- > 0;) {
            if (!st.probes.data[pi].closed_by_rewrite && st.probes.data[pi].vec_obj == vec_obj) {
                  if (st.probes.data[pi].recurrence_failed_once) {
                        return;
                  }
                  if (held_op >= 0) st.probes.data[pi].held_op = held_op;
                  st.probes.data[pi].recurrence_so_far = true;
                  st.probes.data[pi].last_rec_vs = cur_vs;
                  return;
            }
      }
      //// (cut OW1: why a recurrence does or does not register its probe, with the report on)
      if (reports()) {
            const state_of_the_thread& th_of_the_note = state_of_this_thread();
            const stan::math::ChainableStack::AutodiffStackStorage* const tape_of_the_note = stan::math::ChainableStack::instance_;
            std::fprintf(stderr,
                         "RECURRENCE OWNER NOTE: R %ld, row zero %d, rows cut %d, chunk flag %d, depth equal %d, inside %d, "
                         "reverse ran %d, probes %zu\n",
                         R, is_row_zero ? 1 : 0, rows_are_cut(R) ? 1 : 0, static_cast<int>(c09_chunk_active_of_this_chain()),
                         (tape_of_the_note != nullptr && tape_of_the_note->nested_var_stack_sizes_.size() == th_of_the_note.depth) ? 1 : 0,
                         th_of_the_note.inside, th_of_the_note.reverse_ran ? 1 : 0, st.probes.size);
      }
      if (!is_row_zero || !rows_are_cut(R)) return;
      state_of_the_thread& th = state_of_this_thread();
      if (th.inside != 0 || th.reverse_ran) return;
      if (c09_chunk_active_of_this_chain() != 0) return;
      stan::math::ChainableStack::AutodiffStackStorage* const tape = stan::math::ChainableStack::instance_;
      if (tape == nullptr || tape->nested_var_stack_sizes_.size() != th.depth) return;
      const std::size_t seq = st.loops_seen_this_eval++;
      while (st.plans.size <= seq) {
            st.plans.push(fused_loop_plan{});
      }
      fused_loop_probe pr{};
      pr.vec_obj = vec_obj;
      pr.held_op = held_op;
      pr.R = R;
      pr.loop_start_vs = (st.rec_start_vec == vec_obj && st.rec_start_R == R)
          ? st.rec_start_vs
          : tape->var_stack_.size();
      pr.last_rec_vs = cur_vs;
      pr.loop_seq = seq;
      pr.recurrence_so_far = true;
      st.probes.push(pr);

}
inline void vec_collapse_throw_if_recurrence_owner_failed(const void* const vec_obj,
                                                          const long R) {

      if (!::nico::made_once_per_chain::this_thread_has_a_chain()) return;
      if (!::nico::made_once_per_chain::state_of_this_chain().is_sealed) return;
      collapsed_vec_store& st = collapsed_vec_store_of_this_chain();
      //// (cut SP1: its test needs a plan holding a handed vector; with none, nothing to walk)
      if (st.plans_handed_this_eval == 0) return;
      for (std::size_t seq = 0; seq < st.plans.size; seq++) {
            if (st.plans.data[seq].owned_by_other_path
                && st.plans.data[seq].handed_vec_this_eval == vec_obj) {
                  st.plans.data[seq].handed_vec_this_eval = nullptr;
                  st.plans_handed_this_eval--;
                  throw std::runtime_error(
                      "auto-chunking: cut vector loop #"
                      + std::to_string(seq)
                      + " of " + std::to_string(R)
                      + " rows was owned by the recurrence in sizing but did not fold after seal");
            }
      }

}
inline void vec_collapse_note_recurrence_failed(const void* const vec_obj,
                                                const long R,
                                                const long held_op) {

      if (!::nico::made_once_per_chain::this_thread_has_a_chain()) return;
      if (::nico::made_once_per_chain::state_of_this_chain().is_sealed) return;
      collapsed_vec_store& st = collapsed_vec_store_of_this_chain();
      for (std::size_t pi = st.probes.size; pi-- > 0;) {
            if (st.probes.data[pi].vec_obj == vec_obj) {
                  if (held_op >= 0) st.probes.data[pi].held_op = held_op;
                  st.probes.data[pi].closed_by_rewrite = false;
                  st.probes.data[pi].recurrence_so_far = false;
                  st.probes.data[pi].recurrence_failed_once = true;
                  const std::size_t seq = st.probes.data[pi].loop_seq;
                  if (seq < st.plans.size) {
                        st.plans.data[seq].owned_by_other_path = false;
                  }
                  return;
            }
      }
      const std::size_t seq = st.loops_seen_this_eval++;
      while (st.plans.size <= seq) {
            st.plans.push(fused_loop_plan{});
      }
      fused_loop_probe pr{};
      pr.vec_obj = vec_obj;
      pr.vec_data = nullptr;
      pr.first_vi = nullptr;
      pr.held_op = held_op;
      pr.R = R;
      pr.loop_start_vs = (st.rec_start_vec == vec_obj && st.rec_start_R == R)
          ? st.rec_start_vs
          : (stan::math::ChainableStack::instance_ != nullptr
                 ? stan::math::ChainableStack::instance_->var_stack_.size()
                 : 0U);
      pr.loop_start_vn = (stan::math::ChainableStack::instance_ != nullptr)
          ? stan::math::ChainableStack::instance_->var_nochain_stack_.size()
          : 0U;
      pr.loop_seq = seq;
      pr.readers_seen = 0;
      pr.recurrence_failed_once = true;
      st.probes.push(pr);

}
inline void vec_collapse_collect_held_dag(state_of_the_thread& th,
                                          collapsed_vec_store& st,
                                          const long op_id,
                                          const long expected_R) {

      for (std::size_t i = 0; i < st.chunk_held_deps.size; i++) {
            if (st.chunk_held_deps.data[i] == op_id) return;
      }
      if (op_id < 0 || op_id >= th.taken) {
            throw std::runtime_error("auto-chunking: fused loop read invalid held operation id");
      }
      const operation& op = th.pool[op_id];
      if (op.R != expected_R || op.scans || op.folds || op.gathers || op.selects_one_row
          || op.one_piece || op.forward == nullptr || op.reverse == nullptr) {
            throw std::runtime_error(
                "auto-chunking: fused loop read unsupported held operation (scan/fold/gather/one_piece/length mismatch)");
      }
      for (int j = 0; j < op.n_operands; j++) {
            const int okind = op.operands[j].kind;
            if (okind == held_operation) {
                  vec_collapse_collect_held_dag(th, st, op.operands[j].operation, expected_R);
            } else if (okind == one_var) {
                  if (op.operands[j].node != nullptr) c09_note_outer_read(op.operands[j].node);
            } else if (okind != cut_numbers && okind != cut_numbers_with_adjoints
                       && okind != small_numbers
                       && okind != cut_integers && okind != small_integers
                       && okind != cut_vars && okind != small_vars
                       && okind != one_number && okind != one_integer) {
                  throw std::runtime_error(
                      "auto-chunking: fused loop held dependency has unsupported operand kind");
            }
      }
      st.chunk_held_deps.push(op_id);

}
inline bool vec_collapse_collect_single_row_dag(state_of_the_thread& th,
                                                const long op_id,
                                                const long expected_R,
                                                vec_collapse_carved_buf<long>& dag,
                                                const bool note_reads,
                                                const long row) {

      for (std::size_t i = 0; i < dag.size; i++) {
            if (dag.data[i] == op_id) return true;
      }
      if (op_id < 0 || op_id >= th.taken) return false;
      const operation& op = th.pool[op_id];
      if (op.R != expected_R || op.scans || op.folds || op.gathers || op.selects_one_row
          || op.one_piece || op.forward == nullptr || op.reverse == nullptr) {
            return false;
      }
      for (int j = 0; j < op.n_operands; j++) {
            const operand& o = op.operands[j];
            if (o.kind == held_operation) {
                  if (!vec_collapse_collect_single_row_dag(th, o.operation, expected_R, dag, note_reads, row)) {
                        return false;
                  }
            } else if (o.kind == one_var) {
                  if (note_reads && o.node != nullptr) c09_note_outer_read(o.node);
            } else if (o.kind == cut_vars || o.kind == small_vars) {
                  if (note_reads && o.vars != nullptr && row >= 0 && row < o.rows) {
                        stan::math::vari_value<double>* const vi = o.vars[row * o.stride].vi_.get();
                        if (vi != nullptr) c09_note_outer_read(vi);
                  }
            } else if (o.kind != cut_numbers && o.kind != cut_numbers_with_adjoints
                       && o.kind != small_numbers
                       && o.kind != cut_integers && o.kind != small_integers
                       && o.kind != one_number && o.kind != one_integer) {
                  return false;
            }
      }
      dag.push(op_id);
      return true;

}
class fused_held_single_row_vari final : public stan::math::vari {

      const long op_;
      const long row_;

 public:
      fused_held_single_row_vari(const double val,
                                 const long op,
                                 const long row)
          : stan::math::vari(val), op_(op), row_(row) {}
      void chain() final {
            state_of_the_thread& th = state_of_this_thread();
            //// (cut ZS4: an adjoint of 0 runs the row's DAG as stock's tape does, 0 x p, except in a loop chunk's seeded
            ////  pass, where a non-zero adjoint is what marks the slot below)
            if (adj_ == 0.0 && off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations) return;
            if (op_ < 0 || op_ >= th.taken) return;
            //// (cut SA1 b, NL2's form: in a loop chunk's seeded pass, the single-row DAG of an operation taken before the
            ////  chunk is not run again (its forward and reverse would change state the pass never sets back; the chunk's
            ////  real reverse ran it): a non-zero adjoint is noted for the slot the pass seeds, which marks the slot)
            {
                  off_tls_aux_tables& aux_of_the_row = off_tls_aux();
                  if (__builtin_expect(aux_of_the_row.c09_seeded_pass_of_the_evaluation == th.evaluations, 0)
                      && op_ < aux_of_the_row.c09_pool_at_open) {
                        aux_of_the_row.c09_seeded_pass_reached_an_array = true;
                        return;
                  }
                  //// (cut PR1: the probe's pass running the single-row DAG of an operation taken before the chunk changes
                  ////  its written state, which the undo cannot mirror: noted, as run_the_closing notes it (piece_03))
                  if (__builtin_expect(aux_of_the_row.c09_probe_pass_of_the_evaluation == th.evaluations, 0)
                      && op_ < aux_of_the_row.c09_pool_at_open) {
                        aux_of_the_row.c09_probe_reached_an_unmirrored_site = true;
                  }
            }
            collapsed_vec_store& st = collapsed_vec_store_of_this_chain();
            st.single_row_dag.size = 0;
            const long expected_R = th.pool[op_].R;
            if (!vec_collapse_collect_single_row_dag(th, op_, expected_R, st.single_row_dag, false, row_)) return;
            //// (cut SA1 c, LOOP-QC's 05:4x: in a seeded pass, a DAG member taken before the chunk is noted for the slot
            ////  and nothing runs, before the loop below writes its adjoints or its written state (NL2's form, as op_
            ////  above), so a dead local runs exactly and a carried one stops by name)
            if (__builtin_expect(off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) {
                  for (std::size_t di = 0; di < st.single_row_dag.size; di++) {
                        const long dag_op_id = st.single_row_dag.data[di];
                        if (dag_op_id < off_tls_aux().c09_pool_at_open) {
                              off_tls_aux().c09_seeded_pass_reached_an_array = true;
                              return;
                        }
                        const operation& dag_op = th.pool[dag_op_id];
                        for (int j = 0; j < dag_op.n_operands; j++) {
                              const operand& oj = dag_op.operands[j];
                              if (has_adjoints(oj)
                                  && (oj.kind == cut_numbers_with_adjoints
                                      || oj.kind == cut_soa_vars
                                      || oj.kind == small_soa_vars)) {
                                    off_tls_aux().c09_seeded_pass_reached_an_array = true;
                                    return;
                              }
                        }
                  }
            }
            blocks_of_the_thread& cb = connected_blocks();
            const int saved_cur = cb.current;
            const long saved_used = cb.used;
            //// (cut PR1: a node of the DAG taken before the chunk is written here too, which the undo cannot mirror:
            ////  noted in the probe's pass, as op_ is above)
            const bool in_the_probe_pass = off_tls_aux().c09_probe_pass_of_the_evaluation == th.evaluations;
            for (std::size_t di = 0; di < st.single_row_dag.size; di++) {
                  operation& dop = th.pool[st.single_row_dag.data[di]];
                  if (__builtin_expect(in_the_probe_pass, 0)) {
                        if (st.single_row_dag.data[di] < off_tls_aux().c09_pool_at_open) {
                              off_tls_aux().c09_probe_reached_an_unmirrored_site = true;
                        } else {
                              for (int j = 0; j < dop.n_operands; j++) {
                                    const operand& oj = dop.operands[j];
                                    if (has_adjoints(oj)
                                        && (oj.kind == cut_numbers_with_adjoints
                                            || oj.kind == cut_soa_vars
                                            || oj.kind == small_soa_vars)) {
                                          off_tls_aux().c09_probe_reached_an_unmirrored_site = true;
                                          break;
                                    }
                              }
                        }
                  }
                  size_the_workspace(dop, dop.small_values.rows(), 1);
                  bind_the_connected_workspace(dop, 1);
                  dop.rows = nullptr;
                  dop.requested_rows = 1;
                  dop.count_of_the_rows = &dop.requested_rows;
                  {
                        inside_the_engine inside;
                        dop.forward(dop, row_, 1);
                  }
                  dop.adjoints(0, 0) = 0.0;
                  dop.written = true;
            }
            th.pool[op_].adjoints(0, 0) = adj_;
            for (std::size_t di = st.single_row_dag.size; di-- > 0;) {
                  operation& dop = th.pool[st.single_row_dag.data[di]];
                  inside_the_engine inside;
                  dop.reverse(dop, row_, 1);
            }
            cb.current = saved_cur;
            cb.used = saved_used;
      }

};
inline stan::math::var vec_collapse_eval_held_row(const long dep_op,
                                                  const long row) {

      collapsed_vec_store& st = collapsed_vec_store_of_this_chain();
      state_of_the_thread& th = state_of_this_thread();
      const long b = st.chunk_start;
      const long n_chunk = std::min(st.chunk_W, st.R - b);
      if (dep_op < 0 || dep_op >= th.taken) {
            throw std::runtime_error("auto-chunking: fused loop read invalid held operation id");
      }
      if (th.pool[dep_op].R != st.R || row < b || row >= b + n_chunk) {
            const long dep_R = th.pool[dep_op].R;
            if (row < 0 || row >= dep_R) {
                  throw std::runtime_error(
                      "auto-chunking: fused loop read held operation row outside operation bounds");
            }
            const std::uint8_t saved_flag = c09_chunk_active_of_this_chain();
            c09_chunk_active_of_this_chain() = 0;
            st.single_row_dag.size = 0;
            bool ok = vec_collapse_collect_single_row_dag(th, dep_op, dep_R, st.single_row_dag, true, row);
            if (ok) {
                  for (std::size_t di = 0; di < st.single_row_dag.size && ok; di++) {
                        for (std::size_t ci = 0; ci < st.chunk_held_deps.size; ci++) {
                              if (st.chunk_held_deps.data[ci] == st.single_row_dag.data[di]) {
                                    ok = false;
                                    break;
                              }
                        }
                  }
            }
            if (!ok) {
                  c09_chunk_active_of_this_chain() = saved_flag;
                  throw std::runtime_error(
                      "auto-chunking: fused loop read held operation row outside current chunk");
            }
            blocks_of_the_thread& cb = connected_blocks();
            const int saved_cur = cb.current;
            const long saved_used = cb.used;
            for (std::size_t di = 0; di < st.single_row_dag.size; di++) {
                  operation& dop = th.pool[st.single_row_dag.data[di]];
                  size_the_workspace(dop, dop.small_values.rows(), 1);
                  bind_the_connected_workspace(dop, 1);
                  dop.rows = nullptr;
                  dop.requested_rows = 1;
                  dop.count_of_the_rows = &dop.requested_rows;
                  {
                        inside_the_engine inside;
                        dop.forward(dop, row, 1);
                  }
                  dop.written = true;
            }
            const double val = th.pool[dep_op].values(0, 0);
            cb.current = saved_cur;
            cb.used = saved_used;
            c09_chunk_active_of_this_chain() = saved_flag;
            return stan::math::var(new fused_held_single_row_vari(val, dep_op, row));
      }
      bool already_eval = false;
      for (std::size_t i = 0; i < st.chunk_held_deps.size; i++) {
            if (st.chunk_held_deps.data[i] == dep_op) {
                  already_eval = true;
                  break;
            }
      }
      if (!already_eval) {
            const std::uint8_t saved_flag = c09_chunk_active_of_this_chain();
            c09_chunk_active_of_this_chain() = 0;
            const std::size_t prev_deps = st.chunk_held_deps.size;
            vec_collapse_collect_held_dag(th, st, dep_op, st.R);
            for (std::size_t di = prev_deps; di < st.chunk_held_deps.size; di++) {
                  operation& dop = th.pool[st.chunk_held_deps.data[di]];
                  size_the_workspace(dop, dop.small_values.rows(), n_chunk);
                  bind_the_connected_workspace(dop, n_chunk);
                  dop.rows = nullptr;
                  dop.requested_rows = n_chunk;
                  dop.count_of_the_rows = &dop.requested_rows;
                  {
                        inside_the_engine inside;
                        dop.forward(dop, b, n_chunk);
                  }
                  dop.adjoints.topRows(n_chunk).setZero();
                  dop.written = true;
            }
            c09_chunk_active_of_this_chain() = saved_flag;
      }
      const double val = th.pool[dep_op].values(row - b, 0);
      auto* const vi = new stan::math::vari(val);
      st.chunk_held_reads.push(fused_held_read{dep_op, row - b, vi});
      return stan::math::var(vi);

}
//// (cut RD2 (2): a read of row k of the active fill's own target, x[k] while x is filled: true with out set when
////  it is served, false when vec_obj is not the active fill's target. A row past the fill's front is the value x
////  had before the fill (in place, x[i] = f(x[i])), read from the operation it held then as a fill reads any held
////  operation's row; a row the fill has already written, or one past the front with no operation of before, stops
////  by name (r1))
inline bool vec_collapse_read_a_row_raw_of_its_target(const void* const vec_obj,
                                                     const long k,
                                                     std::uintptr_t& out_raw) {

      if (!::nico::made_once_per_chain::this_thread_has_a_chain()) return false;
      //// (cut RD2 (3) b: only while a fill is armed, so every read site calls this with no test of its own)
      if ((c09_chunk_active_of_this_chain() & 2) == 0) return false;
      collapsed_vec_store& st = collapsed_vec_store_of_this_chain();
      if (!st.active || vec_obj == nullptr || st.target_vec != vec_obj) return false;
      if (k < 0 || k >= st.R) {
            throw std::runtime_error("auto-chunking: fused fill read its own target outside its rows");
      }
      if (k > st.last_row) {
            if (st.operation_of_before == 0 || st.rows_of_before != st.R) {
                  throw std::runtime_error(
                      "auto-chunking: fused fill read a row of its own target it has not written yet, and the"
                      " target held no operation before the fill");
            }
            out_raw = vec_collapse_eval_held_row(static_cast<long>(st.operation_of_before) - 1, k).vi_.raw();
            return true;
      }
      //// (cut RD2 (2) r1: a row the fill has already written is never served here: the write of a chunk's last row
      ////  flushes it at once (vec_collapse_write_row), and a node of the chunk's tape given to a consumer the flush
      ////  does not seed is not safe; it stops by name until a design says where the written rows' nodes live)
      throw std::runtime_error(
          "auto-chunking: fused fill read a row of its own target that it has already written (row "
          + std::to_string(k + 1) + ", the fill's front at row " + std::to_string(st.last_row + 1) + ")");

}
inline bool vec_collapse_read_a_row_of_its_target(const void* const vec_obj,
                                                 const long k,
                                                 stan::math::var_value<double>& out) {

      std::uintptr_t raw = 0;
      if (!vec_collapse_read_a_row_raw_of_its_target(vec_obj, k, raw)) return false;
      out = stan::math::var_value<double>(reinterpret_cast<stan::math::vari_value<double>*>(raw));
      return true;

}
inline bool vec_collapse_record_or_consume_closing(const long k,
                                                   const double seed,
                                                   stan::math::var& out) {

      if (!::nico::made_once_per_chain::this_thread_has_a_chain()) return false;
      collapsed_vec_store& st = collapsed_vec_store_of_this_chain();
      state_of_the_thread& th = state_of_this_thread();
      const operation& c = th.pool[k];
      stan::math::ChainableStack::AutodiffStackStorage* const tape = stan::math::ChainableStack::instance_;
      //// (cut SC2, on RP1 b (3): an entry whose F was freed at completion (target_op -1) is
      ////  met only by a read of the mark bound from that very vector (bind_with_mode keeps &x in the operand's object),
      ////  found by one lookup of the table, which holds the newest entry of each vector (c4); a copy or a moved vector
      ////  sits elsewhere and finds none, so the mark's read stops by name. An entry that still holds its F is met by
      ////  its F's number, walked only when there is such an entry. The body below then runs once on the entry found,
      ////  with every test it made before (c3))
      std::size_t found_ci = st.completed.size;
      int found_slot = -1;
      if (st.mark_op >= 0) {
            for (int j = 0; found_slot < 0 && j < c.n_operands; j++) {
                  if (c.operands[j].kind != held_operation || c.operands[j].operation != st.mark_op
                      || c.operands[j].object == nullptr) {
                        continue;
                  }
                  const long idx = vec_collapse_find_a_vector_key(st, c.operands[j].object);
                  if (idx >= 0 && static_cast<std::size_t>(idx) < st.completed.size
                      && st.completed.data[idx].target_op < 0
                      && st.completed.data[idx].vec_obj == c.operands[j].object) {
                        found_ci = static_cast<std::size_t>(idx);
                        found_slot = j;
                  }
            }
      }
      for (std::size_t ci = 0; found_slot < 0 && st.completed_with_an_F > 0 && ci < st.completed.size; ci++) {
            const fused_loop_completed& with_an_F = st.completed.data[ci];
            if (with_an_F.target_op < 0) continue;
            for (int j = 0; j < c.n_operands; j++) {
                  if (c.operands[j].kind == held_operation && c.operands[j].operation == with_an_F.target_op) {
                        found_ci = ci;
                        found_slot = j;
                        break;
                  }
            }
      }
      for (std::size_t ci = found_ci; ci < st.completed.size && ci == found_ci; ci++) {
            fused_loop_completed& comp = st.completed.data[ci];
            int match_slot = found_slot;
            if (match_slot >= 0) {
                  if (comp.consumed) {
                        throw std::runtime_error(
                            "auto-chunking: fused loop vector read more than once (second consumer not supported)");
                  }
                  //// (cut SP1: the statement's shape, and this fill's own plan for its per-i values)
                  const fused_loop_plan& plan_of_the_fill = st.plans.data[comp.loop_seq];
                  const fused_loop_shape& pl = st.shapes.data[plan_of_the_fill.shape];
                  bool ok = (seed == 1.0)
                      && c.name == pl.consumer_name
                      && c.propto == pl.consumer_propto
                      && match_slot == pl.consumer_slot
                      && c.n_operands == pl.consumer_n_operands
                      && c.R == pl.R
                      && c.forward_of_the_closing == pl.consumer_forward
                      && c.reverse_of_the_closing == pl.consumer_reverse;
                  for (int j = 0; ok && j < pl.consumer_n_operands; j++) {
                        if (j == match_slot) continue;
                        const operand& o = c.operands[j];
                        const fused_operand_desc d = desc_of_the_plan(st, plan_of_the_fill, j);
                        if (o.kind != d.kind) { ok = false; break; }
                        if (o.kind == cut_numbers || o.kind == small_numbers) {
                              if (o.numbers != d.data_ptr || o.rows != d.rows || o.cols != d.cols
                                  || o.leading != d.leading || o.stride != d.stride) ok = false;
                        } else if (o.kind == cut_integers || o.kind == small_integers) {
                              if (o.integers != d.int_ptr || o.rows != d.rows || o.cols != d.cols
                                  || o.leading != d.leading || o.stride != d.stride) ok = false;
                        } else if (o.kind == one_number || o.kind == one_integer) {
                              if (o.number != d.const_number) ok = false;
                        } else if (o.kind == one_var) {
                              const void* const expected_slot = (comp.vec_obj != nullptr && d.has_var_slot_offset)
                                  ? static_cast<const void*>(
                                        reinterpret_cast<const char*>(comp.vec_obj) + d.var_slot_offset)
                                  : nullptr;
                              if (o.node != comp.used_nonloop_vis[j] || o.object != expected_slot) ok = false;
                        } else {
                              ok = false;
                        }
                  }
                  if (!ok) {
                        throw std::runtime_error(
                            "auto-chunking: fused loop consumer or seed differed from sizing plan (no O(N) fallback)");
                  }
                  comp.consumed = true;
                  outer_nodes_read_by_the_flushed_chunks& outer
                      = outer_nodes_read_by_the_flushed_chunks_of_the_chain();
                  std::uintptr_t* const nodes = outer.nodes.data();
                  std::sort(nodes, nodes + outer.count);
                  const Eigen::Index n_distinct
                      = static_cast<Eigen::Index>(std::unique(nodes, nodes + outer.count) - nodes);
                  std::size_t n_nz = 0;
                  for (Eigen::Index k_i = 0; k_i < n_distinct; k_i++) {
                        if (reinterpret_cast<const stan::math::vari_value<double>*>(nodes[k_i])->adj_ != 0.0) {
                              n_nz++;
                        }
                  }
                  stan::math::vari_value<double>** vis_copy = nullptr;
                  double* adjs_copy = nullptr;
                  if (n_nz > 0) {
                        vis_copy = pointers_kept_for_a_read<stan::math::vari_value<double>*>(
                            static_cast<long>(n_nz));
                        adjs_copy = numbers_kept_for_a_read(
                            static_cast<long>(n_nz));
                        std::size_t out_i = 0;
                        for (Eigen::Index k_i = 0; k_i < n_distinct; k_i++) {
                              stan::math::vari_value<double>* const sv
                                  = reinterpret_cast<stan::math::vari_value<double>*>(nodes[k_i]);
                              if (sv->adj_ != 0.0) {
                                    vis_copy[out_i] = sv;
                                    adjs_copy[out_i] = sv->adj_;
                                    sv->adj_ = 0.0;
                                    out_i++;
                              }
                        }
                  }
                  outer.count = 0;
                  outer.first_of_the_chunk = 0;
                  c09_forget_the_outer_table(outer);
                  out = stan::math::var(new fused_loop_closing_vari(comp.lp_sum, n_nz, vis_copy, adjs_copy));
                  return true;
            }
      }
      if (::nico::made_once_per_chain::state_of_this_chain().is_sealed && tape != nullptr) {
            vec_collapse_check_handed_owners_after_seal(tape);
      }
      if (st.probes.size > 0 && !::nico::made_once_per_chain::state_of_this_chain().is_sealed && tape != nullptr) {
            for (std::size_t pi = 0; pi < st.probes.size; pi++) {
                  fused_loop_probe& pr = st.probes.data[pi];
                  if (pr.closed_by_rewrite) continue;
                  int match_slot = -1;
                  for (int j = 0; j < c.n_operands; j++) {
                        if (c.operands[j].kind == cut_vars
                            && c.operands[j].vars != nullptr
                            && c.R == pr.R
                            && (static_cast<const void*>(c.operands[j].vars) == pr.vec_data
                                || (pr.first_vi != nullptr
                                    && c.operands[j].vars[0].vi_.get() == pr.first_vi))) {
                              match_slot = j;
                              break;
                        }
                        if (c.operands[j].kind == held_operation
                            && pr.held_op >= 0
                            && c.operands[j].operation == pr.held_op
                            && c.R == pr.R) {
                              match_slot = j;
                              break;
                        }
                  }
                  if (match_slot >= 0) {
                        fused_loop_plan& dst_plan = st.plans.data[pr.loop_seq];
                        if (pr.recurrence_so_far && !pr.recurrence_failed_once) {
                              if (vec_collapse_recurrence_kept_tape_small(pr.loop_start_vs, tape->var_stack_.size())) {
                                    dst_plan.owned_by_other_path = true;
                                    pr.closed_by_rewrite = true;
                                    continue;
                              }
                              pr.recurrence_so_far = false;
                        }
                        ++pr.readers_seen;
                        if (pr.readers_seen > 1) {
                              dst_plan.has_plan = false;
                              dst_plan.reject_reason = "vector read by more than one closing consumer (MUST 2)";
                              continue;
                        }
                        //// (fixed slot count of 8 operands: consumers with > 8 operands or non-unit seed are not fused)
                        if (seed != 1.0) {
                              dst_plan.reject_reason = "consumer seed != 1.0";
                              continue;
                        }
                        if (c.forward_of_the_closing == nullptr || c.reverse_of_the_closing == nullptr
                            || c.n_operands <= 0 || c.n_operands > 8
                            || c.folds || c.scans || c.gathers || c.selects_one_row) {
                              dst_plan.reject_reason = "consumer closing unsupported (>8 operands or fold/scan/gather)";
                              continue;
                        }
                        //// (cut SP1: the statement's shape and this fill's own values, apart;
                        ////  the values go onto plan_values as they are read, one per operand, and a candidate that
                        ////  is rejected gives them back)
                        fused_loop_plan cand{};
                        fused_loop_shape cand_shape{};
                        cand_shape.R = c.R;
                        cand_shape.consumer_name = c.name;
                        cand_shape.consumer_propto = c.propto;
                        cand_shape.consumer_slot = match_slot;
                        cand_shape.consumer_n_operands = c.n_operands;
                        cand_shape.consumer_forward = c.forward_of_the_closing;
                        cand_shape.consumer_reverse = c.reverse_of_the_closing;
                        cand_shape.consumer_scratch_columns = c.scratch_columns;
                        const std::size_t first_value = st.plan_values.size;
                        for (int j = 0; j < c.n_operands; j++) st.plan_values.push(fused_operand_value{});
                        bool all_ok = true;
                        for (int j = 0; j < c.n_operands; j++) {
                              if (j == match_slot) continue;
                              const operand& o = c.operands[j];
                              fused_operand_desc& d = cand_shape.other_ops[j];
                              fused_operand_value& v = st.plan_values.data[first_value + static_cast<std::size_t>(j)];
                              d.kind = o.kind;
                              if (o.kind == cut_numbers || o.kind == small_numbers) {
                                    v.data_ptr = o.numbers;
                                    d.rows = o.rows;
                                    d.cols = o.cols;
                                    d.leading = o.leading;
                                    d.stride = o.stride;
                              } else if (o.kind == cut_integers || o.kind == small_integers) {
                                    v.int_ptr = o.integers;
                                    d.rows = o.rows;
                                    d.cols = o.cols;
                                    d.leading = o.leading;
                                    d.stride = o.stride;
                              } else if (o.kind == one_number || o.kind == one_integer) {
                                    v.const_number = o.number;
                              } else if (o.kind == one_var) {
                                    //// (non-loop var operand must be created before the loop started
                                    ////  AND reside in a live var slot in the same model frame as vec_obj)
                                    bool found_before = false;
                                    if (o.node != nullptr) {
                                          for (std::size_t vi_i = 0; vi_i < pr.loop_start_vs && vi_i < tape->var_stack_.size(); vi_i++) {
                                                if (tape->var_stack_[vi_i] == static_cast<stan::math::vari_base*>(o.node)) {
                                                      found_before = true;
                                                      v.vari_index_hint = static_cast<long>(vi_i);
                                                      break;
                                                }
                                          }
                                          for (std::size_t vi_i = 0; !found_before && vi_i < pr.loop_start_vn && vi_i < tape->var_nochain_stack_.size(); vi_i++) {
                                                if (tape->var_nochain_stack_[vi_i] == static_cast<stan::math::vari_base*>(o.node)) {
                                                      found_before = true;
                                                      v.vari_index_hint = -2 - static_cast<long>(vi_i);
                                                      break;
                                                }
                                          }
                                    }
                                    if (!found_before) {
                                          dst_plan.reject_reason = "consumer non-loop var operand created after loop start (MUST 1)";
                                          all_ok = false;
                                          break;
                                    }
                                    const std::uintptr_t obj_addr = reinterpret_cast<std::uintptr_t>(o.object);
                                    const std::intptr_t delta = (o.object != nullptr && pr.vec_obj != nullptr)
                                        ? (reinterpret_cast<std::intptr_t>(o.object) - reinterpret_cast<std::intptr_t>(pr.vec_obj))
                                        : 0;
                                    bool slot_ok = (o.object != nullptr
                                        && pr.vec_obj != nullptr
                                        && delta != 0
                                        && delta >= -1048576 && delta <= 1048576
                                        && (obj_addr % alignof(stan::math::var_value<double>)) == 0U);
                                    if (slot_ok) {
                                          std::uintptr_t raw_vi = 0;
                                          std::memcpy(&raw_vi, o.object, sizeof(raw_vi));
                                          slot_ok = (raw_vi == reinterpret_cast<std::uintptr_t>(o.node))
                                              || ((raw_vi & bit_of_a_handle) != 0U
                                                  && reinterpret_cast<const stan::math::var_value<double>*>(o.object)->vi_.get() == o.node);
                                    }
                                    if (!slot_ok) {
                                          dst_plan.reject_reason = "consumer non-loop var operand is not in a pre-loop model frame slot";
                                          all_ok = false;
                                          break;
                                    }
                                    v.var_slot_offset = delta;
                                    d.has_var_slot_offset = true;
                              } else {
                                    dst_plan.reject_reason = "consumer operand kind unsupported for fused loop";
                                    all_ok = false;
                                    break;
                              }
                        }
                        if (all_ok) {
                              //// (cut SP1: the shape of one of the last 8 made, when every field it keeps is the same,
                              ////  so the fills of a statement, and of statements that alternate in one loop, share one;
                              ////  else a new one. Exact: nothing compared is per-i)
                              std::size_t shape_index = st.shapes.size;
                              const std::size_t first_of_the_ring = st.shapes.size > 8 ? st.shapes.size - 8 : 0;
                              for (std::size_t s = st.shapes.size; s-- > first_of_the_ring;) {
                                    const fused_loop_shape& kept = st.shapes.data[s];
                                    bool same = kept.R == cand_shape.R
                                        && kept.consumer_name == cand_shape.consumer_name
                                        && kept.consumer_propto == cand_shape.consumer_propto
                                        && kept.consumer_slot == cand_shape.consumer_slot
                                        && kept.consumer_n_operands == cand_shape.consumer_n_operands
                                        && kept.consumer_forward == cand_shape.consumer_forward
                                        && kept.consumer_reverse == cand_shape.consumer_reverse
                                        && kept.consumer_scratch_columns == cand_shape.consumer_scratch_columns;
                                    for (int j = 0; same && j < cand_shape.consumer_n_operands; j++) {
                                          if (j == cand_shape.consumer_slot) continue;
                                          const fused_operand_desc& a = kept.other_ops[j];
                                          const fused_operand_desc& b = cand_shape.other_ops[j];
                                          same = a.kind == b.kind && a.rows == b.rows && a.cols == b.cols
                                              && a.leading == b.leading && a.stride == b.stride
                                              && a.has_var_slot_offset == b.has_var_slot_offset;
                                    }
                                    if (same) {
                                          shape_index = s;
                                          break;
                                    }
                              }
                              if (shape_index == st.shapes.size) st.shapes.push(cand_shape);
                              cand.shape = shape_index;
                              cand.first_value = first_value;
                              //// (cut SP1 b: this seq's plan made again, for a consumer of the
                              ////  same operand count: its old entries take the new values and the push is given back,
                              ////  so nothing is left dead; only after all_ok, so a rejected one never writes over them)
                              if (dst_plan.has_plan
                                  && st.shapes.data[dst_plan.shape].consumer_n_operands == c.n_operands
                                  && dst_plan.first_value + static_cast<std::size_t>(c.n_operands) <= first_value) {
                                    for (int j = 0; j < c.n_operands; j++) {
                                          st.plan_values.data[dst_plan.first_value + static_cast<std::size_t>(j)]
                                              = st.plan_values.data[first_value + static_cast<std::size_t>(j)];
                                    }
                                    st.plan_values.size = first_value;
                                    cand.first_value = dst_plan.first_value;
                              }
                              cand.has_plan = true;
                              dst_plan = cand;
                        } else {
                              st.plan_values.size = first_value;
                        }
                  }
            }
      }
      return false;

}
__attribute__((noinline)) inline bool vec_collapse_arm_common(
    const void* const vec_obj,
    const void* const vec_data,
    const long R,
    const stan::math::var_value<double>& y,
    const long start_row,
    long& out_F,
    const bool yields_without_a_plan,
    const int form_of_the_fill) {

      //// (auto-chunking disabled or outside an evaluation)
      if (!chunking_is_on() || !evaluation_runs()) return false;
      state_of_the_thread& th = state_of_this_thread();
      //// (not bigger than min(50, chunk_size): small vector stays unchunked)
      if (!rows_are_cut(R)) return false;
      //// (inside another engine operation that already chunks it, or after reverse started)
      if (th.inside != 0 || th.reverse_ran) return false;
      //// (already inside an active chunked loop flush)
      if (c09_chunk_active_of_this_chain() != 0) return false;
      stan::math::ChainableStack::AutodiffStackStorage* const tape = stan::math::ChainableStack::instance_;
      //// (inside a nested autodiff scope owned by an outer engine operation)
      if (tape == nullptr || tape->nested_var_stack_sizes_.size() != th.depth) return false;
      collapsed_vec_store& st = collapsed_vec_store_of_this_chain();
      const bool sealed = ::nico::made_once_per_chain::state_of_this_chain().is_sealed;
      if (!sealed) {
            //// (sizing eval 1 probe pass: rows 1..R-1 of a vector already being probed return false so eval 1 reaches value_of_a_closing;
            ////  a fresh row-0 write on a recycled buffer address closes the prior group's probe so each group gets its own plan)
            for (std::size_t pi = 0; pi < st.probes.size; pi++) {
                  if (st.probes.data[pi].closed_by_rewrite) continue;
                  if (start_row != 0) {
                        if (st.probes.data[pi].vec_data == vec_data) return false;
                  } else if (st.probes.data[pi].vec_data == vec_data && st.probes.data[pi].first_vi == y.vi_.get()) {
                        return false;
                  } else if (st.probes.data[pi].vec_data == vec_data || st.probes.data[pi].vec_obj == vec_obj) {
                        if (st.probes.data[pi].recurrence_so_far
                            && !st.probes.data[pi].recurrence_failed_once
                            && vec_collapse_recurrence_kept_tape_small(st.probes.data[pi].loop_start_vs, tape->var_stack_.size())) {
                              const std::size_t prev_seq = st.probes.data[pi].loop_seq;
                              if (prev_seq < st.plans.size) {
                                    st.plans.data[prev_seq].owned_by_other_path = true;
                              }
                        }
                        st.probes.data[pi].closed_by_rewrite = true;
                  }
            }
      } else {
            vec_collapse_check_handed_owners_after_seal(tape);
      }
      const std::size_t seq = st.loops_seen_this_eval++;
      //// (cut OW2: a plan the recurrence owns is armed as no plan: before the seal its probe is recorded and the fold
      ////  runs, after it the loop is handed to the recurrence below)
      const bool has_plan = (seq < st.plans.size) && st.plans.data[seq].has_plan && !st.plans.data[seq].owned_by_other_path
                            && st.plans.data[seq].owned_by_range == false;
      if (!has_plan) {
            if (sealed) {
                  if (seq < st.plans.size && st.plans.data[seq].owned_by_other_path) {
                        if (st.plans.data[seq].handed_vec_this_eval == nullptr) st.plans_handed_this_eval++;
                        st.plans.data[seq].handed_vec_this_eval = vec_obj;
                        st.plans.data[seq].handed_start_vs_this_eval = tape->var_stack_.size();
                        st.plans.data[seq].handed_R_this_eval = R;
                        return false;
                  }
                  if (seq < st.plans.size && st.plans.data[seq].owned_by_range) {
                        return false;
                  }
                  //// (cut SG1 (i): the array fill of cut J has no plan of its own when its rows
                  ////  are read one x[i] at a time; it hands off, its seq taken above, to the per-vector arm, which takes
                  ////  every x[i] at its own seq, chunked, or stops by name; never Stan's own stores)
                  if (yields_without_a_plan) return false;
                  const char* const reason = (seq < st.plans.size && st.plans.data[seq].reject_reason != nullptr)
                      ? st.plans.data[seq].reject_reason
                      : "no supported closing consumer seen in sizing";
                  throw std::runtime_error(
                      std::string("auto-chunking: cut vector loop #")
                      + std::to_string(seq)
                      + " of " + std::to_string(R)
                      + " rows has no fused consumer plan after seal ("
                      + reason + ")");
            }
            //// (sizing eval 1 probe pass: record only per-loop pointer + first vari* + row count, zero O(N) store carved)
            if (start_row == 0 && start_row + 1 < R) {
                  while (st.plans.size <= seq) {
                        st.plans.push(fused_loop_plan{});
                  }
                  fused_loop_probe pr{};
                  pr.vec_obj = vec_obj;
                  pr.vec_data = vec_data;
                  pr.first_vi = y.vi_.get();
                  pr.R = R;
                  pr.loop_start_vs = tape->var_stack_.size();
                  pr.loop_start_vn = tape->var_nochain_stack_.size();
                  pr.loop_seq = seq;
                  pr.readers_seen = 0;
                  //// (NF1: the last row's raw word now, only row 0 written; vi_.raw(), no handle resolved, no vari made)
                  if (vec_data != nullptr) {
                        pr.raw_of_the_last_at_its_start
                            = static_cast<const stan::math::var_value<double>*>(vec_data)[R - 1].vi_.raw();
                        pr.raw_of_row_one_at_its_start
                            = static_cast<const stan::math::var_value<double>*>(vec_data)[1].vi_.raw();
                        pr.knows_the_last_at_its_start = true;
                  }
                  st.probes.push(pr);
            }
            return false;
      }
      //// (cut SP1: the statement's shape, and this fill's own plan for its per-i values)
      const fused_loop_plan& plan_of_the_fill = st.plans.data[seq];
      const fused_loop_shape& pl = st.shapes.data[plan_of_the_fill.shape];
      if (start_row != 0 || start_row + 1 >= R) {
            throw std::runtime_error(
                "auto-chunking: cut vector loop #" + std::to_string(seq)
                + " of " + std::to_string(R)
                + " rows started at row " + std::to_string(start_row)
                + " (non-zero first write cannot fuse yet; no O(N) fallback)");
      }
      if (pl.R != R) {
            throw std::runtime_error(
                "auto-chunking: cut vector loop #" + std::to_string(seq)
                + " length " + std::to_string(R)
                + " differed from sizing plan length " + std::to_string(pl.R)
                + " (no O(N) fallback)");
      }
      //// (read each non-loop var operand from its planned model frame slot relative to vec_obj
      ////  and prove its vari pointer is live on the current tape before loop start; never guess by tape index)
      const int arm_stack_probe = 0;
      const std::uintptr_t arm_sp = reinterpret_cast<std::uintptr_t>(&arm_stack_probe);
      for (int j = 0; j < pl.consumer_n_operands; j++) {
            st.active_used_nonloop_vis[j] = nullptr;
            if (j == pl.consumer_slot) continue;
            const fused_operand_desc d = desc_of_the_plan(st, plan_of_the_fill, j);
            if (d.kind == one_var) {
                  stan::math::vari_value<double>* resolved_vi = nullptr;
                  if (d.has_var_slot_offset && vec_obj != nullptr) {
                        const std::uintptr_t slot_addr = static_cast<std::uintptr_t>(
                            reinterpret_cast<std::intptr_t>(vec_obj) + d.var_slot_offset);
                        if (slot_addr > arm_sp
                            && (slot_addr % alignof(stan::math::var_value<double>)) == 0U) {
                              std::uintptr_t raw_vi = 0;
                              std::memcpy(&raw_vi, reinterpret_cast<const void*>(slot_addr), sizeof(raw_vi));
                              if (raw_vi != 0U && (raw_vi & bit_of_a_handle) == 0U) {
                                    void* const raw_ptr = reinterpret_cast<void*>(raw_vi);
                                    if (tape->memalloc_.in_stack(raw_ptr)) {
                                          stan::math::vari_base* found_vb = nullptr;
                                          //// (cut SC1: this fill's own hint first, one entry read
                                          ////  from the stack itself, so a stale hint only misses; the walks below only then,
                                          ////  their index written back. Was a walk of the whole tape at every arm)
                                          fused_operand_value& value_of_the_operand
                                              = st.plan_values.data[plan_of_the_fill.first_value + static_cast<std::size_t>(j)];
                                          const long hint = value_of_the_operand.vari_index_hint;
                                          if (hint >= 0 && static_cast<std::size_t>(hint) < tape->var_stack_.size()
                                              && tape->var_stack_[static_cast<std::size_t>(hint)]
                                                     == static_cast<stan::math::vari_base*>(raw_ptr)) {
                                                found_vb = tape->var_stack_[static_cast<std::size_t>(hint)];
                                          } else if (hint < -1 && static_cast<std::size_t>(-2 - hint) < tape->var_nochain_stack_.size()
                                                     && tape->var_nochain_stack_[static_cast<std::size_t>(-2 - hint)]
                                                            == static_cast<stan::math::vari_base*>(raw_ptr)) {
                                                found_vb = tape->var_nochain_stack_[static_cast<std::size_t>(-2 - hint)];
                                          }
                                          for (std::size_t vi_i = tape->var_stack_.size(); found_vb == nullptr && vi_i-- > 0;) {
                                                if (tape->var_stack_[vi_i] == static_cast<stan::math::vari_base*>(raw_ptr)) {
                                                      found_vb = tape->var_stack_[vi_i];
                                                      value_of_the_operand.vari_index_hint = static_cast<long>(vi_i);
                                                      break;
                                                }
                                          }
                                          if (found_vb == nullptr) {
                                                for (std::size_t vi_i = tape->var_nochain_stack_.size(); vi_i-- > 0;) {
                                                      if (tape->var_nochain_stack_[vi_i] == static_cast<stan::math::vari_base*>(raw_ptr)) {
                                                            found_vb = tape->var_nochain_stack_[vi_i];
                                                            value_of_the_operand.vari_index_hint = -2 - static_cast<long>(vi_i);
                                                            break;
                                                      }
                                                }
                                          }
                                          if (found_vb != nullptr) {
                                                resolved_vi = dynamic_cast<stan::math::vari_value<double>*>(found_vb);
                                          }
                                    }
                              } else if ((raw_vi & 3U) == 3U) {
                                    ring_of_the_thread& ring = ring_of_this_thread();
                                    const long q = sequence_of_a_handle(raw_vi);
                                    if (!ring.nodes.empty()
                                        && q >= ring.first_of_the_evaluation
                                        && q < ring.next
                                        && ring.nodes[place_in_the_ring(q)].sequence == q) {
                                          resolved_vi = var_of_a_handle(raw_vi);
                                    }
                              } else if ((raw_vi & 3U) == 1U) {
                                    const long op_k = operation_of_a_handle(raw_vi);
                                    const long row = row_of_a_handle(raw_vi);
                                    if (op_k >= 0 && op_k < th.taken && row >= 0 && row < th.pool[static_cast<std::size_t>(op_k)].R) {
                                          resolved_vi = var_of_a_handle(raw_vi);
                                    }
                              }
                        }
                  }
                  if (resolved_vi == nullptr) {
                        if (!sealed) {
                              st.plans.data[seq].has_plan = false;
                              st.plans.data[seq].reject_reason
                                  = "consumer non-loop var operand slot not populated before loop start";
                              return false;
                        }
                        throw std::runtime_error(
                            "auto-chunking: fused loop consumer non-loop var operand "
                            + std::to_string(j)
                            + " not in a live pre-loop model frame slot (MUST 1; no O(N) fallback)");
                  }
                  st.active_used_nonloop_vis[j] = resolved_vi;
            }
      }
      const long W = std::max(1L, chunk_size_of(R));
      stan::math::vari_value<double>* const vi_0 = y.vi_.get();
      //// (cut RP1 b S2: the evaluation's completed-fill mark, made at its first per-vector
      ////  arm, here, before chunk_pool_mark is taken below, so the fill's own pool test never meets it; the arm runs
      ////  only with no loop chunk open, so the mark lies below every later loop chunk's pool_mark and no cut-back
      ////  reaches it. It is set up as a finished F: every read of it but the closing's &x lookup stops by name)
      const long evaluation_now = state_of_this_thread().evaluations;
      if ((form_of_the_fill == 1 || form_of_the_fill == 3) && (st.mark_op < 0 || st.mark_evaluation != evaluation_now)) {
            const long M = next_operation();
            operation& mop = state_of_this_thread().pool[M];
            mop.name = -1;
            mop.n_operands = 0;
            mop.R = R;
            mop.one_piece = false;
            mop.folds = false;
            mop.selects_one_row = false;
            mop.whole = nullptr;
            mop.part = nullptr;
            mop.gathers = false;
            mop.scans = false;
            mop.rows = nullptr;
            mop.reads_the_nuisance_block = false;
            mop.forward = &forward_of_a_collapsed_vec;
            mop.reverse = &reverse_of_a_collapsed_vec;
            mop.replay = &replay_of_a_collapsed_vec;
            size_the_workspace(mop, 0, 0);
            st.mark_op = M;
            st.mark_evaluation = evaluation_now;
      }
      //// (cut RP1 b (2) (c2) / (c3): F and C are the newest pair freed at a per-vector
      ////  fill's completion in THIS evaluation when there is one; every name of those two numbers is forgotten first,
      ////  then each is made fresh at its own number, taken not raised. Else two new numbers, as before)
      long reused_C = -1;
      long F = -1;
      st.next_reused_view = -1;
      st.end_of_the_reused_block = -1;
      //// (cut RP2 p1: only an exact fit: a pair for every form but a matrix's, and for a
      ////  matrix (form 3) a block of a matrix of the same rows and columns, F, C and its views in order)
      //// (cut RP2 b: the first exact fit from the newest down, not the newest alone, so a
      ////  loop body with fills of several forms or shapes finds its own each; the top entry moves into the slot
      ////  taken, so the list holds one entry per distinct shape)
      std::size_t slot_of_the_fit = st.freed_pairs.size;
      for (std::size_t fi = st.freed_pairs.size; fi-- > 0;) {
            const fused_loop_freed_pair& e = st.freed_pairs.data[fi];
            const bool fits = e.evaluation == evaluation_now
                && (form_of_the_fill == 3
                        ? (e.count > 2 && e.rows == st.rows_of_the_fill && e.cols == st.columns_of_the_fill)
                        : e.count == 2);
            if (fits) {
                  slot_of_the_fit = fi;
                  break;
            }
      }
      const bool a_block_fits = slot_of_the_fit < st.freed_pairs.size;
      fused_loop_freed_pair freed{};
      if (a_block_fits) {
            freed = st.freed_pairs.data[slot_of_the_fit];
            st.freed_pairs.data[slot_of_the_fit] = st.freed_pairs.data[st.freed_pairs.size - 1];
            st.freed_pairs.size--;
      }
      if (a_block_fits && form_of_the_fill == 3) {
            forget_every_name_of_the_operations_given_back(freed.F, freed.F + freed.count, freed.F + freed.count);
            off_tls_aux_tables& aux_of_the_block = off_tls_aux();
            if (aux_of_the_block.l2_keys != nullptr) {
                  for (int q = 0; q < 8; q++) aux_of_the_block.l2_keys[q] = 0;
            }
            F = next_operation(freed.F);
            reused_C = freed.C;
            st.next_reused_view = freed.F + 2;
            st.end_of_the_reused_block = freed.F + freed.count;
      } else if (a_block_fits) {
            forget_every_name_of_the_operations_given_back(freed.F, freed.F + 1, freed.F + 1);
            forget_every_name_of_the_operations_given_back(freed.C, freed.C + 1, freed.C + 1);
            off_tls_aux_tables& aux_of_the_reuse = off_tls_aux();
            if (aux_of_the_reuse.l2_keys != nullptr) {
                  for (int q = 0; q < 8; q++) aux_of_the_reuse.l2_keys[q] = 0;
            }
            F = next_operation(freed.F);
            reused_C = freed.C;
      } else {
            F = next_operation();
      }
      operation& fop = state_of_this_thread().pool[F];
      fop.name = -1;
      fop.n_operands = 0;
      fop.R = R;
      fop.one_piece = false;
      fop.folds = false;
      fop.selects_one_row = false;
      fop.whole = nullptr;
      fop.part = nullptr;
      fop.gathers = false;
      fop.scans = false;
      fop.rows = nullptr;
      fop.reads_the_nuisance_block = false;
      fop.forward = &forward_of_a_collapsed_vec;
      fop.reverse = &reverse_of_a_collapsed_vec;
      fop.replay = &replay_of_a_collapsed_vec;
      size_the_workspace(fop, 0, W);
      blocks_of_the_thread& cb = connected_blocks();
      st.cb_saved_current = cb.current;
      st.cb_saved_used = cb.used;
      st.cb_saved = true;
      bind_the_connected_workspace(fop, W);
      const long C_id = (reused_C >= 0) ? next_operation(reused_C) : next_operation();
      operation& cop = state_of_this_thread().pool[C_id];
      cop.name = pl.consumer_name;
      cop.propto = pl.consumer_propto;
      cop.n_operands = pl.consumer_n_operands;
      cop.R = R;
      cop.one_piece = false;
      cop.folds = false;
      cop.selects_one_row = false;
      cop.gathers = false;
      cop.scans = false;
      cop.rows = nullptr;
      cop.reads_the_nuisance_block = false;
      cop.scratch_columns = pl.consumer_scratch_columns;
      cop.forward_of_the_closing = pl.consumer_forward;
      cop.reverse_of_the_closing = pl.consumer_reverse;
      for (int j = 0; j < pl.consumer_n_operands; j++) {
            if (j == pl.consumer_slot) {
                  cop.operands[j] = operand_of_an_operation(F);
                  continue;
            }
            const fused_operand_desc d = desc_of_the_plan(st, plan_of_the_fill, j);
            operand o;
            o.kind = d.kind;
            if (d.kind == cut_numbers || d.kind == small_numbers) {
                  o.numbers = d.data_ptr;
                  o.rows = d.rows;
                  o.cols = d.cols;
                  o.leading = d.leading;
                  o.stride = d.stride;
            } else if (d.kind == cut_integers || d.kind == small_integers) {
                  o.integers = d.int_ptr;
                  o.rows = d.rows;
                  o.cols = d.cols;
                  o.leading = d.leading;
                  o.stride = d.stride;
            } else if (d.kind == one_number || d.kind == one_integer) {
                  o.number = d.const_number;
            } else if (d.kind == one_var) {
                  o.node = st.active_used_nonloop_vis[j];
            }
            cop.operands[j] = o;
      }
      size_the_workspace(cop, 0, W);
      bind_the_connected_workspace(cop, W);
      st.cb_after_fc_current = cb.current;
      st.cb_after_fc_used = cb.used;
      out_F = F;
      st.reset_chunk_scratch();
      st.active_loop_seq = seq;
      st.active_lp_sum = 0.0;
      st.pending_hook_error = nullptr;
      st.active = true;
      st.pending = false;
      st.target_vec = vec_obj;
      st.target_op = F;
      st.form_of_the_fill = form_of_the_fill;
      st.consumer_op = C_id;
      st.R = R;
      st.chunk_W = std::max(1L, chunk_size_of(R));
      st.last_row = 0;
      st.chunk_start = 1;
      st.chunk_mark_vs = tape->var_stack_.size();
      st.chunk_mark_vn = tape->var_nochain_stack_.size();
      st.chunk_mark_va = tape->var_alloc_stack_.size();
      st.chunk_mem_cp = tape->memalloc_.c09_save();
      st.chunk_pool_mark = state_of_this_thread().taken;
      off_tls_aux().c09_mem_cp = st.chunk_mem_cp;
      //// (evaluate row 0 into consumer right now: row 0's vari stays on tape as O(1) prefix)
      fop.values.data()[0] = (vi_0 != nullptr) ? vi_0->val_ : 0.0;
      vec_collapse_run_consumer_chunk(cop, fop, 0, 1);
      if (vi_0 != nullptr && fop.adjoints.data()[0] != 0.0) {
            vi_0->adj_ += fop.adjoints.data()[0];
            c09_note_outer_read(vi_0);
      }
      for (int j = 0; j < pl.consumer_n_operands; j++) {
            if (st.active_used_nonloop_vis[j] != nullptr) {
                  c09_note_outer_read(st.active_used_nonloop_vis[j]);
            }
      }
      c09_cut_the_outer_nodes_of_the_chunk();
      const int stack_probe = 0;
      c09_stack_anchor_of_this_chain() = (st.caller_anchor != 0)
          ? st.caller_anchor
          : reinterpret_cast<std::uintptr_t>(&stack_probe);
      st.caller_anchor = 0;
      c09_chunk_escaped_of_this_chain() = 0;
      {
            ::nico::made_once_per_chain::state_of_a_chain& chain_for_vc = ::nico::made_once_per_chain::state_of_this_chain();
            c09_prepare_outer_mirror(chain_for_vc);
            vec_collapse_set_row_window(chain_for_vc, off_tls_aux(), st.chunk_mem_cp);
            chain_for_vc.c09_chunk_active = 2;
      }
      return true;

}
__attribute__((noinline)) inline bool vec_collapse_arm_at_row(
    Eigen::Matrix<stan::math::var_value<double>, -1, 1>& x,
    const stan::math::var_value<double>& y,
    const long start_row) {

      long F = -1;
      const long R = static_cast<long>(x.size());
      //// (cut AF1 c: the engine's own hold of its target, not the model letting go of it)
      collapsed_vec_store& st = collapsed_vec_store_of_this_chain();
      st.engine_holds_its_target = true;
      if (!vec_collapse_arm_common(static_cast<const void*>(&x), static_cast<const void*>(x.data()), R, y, start_row, F, false, 1)) {
            st.engine_holds_its_target = false;
            return false;
      }
      st.target_is_a_row = false;
      //// (cut RD2 (1): the operation x held before, kept alive by the fill's own holder until the fill ends; cut RD2 (1)
      ////  a: never the evaluation's completed-fill mark, which stands for a finished fill read through its table, not
      ////  an operation whose rows are read)
      if (storage_of(x).nico_holds_an_operation()
          && !(st.mark_op >= 0 && storage_of(x).nico_operation() == static_cast<std::uintptr_t>(st.mark_op + 1))) {
            st.operation_of_before = storage_of(x).nico_operation();
            st.rows_of_before = R;
            a_vector_holds_the_operation(st.operation_of_before);
      }
      storage_of(x).nico_hold(static_cast<std::uintptr_t>(F + 1), R);
      st.engine_holds_its_target = false;
      return true;

}
//// (cut RV2 (a): a row vector filled element by element is the same fill as a column's, its R elements its rows;
////  the target held through the row storage, whose bits are its own)
__attribute__((noinline)) inline bool vec_collapse_arm_at_row(
    Eigen::Matrix<stan::math::var_value<double>, 1, -1>& x,
    const stan::math::var_value<double>& y,
    const long start_row) {

      long F = -1;
      const long R = static_cast<long>(x.size());
      collapsed_vec_store& st = collapsed_vec_store_of_this_chain();
      st.engine_holds_its_target = true;
      if (!vec_collapse_arm_common(static_cast<const void*>(&x), static_cast<const void*>(x.data()), R, y, start_row, F, false, 1)) {
            st.engine_holds_its_target = false;
            return false;
      }
      st.target_is_a_row = true;
      auto& row_storage_of_x = reinterpret_cast<Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>&>(x);
      //// (cut RD2 (1): as the column's, through the row storage, whose bits are its own; RD2 (1) a: never the mark)
      if (row_storage_of_x.nico_holds_an_operation()
          && !(st.mark_op >= 0 && row_storage_of_x.nico_operation() == static_cast<std::uintptr_t>(st.mark_op + 1))) {
            st.operation_of_before = row_storage_of_x.nico_operation();
            st.rows_of_before = R;
            a_vector_holds_the_operation(st.operation_of_before);
      }
      row_storage_of_x.nico_hold(static_cast<std::uintptr_t>(F + 1), R);
      st.engine_holds_its_target = false;
      return true;

}
__attribute__((noinline)) inline bool vec_collapse_arm_array_at_row(
    std::vector<stan::math::var_value<double>>& x,
    const stan::math::var_value<double>& y,
    const long start_row) {

      long F = -1;
      const long R = static_cast<long>(x.size());
      if (!vec_collapse_arm_common(static_cast<const void*>(&x), static_cast<const void*>(x.data()), R, y, start_row, F, false, 0)) {
            return false;
      }
      //// (cut RD2 (1) b: as the vector's arms, for an array that held an operation, never the mark)
      if (is_a_held_op_array(x)) {
            collapsed_vec_store& st = collapsed_vec_store_of_this_chain();
            const std::uintptr_t before = operation_of_a_held_array(x);
            if (!(st.mark_op >= 0 && before == static_cast<std::uintptr_t>(st.mark_op + 1))) {
                  st.operation_of_before = before;
                  st.rows_of_before = R;
                  a_vector_holds_the_operation(before);
            }
      }
      const std::uint8_t saved_active = c09_chunk_active_of_this_chain();
      c09_chunk_active_of_this_chain() = 0;
      x = held_array(static_cast<std::uintptr_t>(F + 1), R);
      c09_chunk_active_of_this_chain() = saved_active;
      return true;

}
//// (strictly O(chunk_size) BayesMVP-pattern fused flush: 1 reverse pass per chunk, zero O(N) store)
inline void vec_collapse_flush_chunk(const bool is_final) {

      collapsed_vec_store& st = collapsed_vec_store_of_this_chain();
      state_of_the_thread& th = state_of_this_thread();
      stan::math::ChainableStack::AutodiffStackStorage* const tape = stan::math::ChainableStack::instance_;
      if (st.pending_hook_error != nullptr) {
            const char* const err_name = st.pending_hook_error;
            st.pending_hook_error = nullptr;
            vec_collapse_disarm_clean();
            throw std::runtime_error(std::string("auto-chunking: fused loop workspace sealed overflow in ") + err_name);
      }
      if (c09_chunk_escaped_of_this_chain() != 0) {
            vec_collapse_disarm_clean();
            throw std::runtime_error("auto-chunking: fused vector-fill loop had a var escape the chunk");
      }
      if (tape == nullptr || th.taken != st.chunk_pool_mark || tape->nested_var_stack_sizes_.size() != th.depth) {
            const long got_taken = th.taken;
            const long want_taken = st.chunk_pool_mark;
            const std::size_t got_depth = (tape != nullptr) ? tape->nested_var_stack_sizes_.size() : 999999U;
            const std::size_t want_depth = th.depth;
            std::string op_ids;
            for (long oi = want_taken; oi < got_taken && oi < want_taken + 8; oi++) {
                  if (oi > want_taken) op_ids += ",";
                  op_ids += std::to_string(th.pool[oi].name) + "(R=" + std::to_string(th.pool[oi].R) + ")";
            }
            vec_collapse_disarm_clean();
            throw std::runtime_error(
                "auto-chunking: fused vector-fill loop changed engine pool or tape depth inside the chunk (taken="
                + std::to_string(got_taken) + " mark=" + std::to_string(want_taken)
                + " ops=[" + op_ids + "]"
                + " depth=" + std::to_string(got_depth) + " th_depth=" + std::to_string(want_depth) + ")");
      }
      operation& fop = th.pool[st.target_op];
      operation& cop = th.pool[st.consumer_op];
      const std::size_t n_rows = st.chunk_ys.size;
      double* const fvals = fop.values.data();
      for (std::size_t k = 0; k < n_rows; k++) {
            stan::math::vari_value<double>* const yk = st.chunk_ys.data[k];
            fvals[k] = (yk != nullptr) ? yk->val_ : 0.0;
      }
      vec_collapse_run_consumer_chunk(cop, fop, st.chunk_start, static_cast<long>(n_rows));
      const double* const fadjs = fop.adjoints.data();
      for (std::size_t k = 0; k < n_rows; k++) {
            if (st.chunk_ys.data[k] != nullptr) {
                  st.chunk_ys.data[k]->adj_ += fadjs[k];
            }
      }
      const std::size_t cur_vs = tape->var_stack_.size();
      for (std::size_t rev_i = cur_vs; rev_i-- > st.chunk_mark_vs;) {
            tape->var_stack_[rev_i]->chain();
      }
      if (st.chunk_held_deps.size > 0) {
            stan::math::internal::nicostan_nuisance_block_t* const nuis_blk
                = stan::math::internal::nicostan_nuisance_block_of_this_chain();
            if (nuis_blk != nullptr && nuis_blk->zeroed_lazily && !nuis_blk->zeroed_everything) {
                  zero_the_rest_of_the_nuisance_gradient(nuis_blk);
            }
            for (std::size_t ri = 0; ri < st.chunk_held_reads.size; ri++) {
                  const fused_held_read& r = st.chunk_held_reads.data[ri];
                  if (r.vi != nullptr && r.vi->adj_ != 0.0) {
                        th.pool[r.dep_op].adjoints(r.local_row, 0) += r.vi->adj_;
                  }
            }
            const bool prev_adj_flag = closing_has_adjoints_now_of_this_chain();
            closing_has_adjoints_now_of_this_chain() = true;
            for (std::size_t di = st.chunk_held_deps.size; di-- > 0;) {
                  operation& dop = th.pool[st.chunk_held_deps.data[di]];
                  {
                        inside_the_engine inside;
                        dop.reverse(dop, st.chunk_start, static_cast<long>(n_rows));
                  }
            }
            closing_has_adjoints_now_of_this_chain() = prev_adj_flag;
            vec_collapse_flush_param_block();
            for (std::size_t di = 0; di < st.chunk_held_deps.size; di++) {
                  const operation& dop = th.pool[st.chunk_held_deps.data[di]];
                  for (int j = 0; j < dop.n_operands; j++) {
                        const operand& o = dop.operands[j];
                        if ((o.kind == cut_vars || o.kind == small_vars) && o.vars != nullptr) {
                              const long first = (o.kind == cut_vars) ? st.chunk_start : 0;
                              const long cnt = (o.kind == cut_vars) ? static_cast<long>(n_rows) : o.rows;
                              for (long r = 0; r < cnt; r++) {
                                    stan::math::vari_value<double>* const ovi = o.vars[(first + r) * o.stride].vi_.get();
                                    if (ovi != nullptr && ovi->adj_ != 0.0) {
                                          c09_note_outer_read(ovi);
                                    }
                              }
                        }
                  }
            }
            blocks_of_the_thread& cb = connected_blocks();
            cb.current = st.cb_after_fc_current;
            cb.used = st.cb_after_fc_used;
      }
      c09_cut_the_outer_nodes_of_the_chunk();
      c09_clear_outer_mirror(::nico::made_once_per_chain::state_of_this_chain());
      if (st.chunk_nuis_pos.size > 0) {
            stan::math::internal::nicostan_nuisance_block_t* const blk
                = stan::math::internal::nicostan_nuisance_block_of_this_chain();
            if (blk != nullptr && blk->gradient != nullptr) {
                  for (std::size_t m = 0; m < st.chunk_nuis_pos.size; m++) {
                        const int pos = st.chunk_nuis_pos.data[m];
                        const double d = st.chunk_nuis_vis.data[m]->adj_;
                        //// (zeroed first where first written, as every writer of the block's gradient is: with the
                        ////  gradient zeroed lazily, zero_the_rest would otherwise wipe this add)
                        if (d != 0.0) {
                              zero_the_nuisance_gradient_first_written(blk->gradient + pos, 1);
                              blk->gradient[pos] += d;
                        }
                        if (pos >= 0 && static_cast<std::size_t>(pos) < blk->nodes_by_value_on_the_main_tape.size()) {
                              blk->nodes_by_value_on_the_main_tape[static_cast<std::size_t>(pos)] = nullptr;
                        }
                  }
            }
      }
      tape->var_stack_.erase(
          tape->var_stack_.begin() + static_cast<std::ptrdiff_t>(st.chunk_mark_vs),
          tape->var_stack_.end());
      tape->var_nochain_stack_.erase(
          tape->var_nochain_stack_.begin() + static_cast<std::ptrdiff_t>(st.chunk_mark_vn),
          tape->var_nochain_stack_.end());
      for (std::size_t a = st.chunk_mark_va; a < tape->var_alloc_stack_.size(); a++) {
            delete tape->var_alloc_stack_[a];
      }
      tape->var_alloc_stack_.erase(
          tape->var_alloc_stack_.begin() + static_cast<std::ptrdiff_t>(st.chunk_mark_va),
          tape->var_alloc_stack_.end());
      tape->memalloc_.c09_restore(st.chunk_mem_cp);
      off_tls_aux_tables& aux = off_tls_aux();
      if (aux.nan_vari_raw != 0 && aux.nan_vari_nochain_idx >= st.chunk_mark_vn) {
            aux.nan_vari_raw = 0;
      }
      st.reset_chunk_scratch();
      if (is_final) {
            //// (cut RP1 b (1) (h1) / (h2): a per-vector fill's only holders of F are x and
            ////  C's operand, so F and C are freed here for the next arm; x is held by the evaluation's mark from now on,
            ////  and its entry is matched by &x alone, its target_op -1, so a reused F's number never meets it)
            const bool frees_its_pair = st.form_of_the_fill == 1 && st.mark_op >= 0
                                        && st.mark_evaluation == th.evaluations && st.target_vec != nullptr;
            //// (cut RP2: a matrix fill whose F, C and views are one whole block frees that
            ////  block; the matrix is held by the mark from now on, every view word of it, and its entry is matched
            ////  by the vector made of it (piece_03's stretch fold moves the entry there))
            const long views_of_the_matrix = st.rows_of_the_fill < st.columns_of_the_fill ? st.rows_of_the_fill
                                                                                          : st.columns_of_the_fill;
            const bool frees_its_block = st.form_of_the_fill == 3 && st.block_is_whole && st.mark_op >= 0
                                         && st.mark_evaluation == th.evaluations && st.matrix_of_the_fill != nullptr
                                         && st.matrix_of_the_fill == st.target_vec && views_of_the_matrix > 0
                                         && st.consumer_op == st.target_op + 1
                                         && st.end_of_the_block == st.target_op + 2 + views_of_the_matrix;
            fused_loop_completed comp{};
            comp.loop_seq = st.active_loop_seq;
            comp.target_op = (frees_its_pair || frees_its_block) ? -1 : st.target_op;
            comp.vec_obj = st.target_vec;
            comp.lp_sum = st.active_lp_sum;
            for (int j = 0; j < 8; j++) comp.used_nonloop_vis[j] = st.active_used_nonloop_vis[j];
            comp.consumed = false;
            st.completed.push(comp);
            //// (cut SC2: a freed fill is found by its vector's key from now on; one that keeps its F is counted)
            if (comp.target_op < 0 && comp.vec_obj != nullptr) {
                  vec_collapse_put_a_vector_key(st, comp.vec_obj, static_cast<long>(st.completed.size - 1));
            } else {
                  st.completed_with_an_F++;
            }
            //// (cut AF1 c: the completion's holds of the target are the engine's own; the disarm below clears this)
            st.engine_holds_its_target = true;
            if (frees_its_pair) {
                  //// (cut RV2 (b): a row target held through the row storage, whose bits are its own)
                  if (st.target_is_a_row) {
                        auto& filled_row = *static_cast<Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>*>(const_cast<void*>(st.target_vec));
                        filled_row.nico_hold(static_cast<std::uintptr_t>(st.mark_op + 1), st.R);
                  } else {
                        auto& filled = *static_cast<Eigen::Matrix<stan::math::var_value<double>, -1, 1>*>(const_cast<void*>(st.target_vec));
                        storage_of(filled).nico_hold(static_cast<std::uintptr_t>(st.mark_op + 1), st.R);
                  }
                  fused_loop_freed_pair freed{};
                  freed.F = st.target_op;
                  freed.C = st.consumer_op;
                  freed.evaluation = th.evaluations;
                  st.freed_pairs.push(freed);
            }
            if (frees_its_block) {
                  auto& filled = *static_cast<var_matrix_storage*>(const_cast<void*>(st.matrix_of_the_fill));
                  const bool held_in_rows = st.rows_of_the_fill < st.columns_of_the_fill;
                  const std::uintptr_t mark_number = static_cast<std::uintptr_t>(st.mark_op + 1);
                  for (long v = 0; v < views_of_the_matrix; v++) {
                        if (held_in_rows) filled.nico_hold_the_row(v, mark_number);
                        else filled.nico_hold_the_column(v, mark_number);
                  }
                  fused_loop_freed_pair freed{};
                  freed.F = st.target_op;
                  freed.C = st.consumer_op;
                  freed.evaluation = th.evaluations;
                  freed.count = 2 + views_of_the_matrix;
                  freed.rows = st.rows_of_the_fill;
                  freed.cols = st.columns_of_the_fill;
                  st.freed_pairs.push(freed);
            }
            vec_collapse_disarm_clean();
            c09_chunk_escaped_of_this_chain() = 0;
            c09_stack_anchor_of_this_chain() = 0;
      } else {
            st.chunk_start += static_cast<long>(n_rows);
            st.chunk_mark_vs = tape->var_stack_.size();
            st.chunk_mark_vn = tape->var_nochain_stack_.size();
            st.chunk_mark_va = tape->var_alloc_stack_.size();
            st.chunk_mem_cp = tape->memalloc_.c09_save();
            aux.c09_mem_cp = st.chunk_mem_cp;
            vec_collapse_set_row_window(::nico::made_once_per_chain::state_of_this_chain(), aux, st.chunk_mem_cp);
            st.chunk_pool_mark = th.taken;
            c09_chunk_escaped_of_this_chain() = 0;
            c09_chunk_active_of_this_chain() |= 2;
      }

}
//// (cut TP1c: a template on x, which is never read here, so a matrix fill drives the same rows with its k)
template <typename X>
inline bool vec_collapse_write_row(
    X& x,
    const stan::math::var_value<double>& y,
    const long i) {

      (void)x;
      collapsed_vec_store& st = collapsed_vec_store_of_this_chain();
      if (!st.active || i != st.last_row + 1 || i >= st.R) {
            return false;
      }
      //// (row i of the operation written here, past write_an_element: the element a held array's read of row i was
      ////  given in this evaluation, kept in the room of the operation, is let go, so the next read takes it as written)
      if (st.target_op >= 0) {
            operation& op = state_of_this_thread().pool[st.target_op];
            if (op.room_of_its_held_reads != nullptr && op.operation_of_its_room == st.target_op
                && op.evaluation_of_its_room == state_of_this_thread().evaluations && i < op.rows_of_its_room) {
                  op.room_of_its_held_reads[i].vi_ = nullptr;
            }
      }
      stan::math::vari_value<double>* const yi = y.vi_.get();
      c09_chunk_active_of_this_chain() &= ~static_cast<std::uint8_t>(2);
      st.chunk_ys.push(yi);
      st.last_row = i;
      const bool is_final = (i == st.R - 1);
      if (is_final || static_cast<long>(st.chunk_ys.size) >= st.chunk_W) {
            vec_collapse_flush_chunk(is_final);
      } else {
            c09_chunk_active_of_this_chain() |= 2;
      }
      return true;

}
inline bool vec_collapse_write_array_row(
    std::vector<stan::math::var_value<double>>& x,
    const stan::math::var_value<double>& y,
    const long i) {

      (void)x;
      collapsed_vec_store& st = collapsed_vec_store_of_this_chain();
      if (!st.active || i != st.last_row + 1 || i >= st.R) {
            return false;
      }
      //// (row i of the operation written here, past write_an_element: the element a held array's read of row i was
      ////  given in this evaluation, kept in the room of the operation, is let go, so the next read takes it as written)
      if (st.target_op >= 0) {
            operation& op = state_of_this_thread().pool[st.target_op];
            if (op.room_of_its_held_reads != nullptr && op.operation_of_its_room == st.target_op
                && op.evaluation_of_its_room == state_of_this_thread().evaluations && i < op.rows_of_its_room) {
                  op.room_of_its_held_reads[i].vi_ = nullptr;
            }
      }
      stan::math::vari_value<double>* const yi = y.vi_.get();
      c09_chunk_active_of_this_chain() &= ~static_cast<std::uint8_t>(2);
      st.chunk_ys.push(yi);
      st.last_row = i;
      const bool is_final = (i == st.R - 1);
      if (is_final || static_cast<long>(st.chunk_ys.size) >= st.chunk_W) {
            vec_collapse_flush_chunk(is_final);
      } else {
            c09_chunk_active_of_this_chain() |= 2;
      }
      return true;

}
template <typename T>
struct vector_is_a_transpose : std::false_type {};
template <typename T>
struct vector_is_a_transpose<Eigen::Transpose<T>> : std::true_type {};

template <typename V>
inline bool bind_a_connected_vector(operand& out,
                                    const V& x) {

      using T = std::decay_t<V>;
      if constexpr (vector_is_a_transpose<T>::value) {
            return bind_a_connected_vector(out, x.nestedExpression());
      } else if constexpr (is_a_column_of_var<T>::value) {
            if (storage_of(x).nico_waits()) {
                  out = unwritten_values(x.size());
                  return true;
            }
            if (storage_of(x).nico_is_a_nuisance()
                && (!rows_are_cut(x.size()) || is_col_array_row_pos(storage_of(x).nico_nuisance_position()))) {
                  return false;
            }
            return bind(out, x);
      } else if constexpr (std::is_same<T, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
            const auto& storage = reinterpret_cast<const row_storage&>(x);
            out.rows = x.size();
            if (storage.nico_waits()) {
                  out = unwritten_values(x.size());
            } else if (storage.nico_holds_an_operation()) {
                  out.kind = held_operation;
                  out.operation = static_cast<long>(storage.nico_operation()) - 1;
                  operation_is_shared(storage.nico_operation());
                  bind_a_read_of_the_nuisance_block(out);
            } else if (storage.nico_is_a_nuisance_row()) {
                  const std::size_t npos = storage.nico_nuisance_position();
                  if (!rows_are_cut(x.size()) || is_col_array_row_pos(npos)) return false;
                  out.kind = held_operation;
                  out.operation = static_cast<long>(hold_a_strided_nuisance_column(npos, x.size(), 1)) - 1;
            } else {
                  return false;
            }
            return true;
      } else {
            return false;
      }

}
template <typename V>
inline bool vector_has_a_connection(const V& x) {

      using T = std::decay_t<V>;
      if constexpr (vector_is_a_transpose<T>::value) {
            return vector_has_a_connection(x.nestedExpression());
      } else if constexpr (is_a_column_of_var<T>::value) {
            const auto& st = storage_of(x);
            return st.nico_holds_an_operation() || st.nico_waits()
                   || (st.nico_is_a_nuisance() && rows_are_cut(x.size())
                       && !is_col_array_row_pos(st.nico_nuisance_position()));
      } else if constexpr (std::is_same<T, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
            const auto& storage = reinterpret_cast<const row_storage&>(x);
            return storage.nico_holds_an_operation() || storage.nico_waits()
                   || (storage.nico_is_a_nuisance_row() && rows_are_cut(x.size())
                       && !is_col_array_row_pos(storage.nico_nuisance_position()));
      } else {
            return false;
      }

}
template <typename V>
inline bool vector_write_is_connected(const V& x) {

      //// (the vector's own bits first: no thread state read for a vector that holds nothing)
      if (vector_has_a_connection(x)) return state_of_this_thread().inside == 0 && evaluation_runs();
      if constexpr (is_a_column_of_var<V>::value) {
            if (tail_row_fold_of_this_thread != nullptr
                && tail_row_fold_of_this_thread->active_row_slice_slot >= 0
                && state_of_this_thread().inside == 0 && evaluation_runs() && chunking_is_on()
                && x.size() > 1) {
                  const auto& rs = tail_row_fold_of_this_thread->row_slices[static_cast<std::size_t>(
                      tail_row_fold_of_this_thread->active_row_slice_slot)];
                  if (rs.evaluation == state_of_this_thread().evaluations
                      && rs.rows == static_cast<long>(x.size())) {
                        return true;
                  }
            }
      }
      return false;

}
template <typename V>
inline void hold_a_vector(
    V& x,
    const operand& source,
    const long rows) {

      const std::uintptr_t number = held_operation_handle_of(
          source,
          rows);
      if constexpr (is_a_column_of_var<V>::value) {
            storage_of(x).nico_hold(
                number,
                rows);
      } else {
            using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
            reinterpret_cast<row_storage&>(x).nico_hold(
                number,
                rows);
      }

}
inline stan::math::var_value<double> element_of_a_connected_row(
    const Eigen::Matrix<stan::math::var_value<double>, 1, -1>& x,
    const Eigen::Index i) {

      using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
      const auto& st = reinterpret_cast<const row_storage&>(x);
      //// (cut MR4 b: a row that holds an operation takes the lean read on its own word first, the number vector[uni]
      ////  and array[uni] pass (rvalue.hpp :178-182, MR2), with no bind or hold; a handle of 0 keeps the route below)
      if (st.nico_holds_an_operation() && st.nico_operation() != 0) {
            const std::uintptr_t handle = lean_read_of_a_confirmed_row(st.nico_operation(), i);
            if (handle != 0) return stan::math::var_value<double>(reinterpret_cast<stan::math::vari_value<double>*>(handle));
      }
      if (st.nico_is_a_nuisance_row()) {
            const std::size_t npos = st.nico_nuisance_position();
            if (is_col_array_row_pos(npos)) {
                  return col_array_element_at(npos, i);
            }
            //// (cut MR4 b: nuisance_value at any size, as vector[uni] (rvalue.hpp :194-197); before, only when the row
            ////  was not cut (rows_are_cut of its size false), else a bind and a held column on every read)
            //// (cut NH3: a row cut by chunks is held once as the read operation of its block, as rvalue.hpp's row
            ////  branch (NH1); the re-read takes the lean read above: no leaf for each element read)
            if (rows_are_cut(static_cast<long>(x.size())) && !inside_a_chunk() && evaluation_runs()) {
                  reinterpret_cast<row_storage&>(const_cast<Eigen::Matrix<stan::math::var_value<double>, 1, -1>&>(x)).nico_hold(hold_a_read_of_the_nuisance_block(npos, x.size()), x.size());
                  return element_of_a_connected_row(x, i);
            }
            return nuisance_value(npos + static_cast<std::size_t>(i));
      }
      if (!vector_write_is_connected(x)) return x.coeff(i);
      operand source;
      (void)bind_a_connected_vector(source, x);
      var_vector column;
      hold_a_vector(column, source, x.size());
      //// (cut MR4: the lean read of a confirmed row of the column's operation first, as vector[uni]'s (rvalue.hpp):
      ////  its handle, with no element read of the operation; any other row as before)
      if (storage_of(column).nico_holds_an_operation() && storage_of(column).nico_operation() != 0) {
            const std::uintptr_t handle = lean_read_of_a_confirmed_row(storage_of(column).nico_operation(), i);
            if (handle != 0) return stan::math::var_value<double>(reinterpret_cast<stan::math::vari_value<double>*>(handle));
      }
      return element_of_a_held_vector(column, i);

}
inline Eigen::Matrix<stan::math::var_value<double>, 1, -1> range_of_a_row(
    const Eigen::Matrix<stan::math::var_value<double>, 1, -1>& x,
    const Eigen::Index first,
    const Eigen::Index count) {

      using row = Eigen::Matrix<stan::math::var_value<double>, 1, -1>;
      if (count == 0) return row(0);
      if (!vector_write_is_connected(x)) return row(x.segment(first, count));
      operand source;
      (void)bind_a_connected_vector(source, x);
      if (more_than_one_chunk() && !rows_are_cut(static_cast<long>(count))
          && state_of_this_thread().inside == 0 && !state_of_this_thread().reverse_ran && evaluation_runs()) {
            row out(count);
            bool all_zero_op = true;
            for (Eigen::Index r = 0; r < count; r++) {
                  if (!try_zero_op_single_row_var(source, static_cast<long>(first + r), 0, out.coeffRef(r))) {
                        all_zero_op = false;
                        break;
                  }
            }
            if (all_zero_op) return out;
      }
      source = range_of_an_operand(source, first, count);
      row out;
      hold_a_vector(out, source, count);
      return out;

}
//// (an indexed write that keeps every row it is given: its first operand is read at those rows, all of them,
////  and only the rows it puts in are listed, each with its place among the write's rows and the row of the
////  second operand it takes; nothing is done for a row it leaves as it was)
inline void rows_an_indexed_write_puts_in(operation& op,
                                          const long b,
                                          const long n) {

      const auto& mapping = *static_cast<const rows_of_a_write*>(op.operands[2].object);
      const long* __restrict__ given = op.rows;
      long* __restrict__ places = op.rows_of_the_source;
      long* __restrict__ sources = op.rows_of_the_second_source;
      const long evaluation = state_of_this_thread().evaluations;
      const bool slices = rows_as_slices;
      const bool from_the_last_place = op.evaluation_of_the_last_write == evaluation
          && op.row_after_the_last_write == b && op.place_after_the_last_write <= mapping.size;
      if (given == nullptr && mapping.increasing != nullptr) {
            //// (the chunk's rows in their order and an index that only increases: the rows of the index inside
            ////  the chunk follow one another from where the chunk before ended)
            const int* const first = mapping.increasing;
            const int* const end = first + mapping.size;
            const int* at = first + (from_the_last_place ? op.place_after_the_last_write
                                                          : first_place_not_before(op, mapping, b));
            const long start_place = at - first;
            const long after = b + n;
            long count = 0;
            if (slices) {
                  for (; at != end && *at <= after; at++) {
                        places[count++] = static_cast<long>(*at) - 1 - b;
                  }
                  if (count > 0) {
                        op.rows_of_the_second_source = nullptr;
                        op.first_of_the_second_source = start_place;
                  }
            } else {
                  for (; at != end && *at <= after; at++) {
                        places[count] = static_cast<long>(*at) - 1 - b;
                        sources[count] = at - first;
                        ++count;
                  }
            }
            op.evaluation_of_the_last_write = evaluation;
            op.row_after_the_last_write = b + n;
            op.place_after_the_last_write = at - first;
            op.counts_of_the_sources[0] = n;
            op.counts_of_the_sources[1] = count;
            return;
      }
      long count = 0;
      //// (the lowest and the highest of a source less its place in the list)
      long low = std::numeric_limits<long>::max();
      long high = std::numeric_limits<long>::min();
      if (given == nullptr) {
            const row_and_source* const begin = mapping.begin();
            const row_and_source* const end = mapping.end();
            const row_and_source* at = begin + (from_the_last_place ? op.place_after_the_last_write
                                                                     : first_place_not_before(op, mapping, b));
            //// (the rows written, sorted and each once: those inside the chunk follow one another the same way)
            const long after = b + n;
            for (; at != end && at->first < after; at++) {
                  const long src = at->second;
                  places[count] = at->first - b;
                  sources[count] = src;
                  const long d = src - count;
                  if (d < low) low = d;
                  if (d > high) high = d;
                  ++count;
            }
            op.evaluation_of_the_last_write = evaluation;
            op.row_after_the_last_write = b + n;
            op.place_after_the_last_write = at - begin;
      } else {
            //// (rows given: while they go up, the index is walked on from the place of the row before, which is
            ////  where the last chunk ended when its last row is before these; a row that goes back is searched)
            if (mapping.source_of_row != nullptr) {
                  const int* __restrict__ src_of = mapping.source_of_row;
                  for (long i = 0; i < n; i++) {
                        const int src_i = src_of[given[i]];
                        if (src_i >= 0) {
                              const long s = static_cast<long>(src_i);
                              places[count] = i;
                              sources[count] = s;
                              const long d = s - count;
                              if (d < low) low = d;
                              if (d > high) high = d;
                              ++count;
                        }
                  }
                  op.evaluation_of_the_last_write = -1;
                  op.row_after_the_last_write = n > 0 ? given[n - 1] + 1 : 0;
                  op.place_after_the_last_write = 0;
            } else {
                  const bool ahead = op.evaluation_of_the_last_write == evaluation && n > 0
                      && op.row_after_the_last_write <= given[0] && op.place_after_the_last_write <= mapping.size;
                  long place = ahead ? op.place_after_the_last_write
                      : (n > 0 ? first_place_not_before(op, mapping, given[0]) : 0);
                  long row_before = ahead ? op.row_after_the_last_write - 1 : -1;
                  bool went_up = true;
                  for (long i = 0; i < n; i++) {
                        const long row = given[i];
                        long source = row;
                        bool written = false;
                        if (row > row_before) {
                              if (place < mapping.size) written = mapping.find_from(row, place, source);
                        } else {
                              written = mapping.find(row, source);
                              went_up = false;
                              place = 0;
                        }
                        row_before = row;
                        if (written) {
                              places[count] = i;
                              sources[count] = source;
                              const long d = source - count;
                              if (d < low) low = d;
                              if (d > high) high = d;
                              ++count;
                        }
                  }
                  if (!went_up) {
                        make_the_source_of_every_row(const_cast<rows_of_a_write&>(mapping), op.R);
                  }
                  if (went_up && n > 0 && place < mapping.size && mapping.row_at(place) <= row_before) ++place;
                  op.evaluation_of_the_last_write = went_up && n > 0 ? evaluation : -1;
                  op.row_after_the_last_write = row_before + 1;
                  op.place_after_the_last_write = place;
            }
      }
      //// (in a chunk that follows a plan, places of its second operand that follow one another: their first)
      if (slices && count > 0 && low == high) {
            op.rows_of_the_second_source = nullptr;
            op.first_of_the_second_source = low;
      }
      op.counts_of_the_sources[0] = n;
      op.counts_of_the_sources[1] = count;

}
//// Indexed writes keep only the requested destination rows and their two source domains.
inline void rows_of_an_indexed_write(operation& op,
                                      const long b,
                                      const long n) {

      op.rows_of_the_source = op.list_of_the_source;
      op.rows_of_the_second_source = op.list_of_the_second_source;
      if (op.keeps_every_row) {
            rows_an_indexed_write_puts_in(op, b, n);
            return;
      }
      const auto& mapping = *static_cast<const rows_of_a_write*>(op.operands[2].object);
      const bool aliases = op.winning_row != 0;
      double* __restrict__ route = op.gathered.col(2).data();
      const long* __restrict__ given = op.rows;
      long* __restrict__ kept_rows = op.rows_of_the_source;
      long* __restrict__ written_rows = op.rows_of_the_second_source;
      //// (each row goes to one of the two lists: its source is put at the place each list has reached, and only
      ////  the list it goes to moves on; so no row waits for a count the row before it left in memory)
      long kept_count = 0;
      long written_count = 0;
      //// (for each list, the lowest and the highest of a row less its place in the list)
      long kept_low = std::numeric_limits<long>::max();
      long kept_high = std::numeric_limits<long>::min();
      long written_low = std::numeric_limits<long>::max();
      long written_high = std::numeric_limits<long>::min();
      const auto goes_to_its_list = [&](const long i, const bool written, const long source) {

            const bool replaced = written && !aliases;
            route[i] = replaced ? 1.0 : 0.0;
            kept_rows[kept_count] = source;
            written_rows[written_count] = source;
            kept_low = replaced ? kept_low : std::min(kept_low, source - kept_count);
            kept_high = replaced ? kept_high : std::max(kept_high, source - kept_count);
            written_low = replaced ? std::min(written_low, source - written_count) : written_low;
            written_high = replaced ? std::max(written_high, source - written_count) : written_high;
            written_count += replaced;
            kept_count += !replaced;

      };
      const long evaluation = state_of_this_thread().evaluations;
      const bool from_the_last_place = op.evaluation_of_the_last_write == evaluation && op.row_after_the_last_write == b
          && op.place_after_the_last_write <= mapping.size;
      if (given == nullptr && mapping.increasing != nullptr) {
            //// (the chunk's rows in their order and an index that only increases: the two walked together from the
            ////  first row of the index at or after the chunk's first, which is where the chunk before ended)
            const int* at = mapping.increasing + (from_the_last_place ? op.place_after_the_last_write
                                                                       : first_place_not_before(op, mapping, b));
            const int* const end = mapping.increasing + mapping.size;
            //// (in a chunk that follows a plan, no row of the chunk written: every row kept at its own row,
            ////  given by the chunk's first, and the place where it was)
            if (rows_as_slices && (at == end || *at > b + n)) {
                  op.rows_of_the_source = nullptr;
                  op.first_of_the_source = b;
                  op.evaluation_of_the_last_write = evaluation;
                  op.row_after_the_last_write = b + n;
                  op.place_after_the_last_write = at - mapping.increasing;
                  op.counts_of_the_sources[0] = n;
                  op.counts_of_the_sources[1] = 0;
                  return;
            }
            //// (every row of the chunk written, from the place reached: the written rows are the n places from
            ////  there, a slice; nothing kept)
            if (rows_as_slices && n > 0 && !aliases && end - at >= n && at[0] == static_cast<int>(b + 1)
                && at[n - 1] == static_cast<int>(b + n)) {
                  op.rows_of_the_second_source = nullptr;
                  op.first_of_the_second_source = at - mapping.increasing;
                  op.evaluation_of_the_last_write = evaluation;
                  op.row_after_the_last_write = b + n;
                  op.place_after_the_last_write = (at - mapping.increasing) + n;
                  op.counts_of_the_sources[0] = 0;
                  op.counts_of_the_sources[1] = n;
                  return;
            }
            //// (an index that only increases, and rows that follow one another: the place moves on by one
            ////  exactly when its row is the one written)
            for (long i = 0; i < n; i++) {
                  const int row = static_cast<int>(b + i + 1);
                  const bool written = at != end && *at == row;
                  goes_to_its_list(i, written, written ? at - mapping.increasing : b + i);
                  at += written;
            }
            op.evaluation_of_the_last_write = evaluation;
            op.row_after_the_last_write = b + n;
            op.place_after_the_last_write = at - mapping.increasing;
      } else if (given == nullptr) {
            const row_and_source* const begin = mapping.begin();
            const row_and_source* const end = mapping.end();
            const row_and_source* at = begin + (from_the_last_place ? op.place_after_the_last_write
                                                                     : first_place_not_before(op, mapping, b));
            //// (in a chunk that follows a plan, no row of the chunk written: as for an index that only
            ////  increases)
            if (rows_as_slices && (at == end || at->first >= b + n)) {
                  op.rows_of_the_source = nullptr;
                  op.first_of_the_source = b;
                  op.evaluation_of_the_last_write = evaluation;
                  op.row_after_the_last_write = b + n;
                  op.place_after_the_last_write = at - begin;
                  op.counts_of_the_sources[0] = n;
                  op.counts_of_the_sources[1] = 0;
                  return;
            }
            //// (the rows written, sorted and each once: the place moves on the same way)
            for (long i = 0; i < n; i++) {
                  const int row = static_cast<int>(b + i);
                  const bool written = at != end && at->first == row;
                  goes_to_its_list(i, written, written ? static_cast<long>(at->second) : b + i);
                  at += written;
            }
            op.evaluation_of_the_last_write = evaluation;
            op.row_after_the_last_write = b + n;
            op.place_after_the_last_write = at - begin;
      } else {
            //// (rows given, those a write above it left: while they go up, the index is walked on from the place of
            ////  the row before, which is where the last chunk ended when its last row is before these; a row that goes
            ////  back, or one far ahead, is searched)
            if (mapping.source_of_row != nullptr) {
                  for (long i = 0; i < n; i++) {
                        const long row = given[i];
                        long source = row;
                        const bool written = mapping.find_among_all(row, source);
                        goes_to_its_list(i, written, source);
                  }
                  op.evaluation_of_the_last_write = -1;
                  op.row_after_the_last_write = n > 0 ? given[n - 1] + 1 : 0;
                  op.place_after_the_last_write = 0;
            } else {
                  const bool ahead = op.evaluation_of_the_last_write == evaluation && n > 0
                      && op.row_after_the_last_write <= given[0] && op.place_after_the_last_write <= mapping.size;
                  long place = ahead ? op.place_after_the_last_write
                      : (n > 0 ? first_place_not_before(op, mapping, given[0]) : 0);
                  long row_before = ahead ? op.row_after_the_last_write - 1 : -1;
                  bool went_up = true;
                  for (long i = 0; i < n; i++) {
                        const long row = given[i];
                        long source = row;
                        bool written = false;
                        if (row > row_before) {
                              if (place < mapping.size) written = mapping.find_from(row, place, source);
                        } else {
                              written = mapping.find(row, source);
                              went_up = false;
                              place = 0;
                        }
                        row_before = row;
                        goes_to_its_list(i, written, source);
                  }
                  if (!went_up) {
                        make_the_source_of_every_row(const_cast<rows_of_a_write&>(mapping), op.R);
                  }
                  if (went_up && n > 0 && place < mapping.size && mapping.row_at(place) <= row_before) ++place;
                  op.evaluation_of_the_last_write = went_up && n > 0 ? evaluation : -1;
                  op.row_after_the_last_write = row_before + 1;
                  op.place_after_the_last_write = place;
            }
      }
      //// (in a chunk that follows a plan, each list whose rows follow one another: their first only)
      if (rows_as_slices && kept_count > 0 && kept_low == kept_high) {
            op.rows_of_the_source = nullptr;
            op.first_of_the_source = kept_low;
      }
      if (rows_as_slices && written_count > 0 && written_low == written_high) {
            op.rows_of_the_second_source = nullptr;
            op.first_of_the_second_source = written_low;
      }
      op.counts_of_the_sources[0] = kept_count;
      op.counts_of_the_sources[1] = written_count;

}
inline void forward_of_an_indexed_write(operation& op,
                                         const long b,
                                         const long n) {

      //// (each of the two: its one number, or its column at the rows it gives, gathered once)
      const double* columns[2] = {nullptr, nullptr};
      double numbers[2] = {0.0, 0.0};
      for (int j = 0; j < 2; j++) {
            if (is_one(op.operands[j])) {
                  numbers[j] = number_of(op.operands[j]);
            } else if (op.counts_of_the_sources[j] > 0) {
                  columns[j] = column_of(op, j, b, op.counts_of_the_sources[j], true);
            }
      }
      double* values = op.values.data();
      //// (every row from one of the two: its column, or its number, as it is)
      for (int j = 0; j < 2; j++) {
            if (op.counts_of_the_sources[1 - j] != 0 || op.counts_of_the_sources[j] != n || n <= 0) continue;
            if (columns[j] == nullptr) {
                  std::fill(values, values + n, numbers[j]);
            } else if (columns[j] != values) {
                  std::memcpy(values, columns[j], n * sizeof(double));
            }
            return;
      }
      const double* route = op.gathered.col(2).data();
      long taken[2] = {0, 0};
      for (long i = 0; i < n; i++) {
            const int j = static_cast<int>(route[i]);
            const long position = taken[j]++;
            values[i] = columns[j] == nullptr ? numbers[j] : columns[j][position];
      }

}
inline void reverse_of_an_indexed_write(operation& op,
                                         const long b,
                                         const long n) {

      //// (every row from one of the two: the adjoints to it as they are, without the route)
      for (int j = 0; j < 2; j++) {
            if (op.counts_of_the_sources[1 - j] != 0 || op.counts_of_the_sources[j] != n || n <= 0) continue;
            if (adjoints_go_to(op, j)) add_into_the_operand(op, j, b, n, column_t(op.adjoints.data(), n));
            return;
      }
      const double* route = op.gathered.col(2).data();
      long original = 0;
      long replacement = 0;
      for (long i = 0; i < n; i++) {
            const int j = static_cast<int>(route[i]);
            op.scratch.coeffRef(j == 0 ? original++ : replacement++, j) = op.adjoints.coeff(i);
      }
      for (int j = 0; j < 2; j++) {
            const long count = op.counts_of_the_sources[j];
            if (count == 0 || !adjoints_go_to(op, j)) continue;
            const column_t adjoints(op.scratch.col(j).data(), count);
            add_into_the_operand(op, j, b, count, adjoints);
      }

}
//// (the write that keeps every row it is given: its first operand's values at those rows, side by side, then the
////  rows it puts in, each at its place among them. Where a plan has it hold its first operand's own values,
////  nothing is copied: the values it writes over are kept aside, and its reverse puts them back)
inline void forward_of_a_write_that_keeps_every_row(operation& op,
                                                    const long b,
                                                    const long n) {

      double* __restrict__ values = op.values.data();
      const bool in_place = op.columns_in_the_plan[0] == values;
      if (!in_place && op.rows == nullptr && op.counts_of_the_sources[1] == n) {
            if (n == 0) return;
            if (is_one(op.operands[1])) {
                  std::fill(values, values + n, number_of(op.operands[1]));
            } else {
                  const double* written = column_of_into(op, 1, b, n, true, values);
                  if (written != values) std::memcpy(values, written, n * sizeof(double));
            }
            return;
      }
      if (!in_place && is_one(op.operands[0])) {
            std::fill(values, values + n, number_of(op.operands[0]));
      } else if (!in_place) {
            const double* kept = column_of_into(op, 0, b, n, true, values);
            if (kept != values) std::memcpy(values, kept, n * sizeof(double));
      }
      const long count = op.counts_of_the_sources[1];
      if (count == 0) return;
      const long* __restrict__ places = op.rows_of_the_source;
      const operation* const first = op.helds_in_the_plan[0];
      const bool first_is_const = first != nullptr && !first->keeps_every_row
          && !first->concatenates && !first->gathers && first->multi_sources == 0
          && (first->n_operands == 0 || (first->n_operands == 1 && is_one(first->operands[0])));
      if (in_place && op.adjoints.data() != nullptr && !first_is_const) {
            double* __restrict__ aside = op.gathered.col(0).data();
            for (long w = 0; w < count; w++) aside[w] = values[places[w]];
      }
      if (is_one(op.operands[1])) {
            const double number = number_of(op.operands[1]);
            for (long w = 0; w < count; w++) values[places[w]] = number;
      } else {
            const double* __restrict__ written = column_of(op, 1, b, count, true);
            for (long w = 0; w < count; w++) values[places[w]] = written[w];
      }

}
//// (the adjoints of the rows it puts in go to its second operand. Its first operand takes those of every row
////  the write is given, with none for the rows put in: where a plan has the two hold the same adjoints, those
////  rows are set to none, the operand's adjoints are marked written, and the values written over are put back
////  for the operand's own reverse)
inline void reverse_of_a_write_that_keeps_every_row(operation& op,
                                                    const long b,
                                                    const long n) {

      double* __restrict__ adjoints = op.adjoints.data();
      const long count = op.counts_of_the_sources[1];
      const long* __restrict__ places = op.rows_of_the_source;
      if (count > 0 && adjoints_go_to(op, 1)) {
            if (op.rows == nullptr && count == n) {
                  add_into_the_operand(op, 1, b, n, column_t(adjoints, n));
            } else {
                  double* __restrict__ of_the_rows_put_in = op.scratch.col(1).data();
                  for (long w = 0; w < count; w++) of_the_rows_put_in[w] = adjoints[places[w]];
                  add_into_the_operand(op, 1, b, count, column_t(of_the_rows_put_in, count));
            }
      }
      operation* const first = op.helds_in_the_plan[0];
      if (first != nullptr && first->adjoints.data() == adjoints) {
            if (first->reverse == &reverse_of_unwritten_values) {
                  first->written = false;
                  return;
            }
            const bool first_is_const = !first->keeps_every_row && !first->concatenates
                && !first->gathers && first->multi_sources == 0
                && (first->n_operands == 0 || (first->n_operands == 1 && is_one(first->operands[0])));
            if (op.columns_in_the_plan[0] == op.values.data() && !first_is_const) {
                  double* __restrict__ values = op.values.data();
                  const double* __restrict__ aside = op.gathered.col(0).data();
                  for (long w = 0; w < count; w++) {
                        adjoints[places[w]] = 0.0;
                        values[places[w]] = aside[w];
                  }
            } else {
                  for (long w = 0; w < count; w++) adjoints[places[w]] = 0.0;
            }
            first->written = true;
            return;
      }
      if (!adjoints_go_to(op, 0)) return;
      if (op.rows == nullptr && count == n) {
            const operand& o0 = op.operands[0];
            if (o0.kind == held_operation || o0.kind == held_clone) {
                  if (o0.positions != nullptr) {
                        operation& hh = held_by(o0);
                        if (!hh.once && !hh.written) {
                              std::fill(hh.adjoints.data(), hh.adjoints.data() + hh.requested_rows, 0.0);
                              hh.written = true;
                        }
                        return;
                  }
                  operation* h0 = op.helds_in_the_plan[0] != nullptr
                      ? op.helds_in_the_plan[0] : o0.held_in_the_plan;
                  if (h0 == nullptr && rows_for(op, 0) == nullptr) {
                        operation& hh = held_by(o0);
                        if (!hh.once) h0 = &hh;
                  }
                  if (h0 != nullptr && !h0->written && h0->adjoints.data() != adjoints) {
                        std::fill(h0->adjoints.data(), h0->adjoints.data() + n, 0.0);
                        h0->written = true;
                  }
            }
            return;
      }
      for (long w = 0; w < count; w++) adjoints[places[w]] = 0.0;
      add_into_the_operand(op, 0, b, n, column_t(adjoints, n));

}
//// (an operation that costs nothing at any row: a write that keeps every row it is given, or one whose
////  operands are all one number, the same value at every row, or none, values never written)
inline bool costs_nothing_at_any_row(const operation& v) {

      if (v.keeps_every_row) return v.writes_onto_one_value;
      if (v.gathers || v.concatenates || v.scans || v.folds || v.selects_one_row || v.recurrence >= 0
          || v.connected_closing != nullptr || v.reads_the_nuisance_block || v.multi_sources != 0) return false;
      for (int i = 0; i < v.n_operands; i++) {
            if (!is_one(v.operands[i])) return false;
      }
      return true;

}
//// (Stan's v[index] = y: v's rows, then each row of the index written in Stan's order; v and y held, vars or
//// numbers)
inline const stan::math::var* replay_of_an_indexed_write_at_rows(operation& op,
                                                     const long* rows,
                                                     const long n) {

      inside_the_engine inside;
      const bool aliases = op.winning_row != 0;
      const auto& mapping = *static_cast<const rows_of_a_write*>(op.operands[2].object);
      int* part = integers_kept_for_a_read(n);
      long* source = rows_kept_for_a_read(n);
      for (long i = 0; i < n; i++) {
            const long row = rows == nullptr ? i : rows[i];
            long from = row;
            const bool written = mapping.find(row, from);
            part[i] = written && !aliases ? 1 : 0;
            source[i] = from;
      }
      const operand& replacement = aliases ? op.operands[0] : op.operands[1];
      return vars_of_two_operands_at_rows(op.operands[0], replacement, part, source, n);

}
inline const stan::math::var* replay_of_an_indexed_write(operation& op) {

      return replay_of_an_indexed_write_at_rows(op, nullptr, op.R);

}
inline const stan::math::var* vars_at_rows(const operand& o,
                               const long* rows,
                               const long n);
inline const stan::math::var* replay_of_multi_write_at_rows(operation& op,
                                                const long* rows,
                                                const long n) {

      inside_the_engine inside;
      const int B = op.multi_sources;
      const auto& mm = *static_cast<const multi_write_mapping*>(op.operands[B].object);
      long counts[max_operands];
      for (int m = 0; m < B; m++) counts[m] = 0;
      for (long i = 0; i < n; i++) {
            const long r = rows == nullptr ? i : rows[i];
            ++counts[mm.branch_of_row[r]];
      }
      long* branch_rows[max_operands];
      const stan::math::var* branch_vars[max_operands];
      stan::math::var branch_one[max_operands];
      long pos[max_operands];
      for (int m = 0; m < B; m++) {
            pos[m] = 0;
            branch_rows[m] = counts[m] > 0 && !is_one(op.operands[m]) ? rows_kept_for_a_read(counts[m]) : nullptr;
            branch_vars[m] = nullptr;
      }
      for (long i = 0; i < n; i++) {
            const long r = rows == nullptr ? i : rows[i];
            const int m = mm.branch_of_row[r];
            if (branch_rows[m] != nullptr) branch_rows[m][pos[m]++] = static_cast<long>(mm.src_of_row[r]);
      }
      for (int m = 0; m < B; m++) {
            pos[m] = 0;
            if (counts[m] == 0) continue;
            if (is_one(op.operands[m])) branch_one[m] = var_of_the_replay(op.operands[m], nullptr, 0);
            else branch_vars[m] = vars_at_rows(op.operands[m], branch_rows[m], counts[m]);
      }
      stan::math::var* out = vars_kept_for_a_read(n);
      for (long i = 0; i < n; i++) {
            const long r = rows == nullptr ? i : rows[i];
            const int m = mm.branch_of_row[r];
            out[i] = branch_vars[m] == nullptr ? branch_one[m] : branch_vars[m][pos[m]++];
      }
      return out;

}
inline const stan::math::var* replay_of_multi_write(operation& op) {

      return replay_of_multi_write_at_rows(op, nullptr, op.R);

}
inline const stan::math::var* replay_of_written_elements_overlay_at_rows(operation& op,
                                                                         const long* rows,
                                                                         const long n) {

      inside_the_engine inside;
      const auto& ov = *static_cast<const written_elements_overlay*>(op.operands[1].object);
      const stan::math::vari* const const_sentinel
          = reinterpret_cast<const stan::math::vari*>(std::uintptr_t{1});
      const stan::math::var* base = (!ov.all_written && ov.has_base)
          ? vars_at_rows(op.operands[0], rows, n)
          : nullptr;
      stan::math::var* out = vars_kept_for_a_read(n);
      for (long i = 0; i < n; i++) {
            const long row = rows == nullptr ? i : rows[i];
            stan::math::vari* const vi = ov.nodes[row];
            if (vi != nullptr) {
                  out[i] = vi == const_sentinel ? stan::math::var(ov.consts[row]) : stan::math::var(vi);
            } else {
                  out[i] = base != nullptr ? base[i] : stan::math::var(std::numeric_limits<double>::quiet_NaN());
            }
      }
      return out;

}
inline const stan::math::var* replay_of_written_elements_overlay(operation& op) {

      return replay_of_written_elements_overlay_at_rows(op, nullptr, op.R);

}
//// ---- A held operation made at some of its rows only: a reader that is not an operation reads a few rows ----
inline const stan::math::var* vars_of_the_operation_at_rows(const std::uintptr_t number,
                                                const long* rows,
                                                const long n);
inline const stan::math::var* vars_at_rows(const operand& o,
                               const long* rows,
                               const long n) {

      if (o.kind == held_operation || o.kind == cut_numbers_with_adjoints) {
            return vars_of_the_operation_at_rows(static_cast<std::uintptr_t>(o.operation + 1), rows, n);
      }
      if ((o.kind == cut_vars || o.kind == small_vars) && rows == nullptr && o.stride == 1) return o.vars;
      stan::math::var* x = vars_kept_for_a_read(n);
      for (long i = 0; i < n; i++) x[i] = var_of_the_replay(o, nullptr, rows == nullptr ? i : rows[i]);
      return x;

}
using replay_at_rows_t = const stan::math::var* (*)(operation&, const long*, long);
template <::nico::chunked_var::call... names>
inline replay_at_rows_t replay_of_two_operands_at_rows_of(const operation& op) {

      replay_at_rows_t out = nullptr;
      ((out = op.replay == &replay_of_two_operands<names> ? &replay_of_two_operands_at_rows<names> : out), ...);
      return out;

}
inline replay_at_rows_t replay_at_rows_of(const operation& op) {

      if (op.replay == &replay_of_a_gather) return &replay_of_a_gather_at_rows;
      if (op.replay == &replay_of_an_affine_view) return &replay_of_an_affine_view_at_rows;
      if (op.replay == &replay_of_a_written_element) return &replay_of_a_written_element_at_rows;
      if (op.replay == &replay_of_written_elements_overlay) return &replay_of_written_elements_overlay_at_rows;
      if (op.replay == &replay_of_an_indexed_write) return &replay_of_an_indexed_write_at_rows;
      if (op.replay == &replay_of_multi_write) return &replay_of_multi_write_at_rows;
      if (op.replay == &replay_of_concatenated_columns) return &replay_of_concatenated_columns_at_rows;
      if (op.replay == &replay_of_unwritten_values) return &replay_of_unwritten_values_at_rows;
      if (op.replay == &replay_of_a_read_of_the_nuisance_block) {
            return &replay_of_a_read_of_the_nuisance_block_at_rows;
      }
      if (op.replay == &replay_of_arena_column_with_adjoints) {
            return &replay_of_arena_column_with_adjoints_at_rows;
      }
      if (op.replay == &replay_of_rows_of_a_matrix_times_a_vector) {
            return &replay_of_rows_of_a_matrix_times_a_vector_at_rows;
      }
      if (op.replay == &replay_of_rows_at_an_index_times_a_vector) {
            return &replay_of_rows_at_an_index_times_a_vector_at_rows;
      }
      if (op.replay_at_rows != nullptr && op.replay_at_rows_of == op.replay) return op.replay_at_rows;
      return replay_of_two_operands_at_rows_of<::nico::chunked_var::call::of_add, ::nico::chunked_var::call::of_subtract, ::nico::chunked_var::call::of_elt_multiply,
                                               ::nico::chunked_var::call::of_multiply, ::nico::chunked_var::call::of_elt_divide, ::nico::chunked_var::call::of_divide,
                                               ::nico::chunked_var::call::of_fmin, ::nico::chunked_var::call::of_fmax>(op);

}
//// (its whole vars when it has them, when half its rows or more are read, or when it has no replay at rows; the
////  part it last made when the same rows are read again, so that an operation read on two paths is made once)
struct part_memo_slot {

      long row_plus_1;
      stan::math::var_value<double> val;

};
struct part_memo_entry_of_operation {

      long evaluation = -1;
      int misses = 0;
      long rows_made = 0;
      long sparse_cap = 0;
      part_memo_slot* sparse_slots = nullptr;
      stan::math::var_value<double>* vals = nullptr;
      unsigned char* ready = nullptr;

};
struct part_memo_table_of_thread {

      part_memo_entry_of_operation* entries = nullptr;
      std::size_t cap = 0;
      void ensure(const std::size_t need) {
            if (need <= cap) return;
            const std::size_t grown = (cap == 0) ? need : std::max(need, cap * 2);
            part_memo_entry_of_operation* const next = static_cast<part_memo_entry_of_operation*>(
                ::nico::made_once_per_chain::take(
                    64,
                    grown * sizeof(part_memo_entry_of_operation),
                    "part_memo_table entries"));
            for (std::size_t i = 0; i < cap; i++) {
                  next[i] = entries[i];
            }
            for (std::size_t i = cap; i < grown; i++) {
                  next[i] = part_memo_entry_of_operation{};
            }
            ::nico::made_once_per_chain::release(entries);
            entries = next;
            cap = grown;
      }
      ~part_memo_table_of_thread() {
            ::nico::made_once_per_chain::release(entries);
            entries = nullptr;
            cap = 0;
      }

};
inline constexpr off_tls_ptr_proxy<part_memo_table_of_thread, &off_tls_aux_tables::part_memo>
    part_memo_of_this_thread{};
inline part_memo_table_of_thread& part_memo_table() {

      if (part_memo_of_this_thread == nullptr) {
            part_memo_of_this_thread = new part_memo_table_of_thread;
      }
      return *part_memo_of_this_thread;

}
inline void destroy_off_tls_heap_ptrs(off_tls_aux_tables& a) noexcept {

      delete a.chunk_ws;
      delete a.kept_places;
      delete a.kept_set_ups;
      delete a.marks_made;
      delete a.tail_fold;
      if (a.var_pool != nullptr) {
            for (int k = 0; k < 2; k++) {
                  std::uintptr_t* b = a.var_pool->pools[k].first_block;
                  while (b != nullptr) {
                        std::uintptr_t* const next = ::nico::auto_chunking::next_block_of_vars(b);
                        ::nico::made_once_per_chain::release(b);
                        b = next;
                  }
            }
            delete a.var_pool;
      }
      if (a.param_block != nullptr) {
            delete[] a.param_block->vectors;
            delete[] a.param_block->nodes_of_the_vectors;
            delete a.param_block;
      }
      delete a.blocks_main;
      delete a.blocks_conn;
      delete a.blocks_kept_idx;
      delete a.blocks_eval_num;
      a.blocks_eval_num = nullptr;
      //// (cut C2a part B: the engine storages' own blocks, made beside the numbers')
      delete a.blocks_engine_num;
      a.blocks_engine_num = nullptr;
      delete a.blocks_kept_setup;
      delete a.blocks_kept_vals;
      delete a.walk_written;
      delete a.gp_chol;
      delete a.part_memo;

}
inline part_memo_slot* allocate_sparse_part_memo_slots(const long cap) {

      const std::uintptr_t raw = reinterpret_cast<std::uintptr_t>(
          bytes_on_the_arena(static_cast<std::size_t>(cap) * sizeof(part_memo_slot) + 16));
      part_memo_slot* const slots = reinterpret_cast<part_memo_slot*>(
          (raw + 15U) & ~static_cast<std::uintptr_t>(15U));
      std::memset(slots, 0, static_cast<std::size_t>(cap) * sizeof(part_memo_slot));
      return slots;

}
inline part_memo_slot* find_sparse_part_memo_slot(part_memo_slot* const slots,
                                                  const long cap,
                                                  const long r) {

      const std::size_t mask = static_cast<std::size_t>(cap - 1);
      std::size_t idx = ((static_cast<std::size_t>(r) * 0x9E3779B97F4A7C15UL) >> 32) & mask;
      for (;;) {
            part_memo_slot& slot = slots[idx];
            if (slot.row_plus_1 == 0 || slot.row_plus_1 == r + 1 || slot.row_plus_1 == -(r + 1)) {
                  return &slot;
            }
            idx = (idx + 1) & mask;
      }

}
inline void ensure_sparse_part_memo_capacity(part_memo_entry_of_operation& entry,
                                             const long needed_items) {

      if (entry.sparse_slots != nullptr && 2 * needed_items <= entry.sparse_cap) return;
      long new_cap = entry.sparse_cap > 0 ? entry.sparse_cap : 32L;
      while (2 * needed_items > new_cap) new_cap *= 4L;
      part_memo_slot* const new_slots = allocate_sparse_part_memo_slots(new_cap);
      if (entry.sparse_slots != nullptr) {
            const long old_cap = entry.sparse_cap;
            part_memo_slot* const old_slots = entry.sparse_slots;
            for (long i = 0; i < old_cap; i++) {
                  const long key = old_slots[i].row_plus_1;
                  if (key > 0) {
                        part_memo_slot* const dst
                            = find_sparse_part_memo_slot(new_slots, new_cap, key - 1);
                        dst->row_plus_1 = key;
                        dst->val = old_slots[i].val;
                  }
            }
      }
      entry.sparse_slots = new_slots;
      entry.sparse_cap = new_cap;

}
inline const stan::math::var* vars_of_the_operation_at_rows(const std::uintptr_t number,
                                                const long* rows,
                                                const long n) {

      state_of_the_thread& s = state_of_this_thread();
      const std::size_t idx = static_cast<std::size_t>(number - 1);
      operation& op = s.pool[idx];
      //// (a read of the nuisance block that is not whole, asked inside the engine (a held operation replayed at a
      ////  chunk's rows: operand_of's replayed route, operands_of_a_function_run_by_chunks.hpp 444-466, and its reverse
      ////  node): read at the asked rows only, one node per row that adds its adjoint into the block's gradient, into
      ////  the chunk's vars kept for a read (replay_of_arena_column_with_adjoints_at_rows below), at every number of
      ////  chunks, one included; never made whole, never the memo of a few rows below)
      if (op.whole == nullptr && op.n_operands == 0 && op.reads_the_nuisance_block && op.nuisance_values != nullptr
          && op.nuisance_gradient != nullptr && inside_a_chunk()) {
            return replay_of_arena_column_with_adjoints_at_rows(op, rows, n);
      }
      if (op.whole == nullptr && inside_a_chunk()) {
            stan::math::ChainableStack::AutodiffStackStorage* const tape_now = stan::math::ChainableStack::instance_;
            if (tape_now != nullptr && tape_now->nested_var_stack_sizes_.size() > s.depth) {
                  const replay_at_rows_t at_rows = replay_at_rows_of(op);
                  if (at_rows != nullptr) {
                        const stan::math::var* const x = at_rows(op, rows, n);
                        if (x != nullptr) return x;
                  }
            }
      }
      if (rows == nullptr && n == op.R) return whole_vars_of_the_operation(number);
      if (op.whole == nullptr && 2 * n < op.R) {
            if (op.part != nullptr && op.n_of_the_part == n
                && (rows == nullptr ? op.rows_of_the_part == nullptr
                                    : op.rows_of_the_part != nullptr
                                      && std::equal(rows, rows + n, op.rows_of_the_part))) {
                  return op.part;
            }
            if (n > 0 && op.R > 0) {
                  part_memo_table_of_thread& pm = part_memo_table();
                  if (idx >= pm.cap) {
                        pm.ensure(std::max(idx + 1, s.pool.size()));
                  }
                  part_memo_entry_of_operation& entry = pm.entries[idx];
                  const long eval = s.evaluations;
                  if (entry.evaluation != eval) {
                        entry.evaluation = eval;
                        entry.misses = 0;
                        entry.rows_made = 0;
                        entry.sparse_cap = 0;
                        entry.sparse_slots = nullptr;
                        entry.vals = nullptr;
                        entry.ready = nullptr;
                  }
                  if (entry.misses >= 1 || op.part != nullptr) {
                        const replay_at_rows_t at_rows = replay_at_rows_of(op);
                        if (at_rows != nullptr && bigger_than_min_of_50_and_chunk_size(op.R) && entry.vals == nullptr) {
                              if (entry.sparse_slots == nullptr) {
                                    const long seed_n = (op.part != nullptr && op.n_of_the_part > 0)
                                        ? op.n_of_the_part : 0L;
                                    if (!rows_are_cut(op.R) && 2 * (seed_n + n) >= op.R) {
                                          const stan::math::var* whole = whole_vars_of_the_operation(number);
                                          if (rows == nullptr) return whole;
                                          if (n == 1) return whole + rows[0];
                                          stan::math::var* out = vars_kept_for_a_read(n);
                                          for (long i = 0; i < n; i++) out[i] = whole[rows[i]];
                                          return out;
                                    }
                                    ensure_sparse_part_memo_capacity(entry, seed_n + n);
                                    if (seed_n > 0) {
                                          for (long i = 0; i < seed_n; i++) {
                                                const long r = op.rows_of_the_part == nullptr
                                                    ? i : op.rows_of_the_part[i];
                                                if (r >= 0 && r < op.R) {
                                                      part_memo_slot* const sl
                                                          = find_sparse_part_memo_slot(
                                                              entry.sparse_slots, entry.sparse_cap, r);
                                                      if (sl->row_plus_1 == 0) {
                                                            sl->row_plus_1 = r + 1;
                                                            sl->val = op.part[i];
                                                            ++entry.rows_made;
                                                      }
                                                }
                                          }
                                    }
                              }
                              if (n == 1) {
                                    const long r0 = rows == nullptr ? 0L : rows[0];
                                    if (r0 >= 0 && r0 < op.R) {
                                          part_memo_slot* const sl0 = find_sparse_part_memo_slot(
                                              entry.sparse_slots, entry.sparse_cap, r0);
                                          if (sl0->row_plus_1 == r0 + 1) return &sl0->val;
                                    }
                              }
                              long n_missing = 0;
                              for (long i = 0; i < n; i++) {
                                    const long r = rows == nullptr ? i : rows[i];
                                    if (r >= 0 && r < op.R) {
                                          const part_memo_slot* const sl = find_sparse_part_memo_slot(
                                              entry.sparse_slots, entry.sparse_cap, r);
                                          if (sl->row_plus_1 == 0) ++n_missing;
                                    }
                              }
                              if (n_missing > 0) {
                                    if (!rows_are_cut(op.R)
                                        && (2 * (entry.rows_made + n_missing) >= op.R
                                            || (entry.misses >= 8
                                                && 8 * (entry.rows_made + n_missing) >= op.R))) {
                                          const stan::math::var* whole = whole_vars_of_the_operation(number);
                                          if (rows == nullptr) return whole;
                                          if (n == 1) return whole + rows[0];
                                          stan::math::var* out = vars_kept_for_a_read(n);
                                          for (long i = 0; i < n; i++) out[i] = whole[rows[i]];
                                          return out;
                                    }
                                    ensure_sparse_part_memo_capacity(entry, entry.rows_made + n_missing);
                                    //// (no fixed array of 50: rows_kept_for_a_read takes n_missing places, from the
                                    ////  store made once when bigger than min(50, chunk_size), else a few on the arena)
                                    long* missing_rows = rows_kept_for_a_read(n_missing);
                                    long m = 0;
                                    for (long i = 0; i < n; i++) {
                                          const long r = rows == nullptr ? i : rows[i];
                                          if (r >= 0 && r < op.R) {
                                                part_memo_slot* const sl = find_sparse_part_memo_slot(
                                                    entry.sparse_slots, entry.sparse_cap, r);
                                                if (sl->row_plus_1 == 0) {
                                                      sl->row_plus_1 = -(r + 1);
                                                      missing_rows[m++] = r;
                                                }
                                          }
                                    }
                                    if (rows_are_cut(entry.rows_made + m)) never_run_unchunked((op.name >= 0 ? ::nico::chunked_var::names_of_the_calls[op.name] : "a read of the nuisance block"), entry.rows_made + m);
                                    const stan::math::var* computed = at_rows(op, missing_rows, m);
                                    part_memo_entry_of_operation& entry_now
                                        = part_memo_table().entries[idx];
                                    if (computed == nullptr) {
                                          for (long i = 0; i < m; i++) {
                                                const long r = missing_rows[i];
                                                part_memo_slot* const sl = find_sparse_part_memo_slot(
                                                    entry_now.sparse_slots, entry_now.sparse_cap, r);
                                                if (sl->row_plus_1 == -(r + 1)) sl->row_plus_1 = 0;
                                          }
                                          const stan::math::var* whole = whole_vars_of_the_operation(number);
                                          if (rows == nullptr) return whole;
                                          if (n == 1) return whole + rows[0];
                                          stan::math::var* out = vars_kept_for_a_read(n);
                                          for (long i = 0; i < n; i++) out[i] = whole[rows[i]];
                                          return out;
                                    }
                                    for (long i = 0; i < m; i++) {
                                          const long r = missing_rows[i];
                                          part_memo_slot* const sl = find_sparse_part_memo_slot(
                                              entry_now.sparse_slots, entry_now.sparse_cap, r);
                                          sl->val = computed[i];
                                          sl->row_plus_1 = r + 1;
                                    }
                                    entry_now.rows_made += m;
                                    ++entry_now.misses;
                              }
                              part_memo_entry_of_operation& entry_ret
                                  = part_memo_table().entries[idx];
                              if (n == 1) {
                                    const long r0 = rows == nullptr ? 0L : rows[0];
                                    if (r0 >= 0 && r0 < op.R) {
                                          part_memo_slot* const sl0 = find_sparse_part_memo_slot(
                                              entry_ret.sparse_slots, entry_ret.sparse_cap, r0);
                                          if (sl0->row_plus_1 == r0 + 1) return &sl0->val;
                                    }
                              }
                              if (n > 1) {
                                    stan::math::var* out = vars_kept_for_a_read(n);
                                    for (long i = 0; i < n; i++) {
                                          const long r = rows == nullptr ? i : rows[i];
                                          if (r >= 0 && r < op.R) {
                                                part_memo_slot* const sl = find_sparse_part_memo_slot(
                                                    entry_ret.sparse_slots, entry_ret.sparse_cap, r);
                                                out[i] = sl->val;
                                          } else {
                                                out[i] = stan::math::var(0.0);
                                          }
                                    }
                                    return out;
                              }
                        }
                  }
            }
            const replay_at_rows_t at_rows = replay_at_rows_of(op);
            if (at_rows != nullptr && rows_are_cut(n)) never_run_unchunked((op.name >= 0 ? ::nico::chunked_var::names_of_the_calls[op.name] : "a read of the nuisance block"), n);
            const stan::math::var* x = at_rows == nullptr ? nullptr : at_rows(op, rows, n);
            if (x != nullptr) {
                  long* kept = nullptr;
                  if (rows != nullptr) {
                        kept = rows_kept_for_a_read(n);
                        std::copy(rows, rows + n, kept);
                  }
                  op.part = x;
                  op.rows_of_the_part = kept;
                  op.n_of_the_part = n;
                  if (n > 0 && op.R > 0) ++part_memo_table().entries[idx].misses;
                  if (reports()) {
                        std::fprintf(stderr, "MADE AT ROWS %s (operation %ld, %ld of %ld rows)\n",
                                     op.name >= 0 ? ::nico::chunked_var::names_of_the_calls[op.name]
                                                  : "a read of the nuisance block",
                                     static_cast<long>(number - 1), n, op.R);
                  }
                  return x;
            }
      }
      const stan::math::var* whole = whole_vars_of_the_operation(number);
      stan::math::var* x = vars_kept_for_a_read(n);
      for (long i = 0; i < n; i++) x[i] = whole[rows == nullptr ? i : rows[i]];
      return x;

}
//// (cut N1': the class nuisance_row_vari is in piece 02, before var_of_a_handle, which makes one node of it)
inline const stan::math::var* replay_of_arena_column_with_adjoints_at_rows(operation& op,
                                                                           const long* rows,
                                                                           const long n) {

      // stan::math::var* x = vars_kept_for_a_read(n);
      //// (the n nodes, at min(49, chunk_size) rows or more, sit in the storage made once, as x does
      ////  (numbers_in_storage_made_once, the blocks made once, never Stan's arena and never freed by a nested recovery),
      ////  placed there with ::new, so a read of the nuisance block at a chunk's rows (or at every row, at 1 chunk) never
      ////  asks Stan's arena for a new block during sampling; fewer rows, on the arena as Stan makes them)
      constexpr long numbers_of_a_node
          = static_cast<long>((sizeof(nuisance_row_vari) + sizeof(double) - 1) / sizeof(double));
      // double* const places_of_the_nodes
      //     = bigger_than_min_of_50_and_chunk_size(n) ? numbers_in_storage_made_once(n * numbers_of_a_node) : nullptr;
      //// (inside a chunk's nested scope (operands_of_a_function_run_by_chunks.hpp 465-478, the forward, and 383-395,
      ////  the reverse), x and the n nodes are dead once that scope is recovered, so they take the thread's one place
      ////  (off_tls_aux_tables::place_of_the_nuisance_reads), given again to the next chunk's read: one chunk-sized
      ////  place for every chunk, not O(N) numbers carved a gradient. The place is given again only when the scope that
      ////  last read into it has ended: a deeper depth (closed, as scopes close last-in first-out), the same depth with
      ////  another start, or the same start with Stan's stack below its size after that read; a read of the same scope
      ////  goes after the earlier reads; a deeper read while an outer scope may hold the place, a read outside a nested
      ////  scope, or before the workspace is made, keeps the storage of each read as before)
      stan::math::ChainableStack::AutodiffStackStorage* const tape_of_the_read = stan::math::ChainableStack::instance_;
      state_of_the_thread& th_of_the_read = state_of_this_thread();
      auto& place = off_tls_aux().place_of_the_nuisance_reads;
      bool in_the_place = false;
      stan::math::var* x = nullptr;
      double* places_of_the_nodes = nullptr;
      if (bigger_than_min_of_50_and_chunk_size(n)) {
            const std::size_t depth_now = tape_of_the_read->nested_var_stack_sizes_.size();
            if (th_of_the_read.open && th_of_the_read.tape == tape_of_the_read && depth_now > th_of_the_read.depth) {
                  const std::size_t start_now = tape_of_the_read->nested_var_stack_sizes_.back();
                  const bool same_evaluation
                      = place.evaluation == th_of_the_read.evaluations && place.numbers != nullptr;
                  const bool same_scope = same_evaluation && place.depth == depth_now
                                          && place.start_of_the_scope == start_now
                                          && tape_of_the_read->var_stack_.size() >= place.stack_after;
                  if (!same_evaluation) {
                        place.numbers = nullptr;
                        place.room = 0;
                        place.used = 0;
                        in_the_place = true;
                  } else if (same_scope) {
                        in_the_place = true;
                  } else if (depth_now <= place.depth) {
                        place.used = 0;
                        in_the_place = true;
                  }
                  if (in_the_place) {
                        const long numbers_of_the_read = n * (1 + numbers_of_a_node);
                        if (place.used + numbers_of_the_read > place.room) {
                              //// (a new place, at least twice the last: the earlier reads of this scope stay where
                              ////  they are, in the storage of the evaluation)
                              place.room = std::max(numbers_of_the_read, 2 * place.room);
                              place.numbers = numbers_in_storage_made_once(place.room);
                              place.used = 0;
                        }
                        x = reinterpret_cast<stan::math::var*>(place.numbers + place.used);
                        places_of_the_nodes = place.numbers + place.used + n;
                        place.used += numbers_of_the_read;
                        place.evaluation = th_of_the_read.evaluations;
                        place.depth = depth_now;
                        place.start_of_the_scope = start_now;
                  }
            }
            if (!in_the_place) {
                  x = vars_kept_for_a_read(n);
                  places_of_the_nodes = numbers_in_storage_made_once(n * numbers_of_a_node);
            }
      } else {
            x = vars_kept_for_a_read(n);
      }
      if (rows == nullptr) {
            if (n > 0) {
                  const long span = (n - 1) * op.nuisance_stride + 1;
                  ::nico::auto_chunking::zero_the_nuisance_gradient_first_written(
                      op.nuisance_gradient,
                      span);
            }
            for (long i = 0; i < n; i++) {
                  const long idx = i * op.nuisance_stride;
                  // new (&x[i]) stan::math::var(
                  //     new nuisance_row_vari(op.nuisance_values[idx], op.nuisance_gradient + idx));
                  nuisance_row_vari* const node
                      = places_of_the_nodes != nullptr
                            ? ::new (static_cast<void*>(places_of_the_nodes + i * numbers_of_a_node))
                                  nuisance_row_vari(op.nuisance_values[idx], op.nuisance_gradient + idx)
                            : new nuisance_row_vari(op.nuisance_values[idx], op.nuisance_gradient + idx);
                  new (&x[i]) stan::math::var(node);
            }
      } else {
            for (long i = 0; i < n; i++) {
                  const long idx = rows[i] * op.nuisance_stride;
                  ::nico::auto_chunking::zero_the_nuisance_gradient_first_written(
                      op.nuisance_gradient + idx,
                      1);
                  // new (&x[i]) stan::math::var(
                  //     new nuisance_row_vari(op.nuisance_values[idx], op.nuisance_gradient + idx));
                  nuisance_row_vari* const node
                      = places_of_the_nodes != nullptr
                            ? ::new (static_cast<void*>(places_of_the_nodes + i * numbers_of_a_node))
                                  nuisance_row_vari(op.nuisance_values[idx], op.nuisance_gradient + idx)
                            : new nuisance_row_vari(op.nuisance_values[idx], op.nuisance_gradient + idx);
                  new (&x[i]) stan::math::var(node);
            }
      }
      //// (Stan's stack after this read's nodes: within this scope it only grows, so a later read that finds it
      ////  smaller, or another start, knows this scope was recovered)
      if (in_the_place) place.stack_after = tape_of_the_read->var_stack_.size();
      return x;

}
inline const stan::math::var* replay_of_arena_column_with_adjoints(operation& op) {

      return replay_of_arena_column_with_adjoints_at_rows(op, nullptr, op.R);

}
using fast_row_read_budget = off_tls_fast_row_budget;
inline bool eval_fast_single_row_rec(const operand& o,
                                     const long row,
                                     const int depth,
                                     stan::math::var& out) {

      if (depth > 4 || row < 0) return false;
      switch (o.kind) {
      case one_number:
      case one_integer:
            out = stan::math::var(o.number);
            return true;
      case one_var:
            out = stan::math::var(o.node);
            return true;
      case cut_numbers:
      case small_numbers:
            if (row >= o.rows || o.numbers == nullptr) return false;
            out = stan::math::var(o.numbers[row * o.stride]);
            return true;
      case cut_integers:
      case small_integers:
            if (row >= o.rows || o.integers == nullptr) return false;
            out = stan::math::var(static_cast<double>(o.integers[row * o.stride]));
            return true;
      case cut_vars:
      case small_vars:
            if (row >= o.rows || o.vars == nullptr) return false;
            out = o.vars[row * o.stride];
            return true;
      case cut_numbers_with_adjoints:
            if (row >= o.rows || o.numbers == nullptr || o.adjoints == nullptr) return false;
            out = stan::math::var(
                (::nico::auto_chunking::zero_the_nuisance_gradient_first_written(o.adjoints + row * o.stride, 1),
                 new nuisance_row_vari(o.numbers[row * o.stride], o.adjoints + row * o.stride)));
            return true;
      case cut_soa_vars:
      case small_soa_vars:
            if (row >= o.rows || o.numbers == nullptr || o.adjoints == nullptr) return false;
            out = stan::math::var_value<double>(
                new soa_element_vari(
                    o.numbers[row * o.stride],
                    o.adjoints + row * o.stride));
            return true;
      case held_operation:
            break;
      default:
            return false;
      }
      if (o.stride != 1 || o.positions != nullptr || o.operation < 0) return false;
      const operation& h = state_of_this_thread().pool[o.operation];
      if (row >= h.R || h.scans || h.folds || h.selects_one_row || h.recurrence >= 0
          || h.connected_closing != nullptr || h.original >= 0) {
            return false;
      }
      if (h.whole != nullptr) {
            out = h.whole[row];
            return true;
      }
      if (h.forward == &forward_of_a_parameter_column && h.operands[0].vars != nullptr) {
            out = h.operands[0].vars[row * h.operands[0].stride];
            return true;
      }
      if ((h.name == static_cast<int>(::nico::chunked_var::call::of_rep_vector)
           || h.name == static_cast<int>(::nico::chunked_var::call::of_rep_row_vector)
           || h.name == static_cast<int>(::nico::chunked_var::call::of_rep_array))
          && h.n_operands == 1
          && is_one(h.operands[0])) {
            return try_zero_op_single_row_var(
                h.operands[0],
                0L,
                depth + 1,
                out);
      }
      if (h.reads_the_nuisance_block) {
            if (h.nuisance_values == nullptr || h.nuisance_gradient == nullptr) return false;
            const long idx = row * h.nuisance_stride;
            out = stan::math::var(
                (::nico::auto_chunking::zero_the_nuisance_gradient_first_written(h.nuisance_gradient + idx, 1),
                 new nuisance_row_vari(h.nuisance_values[idx], h.nuisance_gradient + idx)));
            return true;
      }
      if (h.replay == &replay_of_a_gather) {
            const int* const idx_arr = h.operands[1].integers;
            if (idx_arr == nullptr) return false;
            const long src_r = static_cast<long>(idx_arr[row]) - 1L;
            if (src_r < 0 || src_r >= h.operands[0].rows) return false;
            return eval_fast_single_row_rec(h.operands[0], src_r, depth + 1, out);
      }
      if (h.replay == &replay_of_an_affine_view) {
            const long first = static_cast<long>(h.operands[1].number);
            const long stride = h.operands[1].stride;
            return eval_fast_single_row_rec(h.operands[0], first + row * stride, depth + 1, out);
      }
      if (h.replay == &replay_of_a_written_element) {
            if (row == h.winning_row) {
                  return eval_fast_single_row_rec(h.operands[1], 0L, depth + 1, out);
            }
            return eval_fast_single_row_rec(h.operands[0], row, depth + 1, out);
      }
      const ::nico::chunked_var::call cname = static_cast<::nico::chunked_var::call>(h.name);
      if (h.replay == &replay_of_rows_of_a_matrix_times_a_vector
          || ((cname == ::nico::chunked_var::call::of_multiply || cname == ::nico::chunked_var::call::of_nico_multiply) && h.n_operands == 2
              && h.operands[0].cols > 1 && h.operands[1].cols == 1 && h.operands[0].rows == h.R
              && h.operands[1].rows == h.operands[0].cols)) {
            const operand& m = h.operands[0];
            const operand& v = h.operands[1];
            const long K = v.rows;
            if (K <= 0 || bigger_than_min_of_50_and_chunk_size(K) || m.numbers == nullptr) return false;
            if (v.kind == small_vars || v.kind == cut_vars) {
                  if (v.vars == nullptr || v.stride != 1) return false;
                  double* const rbuf = numbers_kept_for_a_read(K);
                  for (long k = 0; k < K; k++) rbuf[k] = m.numbers[row + k * m.leading];
                  out = stan::math::dot_product(
                      ::Eigen::Map<const ::Eigen::Matrix<double, -1, 1>>(rbuf, K),
                      ::Eigen::Map<const ::Eigen::Matrix<stan::math::var, -1, 1>>(v.vars, K));
                  return true;
            }
            if (v.kind == small_numbers || v.kind == cut_numbers) {
                  if (v.numbers == nullptr) return false;
                  double s = 0.0;
                  for (long k = 0; k < K; k++) {
                        s += m.numbers[row + k * m.leading] * v.numbers[k * v.stride];
                  }
                  out = stan::math::var(s);
                  return true;
            }
            return false;
      }
      if (cname == ::nico::chunked_var::call::of_fma && h.n_operands == 3 && h.chain == nullptr) {
            stan::math::var va, vb, vc;
            if (!eval_fast_single_row_rec(
                    h.operands[0], is_one(h.operands[0]) ? 0L : row, depth + 1, va)) {
                  return false;
            }
            if (!eval_fast_single_row_rec(
                    h.operands[1], is_one(h.operands[1]) ? 0L : row, depth + 1, vb)) {
                  return false;
            }
            if (!eval_fast_single_row_rec(
                    h.operands[2], is_one(h.operands[2]) ? 0L : row, depth + 1, vc)) {
                  return false;
            }
            out = stan::math::fma(va, vb, vc);
            return true;
      }
      if (h.n_operands == 2 && (h.replay == &replay_of_two_operands<::nico::chunked_var::call::of_add>
                                || h.replay == &replay_of_two_operands<::nico::chunked_var::call::of_subtract>
                                || h.replay == &replay_of_two_operands<::nico::chunked_var::call::of_elt_multiply>
                                || h.replay == &replay_of_two_operands<::nico::chunked_var::call::of_multiply>
                                || h.replay == &replay_of_two_operands<::nico::chunked_var::call::of_elt_divide>
                                || h.replay == &replay_of_two_operands<::nico::chunked_var::call::of_divide>
                                || h.replay == &replay_of_two_operands<::nico::chunked_var::call::of_fmin>
                                || h.replay == &replay_of_two_operands<::nico::chunked_var::call::of_fmax>)) {
            stan::math::var va, vb;
            if (!eval_fast_single_row_rec(
                    h.operands[0], is_one(h.operands[0]) ? 0L : row, depth + 1, va)) {
                  return false;
            }
            if (!eval_fast_single_row_rec(
                    h.operands[1], is_one(h.operands[1]) ? 0L : row, depth + 1, vb)) {
                  return false;
            }
            if (cname == ::nico::chunked_var::call::of_add) out = va + vb;
            else if (cname == ::nico::chunked_var::call::of_subtract) out = va - vb;
            else if (cname == ::nico::chunked_var::call::of_elt_multiply || cname == ::nico::chunked_var::call::of_multiply
                     || cname == ::nico::chunked_var::call::of_nico_multiply)
                  out = va * vb;
            else if (cname == ::nico::chunked_var::call::of_elt_divide || cname == ::nico::chunked_var::call::of_divide) {
                  //// (cut QD1 (iii): one row of a division by Stan's own divide or elt_divide on one element, so its node
                  ////  is stock's; a dividend of numbers by a divisor of vars goes in as a number)
                  const bool divide = cname == ::nico::chunked_var::call::of_divide;
                  const bool one_a = is_one(h.operands[0]);
                  const bool one_b = is_one(h.operands[1]);
                  const Eigen::Map<const Eigen::Matrix<stan::math::var, -1, 1>> ma(&va, 1);
                  const Eigen::Map<const Eigen::Matrix<stan::math::var, -1, 1>> mb(&vb, 1);
                  Eigen::Map<Eigen::Matrix<stan::math::var, -1, 1>> mo(&out, 1);
                  if (one_a && one_b) {
                        out = va / vb;
                  } else if (one_b) {
                        if (divide) {
                              mo = stan::math::divide(ma, vb);
                        } else {
                              mo = stan::math::elt_divide(ma, vb);
                        }
                  } else if (one_a) {
                        if (divide) {
                              mo = stan::math::divide(va, mb);
                        } else {
                              mo = stan::math::elt_divide(va, mb);
                        }
                  } else if (divide) {
                        mo = stan::math::divide(ma, mb);
                  } else if (!has_adjoints(h.operands[0]) && has_adjoints(h.operands[1])) {
                        const double xa = va.val();
                        const Eigen::Map<const Eigen::Matrix<double, -1, 1>> mx(&xa, 1);
                        mo = stan::math::elt_divide(mx, mb);
                  } else {
                        mo = stan::math::elt_divide(ma, mb);
                  }
            }
            else if (cname == ::nico::chunked_var::call::of_fmin) out = stan::math::fmin(va, vb);
            else out = stan::math::fmax(va, vb);
            return true;
      }
      if (h.n_operands == 1 && !is_one(h.operands[0])
          && (cname == ::nico::chunked_var::call::of_minus || cname == ::nico::chunked_var::call::of_exp || cname == ::nico::chunked_var::call::of_log
              || cname == ::nico::chunked_var::call::of_square || cname == ::nico::chunked_var::call::of_sqrt)) {
            stan::math::var va;
            if (!eval_fast_single_row_rec(h.operands[0], row, depth + 1, va)) return false;
            if (cname == ::nico::chunked_var::call::of_minus) out = -va;
            else if (cname == ::nico::chunked_var::call::of_exp) out = stan::math::exp(va);
            else if (cname == ::nico::chunked_var::call::of_log) out = stan::math::log(va);
            else if (cname == ::nico::chunked_var::call::of_square) out = stan::math::square(va);
            else out = stan::math::sqrt(va);
            return true;
      }
      return false;

}
inline bool try_zero_op_single_row_var(const operand& o,
                                       const long row,
                                       const int depth,
                                       stan::math::var& out) {

      if (depth > 4 || row < 0) return false;
      switch (o.kind) {
      case one_number:
      case one_integer:
            out = stan::math::var(o.number);
            return true;
      case one_var:
            out = stan::math::var(o.node);
            return true;
      case cut_numbers:
      case small_numbers:
            if (row >= o.rows || o.numbers == nullptr) return false;
            out = stan::math::var(o.numbers[row * o.stride]);
            return true;
      case cut_integers:
      case small_integers:
            if (row >= o.rows || o.integers == nullptr) return false;
            out = stan::math::var(static_cast<double>(o.integers[row * o.stride]));
            return true;
      case cut_vars:
      case small_vars:
            if (row >= o.rows || o.vars == nullptr) return false;
            out = o.vars[row * o.stride];
            return true;
      case cut_numbers_with_adjoints:
            if (row >= o.rows || o.numbers == nullptr || o.adjoints == nullptr) return false;
            out = stan::math::var(
                (::nico::auto_chunking::zero_the_nuisance_gradient_first_written(o.adjoints + row * o.stride, 1),
                 new nuisance_row_vari(o.numbers[row * o.stride], o.adjoints + row * o.stride)));
            return true;
      case cut_soa_vars:
      case small_soa_vars:
            if (row >= o.rows || o.numbers == nullptr || o.adjoints == nullptr) return false;
            out = stan::math::var_value<double>(
                new soa_element_vari(
                    o.numbers[row * o.stride],
                    o.adjoints + row * o.stride));
            return true;
      case held_operation:
            break;
      default:
            return false;
      }
      if (o.stride != 1 || o.positions != nullptr || o.operation < 0) return false;
      const state_of_the_thread& s = state_of_this_thread();
      if (o.operation >= s.taken) return false;
      const operation& h = s.pool[o.operation];
      if (row >= h.R || h.scans || h.folds || h.selects_one_row || h.recurrence >= 0
          || h.connected_closing != nullptr || h.original >= 0) {
            return false;
      }
      if (h.whole != nullptr) {
            out = h.whole[row];
            return true;
      }
      if (h.forward == &forward_of_a_parameter_column && h.operands[0].vars != nullptr) {
            out = h.operands[0].vars[row * h.operands[0].stride];
            return true;
      }
      if ((h.name == static_cast<int>(::nico::chunked_var::call::of_rep_vector)
           || h.name == static_cast<int>(::nico::chunked_var::call::of_rep_row_vector)
           || h.name == static_cast<int>(::nico::chunked_var::call::of_rep_array))
          && h.n_operands == 1
          && is_one(h.operands[0])) {
            return try_zero_op_single_row_var(
                h.operands[0],
                0L,
                depth + 1,
                out);
      }
      if (h.reads_the_nuisance_block) {
            if (h.nuisance_values == nullptr || h.nuisance_gradient == nullptr) return false;
            const long idx = row * h.nuisance_stride;
            out = stan::math::var(
                (::nico::auto_chunking::zero_the_nuisance_gradient_first_written(h.nuisance_gradient + idx, 1),
                 new nuisance_row_vari(h.nuisance_values[idx], h.nuisance_gradient + idx)));
            return true;
      }
      if (h.name == static_cast<int>(::nico::chunked_var::call::of_an_element_written)) {
            if (h.forward == &forward_of_written_elements_overlay
                && h.operands[1].kind == small_integers && h.operands[1].object != nullptr) {
                  const auto& ov = *static_cast<const written_elements_overlay*>(h.operands[1].object);
                  stan::math::vari* const vi = ov.nodes[row];
                  if (vi != nullptr) {
                        const auto* const const_sentinel
                            = reinterpret_cast<stan::math::vari*>(std::uintptr_t{1});
                        out = (vi == const_sentinel) ? stan::math::var(ov.consts[row]) : stan::math::var(vi);
                        return true;
                  }
                  if (!ov.all_written && ov.has_base) {
                        return try_zero_op_single_row_var(h.operands[0], row, depth + 1, out);
                  }
                  return false;
            }
            if (h.replay == &replay_of_a_written_element) {
                  if (row == h.winning_row) {
                        return try_zero_op_single_row_var(h.operands[1], 0L, depth + 1, out);
                  }
                  return try_zero_op_single_row_var(h.operands[0], row, depth + 1, out);
            }
      }
      if (h.replay == &replay_of_a_gather) {
            const int* const idx_arr = h.operands[1].integers;
            if (idx_arr == nullptr) return false;
            const long src_r = static_cast<long>(idx_arr[row]) - 1L;
            if (src_r < 0 || src_r >= h.operands[0].rows) return false;
            return try_zero_op_single_row_var(h.operands[0], src_r, depth + 1, out);
      }
      if (h.replay == &replay_of_an_affine_view) {
            const long first = static_cast<long>(h.operands[1].number);
            const long stride = h.operands[1].stride;
            return try_zero_op_single_row_var(h.operands[0], first + row * stride, depth + 1, out);
      }
      return false;

}
inline bool try_fast_single_row_var(const operand& o,
                                    const long row,
                                    stan::math::var& out) {

      state_of_the_thread& s = state_of_this_thread();
      if (s.reverse_ran || !chunking_is_on() || !evaluation_runs()) return false;
      if (try_zero_op_single_row_var(o, row, 0, out)) return true;
      if (o.kind != held_operation || o.operation < 0) return false;
      //// (cut TH1d: with a loop chunk open, a row is made now, in this row: a node kept below from an earlier cycle
      ////  of the chunk is no node a later cycle may take (XR1))
      if (::nico::made_once_per_chain::this_thread_has_a_chain() && (c09_chunk_active_of_this_chain() & 1) != 0) {
            inside_the_engine inside;
            return eval_fast_single_row_rec(o, row, 0, out);
      }
      auto& fb = off_tls_aux().fast_row_budget;
      if (fb.evaluation != s.evaluations) {
            fb.evaluation = s.evaluations;
            fb.used = 0;
      }
      for (int idx = 0; idx < fb.used; idx++) {
            if (fb.ops[idx] == o.operation && fb.rows[idx] == row) {
                  out = stan::math::var(fb.vps[idx]);
                  return true;
            }
      }
      if (fb.used >= 4) return false;
      inside_the_engine inside;
      if (!eval_fast_single_row_rec(o, row, 0, out)) return false;
      fb.ops[fb.used] = o.operation;
      fb.rows[fb.used] = row;
      fb.vps[fb.used] = out.vi_;
      ++fb.used;
      return true;

}
//// an operand of an indexed write: a held or waiting vector; else its vars as they are at the write, copied onto
//// the tape's arena (the vector may be written again); else its numbers, kept by the write (numbers_to_keep)
template <typename Y>
inline bool bind_a_vector_of_a_write(operand& out,
                                     bool& numbers_to_keep,
                                     const Y& y) {

      using U = std::decay_t<Y>;
      numbers_to_keep = false;
      if constexpr (std::is_same<U, var_vector>::value || std::is_same<U, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            if (vector_has_a_connection(y)) {
                  if (!bind_a_connected_vector(out, y)) return false;
                  out.object = nullptr;
                  return out.kind == held_operation
                         || out.kind == cut_vars || out.kind == small_vars
                         || (out.kind == cut_numbers_with_adjoints && out.operation >= 0);
            }
            const long n = y.size();
            stan::math::var* kept = vars_kept_for_a_read(n);
            const auto copy = [&](const long b, const long m) {

                  for (long j = b; j < b + m; j++) kept[j] = y.coeff(j);

            };
            for_each_chunk(n, copy);
            out = operand();
            out.rows = n;
            out.leading = n;
            out.vars = kept;
            out.kind = rows_are_cut(n) ? cut_vars : small_vars;
            return true;
      } else if constexpr (stan::is_eigen_vector<U>::value) {
            if constexpr (std::is_same<typename U::Scalar, double>::value) {
                  out = operand();
                  out.rows = y.size();
                  out.leading = out.rows;
                  out.kind = rows_are_cut(out.rows) ? cut_numbers : small_numbers;
                  if constexpr (eigen_assignment_is_a_constant<U>::value) {
                        out.kind = one_number;
                        out.number = y.functor()();
                        out.rows = 1;
                        out.leading = 1;
                  } else {
                        numbers_to_keep = true;
                  }
                  return true;
            } else if constexpr (std::is_same<typename U::Scalar, stan::math::var>::value) {
                  const long n = static_cast<long>(y.size());
                  stan::math::var* kept = vars_kept_for_a_read(n);
                  for (long j = 0; j < n; j++) kept[j] = y.coeff(j);
                  out = operand();
                  out.rows = n;
                  out.leading = n;
                  out.vars = kept;
                  out.kind = rows_are_cut(n) ? cut_vars : small_vars;
                  return true;
            } else {
                  return false;
            }
      } else {
            return false;
      }

}
template <typename V, typename Y, typename I>
inline bool write_a_vector_index(V& x,
                                  const Y& y,
                                  const I& index,
                                  const char* name) {

      using T = std::decay_t<V>;
      using U = std::decay_t<Y>;
      if constexpr (!std::is_same<T, var_vector>::value && !std::is_same<T, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            return false;
      } else {
            if (state_of_this_thread().inside != 0 || !evaluation_runs() || !chunking_is_on()) return false;
            bool y_is_connected = false;
            if constexpr (std::is_same<U, var_vector>::value
                          || std::is_same<U, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
                  y_is_connected = vector_has_a_connection(y);
            }
            bool x_holds_op = false;
            if constexpr (is_a_column_of_var<T>::value) {
                  x_holds_op = storage_of(x).nico_holds_an_operation();
            } else {
                  using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
                  x_holds_op = reinterpret_cast<const row_storage&>(x).nico_holds_an_operation();
            }
            if (!x_holds_op && !y_is_connected) {
                  //// (a vector of few rows next to the N rows, as a model's cutpoints: Stan's own write on it whole)
                  if (!rows_are_cut(static_cast<long>(x.size()))) {
                        return false;
                  }
                  if (!vector_has_a_connection(x)) {
                        if (reports()) std::fprintf(stderr, "WRITE NOT TAKEN vector: nothing connected\n");
                        return false;
                  }
            }
            const long size = static_cast<long>(index.size());
            if (size == 0) return true;
            const long rows_idx = static_cast<long>(x.size());
            if (more_than_one_chunk() && rows_are_cut(rows_idx)
                && static_cast<const void*>(&x) != static_cast<const void*>(&y)
                && (x_holds_op || vector_has_a_connection(x))) {
                  if constexpr (stan::is_eigen_vector<U>::value
                                && (std::is_same<stan::value_type_t<U>, stan::math::var>::value
                                    || std::is_same<stan::value_type_t<U>, double>::value)) {
                        if (!y_is_connected
                            && (!rows_are_cut(size) || std::is_same<stan::value_type_t<U>, stan::math::var>::value)) {
                              for (long j = 0; j < size; j++) {
                                    stan::math::check_range("vector[multi] assign", name, rows_idx,
                                                            static_cast<long>(index[j]));
                              }
                              long op_k = -1;
                              written_elements_overlay* ov = acquire_written_overlay(x, op_k);
                              if (ov != nullptr) {
                                    for (long j = 0; j < size; j++) {
                                          const long r = static_cast<long>(index[j]) - 1;
                                          written_overlay_set_scalar(*ov, r, y.coeff(j));
                                    }
                                    if (ov->all_written) state_of_this_thread().pool[op_k].operands[0] = operand();
                                    return true;
                              }
                        } else if (y_is_connected && !rows_are_cut(size)) {
                              if constexpr (std::is_same<U, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                                            || std::is_same<U, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
                                    for (long j = 0; j < size; j++) {
                                          stan::math::check_range(
                                              "vector[multi] assign",
                                              name,
                                              rows_idx,
                                              static_cast<long>(index[j]));
                                    }
                                    std::uintptr_t x_op_handle = 0;
                                    if constexpr (is_a_column_of_var<T>::value) {
                                          if (storage_of(x).nico_holds_an_operation()) {
                                                x_op_handle = storage_of(x).nico_operation();
                                          }
                                    } else {
                                          const auto& x_row_st = reinterpret_cast<
                                              const Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>&>(x);
                                          if (x_row_st.nico_holds_an_operation()) {
                                                x_op_handle = x_row_st.nico_operation();
                                          }
                                    }
                                    std::uintptr_t y_op_handle = 0;
                                    if constexpr (std::is_same<U, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
                                          if (storage_of(y).nico_holds_an_operation()) {
                                                y_op_handle = storage_of(y).nico_operation();
                                          }
                                    } else {
                                          const auto& y_row_st = reinterpret_cast<
                                              const Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>&>(y);
                                          if (y_row_st.nico_holds_an_operation()) {
                                                y_op_handle = y_row_st.nico_operation();
                                          }
                                    }
                                    if (x_op_handle != 0 && x_op_handle == y_op_handle) {
                                          operation_is_shared(x_op_handle);
                                    }
                                    long op_k = -1;
                                    written_elements_overlay* const ov = acquire_written_overlay(
                                        x,
                                        op_k);
                                    if (ov != nullptr) {
                                          for (long j = 0; j < size; j++) {
                                                const long r = static_cast<long>(index[j]) - 1;
                                                const stan::math::var_value<double> elem
                                                    = [&]() -> stan::math::var_value<double> {
                                                          if constexpr (std::is_same<U, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
                                                                return element_of_a_held_vector(
                                                                    y,
                                                                    j);
                                                          } else {
                                                                return element_of_a_connected_row(
                                                                    y,
                                                                    j);
                                                          }
                                                    }();
                                                written_overlay_set_scalar(
                                                    *ov,
                                                    r,
                                                    elem);
                                          }
                                          if (ov->all_written) {
                                                state_of_this_thread().pool[op_k].operands[0] = operand();
                                          }
                                          return true;
                                    }
                              }
                        }
                  }
            }
            long prev_held_op = -1;
            bool x_was_unshared = false;
            if constexpr (is_a_column_of_var<T>::value) {
                  if (storage_of(x).nico_holds_an_operation()) {
                        prev_held_op = static_cast<long>(storage_of(x).nico_operation()) - 1;
                        if (prev_held_op >= 0) x_was_unshared = !state_of_this_thread().pool[prev_held_op].shared;
                  }
            } else {
                  using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
                  const auto& st = reinterpret_cast<const row_storage&>(x);
                  if (st.nico_holds_an_operation()) {
                        prev_held_op = static_cast<long>(st.nico_operation()) - 1;
                        if (prev_held_op >= 0) x_was_unshared = !state_of_this_thread().pool[prev_held_op].shared;
                  }
            }
            operand original;
            operand replacement;
            bool numbers_of_x = false;
            bool numbers_of_y = false;
            if (!bind_a_vector_of_a_write(original, numbers_of_x, static_cast<const T&>(x)) || numbers_of_x) {
                  if (reports()) {
                        std::fprintf(stderr, "WRITE NOT TAKEN vector: original not bound (numbers %d, x connected %d)\n",
                                     static_cast<int>(numbers_of_x), static_cast<int>(vector_has_a_connection(x)));
                  }
                  return false;
            }
            if (!bind_a_vector_of_a_write(replacement, numbers_of_y, y)) {
                  if (reports()) std::fprintf(stderr, "WRITE NOT TAKEN vector: replacement not bound\n");
                  return false;
            }
            const auto keep_replacement_numbers = [&](operand& rep_op) {
                  if constexpr (stan::is_eigen_vector<U>::value
                                && std::is_same<stan::value_type_t<U>, double>::value) {
                        if (numbers_of_y) {
                              const long n = static_cast<long>(y.size());
                              double* kept = numbers_kept_for_a_read(n);
                              const auto copy = [&](const long b, const long m) {
                                    for (long j = 0; j < m; j++) kept[b + j] = y.coeff(b + j);
                              };
                              for_each_chunk(n, copy);
                              rep_op.numbers = kept;
                        }
                  }
            };
            const auto make_multi_mapping = [&](const long rows) -> multi_write_mapping& {
                  multi_write_mapping& mm = *new (bytes_on_the_arena(sizeof(multi_write_mapping))) multi_write_mapping();
                  mm.rows = rows;
                  mm.branch_of_row = reinterpret_cast<std::int16_t*>(bytes_kept_for_a_read<std::uint8_t>(rows * static_cast<long>(sizeof(std::int16_t))));
                  mm.src_of_row = integers_kept_for_a_read(rows);
                  for (long r = 0; r < rows; r++) {
                        mm.branch_of_row[r] = 0;
                        mm.src_of_row[r] = static_cast<int>(r);
                  }
                  return mm;
            };
            const auto install = [&](const long count) {

                  const long rows = x.size();
                  const bool aliases = (static_cast<const void*>(&x) == static_cast<const void*>(&y))
                      || (prev_held_op >= 0 && replacement.kind == held_operation
                          && replacement.operation == prev_held_op);
                  //// Coalesce chained unshared non-aliasing writes onto one flat multi-branch operation
                  //// at a fresh pool index k_new > all operand indices (preserving strict topological order)
                  if (!aliases && x_was_unshared && prev_held_op >= 0) {
                        const operation& prev_check = state_of_this_thread().pool[prev_held_op];
                        if (prev_check.source_rows_of == &rows_of_multi_write && prev_check.R == rows
                            && prev_check.multi_sources < max_operands - 1) {
                              const long k_new = next_operation();
                              const operation& prev = state_of_this_thread().pool[prev_held_op];
                              operation& op_new = state_of_this_thread().pool[k_new];
                              const int b_idx = prev.multi_sources;
                              operand rep = replacement;
                              keep_replacement_numbers(rep);
                              const auto& prev_mm = *static_cast<const multi_write_mapping*>(
                                  prev.operands[b_idx].object);
                              multi_write_mapping& mm
                                  = *new (bytes_on_the_arena(sizeof(multi_write_mapping))) multi_write_mapping();
                              mm.rows = rows;
                              mm.branch_of_row = reinterpret_cast<std::int16_t*>(bytes_kept_for_a_read<std::uint8_t>(rows * static_cast<long>(sizeof(std::int16_t))));
                              mm.src_of_row = integers_kept_for_a_read(rows);
                              std::memcpy(mm.branch_of_row, prev_mm.branch_of_row,
                                          static_cast<std::size_t>(rows) * sizeof(std::int16_t));
                              std::memcpy(mm.src_of_row, prev_mm.src_of_row,
                                          static_cast<std::size_t>(rows) * sizeof(int));
                              for (long j = 0; j < count; j++) {
                                    const int r = static_cast<int>(index[j]) - 1;
                                    mm.branch_of_row[r] = static_cast<std::int16_t>(b_idx);
                                    mm.src_of_row[r] = static_cast<int>(j);
                              }
                              bool any_b0 = false;
                              for (long r = 0; r < rows; r++) {
                                    if (mm.branch_of_row[r] == 0) {
                                          any_b0 = true;
                                          break;
                                    }
                              }
                              operand mm_op;
                              mm_op.kind = small_integers;
                              mm_op.rows = rows;
                              mm_op.leading = rows;
                              mm_op.object = &mm;
                              op_new.name = static_cast<int>(::nico::chunked_var::call::of_an_element_written);
                              op_new.propto = false;
                              op_new.reads_the_nuisance_block = false;
                              for (int m = 0; m < b_idx; m++) op_new.operands[m] = prev.operands[m];
                              if (!any_b0) op_new.operands[0] = operand();
                              op_new.operands[b_idx] = rep;
                              op_new.operands[b_idx + 1] = mm_op;
                              op_new.R = rows;
                              op_new.one_piece = !rows_are_cut(rows);
                              op_new.gathers = true;
                              op_new.concatenates = false;
                              op_new.multi_sources = b_idx + 1;
                              op_new.n_operands = b_idx + 2;
                              op_new.source = 0;
                              op_new.keeps_every_row = false;
                              op_new.source_rows_of = &rows_of_multi_write;
                              op_new.folds = false;
                              op_new.selects_one_row = false;
                              op_new.scans = false;
                              op_new.rows = nullptr;
                              op_new.whole = nullptr;
                              op_new.part = nullptr;
                              op_new.replay = &replay_of_multi_write;
                              op_new.winning_row = 0;
                              op_new.forward = &forward_of_multi_write;
                              op_new.reverse = &reverse_of_multi_write;
                              op_new.shared = false;
                              size_the_workspace(op_new, 0, 0);
                              operand result;
                              result.kind = held_operation;
                              result.operation = k_new;
                              result.rows = rows;
                              hold_a_vector(x, result, rows);
                              return;
                        }
                        if (prev_check.source_rows_of == &rows_of_an_indexed_write && prev_check.winning_row == 0
                            && !prev_check.keeps_every_row && prev_check.R == rows) {
                              const long k_new = next_operation();
                              const operation& prev = state_of_this_thread().pool[prev_held_op];
                              operation& op_new = state_of_this_thread().pool[k_new];
                              const auto* old_map = static_cast<const rows_of_a_write*>(prev.operands[2].object);
                              multi_write_mapping& mm = make_multi_mapping(rows);
                              if (old_map->increasing != nullptr) {
                                    for (long j = 0; j < old_map->size; j++) {
                                          const int r = old_map->increasing[j] - 1;
                                          mm.branch_of_row[r] = 1;
                                          mm.src_of_row[r] = static_cast<int>(j);
                                    }
                              } else if (old_map->first != nullptr) {
                                    for (long j = 0; j < old_map->size; j++) {
                                          const int r = old_map->first[j].first;
                                          mm.branch_of_row[r] = 1;
                                          mm.src_of_row[r] = old_map->first[j].second;
                                    }
                              }
                              for (long j = 0; j < count; j++) {
                                    const int r = static_cast<int>(index[j]) - 1;
                                    mm.branch_of_row[r] = 2;
                                    mm.src_of_row[r] = static_cast<int>(j);
                              }
                              bool any_b0 = false;
                              for (long r = 0; r < rows; r++) {
                                    if (mm.branch_of_row[r] == 0) {
                                          any_b0 = true;
                                          break;
                                    }
                              }
                              operand rep = replacement;
                              keep_replacement_numbers(rep);
                              operand mm_op;
                              mm_op.kind = small_integers;
                              mm_op.rows = rows;
                              mm_op.leading = rows;
                              mm_op.object = &mm;
                              op_new.name = static_cast<int>(::nico::chunked_var::call::of_an_element_written);
                              op_new.propto = false;
                              op_new.reads_the_nuisance_block = false;
                              op_new.operands[0] = any_b0 ? prev.operands[0] : operand();
                              op_new.operands[1] = prev.operands[1];
                              op_new.operands[2] = rep;
                              op_new.operands[3] = mm_op;
                              op_new.R = rows;
                              op_new.one_piece = !rows_are_cut(rows);
                              op_new.gathers = true;
                              op_new.concatenates = false;
                              op_new.multi_sources = 3;
                              op_new.n_operands = 4;
                              op_new.source = 0;
                              op_new.keeps_every_row = false;
                              op_new.source_rows_of = &rows_of_multi_write;
                              op_new.folds = false;
                              op_new.selects_one_row = false;
                              op_new.scans = false;
                              op_new.rows = nullptr;
                              op_new.whole = nullptr;
                              op_new.part = nullptr;
                              op_new.replay = &replay_of_multi_write;
                              op_new.winning_row = 0;
                              op_new.forward = &forward_of_multi_write;
                              op_new.reverse = &reverse_of_multi_write;
                              op_new.shared = false;
                              size_the_workspace(op_new, 0, 0);
                              operand result;
                              result.kind = held_operation;
                              result.operation = k_new;
                              result.rows = rows;
                              hold_a_vector(x, result, rows);
                              return;
                        }
                  }
                  if (!aliases && count == rows
                      && (replacement.kind == held_operation || replacement.kind == cut_numbers_with_adjoints)
                      && replacement.operation >= 0 && replacement.rows == rows
                      && replacement.stride == 1 && replacement.positions == nullptr) {
                        bool identity_all = true;
                        for (long j = 0; j < rows; j++) {
                              if (static_cast<long>(index[j]) != j + 1L) {
                                    identity_all = false;
                                    break;
                              }
                        }
                        if (identity_all) {
                              operand direct_res;
                              direct_res.kind = held_operation;
                              direct_res.operation = replacement.operation;
                              direct_res.rows = rows;
                              operation_is_shared(static_cast<std::uintptr_t>(replacement.operation + 1));
                              hold_a_vector(x, direct_res, rows);
                              return;
                        }
                  }
                  const long k = next_operation();
                  operation& op = state_of_this_thread().pool[k];
                  op.name = static_cast<int>(::nico::chunked_var::call::of_an_element_written);
                  op.propto = false;
                  op.reads_the_nuisance_block = false;
                  op.n_operands = 3;
                  op.operands[0] = original;
                  op.operands[1] = replacement;
                  keep_replacement_numbers(op.operands[1]);
                  bool increasing = !aliases;
                  const auto check = [&](const long b, const long n) {

                        for (long j = std::max(b, 1L); increasing && j < b + n; j++) {
                              if (index[j] <= index[j - 1]) increasing = false;
                        }

                  };
                  if (increasing) for_each_chunk(count, check);
                  kept_index* k_idx = (!increasing && !aliases) ? index_kept_once(index, count) : nullptr;
                  if (!increasing && !aliases && k_idx == nullptr) {
                        //// Dynamic non-monotonic write: O(rows + count) direct multi_write mapping (zero sort/search)
                        multi_write_mapping& mm = make_multi_mapping(rows);
                        for (long j = 0; j < count; j++) {
                              const int r = static_cast<int>(index[j]) - 1;
                              mm.branch_of_row[r] = 1;
                              mm.src_of_row[r] = static_cast<int>(j);
                        }
                        operand mm_op;
                        mm_op.kind = small_integers;
                        mm_op.rows = rows;
                        mm_op.leading = rows;
                        mm_op.object = &mm;
                        op.operands[2] = mm_op;
                        op.R = rows;
                        op.one_piece = !rows_are_cut(rows);
                        op.gathers = true;
                        op.concatenates = false;
                        op.multi_sources = 2;
                        op.source = 0;
                        op.keeps_every_row = false;
                        op.source_rows_of = &rows_of_multi_write;
                        op.folds = false;
                        op.selects_one_row = false;
                        op.scans = false;
                        op.rows = nullptr;
                        op.whole = nullptr;
                        op.part = nullptr;
                        op.replay = &replay_of_multi_write;
                        op.winning_row = 0;
                        op.forward = &forward_of_multi_write;
                        op.reverse = &reverse_of_multi_write;
                        size_the_workspace(op, 0, 0);
                        operand result;
                        result.kind = held_operation;
                        result.operation = k;
                        result.rows = rows;
                        hold_a_vector(x, result, rows);
                        return;
                  }
                  rows_of_a_write& mapping =
                        *new (bytes_on_the_arena(sizeof(rows_of_a_write))) rows_of_a_write();
                  mapping.size = count;
                  if (increasing) {
                        if constexpr (views_the_model_s_index<I>::value) {
                              if (index.views()) mapping.increasing = index.data();
                        }
                        if (mapping.increasing == nullptr) mapping.increasing = integers_kept_once(index, count);
                  } else if (k_idx != nullptr && k_idx->rows_written != nullptr) {
                        mapping.first = k_idx->rows_written;
                        mapping.size = k_idx->rows_written_size;
                  } else {
                        //// O(count) stamped deduplication via persistent chunk workspace (zero binary search)
                        auto& cws = workspace_of_the_chunks();
                        const int stamp = cws.next_write_stamp(rows);
                        int* stamp_arr = cws.write_stamp_of_row.data();
                        int* pos_arr = cws.write_pos_of_row.data();
                        mapping.first = static_cast<std::pair<int, int>*>(
                              carve_for_the_kept_indices(count * sizeof(std::pair<int, int>)));
                        long n_unique = 0;
                        for (long j = 0; j < count; j++) {
                              int src = static_cast<int>(j);
                              if (aliases && stamp_arr[j] == stamp) src = pos_arr[j];
                              const int dst = static_cast<int>(index[j]) - 1;
                              if (stamp_arr[dst] != stamp) {
                                    stamp_arr[dst] = stamp;
                                    mapping.first[n_unique++] = {dst, dst};
                              }
                              pos_arr[dst] = src;
                        }
                        mapping.size = n_unique;
                        std::sort(mapping.begin(), mapping.end(), [](const auto& a, const auto& b) {
                              return a.first < b.first;
                        });
                        for (long u = 0; u < n_unique; u++) {
                              mapping.first[u].second = pos_arr[mapping.first[u].first];
                        }
                        if (k_idx != nullptr) {
                              k_idx->rows_written = mapping.first;
                              k_idx->rows_written_size = mapping.size;
                        }
                  }
                  operand indices;
                  indices.kind = small_integers;
                  indices.rows = count;
                  indices.leading = count;
                  indices.object = &mapping;
                  op.operands[2] = indices;
                  op.R = rows;
                  op.one_piece = !rows_are_cut(rows);
                  op.gathers = true;
                  op.concatenates = true;
                  op.source = 0;
                  const bool onto_one_value = !aliases && original.kind == held_operation
                      && costs_nothing_at_any_row(state_of_this_thread().pool[original.operation]);
                  op.keeps_every_row = onto_one_value
                      || (!aliases
                          && (original.kind == held_operation || original.kind == cut_vars
                              || original.kind == small_vars)
                          && count * 4 <= rows);
                  op.writes_onto_one_value = onto_one_value;
                  op.source_rows_of = &rows_of_an_indexed_write;
                  op.folds = false;
                  op.selects_one_row = false;
                  op.scans = false;
                  op.rows = nullptr;
                  op.whole = nullptr;
                  op.part = nullptr;
                  op.replay = &replay_of_an_indexed_write;
                  op.winning_row = aliases ? 1 : 0;
                  op.forward = op.keeps_every_row ? &forward_of_a_write_that_keeps_every_row
                      : &forward_of_an_indexed_write;
                  op.reverse = op.keeps_every_row ? &reverse_of_a_write_that_keeps_every_row
                      : &reverse_of_an_indexed_write;
                  size_the_workspace(op, 0, 0);
                  operand result;
                  result.kind = held_operation;
                  result.operation = k;
                  result.rows = rows;
                  hold_a_vector(x, result, rows);

            };
            long checked = 0;
            const auto validate = [&](const long b, const long n) {

                  for (long j = 0; j < n; j++) {
                        stan::math::check_range(
                            "vector[multi] assign", name, x.size(), index[b + j]);
                        ++checked;
                  }

            };
            try {
                  for_each_chunk(size, validate);
            } catch (const std::out_of_range&) {
                  if (checked > 0) install(checked);
                  throw;
            }
            install(size);
            return true;
      }

}

template <typename I>
inline bool array_index_is_written(std::vector<stan::math::var_value<double>>& x,
                                    const std::vector<stan::math::var_value<double>>& y,
                                    const I& index,
                                    const char* name) {

      if (state_of_this_thread().inside != 0 || !evaluation_runs()) {
            return false;
      }
      if (is_a_nuisance_array(x)) {
            if (!lift_or_materialize_nuisance_array(x)) return false;
      }
      if (!is_a_held_op_array(x)) {
            return false;
      }
      if (!is_a_held_op_array(y)) {
            if (is_a_nuisance_array(y)) return false;
            const long rows_a = static_cast<long>(x.size());
            const long sz_a = static_cast<long>(index.size());
            if (!more_than_one_chunk() || !rows_are_cut(rows_a) || sz_a == 0 || &x == &y) return false;
            for (long j = 0; j < sz_a; j++) {
                  stan::math::check_range("array[multi] assign", name, rows_a, static_cast<long>(index[j]));
            }
            Eigen::Matrix<stan::math::var_value<double>, -1, 1> destination;
            storage_of(destination).nico_hold(operation_of_a_held_array(x), rows_a);
            long op_k = -1;
            written_elements_overlay* ov = acquire_written_overlay(destination, op_k);
            if (ov == nullptr) return false;
            for (long j = 0; j < sz_a; j++) {
                  written_overlay_set_scalar(*ov, static_cast<long>(index[j]) - 1,
                                             y[static_cast<std::size_t>(j)]);
            }
            if (ov->all_written) state_of_this_thread().pool[op_k].operands[0] = operand();
            std::vector<stan::math::var_value<double>> replacement
                = held_array(storage_of(destination).nico_operation(), rows_a);
            x.swap(replacement);
            return true;
      }
      Eigen::Matrix<stan::math::var_value<double>, -1, 1> destination;
      Eigen::Matrix<stan::math::var_value<double>, -1, 1> source;
      storage_of(destination).nico_hold(operation_of_a_held_array(x), static_cast<long>(x.size()));
      storage_of(source).nico_hold(operation_of_a_held_array(y), static_cast<long>(y.size()));
      const auto install = [&]() {

            std::vector<stan::math::var_value<double>> replacement
                = held_array(storage_of(destination).nico_operation(), static_cast<long>(destination.rows()));
            x.swap(replacement);

      };
      try {
            const bool written = &x == &y ? write_a_vector_index(destination, destination, index, name)
                                           : write_a_vector_index(destination, source, index, name);
            if (!written) return false;
      } catch (...) {
            install();
            throw;
      }
      install();
      return true;

}

template <typename V, typename Y>
inline bool write_a_vector_range(V& x,
                                  const Y& y,
                                  const Eigen::Index first,
                                  const Eigen::Index count) {

      using T = std::decay_t<V>;
      if constexpr (!std::is_same<T, var_vector>::value
                    && !std::is_same<T, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            return false;
      } else {
            if (state_of_this_thread().inside != 0 || !evaluation_runs() || count == 0) return false;
            //// (Stan's own vars written into a vector that holds an operation: read where they are)
            const bool y_is_held = vector_has_a_connection(y);
            const bool x_is_held = vector_has_a_connection(x);
            const long rows = x.size();
            const bool all_rows = first == 0 && count == rows;
            bool x_waits = false;
            if constexpr (is_a_column_of_var<T>::value) {
                  x_waits = storage_of(x).nico_waits();
            } else if constexpr (std::is_same<T, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
                  using row_st = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
                  x_waits = reinterpret_cast<const row_st&>(x).nico_waits();
            }
            if (more_than_one_chunk() && rows_are_cut(rows) && (x_is_held || x_waits)
                && count > 0 && count < rows) {
                  using U = std::decay_t<Y>;
                  if constexpr (stan::is_eigen_vector<U>::value
                                && (std::is_same<stan::value_type_t<U>, stan::math::var>::value
                                    || std::is_same<stan::value_type_t<U>, double>::value)) {
                        if (!y_is_held
                            && (!rows_are_cut(static_cast<long>(count))
                                || std::is_same<stan::value_type_t<U>, stan::math::var>::value)) {
                              long op_k = -1;
                              written_elements_overlay* ov = acquire_written_overlay(x, op_k);
                              if (ov != nullptr) {
                                    for (long r = 0; r < static_cast<long>(count); r++) {
                                          written_overlay_set_scalar(*ov, static_cast<long>(first) + r, y.coeff(r));
                                    }
                                    if (ov->all_written) state_of_this_thread().pool[op_k].operands[0] = operand();
                                    return true;
                              }
                        } else if (y_is_held
                                   && !rows_are_cut(static_cast<long>(count))
                                   && static_cast<const void*>(&x) != static_cast<const void*>(&y)) {
                              if constexpr (std::is_same<U, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                                            || std::is_same<U, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
                                    std::uintptr_t x_op_handle = 0;
                                    if constexpr (is_a_column_of_var<T>::value) {
                                          if (storage_of(x).nico_holds_an_operation()) {
                                                x_op_handle = storage_of(x).nico_operation();
                                          }
                                    } else {
                                          const auto& x_row_st = reinterpret_cast<
                                              const Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>&>(x);
                                          if (x_row_st.nico_holds_an_operation()) {
                                                x_op_handle = x_row_st.nico_operation();
                                          }
                                    }
                                    std::uintptr_t y_op_handle = 0;
                                    if constexpr (std::is_same<U, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
                                          if (storage_of(y).nico_holds_an_operation()) {
                                                y_op_handle = storage_of(y).nico_operation();
                                          }
                                    } else {
                                          const auto& y_row_st = reinterpret_cast<
                                              const Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>&>(y);
                                          if (y_row_st.nico_holds_an_operation()) {
                                                y_op_handle = y_row_st.nico_operation();
                                          }
                                    }
                                    if (x_op_handle != 0 && x_op_handle == y_op_handle) {
                                          operation_is_shared(x_op_handle);
                                    }
                                    long op_k = -1;
                                    written_elements_overlay* const ov = acquire_written_overlay(
                                        x,
                                        op_k);
                                    if (ov != nullptr) {
                                          for (long r = 0; r < static_cast<long>(count); r++) {
                                                const stan::math::var_value<double> elem
                                                    = [&]() -> stan::math::var_value<double> {
                                                          if constexpr (std::is_same<U, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
                                                                return element_of_a_held_vector(
                                                                    y,
                                                                    r);
                                                          } else {
                                                                return element_of_a_connected_row(
                                                                    y,
                                                                    r);
                                                          }
                                                    }();
                                                written_overlay_set_scalar(
                                                    *ov,
                                                    static_cast<long>(first) + r,
                                                    elem);
                                          }
                                          if (ov->all_written) {
                                                state_of_this_thread().pool[op_k].operands[0] = operand();
                                          }
                                          return true;
                                    }
                              }
                        }
                  }
            }
            const auto note_range_owned_if_untouched = [&]() {
                  if (::nico::made_once_per_chain::this_thread_has_a_chain() == false
                      || ::nico::made_once_per_chain::state_of_this_chain().is_sealed
                      || rows_are_cut(rows) == false
                      || first < 1 || count < 2 || first + count > rows
                      || x_is_held || x_waits) {
                        return;
                  }
                  collapsed_vec_store& st_range = collapsed_vec_store_of_this_chain();
                  for (std::size_t pi = st_range.probes.size; pi-- > 0;) {
                        fused_loop_probe& pr = st_range.probes.data[pi];
                        if (pr.closed_by_rewrite == false
                            && pr.vec_obj == static_cast<const void*>(&x)
                            && pr.R == rows
                            && pr.vec_data != nullptr
                            && pr.knows_the_last_at_its_start) {
                              const stan::math::var_value<double>* const buf
                                  = static_cast<const stan::math::var_value<double>*>(pr.vec_data);
                              if (buf[1].vi_.raw() == pr.raw_of_row_one_at_its_start
                                  && buf[rows - 1].vi_.raw() == pr.raw_of_the_last_at_its_start) {
                                    pr.written_by_range = true;
                              }
                              break;
                        }
                  }
            };
            if (__builtin_expect(reports(), 0) && rows_are_cut(rows)) {
                  std::fprintf(stderr,
                               "RANGE WRITE DIAG: vec %p, len %ld, first %ld, count %ld, x_held %d, y_held %d, x_waits %d\n",
                               static_cast<const void*>(&x), static_cast<long>(rows),
                               static_cast<long>(first), static_cast<long>(count),
                               x_is_held ? 1 : 0, y_is_held ? 1 : 0, x_waits ? 1 : 0);
            }
            if (!y_is_held) {
                  if (!x_is_held || x_waits) {
                        //// (cut FIX-3b Case B: non-cut slice copy after index-0 write is not a scalar loop)
                        if (rows_are_cut(static_cast<long>(count)) == false) {
                              note_range_owned_if_untouched();
                        }
                        return false;
                  }
            }
            operand replacement;
            if (y_is_held) {
                  if (!bind_a_connected_vector(replacement, y)) return false;
            } else if constexpr (stan::is_eigen<std::decay_t<Y>>::value
                                 && std::is_same<stan::value_type_t<std::decay_t<Y>>, double>::value) {
                  double* kept = numbers_kept_for_a_read(static_cast<long>(count));
                  const auto copy_y = [&](const long first_c, const long n_c) {
                        for (long i = first_c; i < first_c + n_c; i++) kept[i] = y.coeff(i);
                  };
                  for_each_chunk(static_cast<long>(count), copy_y);
                  replacement = operand();
                  replacement.kind = rows_are_cut(static_cast<long>(count)) ? cut_numbers : small_numbers;
                  replacement.numbers = kept;
                  replacement.rows = static_cast<long>(count);
                  replacement.leading = static_cast<long>(count);
                  replacement.stride = 1;
            } else {
                  if (!bind_stans_own_vars(replacement, y)) return false;
            }
            if (!all_rows) {
                  //// (a vector of Stan's own vars written with a held one: its other rows read where they are)
                  operand original;
                  if (x_is_held ? !bind_a_connected_vector(original, x) : !bind_stans_own_vars(original, x)) {
                        return false;
                  }
                  if (first > 0) {
                        const operand prefix = range_of_an_operand(original, 0, first);
                        replacement = connect_columns_of_a_vector(prefix, replacement);
                  }
                  const long after = first + count;
                  if (after < rows) {
                        const operand suffix = range_of_an_operand(original, after, rows - after);
                        replacement = connect_columns_of_a_vector(replacement, suffix);
                  }
            }
            if (replacement.kind != held_operation) {
                  const operand zero;
                  replacement.operation = connect_two_operands(replacement, zero, rows, false);
            }
            //// (cut FIX-3b Case A: held slice promoted to lazy chunked op via hold_a_vector is not a scalar loop)
            if (y_is_held) {
                  note_range_owned_if_untouched();
                  //// (cut FIX-3c-b: single-element-written held target overwritten across [1..len-1] by a held range)
                  if (x_is_held && x_waits == false && first == 1 && count == rows - 1
                      && ::nico::made_once_per_chain::this_thread_has_a_chain()
                      && ::nico::made_once_per_chain::state_of_this_chain().is_sealed == false) {
                        std::uintptr_t x_op_num = 0;
                        if constexpr (is_a_column_of_var<T>::value) {
                              if (storage_of(x).nico_holds_an_operation()) x_op_num = storage_of(x).nico_operation();
                        } else {
                              const Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>& rx
                                  = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>&>(x);
                              if (rx.nico_holds_an_operation()) x_op_num = rx.nico_operation();
                        }
                        const long x_op_k = static_cast<long>(x_op_num) - 1;
                        state_of_the_thread& st_chk = state_of_this_thread();
                        if (x_op_k >= 0 && x_op_k < st_chk.taken) {
                              const operation& x_held_op = st_chk.pool[x_op_k];
                              if (x_held_op.name == static_cast<int>(::nico::chunked_var::call::of_an_element_written)
                                  && x_held_op.n_operands == 2 && x_held_op.writes_in_a_row == 1) {
                                    collapsed_vec_store& st_range = collapsed_vec_store_of_this_chain();
                                    for (std::size_t pi = st_range.probes.size; pi-- > 0;) {
                                          fused_loop_probe& pr = st_range.probes.data[pi];
                                          if (pr.closed_by_rewrite == false
                                              && pr.vec_obj == static_cast<const void*>(&x)
                                              && pr.R == rows) {
                                                pr.written_by_range = true;
                                                break;
                                          }
                                    }
                              }
                        }
                  }
            }
            hold_a_vector(x, replacement, rows);
            return true;
      }

}

inline bool array_range_is_written(std::vector<stan::math::var_value<double>>& x,
                                    const std::vector<stan::math::var_value<double>>& y,
                                    const Eigen::Index first,
                                    const Eigen::Index count,
                                    const char* name) {

      if (state_of_this_thread().inside != 0 || !evaluation_runs()) return false;
      if (!is_a_held_array(y)) {
            if (!is_a_held_array(x)) return false;
            if (count == 0) return true;
            const Eigen::Index rows_a = static_cast<Eigen::Index>(x.size());
            if (!more_than_one_chunk() || !rows_are_cut(static_cast<long>(rows_a)) || &x == &y) return false;
            stan::math::check_range("array[multi, ...] assign", name, x.size(),
                                    static_cast<std::size_t>(first + 1));
            const Eigen::Index available_a = rows_a - first;
            const bool incomplete_a = count > available_a;
            const Eigen::Index written_a = incomplete_a ? available_a : count;
            Eigen::Matrix<stan::math::var_value<double>, -1, 1> dest_a;
            storage_of(dest_a).nico_hold(operation_of_a_held_array(x), static_cast<long>(rows_a));
            long op_k = -1;
            written_elements_overlay* ov = acquire_written_overlay(dest_a, op_k);
            if (ov == nullptr) return false;
            for (Eigen::Index r = 0; r < written_a; r++) {
                  written_overlay_set_scalar(*ov, static_cast<long>(first + r),
                                             y[static_cast<std::size_t>(r)]);
            }
            if (ov->all_written) state_of_this_thread().pool[op_k].operands[0] = operand();
            std::vector<stan::math::var_value<double>> replacement_a
                = held_array(storage_of(dest_a).nico_operation(), static_cast<long>(rows_a));
            x.swap(replacement_a);
            if (incomplete_a) {
                  stan::math::check_range("array[multi, ...] assign", name, x.size(),
                                          static_cast<std::size_t>(rows_a + 1));
            }
            return true;
      }
      if (count == 0) return true;
      if (first == 0 && count == static_cast<Eigen::Index>(x.size())
          && count == static_cast<Eigen::Index>(y.size())) {
            std::vector<stan::math::var_value<double>> replacement = held_array_of(y);
            x.swap(replacement);
            return true;
      }
      if (is_a_nuisance_array(x)) {
            if (!lift_or_materialize_nuisance_array(x)) return false;
      }
      if (!is_a_held_op_array(x) || !is_a_held_op_array(y)) return false;
      const Eigen::Index rows = static_cast<Eigen::Index>(x.size());
      stan::math::check_range("array[multi, ...] assign", name, x.size(),
                              static_cast<std::size_t>(first + 1));
      const Eigen::Index available = rows - first;
      const bool incomplete = count > available;
      if (incomplete && &x == &y) {
            struct affine_index {

                  const Eigen::Index first;
                  const Eigen::Index count;
                  Eigen::Index size() const {

                        return count;

                  }
                  Eigen::Index operator[](const long row) const {

                        return first + row + 1;

                  }

            } index{first, count};
            return array_index_is_written(x, x, index, name);
      }
      const Eigen::Index written = incomplete ? available : count;
      Eigen::Matrix<stan::math::var_value<double>, -1, 1> destination;
      Eigen::Matrix<stan::math::var_value<double>, -1, 1> source;
      storage_of(destination).nico_hold(operation_of_a_held_array(x), static_cast<long>(x.size()));
      storage_of(source).nico_hold(operation_of_a_held_array(y), static_cast<long>(y.size()));
      if (incomplete) {
            operand replacement;
            (void)bind(replacement, source);
            replacement = range_of_an_operand(replacement, 0, written);
            storage_of(source).nico_hold(static_cast<std::uintptr_t>(replacement.operation + 1), written);
      }
      if (!write_a_vector_range(destination, source, first, written)) return false;
      std::vector<stan::math::var_value<double>> replacement
          = held_array(storage_of(destination).nico_operation(), static_cast<long>(destination.rows()));
      x.swap(replacement);
      if (incomplete) {
            stan::math::check_range("array[multi, ...] assign", name, x.size(),
                                    static_cast<std::size_t>(rows + 1));
      }
      return true;

}


