#pragma once
//// ---- The replay of a call whole: its result's vars of all rows, on the evaluation's tape (counted) -------------
////
template <typename T>
inline decltype(auto) argument_of_the_replay(const operand& o) {

      if constexpr (std::is_arithmetic<T>::value) {
            return static_cast<T>(o.number);
      } else if constexpr (std::is_same<T, stan::math::var>::value) {
            return stan::math::var(o.node);
      } else if constexpr (stan::is_eigen<T>::value) {
            using S = typename T::Scalar;
            if constexpr (std::is_same<S, stan::math::var>::value) {
                  const bool held = o.kind == held_operation || o.kind == cut_numbers_with_adjoints;
                  const stan::math::var* x = held ? whole_vars_of_the_operation(static_cast<std::uintptr_t>(o.operation + 1))
                                      : o.vars;
                  const long rows = held ? state_of_this_thread().pool[o.operation].R : o.rows;
                  if constexpr (T::RowsAtCompileTime == 1 && T::ColsAtCompileTime == -1) {
                        return Eigen::Map<const typename T::PlainObject>(x, 1, rows);
                  } else {
                        return Eigen::Map<const typename T::PlainObject>(x, rows, o.cols);
                  }
            } else {
                  if constexpr (T::RowsAtCompileTime == 1 && T::ColsAtCompileTime == -1) {
                        return Eigen::Map<const typename T::PlainObject>(o.numbers, 1, o.rows);
                  } else {
                        return Eigen::Map<const typename T::PlainObject, 0, Eigen::OuterStride<>>(
                            o.numbers, o.rows, o.cols, Eigen::OuterStride<>(o.leading));
                  }
            }
      } else if constexpr (std::is_same<T, std::vector<stan::math::var>>::value) {
            const bool held = o.kind == held_operation || o.kind == cut_numbers_with_adjoints;
            const stan::math::var* x = held ? whole_vars_of_the_operation(static_cast<std::uintptr_t>(o.operation + 1))
                                : o.vars;
            const long rows = held ? state_of_this_thread().pool[o.operation].R : o.rows;
            return std::vector<stan::math::var>(x, x + rows);
      } else {
            return *static_cast<const T*>(o.object);
      }

}
template <typename Plain, typename F, typename... P, std::size_t... I>
inline Plain replay_with(const F& f,
                         const operation& op,
                         std::index_sequence<I...>) {

      return Plain(f(argument_of_the_replay<std::decay_t<P>>(op.operands[I])...));

}
template <typename Plain, typename F, typename... P>
inline const stan::math::var* replay_the_call_whole(operation& op) {

      inside_the_engine inside;
      const F& f = *reinterpret_cast<const F*>(op.call_object);
      const Plain whole = replay_with<Plain, F, P...>(f, op, std::index_sequence_for<P...>{});
      stan::math::var_value<double>* x = vars_kept_for_a_read(op.R);
      if constexpr (stan::is_std_vector<Plain>::value) {
            for (long i = 0; i < op.R; i++) {
                  new (&x[i]) stan::math::var_value<double>(whole[static_cast<std::size_t>(i)]);
            }
      } else {
            for (long i = 0; i < op.R; i++) {
                  new (&x[i]) stan::math::var_value<double>(whole.coeff(i));
            }
      }
      return x;

}
//// (a call row by row: a number, a var, or a column of the call's rows, read at the rows only)
template <typename T, typename = void>
struct argument_is_a_column_or_one
    : std::integral_constant<bool, std::is_arithmetic<T>::value || std::is_same<T, stan::math::var>::value> {};
template <typename T>
struct argument_is_a_column_or_one<T, std::enable_if_t<stan::is_eigen<T>::value>>
    : std::integral_constant<bool, T::RowsAtCompileTime != 1
                                       && (std::is_same<typename T::Scalar, stan::math::var>::value
                                           || std::is_same<typename T::Scalar, double>::value)> {};
//// (the rows of a part are known at run time only: a type with a fixed number of rows would read past the part)
template <typename T>
using at_rows_known_at_run_time = Eigen::Matrix<typename T::Scalar, -1, (T::ColsAtCompileTime == 1 ? 1 : -1)>;
template <typename T>
inline decltype(auto) argument_at_rows(const operand& o,
                                       const long* rows,
                                       const long n) {

      if constexpr (!stan::is_eigen<T>::value) {
            return argument_of_the_replay<T>(o);
      } else if constexpr (std::is_same<typename T::Scalar, stan::math::var>::value) {
            return Eigen::Map<const at_rows_known_at_run_time<T>>(vars_at_rows(o, rows, n), n, 1);
      } else {
            double* x = numbers_kept_for_a_read(n);
            for (long i = 0; i < n; i++) x[i] = o.numbers[(rows == nullptr ? i : rows[i]) * o.stride];
            return Eigen::Map<const at_rows_known_at_run_time<T>>(x, n, 1);
      }

}
template <typename Plain, typename F, typename... P, std::size_t... I>
inline Plain replay_at_rows_with(const F& f,
                                 const operation& op,
                                 const long* rows,
                                 const long n,
                                 std::index_sequence<I...>) {

      return Plain(f(argument_at_rows<std::decay_t<P>>(op.operands[I], rows, n)...));

}
//// (nothing when an operand is not one value or a column of the call's rows)
template <typename Plain, typename F, typename... P>
inline const stan::math::var* replay_the_call_at_rows(operation& op,
                                          const long* rows,
                                          const long n) {

      for (int j = 0; j < op.n_operands; j++) {
            const operand& o = op.operands[j];
            if (!is_one(o) && (o.cols != 1 || o.rows != op.R)) return nullptr;
      }
      inside_the_engine inside;
      const F& f = *reinterpret_cast<const F*>(op.call_object);
      using Part = at_rows_known_at_run_time<Plain>;
      const Part part = replay_at_rows_with<Part, F, P...>(f, op, rows, n, std::index_sequence_for<P...>{});
      stan::math::var_value<double>* x = vars_kept_for_a_read(n);
      for (long i = 0; i < n; i++) {
            new (&x[i]) stan::math::var_value<double>(part.coeff(i));
      }
      return x;

}

////
//// ---- Stan's v[idx]: an operation that reads v at the rows of the index, chunk by chunk ---------------------------
////
//// (the n integers of an index from 1 at x are first + 1, first + 2, ...: one pass, nothing written)
inline bool integers_follow_one_another(const int* __restrict__ x,
                                        const long n,
                                        const long first) {

      long differ = 0;
      for (long i = 0; i < n; i++) differ |= static_cast<long>(x[i]) - 1 - first - i;
      return differ == 0;

}
inline void rows_of_an_index_as_they_are(operation& op,
                                         const long b,
                                         const long n,
                                         const int* const index_of_a_reader = nullptr) {

      const int* __restrict__ index = index_of_a_reader != nullptr ? index_of_a_reader
                                                                   : op.operands[1].integers;
      const long* __restrict__ rows = op.rows;
      //// (in a chunk that follows a plan: source rows that follow one another are given by their first; when
      ////  they did at the chunk before they are only checked, and written only when they do not)
      const bool were_a_slice = op.rows_of_the_source == nullptr;
      long* __restrict__ source = op.list_of_the_source;
      op.rows_of_the_source = source;
      if (rows == nullptr) {
            index += b;
            if (rows_as_slices && n > 0) {
                  const long first = static_cast<long>(index[0]) - 1;
                  if (were_a_slice && integers_follow_one_another(index, n, first)) {
                        op.rows_of_the_source = nullptr;
                        op.first_of_the_source = first;
                        return;
                  }
                  long differ = 0;
                  for (long i = 0; i < n; i++) {
                        source[i] = index[i] - 1;
                        differ |= source[i] - first - i;
                  }
                  if (differ == 0) {
                        op.rows_of_the_source = nullptr;
                        op.first_of_the_source = first;
                  }
                  return;
            }
            for (long i = 0; i < n; i++) source[i] = index[i] - 1;
      } else {
            if (rows_as_slices && n > 0) {
                  const long first = static_cast<long>(index[rows[0]]) - 1;
                  long differ = 0;
                  for (long i = 0; i < n; i++) {
                        source[i] = index[rows[i]] - 1;
                        differ |= source[i] - first - i;
                  }
                  if (differ == 0) {
                        op.rows_of_the_source = nullptr;
                        op.first_of_the_source = first;
                  }
                  return;
            }
            for (long i = 0; i < n; i++) source[i] = index[rows[i]] - 1;
      }

}
//// (the rows of the source an index read asks in this chunk: as they are, then each row once when the index
////  holds a row more than once and the source is an operation computed in the chunk: the distinct rows in
////  order, a slice when they follow one another in a chunk that follows a plan; the place of each of the
////  index read's own rows among them in the second column of its scratch)
inline void rows_of_an_index(operation& op,
                             const long b,
                             const long n) {

      op.source_rows_given_once = false;
      op.counts_of_the_sources[0] = n;
      op.places_in_the_source = nullptr;
      op.source_run_lengths = nullptr;
      //// (its source can be asked each row once: an operation computed in the chunk, not run once, not sharing
      ////  its values with this index read)
      bool can = n >= 2 && op.forward == &kernel_of_one_operand<values_of_an_index>::forward
          && op.operands[0].kind == held_operation && op.scratch.rows() >= n && op.scratch.cols() >= 2;
      if (can) {
            const operation& held = state_of_this_thread().pool[op.operands[0].operation];
            can = !held.once && held.values.data() != op.values.data();
      }
      const int* const integers = op.operands[1].integers;
      const long* const given = op.rows;
      //// (the same index at the same rows as the index read that last worked out its rows, in this chunk: its
      ////  rows of the source, their count and the places taken, nothing worked out again)
      struct index_ring_cache_t {
            long eval_id = -1;
            long chunk_id = -1;
            int next_slot = 0;
            const operation* ops[8] = {};
      };
      struct the_ring_of_the_last_index_reads_of_the_chain {};
      index_ring_cache_t& ring_cache
          = ::nico::made_once_per_chain::object_made_once<index_ring_cache_t,
                                                          the_ring_of_the_last_index_reads_of_the_chain>();
      const long cur_eval_id = state_of_this_thread().evaluations;
      if (ring_cache.eval_id != cur_eval_id || ring_cache.chunk_id != chunks_begun_in_the_thread) {
            ring_cache.eval_id = cur_eval_id;
            ring_cache.chunk_id = chunks_begun_in_the_thread;
            ring_cache.next_slot = 0;
            for (int e = 0; e < 8; e++) ring_cache.ops[e] = nullptr;
      }
      for (int e = 0; e < 8; e++) {
            const operation* const last = ring_cache.ops[e];
            if (last == nullptr || last == &op) continue;
            if (last->index_of_its_source_rows == integers
                && last->rows_its_source_rows_are_for == given && last->first_its_source_rows_are_for == b
                && last->count_its_source_rows_are_for == n
                && last->chunk_its_source_rows_are_for == chunks_begun_in_the_thread
                && last->slices_when_its_source_rows_were_worked_out == rows_as_slices
                && last->its_source_rows_could_be_given_once == can) {
                  op.rows_of_the_source = last->rows_of_the_source;
                  op.first_of_the_source = last->first_of_the_source;
                  op.counts_of_the_sources[0] = last->counts_of_the_sources[0];
                  op.source_rows_given_once = last->source_rows_given_once;
                  op.places_in_the_source = last->places_in_the_source;
                  op.source_run_lengths = last->source_run_lengths;
                  op.gave_its_source_rows_once = op.gave_its_source_rows_once || op.source_rows_given_once;
                  return;
            }
      }
      rows_of_an_index_as_they_are(op, b, n);
      op.index_of_its_source_rows = integers;
      op.rows_its_source_rows_are_for = given;
      op.first_its_source_rows_are_for = b;
      op.count_its_source_rows_are_for = n;
      op.chunk_its_source_rows_are_for = chunks_begun_in_the_thread;
      op.slices_when_its_source_rows_were_worked_out = rows_as_slices;
      op.its_source_rows_could_be_given_once = can;
      last_index_read_that_worked_out_its_rows = &op;
      ring_cache.ops[ring_cache.next_slot] = &op;
      ring_cache.next_slot = (ring_cache.next_slot + 1) & 7;
      long* const source = op.rows_of_the_source;
      if (source == nullptr || !can) return;
      long* const place = reinterpret_cast<long*>(op.scratch.col(1).data());
      bool going_up = true;
      long repeats = 0;
      long lowest = source[0];
      long highest = source[0];
      for (long i = 1; i < n; i++) {
            going_up = going_up && source[i] >= source[i - 1];
            repeats += source[i] == source[i - 1];
            lowest = std::min(lowest, source[i]);
            highest = std::max(highest, source[i]);
      }
      long u = 0;
      if (going_up) {
            //// (rows that never go down: a row the same as the one before it is that one again)
            if (repeats == 0) return;
            long* const run_len = (op.scratch.cols() >= 3 && op.scratch.rows() >= n)
                ? reinterpret_cast<long*>(op.scratch.col(2).data()) : nullptr;
            long last_row = source[0];
            place[0] = 0;
            u = 1;
            long len = 1;
            for (long i = 1; i < n; i++) {
                  const long row = source[i];
                  if (row != last_row) {
                        if (run_len != nullptr) run_len[u - 1] = len;
                        source[u++] = row;
                        last_row = row;
                        len = 1;
                  } else {
                        ++len;
                  }
                  place[i] = u - 1;
            }
            if (run_len != nullptr) run_len[u - 1] = len;
            op.source_run_lengths = run_len;
      } else {
            //// (rows in any order that lie close together: each marked at its place from the lowest;
            ////  when the span is wide, sort (row, orig_i) in linear time via keys_sorted_by_their_rows)
            const long span = highest - lowest + 1;
            if (span <= 4 * n + 64) {
                  int* const at = places_of_the_rows_of_this_thread(span);
                  std::fill(at, at + span, -1);
                  for (long i = 0; i < n; i++) at[source[i] - lowest] = 0;
                  for (long r = 0; r < span; r++) {
                        if (at[r] < 0) continue;
                        at[r] = static_cast<int>(u++);
                  }
                  if (u == n) return;
                  for (long i = 0; i < n; i++) place[i] = at[source[i] - lowest];
                  for (long r = 0; r < span; r++) {
                        if (at[r] >= 0) source[at[r]] = lowest + r;
                  }
            } else {
                  if (lowest < 0 || highest > std::numeric_limits<int>::max()) return;
                  std::uint64_t* const keys = keys_of_the_rows_of_this_thread(n);
                  for (long i = 0; i < n; i++) {
                        keys[i] = (static_cast<std::uint64_t>(source[i]) << 32)
                            | static_cast<std::uint64_t>(i);
                  }
                  const std::uint64_t* const sorted = keys_sorted_by_their_rows(keys, n, highest);
                  bool any_dup = false;
                  for (long q = 1; q < n; q++) {
                        if ((sorted[q] >> 32) == (sorted[q - 1] >> 32)) {
                              any_dup = true;
                              break;
                        }
                  }
                  if (!any_dup) return;
                  long row_before = -1;
                  for (long q = 0; q < n; q++) {
                        const long row = static_cast<long>(sorted[q] >> 32);
                        if (row != row_before) {
                              source[u++] = row;
                              row_before = row;
                        }
                        place[sorted[q] & 0xFFFFFFFFUL] = u - 1;
                  }
            }
      }
      op.counts_of_the_sources[0] = u;
      op.source_rows_given_once = true;
      op.gave_its_source_rows_once = true;
      op.places_in_the_source = place;
      //// (in a chunk that follows a plan: distinct rows that follow one another are given by their first)
      if (rows_as_slices && source[u - 1] - source[0] == u - 1) {
            op.rows_of_the_source = nullptr;
            op.first_of_the_source = source[0];
      }

}
//// (its source made at the rows the index reads only)
inline const stan::math::var* replay_of_a_gather_at_rows(operation& op,
                                             const long* rows,
                                             const long n) {

      inside_the_engine inside;
      const int* index = op.operands[1].integers;
      long* source = rows_kept_for_a_read(n);
      for (long i = 0; i < n; i++) source[i] = index[rows == nullptr ? i : rows[i]] - 1;
      return vars_at_rows(op.operands[0], source, n);

}
inline const stan::math::var* replay_of_a_gather(operation& op) {

      return replay_of_a_gather_at_rows(op, nullptr, op.R);

}
//// (a call that reads an index read's source at its rows itself: those rows, as the index read's are)
inline void rows_of_the_gathered_operand_of_a_reader(operation& op,
                                                    const long b,
                                                    const long n) {

      op.source_rows_given_once = false;
      op.counts_of_the_sources[0] = n;
      op.places_in_the_source = nullptr;
      op.source_run_lengths = nullptr;
      rows_of_an_index_as_they_are(op, b, n, op.index_of_the_gathered_operand);

}
inline const stan::math::var* replay_of_a_reader_of_a_gather(operation& op) {

      const operand read_at_rows = op.operands[op.source];
      op.operands[op.source] = op.index_read_it_reads;
      const stan::math::var* whole = nullptr;
      try {
            whole = op.replay_of_the_reader(op);
      } catch (...) {
            op.operands[op.source] = read_at_rows;
            throw;
      }
      op.operands[op.source] = read_at_rows;
      return whole;

}
inline const stan::math::var* replay_at_rows_of_a_reader_of_a_gather(operation& op,
                                                                    const long* rows,
                                                                    const long n) {

      const operand read_at_rows = op.operands[op.source];
      op.operands[op.source] = op.index_read_it_reads;
      const stan::math::var* whole = nullptr;
      try {
            whole = op.replay_at_rows_of_the_reader(op, rows, n);
      } catch (...) {
            op.operands[op.source] = read_at_rows;
            throw;
      }
      op.operands[op.source] = read_at_rows;
      return whole;

}
//// (an elementwise call of two operands, one of them an index read of the call's rows from a source that is no
////  operation: the call reads the source at the index's rows itself)
inline void read_a_gather_in_its_reader(operation& op) {

      if (op.n_operands != 2 || op.gathers || op.concatenates || op.multi_sources > 0 || op.R <= 1) return;
      int found = -1;
      for (int j = 0; j < 2; j++) {
            const operand& o = op.operands[j];
            if (o.kind != held_operation || o.operation < 0 || o.positions != nullptr || o.rows != op.R) continue;
            const operation& g = state_of_this_thread().pool[o.operation];
            if (g.name != static_cast<int>(::nico::chunked_var::call::of_an_index) || !g.gathers || g.n_operands != 2
                || g.source != 0 || g.source_rows_of != &rows_of_an_index || g.rows != nullptr
                || g.R != op.R || g.one_piece != op.one_piece || g.operands[1].integers == nullptr) continue;
            const int kind = g.operands[0].kind;
            if (kind != cut_vars && kind != small_vars && kind != cut_numbers && kind != small_numbers
                && kind != cut_numbers_with_adjoints) continue;
            if (g.operands[0].cols != 1) continue;
            if (found >= 0) return;
            found = j;
      }
      if (found < 0) return;
      const operation& g = state_of_this_thread().pool[op.operands[found].operation];
      op.index_read_it_reads = op.operands[found];
      op.index_of_the_gathered_operand = g.operands[1].integers;
      op.operands[found] = g.operands[0];
      op.gathers = true;
      op.source = found;
      op.source_rows_of = &rows_of_the_gathered_operand_of_a_reader;
      op.replay_of_the_reader = nullptr;
      op.replay_at_rows_of_the_reader = nullptr;

}
//// (its replays, once set, run with the index read put back)
inline void let_a_reader_of_a_gather_replay_with_it(operation& op) {

      if (!op.gathers || op.source_rows_of != &rows_of_the_gathered_operand_of_a_reader) return;
      if (op.replay != nullptr && op.replay != &replay_of_a_reader_of_a_gather) {
            op.replay_of_the_reader = op.replay;
            op.replay = &replay_of_a_reader_of_a_gather;
      }
      if (op.replay_at_rows != nullptr && op.replay_at_rows != &replay_at_rows_of_a_reader_of_a_gather) {
            op.replay_at_rows_of_the_reader = op.replay_at_rows;
            op.replay_at_rows = &replay_at_rows_of_a_reader_of_a_gather;
      }
      if (op.replay_at_rows_of != nullptr) op.replay_at_rows_of = op.replay;

}
//// (the model's own index read where it is, never copied; one Stan made for the call kept by the operation: moved
//// when Stan hands it over, else copied into the operation's own, its storage kept)
inline var_vector gathered_column(const operand& source,
                                  const operand& index,
                                  const long k) {

      operation& op = state_of_this_thread().pool[k];
      op.name = static_cast<int>(::nico::chunked_var::call::of_an_index);
      op.propto = false;
      op.reads_the_nuisance_block = false;
      op.gathers = true;
      op.source = 0;
      op.source_rows_of = &rows_of_an_index;
      op.folds = false;
      op.selects_one_row = false;
      op.scans = false;
      op.rows = nullptr;
      op.n_operands = 2;
      op.operands[0] = source;
      bind_a_read_of_the_nuisance_block(op.operands[0]);
      op.operands[1] = index;
      op.R = index.rows;
      op.one_piece = !rows_are_cut(op.R);
      op.whole = nullptr;
      op.part = nullptr;
      op.forward = &kernel_of_one_operand<values_of_an_index>::forward;
      op.reverse = &kernel_of_one_operand<values_of_an_index>::reverse;
      op.replay = &replay_of_a_gather;
      //// (its kept values copied in place of its gather only from a source larger than a closing's chunk of
      ////  numbers: a gather from one the cache holds costs less than the copy)
      op.forward_only_reads_its_operands = source.rows > numbers_of_one_chunk();
      size_the_workspace(op, 0, 0);
      var_vector out;
      storage_of(out).nico_hold(static_cast<std::uintptr_t>(k + 1), op.R);
      return out;

}
inline void rows_of_a_group_index(operation& op,
                                  const long b,
                                  const long n) {

      const int* index = op.operands[1].integers;
      const long groups = op.operands[0].rows;
      //// (one pass: each row of the source and the smallest and largest index; Stan's own check of each index
      //// only when one of the chunk's is outside 1 to the number of groups, before any row is read)
      long* source = op.rows_of_the_source;
      int smallest = std::numeric_limits<int>::max();
      int largest = std::numeric_limits<int>::min();
      if (op.rows == nullptr) {
            for (long i = 0; i < n; i++) {
                  const int g = index[b + i];
                  smallest = std::min(smallest, g);
                  largest = std::max(largest, g);
                  source[i] = g - 1;
            }
      } else {
            for (long i = 0; i < n; i++) {
                  const int g = index[op.rows[i]];
                  smallest = std::min(smallest, g);
                  largest = std::max(largest, g);
                  source[i] = g - 1;
            }
      }
      if (n > 0 && (smallest < 1 || largest > groups)) {
            for (long i = 0; i < n; i++) {
                  const long row = op.rows == nullptr ? b + i : op.rows[i];
                  stan::math::check_bounded("nico_bernoulli_logit_glm_w_coeffs_by_grp_lpmf",
                                            "Group indices", index[row], 1, groups);
            }
      }

}
inline operand connect_a_group_gather(const operand& source,
                                      const operand& index) {

      const long k = next_operation();
      const var_vector gathered = gathered_column(source, index, k);
      state_of_this_thread().pool[k].source_rows_of = &rows_of_a_group_index;
      operand out;
      out.kind = held_operation;
      out.operation = k;
      out.rows = index.rows;
      return out;

}
inline void connect_the_grouped_glm_predictor(operand* operands) {

      const operand x = operands[1];
      const operand group = operands[2];
      const operand alpha = operands[3];
      const operand coefficients = operands[4];
      operand predictor = is_one(alpha) ? alpha : connect_a_group_gather(alpha, group);
      for (long j = 0; j < x.cols; j++) {
            operand column = coefficients;
            column.cols = 1;
            if (coefficients.kind == held_columns) {
                  const auto& storage = *static_cast<const var_matrix_storage*>(coefficients.object);
                  column.kind = held_operation;
                  column.operation = static_cast<long>(storage.nico_operation_of_the_column(j)) - 1;
                  column.object = nullptr;
                  bind_a_read_of_the_nuisance_block(column);
            } else {
                  if (column.vars != nullptr) column.vars += j * coefficients.leading;
                  if (column.numbers != nullptr) column.numbers += j * coefficients.leading;
                  if (column.adjoints != nullptr) column.adjoints += j * coefficients.leading;
            }
            const operand coefficient = connect_a_group_gather(column, group);
            operand design = x;
            design.cols = 1;
            design.numbers += j * x.leading;
            operand term;
            term.kind = held_operation;
            term.operation = connect_two_operands(design, coefficient, x.rows, true);
            term.rows = x.rows;
            predictor.operation = connect_two_operands(predictor, term, x.rows, false);
            predictor.kind = held_operation;
            predictor.rows = x.rows;
      }
      if (is_one(predictor)) {
            const operand zero;
            predictor.operation = connect_two_operands(predictor, zero, x.rows, false);
            predictor.kind = held_operation;
            predictor.rows = x.rows;
      }
      operands[1] = predictor;
      operands[3] = operand();
      operands[4] = operand();
      operands[4].number = coefficients.rows;

}

template <typename V, typename Y, typename I>
inline bool write_a_vector_index(V& x,
                                  const Y& y,
                                  const I& index,
                                  const char* name);

struct int_span_for_index {
      const int* ptr = nullptr;
      std::size_t len = 0;
      bool is_view = false;
      const int* data() const noexcept { return ptr; }
      std::size_t size() const noexcept { return len; }
      int operator[](const std::size_t i) const noexcept { return ptr[i]; }
      bool views() const noexcept { return is_view; }
};

template <typename V, typename I>
inline var_vector gather_by_an_index(const V& v,
                                     I&& index) {

      const long R = static_cast<long>(index.size());
      if (R <= 0) return var_vector(0);
      state_of_the_thread& st = state_of_this_thread();
      if (st.inside == 0 && chunking_is_on() && evaluation_runs()
          && (element_is_the_engines(v) || rows_are_cut(R))) {
            operand source;
            (void)bind(source, v);
            bool idx_views = false;
            if constexpr (views_the_model_s_index<std::decay_t<I>>::value) {
                  idx_views = index.views();
            }
            const int* ints = idx_views ? index.data() : integers_kept_once(index, R);

            //// (1. Unwrap gather-of-gather: gather(gather(base, idx1), idx2) -> gather(base, idx1[idx2]))
            int depth_guard = 0;
            while (depth_guard < 8 && source.kind == held_operation && source.operation >= 0
                   && source.operation < st.taken && source.stride == 1 && source.positions == nullptr) {
                  const operation& gop = st.pool[source.operation];
                  if (gop.source_rows_of == &rows_of_an_index && gop.n_operands == 2
                      && !gop.concatenates && gop.multi_sources == 0
                      && gop.operands[0].positions == nullptr && gop.operands[1].integers != nullptr) {
                        const int* const idx1 = gop.operands[1].integers;
                        const long r1 = gop.R;
                        int* comp = static_cast<int*>(
                            carve_for_the_kept_indices(static_cast<std::size_t>(R) * sizeof(int)));
                        bool ok = true;
                        for (long i = 0; i < R; i++) {
                              const long p = static_cast<long>(ints[i]) - 1L;
                              if (p < 0 || p >= r1) {
                                    ok = false;
                                    break;
                              }
                              comp[i] = idx1[p];
                        }
                        if (!ok) break;
                        ints = integers_kept_once(
                            int_span_for_index{comp, static_cast<std::size_t>(R), false}, R);
                        source = gop.operands[0];
                        ++depth_guard;
                        continue;
                  }
                  break;
            }

            //// (2. Unwrap gather of an N-row indexed write onto a scalar broadcast: bypass the N-row write)
            if (source.kind == held_operation && source.operation >= 0 && source.operation < st.taken
                && source.stride == 1 && source.positions == nullptr) {
                  const operation& wop = st.pool[source.operation];
                  if (wop.source_rows_of == &rows_of_an_indexed_write && wop.winning_row == 0
                      && wop.n_operands == 3 && wop.operands[2].object != nullptr) {
                        operand scalar_base;
                        bool has_scalar_base = false;
                        if (is_one(wop.operands[0])) {
                              scalar_base = wop.operands[0];
                              has_scalar_base = true;
                        } else if (wop.operands[0].kind == held_operation
                                   && wop.operands[0].operation >= 0
                                   && wop.operands[0].operation < st.taken) {
                              const operation& bop = st.pool[wop.operands[0].operation];
                              if (bop.name == static_cast<int>(::nico::chunked_var::call::of_multiply) && bop.n_operands == 2
                                  && is_one(bop.operands[0]) && bop.operands[1].kind == one_number
                                  && bop.operands[1].number == 1.0 && bop.chain == nullptr
                                  && !bop.gathers && !bop.concatenates && bop.multi_sources == 0
                                  && !bop.scans && !bop.folds && !bop.selects_one_row
                                  && bop.recurrence < 0 && bop.connected_closing == nullptr) {
                                    scalar_base = bop.operands[0];
                                    has_scalar_base = true;
                              }
                        }
                        const operand repl_op = wop.operands[1];
                        if (has_scalar_base
                            && (repl_op.kind == held_operation || repl_op.kind == cut_numbers_with_adjoints)
                            && repl_op.operation >= 0 && repl_op.stride == 1
                            && repl_op.positions == nullptr) {
                              const auto& mapping = *static_cast<const rows_of_a_write*>(wop.operands[2].object);
                              int* sub_src = static_cast<int*>(
                                  carve_for_the_kept_indices(static_cast<std::size_t>(R) * sizeof(int)));
                              int* sub_dst = static_cast<int*>(
                                  carve_for_the_kept_indices(static_cast<std::size_t>(R) * sizeof(int)));
                              bool r_nondec = true;
                              for (long i = 1; i < R; i++) {
                                    if (ints[i] < ints[i - 1]) {
                                          r_nondec = false;
                                          break;
                                    }
                              }
                              long H = 0;
                              if (r_nondec && mapping.increasing != nullptr) {
                                    long p = 0;
                                    const long msize = mapping.size;
                                    const int* const minc = mapping.increasing;
                                    for (long i = 0; i < R; i++) {
                                          const int target = ints[i];
                                          while (p < msize && minc[p] < target) ++p;
                                          if (p < msize && minc[p] == target) {
                                                sub_src[H] = static_cast<int>(p + 1L);
                                                sub_dst[H] = static_cast<int>(i + 1L);
                                                ++H;
                                          }
                                    }
                              } else {
                                    for (long i = 0; i < R; i++) {
                                          long src_pos = 0;
                                          if (mapping.find(static_cast<long>(ints[i]) - 1L, src_pos)) {
                                                sub_src[H] = static_cast<int>(src_pos + 1L);
                                                sub_dst[H] = static_cast<int>(i + 1L);
                                                ++H;
                                          }
                                    }
                              }
                              if (H == 0) {
                                    operand one_op;
                                    one_op.number = 1.0;
                                    const long bk = connect_two_operands(scalar_base, one_op, R, true);
                                    var_vector z_out;
                                    storage_of(z_out).nico_hold(static_cast<std::uintptr_t>(bk + 1), R);
                                    return z_out;
                              }
                              const int* kept_src = integers_kept_once(
                                  int_span_for_index{sub_src, static_cast<std::size_t>(H), false}, H);
                              var_vector repl_vec;
                              storage_of(repl_vec).nico_hold(
                                  static_cast<std::uintptr_t>(repl_op.operation + 1), repl_op.rows);
                              if (H == R) {
                                    return gather_by_an_index(
                                        repl_vec,
                                        int_span_for_index{kept_src, static_cast<std::size_t>(R), true});
                              }
                              const int* kept_dst = integers_kept_once(
                                  int_span_for_index{sub_dst, static_cast<std::size_t>(H), false}, H);
                              var_vector hits_vec = gather_by_an_index(
                                  repl_vec, int_span_for_index{kept_src, static_cast<std::size_t>(H), true});
                              operand one_op;
                              one_op.number = 1.0;
                              const long bk = connect_two_operands(scalar_base, one_op, R, true);
                              var_vector base_vec;
                              storage_of(base_vec).nico_hold(static_cast<std::uintptr_t>(bk + 1), R);
                              if (write_a_vector_index(
                                      base_vec, hits_vec,
                                      int_span_for_index{kept_dst, static_cast<std::size_t>(H), true},
                                      "gather_of_write")) {
                                    return base_vec;
                              }
                        }
                  }
            }

            //// (3. Contiguous slice / identity index -> zero-gather affine view or identity)
            if ((source.kind == held_operation || source.kind == cut_numbers_with_adjoints)
                && source.operation >= 0 && source.stride == 1 && source.positions == nullptr) {
                  const int first_1b = ints[0];
                  if (first_1b >= 1 && (static_cast<long>(first_1b) - 1L) + R <= source.rows) {
                        bool contig = true;
                        for (long i = 1; i < R; i++) {
                              if (ints[i] != first_1b + static_cast<int>(i)) {
                                    contig = false;
                                    break;
                              }
                        }
                        if (contig) {
                              const bool full_op_view
                                  = (source.kind == held_operation)
                                    || (source.kind == cut_numbers_with_adjoints
                                        && source.numbers == st.pool[source.operation].nuisance_values
                                        && source.stride == st.pool[source.operation].nuisance_stride
                                        && R == st.pool[source.operation].R);
                              if (first_1b == 1 && R == source.rows && full_op_view) {
                                    var_vector id_out;
                                    operation_is_shared(static_cast<std::uintptr_t>(source.operation + 1));
                                    storage_of(id_out).nico_hold(
                                        static_cast<std::uintptr_t>(source.operation + 1), R);
                                    return id_out;
                              }
                              operand sliced = range_of_an_operand(
                                  source, static_cast<long>(first_1b) - 1L, R, 1L);
                              var_vector sl_out;
                              operation_is_shared(static_cast<std::uintptr_t>(sliced.operation + 1));
                              storage_of(sl_out).nico_hold(
                                  static_cast<std::uintptr_t>(sliced.operation + 1), R);
                              return sl_out;
                        }
                  }
            }

            //// (4. Per-evaluation CSE for identical (source_op, numbers, integers_ptr, R) gathers)
            const bool can_cse
                = (source.kind == held_operation || source.kind == cut_numbers_with_adjoints)
                  && source.operation >= 0 && source.stride == 1 && source.positions == nullptr;
            std::size_t cse_slot = 0;
            if (can_cse) {
                  tail_row_fold_state& aux = tail_row_fold();
                  const std::uintptr_t h
                      = (static_cast<std::uintptr_t>(source.operation) * 11400714819323198485ULL)
                      ^ (reinterpret_cast<std::uintptr_t>(source.numbers) >> 3)
                      ^ (reinterpret_cast<std::uintptr_t>(ints) >> 3)
                      ^ (static_cast<std::uintptr_t>(R) * 0x9E3779B97F4A7C15ULL);
                  cse_slot = static_cast<std::size_t>((h >> 12) ^ h) & (aux.gather_cse.size() - 1U);
                  for (std::size_t probe = 0; probe < 2U; probe++) {
                        const auto& e = aux.gather_cse[(cse_slot + probe) & (aux.gather_cse.size() - 1U)];
                        if (e.evaluation == st.evaluations && e.src_op == source.operation
                            && e.numbers == source.numbers && e.integers == ints && e.rows == R
                            && e.gather_op >= 0 && e.gather_op < st.taken) {
                              var_vector cse_out;
                              operation_is_shared(static_cast<std::uintptr_t>(e.gather_op + 1));
                              storage_of(cse_out).nico_hold(
                                  static_cast<std::uintptr_t>(e.gather_op + 1), R);
                              return cse_out;
                        }
                  }
            }

            operand rows;
            rows.kind = cut_integers;
            rows.rows = R;
            rows.leading = R;
            const long k = next_operation();
            rows.integers = ints;
            var_vector res = gathered_column(source, rows, k);
            if (can_cse) {
                  tail_row_fold_state& aux = tail_row_fold();
                  std::size_t dst_slot = cse_slot;
                  if (aux.gather_cse[dst_slot].evaluation == st.evaluations) {
                        dst_slot = (cse_slot + 1U) & (aux.gather_cse.size() - 1U);
                  }
                  aux.gather_cse[dst_slot] = tail_row_fold_state::gather_cse_entry{
                      st.evaluations, source.operation, source.numbers, ints, R, k};
            }
            return res;
      }
      //// (while an evaluation runs, the R vars chosen are copied into the store made once and read there by the vector
      ////  returned, nico_view; never v's own storage. Before sampling, Stan's own copy below)
      if (evaluation_runs()) {
            stan::math::var_value<double>* const kept_of_v = vars_kept_for_a_read(R);
            for (long i = 0; i < R; i++) {
                  new (&kept_of_v[i]) stan::math::var_value<double>(v.coeff(index[i] - 1));
            }
            var_vector viewed_of_v;
            storage_of(viewed_of_v).nico_view(kept_of_v, R);
            return viewed_of_v;
      }
      var_vector out(R);
      stan::math::var* const dst = out.data();
      if constexpr (has_direct_access<std::decay_t<V>>::value) {
            if (v.innerStride() == 1) {
                  const stan::math::var* const src = v.data();
                  for (long i = 0; i < R; i++) dst[i] = src[index[i] - 1];
                  return out;
            }
      }
      for (long i = 0; i < R; i++) dst[i] = v.coeff(index[i] - 1);
      return out;

}

template <typename I>
inline std::vector<stan::math::var_value<double>> array_by_an_index(
    const std::vector<stan::math::var_value<double>>& x,
    I&& index,
    const char* name) {

      const long count = static_cast<long>(index.size());
      if (count == 0) return {};
      const auto validate = [&](const long b, const long n) {

            for (long j = 0; j < n; j++) {
                  stan::math::check_range("array[..., ...] index", name, x.size(), index[b + j]);
            }

      };
      for_each_chunk(count, validate);
      Eigen::Matrix<stan::math::var_value<double>, -1, 1> source;
      if (is_a_nuisance_array(x)) {
            storage_of(source).nico_hold_nuisance(nuisance_position_of_array(x), static_cast<long>(x.size()));
      } else if (is_a_held_op_array(x)) {
            storage_of(source).nico_hold(operation_of_a_held_array(x), static_cast<long>(x.size()));
      } else {
            const long xn = static_cast<long>(x.size());
            if (xn > 0 && vars_are_deserializer_parameters(x.data(), xn)) {
                  storage_of(source).nico_view(x.data(), xn);
            } else {
                  stan::math::var* const kept = vars_kept_for_a_read(xn);
                  for (long i = 0; i < xn; i++) new (&kept[i]) stan::math::var(x[static_cast<std::size_t>(i)]);
                  storage_of(source).nico_view(kept, xn);
            }
      }
      const auto result = gather_by_an_index(source, std::forward<I>(index));
      return held_array_of(result);

}

////
//// ---- Stan's M[:, j] and M[:, j] = y on a matrix of held columns ---------------------------------------------------
////
enum gp_slot_kind : int {

      gp_slot_none = 0,
      gp_slot_cov = 1,
      gp_slot_chol = 2

};
struct gp_dist_cache {

      long N = 0;
      int D = 0;
      Eigen::Matrix<double, -1, -1> coords;
      Eigen::Matrix<double, -1, 1> dist_sq_low;

};
struct gp_shared_dist_registry {

      std::mutex mtx;
      std::deque<gp_dist_cache> entries;

};
inline gp_shared_dist_registry& gp_shared_dists() {

      static gp_shared_dist_registry reg;
      return reg;

}
struct gp_jitter_node {

      int mode = 0;
      stan::math::vari* scalar_vari = nullptr;
      stan::math::vari** vec_varis = nullptr;
      gp_jitter_node* next = nullptr;

};
struct gp_lr_rank1_node {

      double scale = 0.0;
      double inv_d_scale = 0.0;
      const double* g = nullptr;
      const double* u = nullptr;
      const double* diag = nullptr;
      gp_lr_rank1_node* next = nullptr;

};
struct gp_matrix_slot {

      long eval = -1;
      gp_slot_kind kind = gp_slot_none;
      long N = 0;
      int D = 0;
      long source_cov_slot = -1;
      long offdiag_owner_slot = -1;
      Eigen::Matrix<double, -1, 1> offdiag_k;
      Eigen::Matrix<double, -1, 1> work_low;
      long work_low_N = 0;
      int work_low_D = 0;
      Eigen::Matrix<double, -1, 1> work_low_coords;
      Eigen::Matrix<double, -1, 1> diag_vec;
      double diag_val = 0.0;
      bool has_diag_vec = false;
      bool offdiag_ready = false;
      bool L_adj_initialized = false;
      //// (a contribution of the diagonal alone to L_adj, held until the lower triangle has been written)
      const double* held_diagonal_of_L_adj = nullptr;
      double mnc_adj = 0.0;
      const double* mnc_u = nullptr;
      const double* mnc_g = nullptr;
      gp_lr_rank1_node* rank1_head = nullptr;
      stan::math::vari** materialized_tri_varis = nullptr;
      //// (their numbers taken from the one workspace of the chain)
      ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1,-1> mat;
      ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1,-1> L_adj;
      ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1,1> work;
      ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1,-1> coords;
      const double* cached_dist_sq_low = nullptr;
      double sigma_val = 0.0;
      stan::math::vari* sigma_vari = nullptr;
      bool ard_length_scale = false;
      double ls_scalar_val = 1.0;
      stan::math::vari* ls_scalar_vari = nullptr;
      ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1,1> ls_vec_val;
      stan::math::vari** ls_vec_varis = nullptr;
      gp_jitter_node* jitter_head = nullptr;
      stan::math::vari** diag_varis = nullptr;
      stan::math::vari** plain_A_varis = nullptr;
      //// (a factor made from the expansion of its kernel: its rank, sigma and l, and on the arena U^T (r x N),
      ////  the points less their middle, the jitter, and the factor C of M = I + U^T D^-1 U)
      long lr_rank = 0;
      bool lr_mat_initialized = false;
      double lr_sigma = 0.0;
      double lr_ls = 1.0;
      const double* lr_Ut = nullptr;
      const double* lr_t = nullptr;
      const double* lr_delta = nullptr;
      const double* lr_C = nullptr;
      //// (and for the reverse of any reader: W^T (r x N), d, the factors C_j every lr_seg rows)
      const double* lr_Wt = nullptr;
      const double* lr_d = nullptr;
      const double* lr_ckpt = nullptr;
      long lr_seg = 0;
      //// (cut MN1: the readers of a covariance in this evaluation; a second is a named stop, since stock runs the
      ////  covariance's reverse once on the sum of its readers' adjoints)
      long readers_of_the_covariance = 0;
      long direct_G_slot = -1;
      bool upper_holds_cov_k = false;
      //// (GEN-6: 2D row-major tile-packed lower-triangular factor & reverse gradient storage)
      long tile_B = 0;
      long tile_T = 0;
      bool tiled_L_ready = false;
      bool tiled_mat_unpacked = false;
      bool sensitivities_fused_done = false;
      ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1, 1> L_tiles;
      ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1, 1> G_tiles;

};
struct gp_lt_mv_slot {

      long eval = -1;
      long chol_slot = -1;
      long N = 0;
      //// (their numbers taken from the one workspace of the chain)
      ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1,1> z_val;
      ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1,1> f_vals;
      ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1,1> f_adj;
      ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1,1> tmp_z_adj;
      stan::math::vari** z_varis = nullptr;
      double* z_adjoints = nullptr;
      stan::math::vari** replay_varis = nullptr;
      int mode = 0;

};
struct gp_chol_thread_state {

      long used_slots = 0;
      long used_mv_slots = 0;
      std::vector<gp_matrix_slot> slots;
      std::vector<gp_lt_mv_slot> mv_slots;
      std::vector<const gp_dist_cache*> dist_refs;

};
inline constexpr off_tls_ptr_proxy<gp_chol_thread_state, &off_tls_aux_tables::gp_chol>
    gp_chol_of_this_thread{};
inline gp_chol_thread_state& gp_chol_state() {

      if (gp_chol_of_this_thread == nullptr) {
            gp_chol_of_this_thread = new gp_chol_thread_state;
            gp_chol_of_this_thread->slots.resize(16);
            gp_chol_of_this_thread->mv_slots.resize(16);
            gp_chol_of_this_thread->dist_refs.reserve(32);
      }
      return *gp_chol_of_this_thread;

}
inline void gp_chol_reset_for_evaluation() {

      if (gp_chol_of_this_thread == nullptr) return;
      gp_chol_of_this_thread->used_slots = 0;
      gp_chol_of_this_thread->used_mv_slots = 0;

}
inline long alloc_gp_matrix_slot(const long N) {

      gp_chol_thread_state& st = gp_chol_state();
      const long idx = st.used_slots++;
      //// (the slots are made by the sizing gradients before the seal; one more after it is an error naming it)
      if ((static_cast<std::size_t>(idx) >= st.slots.size())
          && ::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
            throw std::runtime_error("auto-chunking: a GP matrix slot of the engine was asked for during sampling,"
                                     " outside the workspace of the chain made once before sampling");
      }
      if (static_cast<std::size_t>(idx) >= st.slots.size()) {
            st.slots.resize(static_cast<std::size_t>(idx + 8));
      }
      gp_matrix_slot& slot = st.slots[static_cast<std::size_t>(idx)];
      slot.eval = state_of_this_thread().evaluations;
      slot.kind = gp_slot_none;
      slot.N = N;
      slot.D = 0;
      slot.source_cov_slot = -1;
      slot.offdiag_owner_slot = idx;
      slot.diag_val = 0.0;
      slot.has_diag_vec = false;
      slot.offdiag_ready = false;
      slot.L_adj_initialized = false;
      slot.held_diagonal_of_L_adj = nullptr;
      slot.mnc_adj = 0.0;
      slot.mnc_u = nullptr;
      slot.mnc_g = nullptr;
      slot.rank1_head = nullptr;
      slot.materialized_tri_varis = nullptr;
      slot.cached_dist_sq_low = nullptr;
      slot.sigma_val = 0.0;
      slot.sigma_vari = nullptr;
      slot.ard_length_scale = false;
      slot.ls_scalar_val = 1.0;
      slot.ls_scalar_vari = nullptr;
      slot.ls_vec_varis = nullptr;
      slot.jitter_head = nullptr;
      slot.diag_varis = nullptr;
      slot.plain_A_varis = nullptr;
      slot.lr_rank = 0;
      slot.lr_mat_initialized = false;
      slot.lr_Ut = nullptr;
      slot.lr_t = nullptr;
      slot.lr_delta = nullptr;
      slot.lr_C = nullptr;
      slot.lr_Wt = nullptr;
      slot.lr_d = nullptr;
      slot.lr_ckpt = nullptr;
      slot.lr_seg = 0;
      slot.readers_of_the_covariance = 0;
      slot.direct_G_slot = -1;
      slot.upper_holds_cov_k = false;
      slot.tile_B = 0;
      slot.tile_T = 0;
      slot.tiled_L_ready = false;
      slot.tiled_mat_unpacked = false;
      slot.sensitivities_fused_done = false;
      return idx;

}
inline const gp_matrix_slot& gp_offdiag_owner(const gp_chol_thread_state& st,
                                              const gp_matrix_slot& slot) {

      const long idx = slot.offdiag_owner_slot;
      if (idx >= 0 && static_cast<std::size_t>(idx) < st.slots.size()) {
            return st.slots[static_cast<std::size_t>(idx)];
      }
      return slot;

}
inline gp_matrix_slot& gp_offdiag_owner_mut(gp_chol_thread_state& st,
                                            gp_matrix_slot& slot) {

      const long idx = slot.offdiag_owner_slot;
      if (idx >= 0 && static_cast<std::size_t>(idx) < st.slots.size()) {
            return st.slots[static_cast<std::size_t>(idx)];
      }
      return slot;

}
template <typename VectorOfNumbers>
inline void gp_resize_persistent_vec(VectorOfNumbers& v,
                                     const long n) {

      if (v.size() == n) return;
      //// (sized by the sizing gradients before the seal; a new size after it is an error naming it)
      if (::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
            throw std::runtime_error("auto-chunking: a GP vector of the engine asked for "
                                     + std::to_string(n)
                                     + " elements during sampling, outside the workspace of the chain made once"
                                     + " before sampling (sealed at "
                                     + std::to_string(v.size())
                                     + ")");
      }
      state_of_the_thread& st = state_of_this_thread();
      const long saved = st.stan_bodies;
      st.stan_bodies = 0;
      v.resize(n);
      st.stan_bodies = saved;

}
#ifdef NICO_HAND_WRITTEN_SIMD
#define NICO_HAND_WRITTEN_SIMD_PART 4
#include "../../NicoSIMD/hand_written_SIMD_of_the_auto_chunking_engine.hpp"
#undef NICO_HAND_WRITTEN_SIMD_PART
#else
//// ---- the GP kernel's sigma_sq * exp(dsq * neg_half_inv_l2): std::exp at every element (the version 4 at a
//// time, with its tables, is part 4 of NicoSIMD's hand_written_SIMD_of_the_auto_chunking_engine.hpp)
inline void gp_scaled_exp_0ulp(double* const dst,
                               const double* const dsq,
                               const long M,
                               const double neg_half_inv_l2,
                               const double sigma_sq) {

      for (long p = 0; p < M; p++) dst[p] = sigma_sq * std::exp(dsq[p] * neg_half_inv_l2);

}
#endif
inline bool gp_has_sq_dist_source(const gp_matrix_slot& owner) {

      if (owner.cached_dist_sq_low != nullptr) return true;
      return (owner.work_low_D > 0)
             && (owner.work_low_N == owner.N)
             && (owner.work_low_coords.size() == owner.N * static_cast<long>(owner.work_low_D));

}
inline double gp_sq_dist_of_pair(const gp_matrix_slot& owner,
                                 const long i,
                                 const long j) {

      if (owner.cached_dist_sq_low != nullptr) {
            const long lo = (i < j) ? i : j;
            const long hi = (i < j) ? j : i;
            const long pos = lo * (owner.N - 1L) - (lo * (lo - 1L)) / 2L + (hi - lo - 1L);
            return owner.cached_dist_sq_low[pos];
      }
      const int D = owner.work_low_D;
      const double* const wc = owner.work_low_coords.data();
      if (D == 1) {
            const double diff = wc[i] - wc[j];
            return diff * diff;
      }
      if (D == 2) {
            const double d0 = wc[i * 2L] - wc[j * 2L];
            const double d1 = wc[i * 2L + 1L] - wc[j * 2L + 1L];
            return d0 * d0 + d1 * d1;
      }
      double s = 0.0;
      const double* const wi = wc + i * static_cast<long>(D);
      const double* const wj = wc + j * static_cast<long>(D);
      for (int d = 0; d < D; d++) {
            const double diff = wi[d] - wj[d];
            s += diff * diff;
      }
      return s;

}
inline long gp_tile_index(const long ti,
                          const long tj) {

      return (ti * (ti + 1L)) / 2L + tj;

}
inline long gp_tile_storage_elems(const long N,
                                  const long B) {

      if (N <= 0L || B <= 0L) return 0L;
      const long T = (N + B - 1L) / B;
      return ((T * (T + 1L)) / 2L) * B * B;

}
inline long gp_tile_max_storage_elems(const long N) {

      if (N <= 0L) return 0L;
      const long b32 = (N < 32L) ? N : 32L;
      const long b48 = (N < 48L) ? N : 48L;
      const long b64 = (N < 64L) ? N : 64L;
      const long b128 = (N < 128L) ? N : 128L;
      long m = gp_tile_storage_elems(N, b32);
      const long m48 = gp_tile_storage_elems(N, b48);
      if (m48 > m) m = m48;
      const long m64 = gp_tile_storage_elems(N, b64);
      if (m64 > m) m = m64;
      const long m128 = gp_tile_storage_elems(N, b128);
      if (m128 > m) m = m128;
      return m;

}
inline void gp_ensure_tile_buf(::nico::made_once_per_chain::matrix_of_the_workspace<double, -1, 1>& buf,
                               const long N,
                               const long need) {

      if (buf.size() >= need) return;
      const long cap = gp_tile_max_storage_elems(N);
      const long target = (cap > need) ? cap : need;
      if (::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
            throw std::runtime_error("auto-chunking: a GP tiled matrix buffer asked for "
                                     + std::to_string(need)
                                     + " elements during sampling, outside the workspace of the chain made once"
                                     + " before sampling (sealed at "
                                     + std::to_string(buf.size())
                                     + ")");
      }
      gp_resize_persistent_vec(buf, target);

}
inline void gp_ensure_tile_work(gp_matrix_slot& chol,
                                const long N) {

      if (N <= 0L) return;
      const long max_B = (N < 128L) ? N : 128L;
      const long need = max_B * max_B + 2L * N * max_B;
      if (chol.work.size() >= need) return;
      if (::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
            throw std::runtime_error("auto-chunking: a GP tile scratch buffer asked for "
                                     + std::to_string(need)
                                     + " elements during sampling, outside the workspace of the chain made once"
                                     + " before sampling (sealed at "
                                     + std::to_string(chol.work.size())
                                     + ")");
      }
      gp_resize_persistent_vec(chol.work, need);

}
inline void ensure_gp_offdiag_k(gp_matrix_slot& owner) {

      if (owner.offdiag_ready) return;
      const long N = owner.N;
      const long M = N * (N - 1) / 2;
      gp_resize_persistent_vec(owner.offdiag_k, M);
      if (M > 0) {
            const double sigma_sq = owner.sigma_val * owner.sigma_val;
            const double neg_half_inv_l2
                = -0.5 / (owner.ls_scalar_val * owner.ls_scalar_val);
            if (owner.cached_dist_sq_low != nullptr) {
                  gp_scaled_exp_0ulp(owner.offdiag_k.data(), owner.cached_dist_sq_low, M, neg_half_inv_l2, sigma_sq);
            } else if (gp_has_sq_dist_source(owner)) {
                  double* const dst = owner.offdiag_k.data();
                  long pos = 0;
                  for (long j = 0; j < N - 1; j++) {
                        for (long i = j + 1; i < N; i++) {
                              dst[pos] = sigma_sq * std::exp(gp_sq_dist_of_pair(owner, i, j) * neg_half_inv_l2);
                              pos += 1;
                        }
                  }
            }
      }
      owner.offdiag_ready = true;

}
inline long alloc_gp_mv_slot(const long N,
                             const long chol_slot) {

      gp_chol_thread_state& st = gp_chol_state();
      const long idx = st.used_mv_slots++;
      //// (the slots are made by the sizing gradients before the seal; one more after it is an error naming it)
      if ((static_cast<std::size_t>(idx) >= st.mv_slots.size())
          && ::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
            throw std::runtime_error("auto-chunking: a GP multivariate slot of the engine was asked for during"
                                     " sampling, outside the workspace of the chain made once before sampling");
      }
      if (static_cast<std::size_t>(idx) >= st.mv_slots.size()) {
            st.mv_slots.resize(static_cast<std::size_t>(idx + 8));
      }
      gp_lt_mv_slot& mv = st.mv_slots[static_cast<std::size_t>(idx)];
      mv.eval = state_of_this_thread().evaluations;
      mv.chol_slot = chol_slot;
      mv.N = N;
      gp_resize_persistent_vec(mv.z_val, N);
      gp_resize_persistent_vec(mv.f_vals, N);
      gp_resize_persistent_vec(mv.f_adj, N);
      mv.f_adj.setZero();
      gp_resize_persistent_vec(mv.tmp_z_adj, N);
      mv.z_varis = nullptr;
      mv.z_adjoints = nullptr;
      mv.replay_varis = nullptr;
      mv.mode = 0;
      return idx;

}
inline long gp_matrix_slot_index(const var_matrix_storage& s,
                                 const Eigen::Index rows,
                                 const Eigen::Index cols) {

      if (!s.nico_in_columns() || rows <= 0 || cols <= 0 || rows != cols) return -1;
      const std::uintptr_t tag = s.nico_operation_of_the_column(0);
      if ((tag & gp_matrix_tag_bit) == 0) return -1;
      const long idx = static_cast<long>(tag & (gp_matrix_tag_bit - 1)) - 1;
      if (gp_chol_of_this_thread == nullptr) return -1;
      const gp_chol_thread_state& st = *gp_chol_of_this_thread;
      if (idx < 0 || idx >= st.used_slots) return -1;
      const gp_matrix_slot& slot = st.slots[static_cast<std::size_t>(idx)];
      if (slot.eval != state_of_this_thread().evaluations || slot.N != rows) return -1;
      return idx;

}
inline void tag_var_matrix_with_gp_slot(var_matrix& out,
                                        const long N,
                                        const long slot_idx) {

      auto& storage = reinterpret_cast<var_matrix_storage&>(out);
      storage.nico_wait(N, N);
      storage.nico_hold_the_column(
          0, gp_matrix_tag_bit | static_cast<std::uintptr_t>(slot_idx + 1));

}
inline void ensure_gp_chol_mat(gp_matrix_slot& chol);
inline void check_finite_gp_matrix(const char* function,
                                   const char* name,
                                   const var_matrix_storage& s,
                                   const Eigen::Index rows,
                                   const Eigen::Index cols) {

      const long idx = gp_matrix_slot_index(s, rows, cols);
      if (idx < 0) return;
      gp_chol_thread_state& st = gp_chol_state();
      gp_matrix_slot& slot = st.slots[static_cast<std::size_t>(idx)];
      const long N = slot.N;
      if (slot.kind == gp_slot_cov) {
            if (slot.has_diag_vec) {
                  for (long i = 0; i < N; i++) {
                        stan::math::check_finite(function, name, slot.diag_vec.coeff(i));
                  }
            } else {
                  stan::math::check_finite(function, name, slot.diag_val);
            }
            gp_matrix_slot& owner = gp_offdiag_owner_mut(st, slot);
            ensure_gp_offdiag_k(owner);
            const Eigen::Matrix<double, -1, 1>& ok = owner.offdiag_k;
            const long M = ok.size();
            for (long p = 0; p < M; p++) {
                  stan::math::check_finite(function, name, ok.coeff(p));
            }
      } else if (slot.tiled_L_ready) {
            const long B = slot.tile_B;
            const long T = slot.tile_T;
            const long B2 = B * B;
            const double* const lbase = slot.L_tiles.data();
            for (long tj = 0; tj < T; tj++) {
                  const long j0 = tj * B;
                  const long bj = (B < (N - j0)) ? B : (N - j0);
                  for (long ti = tj; ti < T; ti++) {
                        const long i0 = ti * B;
                        const long bi = (B < (N - i0)) ? B : (N - i0);
                        const double* const tptr = lbase + gp_tile_index(ti, tj) * B2;
                        for (long c = 0; c < bj; c++) {
                              const long r_start = (ti == tj) ? c : 0L;
                              const double* const col_p = tptr + c * bi;
                              for (long r = r_start; r < bi; r++) {
                                    stan::math::check_finite(function, name, col_p[r]);
                              }
                        }
                  }
            }
      } else {
            ensure_gp_chol_mat(slot);
            const Eigen::Matrix<double, -1, -1>& mat = slot.mat;
            for (Eigen::Index j = 0; j < cols; j++) {
                  for (Eigen::Index i = j; i < rows; i++) {
                        stan::math::check_finite(function, name, mat.coeff(i, j));
                  }
            }
      }

}
__attribute__((noinline)) inline void accumulate_gp_cov_sens_recompute(
    const long N,
    const Eigen::Matrix<double, -1, -1>& G,
    const double* const dsq_ptr,
    const double sigma_sq,
    const double ls_scalar_val,
    const bool need_sigma,
    const bool need_ls_scalar,
    double& adjsigma,
    double& adjl) {

      const double neg_half_inv_l2 = -0.5 / (ls_scalar_val * ls_scalar_val);
      //// (cut PB1: read only inside this call, so a number of the evaluation, given back with a loop chunk's window)
      double* const gk_buf = numbers_of_the_evaluation(256L);
      long pos = 0;
      for (long j = 0; j < N - 1; j++) {
            const long len = N - 1 - j;
            const double* const g_base = G.data() + (j + 1) + j * G.outerStride();
            for (long s = 0; s < len; s += 256L) {
                  const long sn = std::min(256L, len - s);
                  const ::Eigen::Map<const ::Eigen::Array<double, -1, 1>> g_sub(g_base + s, sn);
                  const ::Eigen::Map<const ::Eigen::Array<double, -1, 1>> dsq_sub(
                      dsq_ptr + pos + s, sn);
                  ::Eigen::Map<::Eigen::Array<double, -1, 1>> gk_sub(gk_buf, sn);
#ifdef NICO_HAND_WRITTEN_SIMD
                  gk_sub = g_sub * (sigma_sq * (dsq_sub * neg_half_inv_l2).exp());
#else
                  //// (the kernel's values as the forward makes them in an A1 / A2 build, one std::exp an element)
                  gp_scaled_exp_0ulp(gk_buf, dsq_ptr + pos + s, sn, neg_half_inv_l2, sigma_sq);
                  gk_sub *= g_sub;
#endif
                  if (need_sigma) adjsigma += gk_sub.sum();
                  if (need_ls_scalar) adjl += (gk_sub * dsq_sub).sum();
            }
            pos += len;
      }

}
inline void accumulate_gp_cov_sensitivities(gp_chol_thread_state& st,
                                            const gp_matrix_slot& cov_slot,
                                            const ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1,-1>& G,
                                            const double* const upper_k_mat,
                                            const long upper_k_ld) {

      const long N = cov_slot.N;
      double untouched_diag_sum = 0.0;
      if (cov_slot.diag_varis == nullptr) {
            untouched_diag_sum = G.diagonal().head(N).sum();
            for (const gp_jitter_node* jn = cov_slot.jitter_head; jn != nullptr; jn = jn->next) {
                  if (jn->mode == 1 && jn->scalar_vari != nullptr) {
                        jn->scalar_vari->adj_ += untouched_diag_sum;
                  } else if (jn->mode == 2 && jn->vec_varis != nullptr) {
                        for (long i = 0; i < N; i++) {
                              if (jn->vec_varis[i] != nullptr) jn->vec_varis[i]->adj_ += G.coeff(i, i);
                        }
                  }
            }
      } else {
            for (long i = 0; i < N; i++) {
                  stan::math::vari* const dv = cov_slot.diag_varis[i];
                  const double gi = G.coeff(i, i);
                  if (dv != nullptr) {
                        if (reinterpret_cast<std::uintptr_t>(dv) > 1) dv->adj_ += gi;
                  } else {
                        untouched_diag_sum += gi;
                        for (const gp_jitter_node* jn = cov_slot.jitter_head; jn != nullptr;
                             jn = jn->next) {
                              if (jn->mode == 1 && jn->scalar_vari != nullptr) {
                                    jn->scalar_vari->adj_ += gi;
                              } else if (jn->mode == 2 && jn->vec_varis != nullptr
                                         && jn->vec_varis[i] != nullptr) {
                                    jn->vec_varis[i]->adj_ += gi;
                              }
                        }
                  }
            }
      }
      const bool need_sigma = cov_slot.sigma_vari != nullptr;
      const bool need_ls_scalar
          = !cov_slot.ard_length_scale && cov_slot.ls_scalar_vari != nullptr;
      const bool need_ls_ard = cov_slot.ard_length_scale && cov_slot.ls_vec_varis != nullptr;
      if (!need_sigma && !need_ls_scalar && !need_ls_ard) return;
      const gp_matrix_slot& owner = gp_offdiag_owner(st, cov_slot);
      const double* const ok_ptr = owner.offdiag_ready ? owner.offdiag_k.data() : nullptr;
      const double sigma = cov_slot.sigma_val;
      const double sigma_sq = sigma * sigma;
      if (!cov_slot.ard_length_scale) {
#ifndef NICO_HAND_WRITTEN_SIMD
            //// (cut GQ1: a length scale that has an adjoint is stock's rev gp_exp_quad_cov, rev/fun/gp_exp_quad_cov.hpp,
            ////  its reverse line for line: pos over the lower triangle in its blocks of 10, prod_add = val adj,
            ////  adjl += prod_add sq_dist, adjsigma += prod_add; then the diagonal's sum of val adj as its own number,
            ////  added to adjsigma; then its two last lines. The column-major index of (i, j) in the caches is the
            ////  start of column j, j (N - 1) - j (j - 1) / 2, plus i - j - 1)
            if (need_ls_scalar) {
                  const double* const dsq = owner.cached_dist_sq_low;
                  const double l_val = cov_slot.ls_scalar_val;
                  const double neg_half_inv_l_sq = -0.5 / (l_val * l_val);
                  double adjl = 0.0;
                  double adjsigma = 0.0;
                  if (dsq != nullptr) {
                        constexpr long block_size = 10;
                        if (ok_ptr != nullptr) {
                              for (long jb = 0; jb < N; jb += block_size) {
                                    const long j_end = std::min(N, jb + block_size);
                                    for (long ib = jb; ib < N; ib += block_size) {
                                          const long i_end = std::min(N, ib + block_size);
                                          for (long j = jb; j < j_end; j++) {
                                                const long start_of_column = j * (N - 1) - (j * (j - 1)) / 2;
                                                for (long i = std::max(ib, j + 1); i < i_end; i++) {
                                                      const long q = start_of_column + (i - j - 1);
                                                      const double prod_add = ok_ptr[q] * G.coeff(i, j);
                                                      adjl += prod_add * dsq[q];
                                                      if (need_sigma) adjsigma += prod_add;
                                                }
                                          }
                                    }
                              }
                        } else if (upper_k_mat != nullptr) {
                              for (long jb = 0; jb < N; jb += block_size) {
                                    const long j_end = std::min(N, jb + block_size);
                                    for (long ib = jb; ib < N; ib += block_size) {
                                          const long i_end = std::min(N, ib + block_size);
                                          for (long j = jb; j < j_end; j++) {
                                                const long start_of_column = j * (N - 1) - (j * (j - 1)) / 2;
                                                for (long i = std::max(ib, j + 1); i < i_end; i++) {
                                                      const long q = start_of_column + (i - j - 1);
                                                      const double prod_add
                                                          = upper_k_mat[j + i * upper_k_ld] * G.coeff(i, j);
                                                      adjl += prod_add * dsq[q];
                                                      if (need_sigma) adjsigma += prod_add;
                                                }
                                          }
                                    }
                              }
                        } else {
                              for (long jb = 0; jb < N; jb += block_size) {
                                    const long j_end = std::min(N, jb + block_size);
                                    for (long ib = jb; ib < N; ib += block_size) {
                                          const long i_end = std::min(N, ib + block_size);
                                          for (long j = jb; j < j_end; j++) {
                                                const long start_of_column = j * (N - 1) - (j * (j - 1)) / 2;
                                                for (long i = std::max(ib, j + 1); i < i_end; i++) {
                                                      const long q = start_of_column + (i - j - 1);
                                                      const double val
                                                          = sigma_sq * std::exp(dsq[q] * neg_half_inv_l_sq);
                                                      const double prod_add = val * G.coeff(i, j);
                                                      adjl += prod_add * dsq[q];
                                                      if (need_sigma) adjsigma += prod_add;
                                                }
                                          }
                                    }
                              }
                        }
                  } else if (gp_has_sq_dist_source(owner)) {
                        constexpr long block_size = 10;
                        for (long jb = 0; jb < N; jb += block_size) {
                              const long j_end = std::min(N, jb + block_size);
                              for (long ib = jb; ib < N; ib += block_size) {
                                    const long i_end = std::min(N, ib + block_size);
                                    for (long j = jb; j < j_end; j++) {
                                          const long start_of_column = j * (N - 1) - (j * (j - 1)) / 2;
                                          for (long i = std::max(ib, j + 1); i < i_end; i++) {
                                                const double sq_d = gp_sq_dist_of_pair(owner, i, j);
                                                double val = 0.0;
                                                if (ok_ptr != nullptr) {
                                                      const long q = start_of_column + (i - j - 1);
                                                      val = ok_ptr[q];
                                                } else if (upper_k_mat != nullptr) {
                                                      val = upper_k_mat[j + i * upper_k_ld];
                                                } else {
                                                      val = sigma_sq * std::exp(sq_d * neg_half_inv_l_sq);
                                                }
                                                const double prod_add = val * G.coeff(i, j);
                                                adjl += prod_add * sq_d;
                                                if (need_sigma) adjsigma += prod_add;
                                          }
                                    }
                              }
                        }
                  }
                  if (need_sigma) {
                        double d = 0.0;
                        bool first_term = true;
                        for (long i = 0; i < N; i++) {
                              if (cov_slot.diag_varis != nullptr && cov_slot.diag_varis[i] != nullptr) continue;
                              const double t = sigma_sq * G.coeff(i, i);
                              if (first_term) {
                                    d = t;
                                    first_term = false;
                              } else {
                                    d += t;
                              }
                        }
                        adjsigma += d;
                        cov_slot.sigma_vari->adj_ += adjsigma * 2.0 / sigma;
                  }
                  cov_slot.ls_scalar_vari->adj_ += adjl / (l_val * l_val * l_val);
                  return;
            }
            //// (cut GQ1b: a length scale of data is prim's gp_exp_quad_cov, prim/fun/gp_exp_quad_cov.hpp: sigma_sq =
            ////  square(sigma) one node, every diagonal element that node, each lower (i, j) a product node of it by
            ////  exp(sq_dist neg_half_inv_l_sq) in the blocks of 10. Its reverse: the diagonal's adds into sigma_sq's
            ////  adjoint, j up; then the product nodes from the last made to the first, adj * bd; then square's line)
            if (need_sigma) {
                  const double* const dsq = owner.cached_dist_sq_low;
                  const double l_val = cov_slot.ls_scalar_val;
                  const double neg_half_inv_l_sq = -0.5 / (l_val * l_val);
                  double S = 0.0;
                  for (long j = 0; j < N; j++) {
                        if (cov_slot.diag_varis != nullptr && cov_slot.diag_varis[j] != nullptr) continue;
                        S += G.coeff(j, j);
                  }
                  if (dsq != nullptr) {
                        constexpr long block_size = 10;
                        const long last_block = ((N - 1) / block_size) * block_size;
                        for (long jb = last_block; jb >= 0; jb -= block_size) {
                              const long j_end = std::min(N, jb + block_size);
                              for (long ib = last_block; ib >= jb; ib -= block_size) {
                                    const long i_end = std::min(N, ib + block_size);
                                    for (long j = j_end - 1; j >= jb; j--) {
                                          const long start_of_column = j * (N - 1) - (j * (j - 1)) / 2;
                                          for (long i = i_end - 1; i >= std::max(ib, j + 1); i--) {
                                                const long q = start_of_column + (i - j - 1);
                                                S += G.coeff(i, j) * std::exp(dsq[q] * neg_half_inv_l_sq);
                                          }
                                    }
                              }
                        }
                  } else if (gp_has_sq_dist_source(owner)) {
                        constexpr long block_size = 10;
                        const long last_block = ((N - 1) / block_size) * block_size;
                        for (long jb = last_block; jb >= 0; jb -= block_size) {
                              const long j_end = std::min(N, jb + block_size);
                              for (long ib = last_block; ib >= jb; ib -= block_size) {
                                    const long i_end = std::min(N, ib + block_size);
                                    for (long j = j_end - 1; j >= jb; j--) {
                                          for (long i = i_end - 1; i >= std::max(ib, j + 1); i--) {
                                                const double sq_d = gp_sq_dist_of_pair(owner, i, j);
                                                S += G.coeff(i, j) * std::exp(sq_d * neg_half_inv_l_sq);
                                          }
                                    }
                              }
                        }
                  }
                  cov_slot.sigma_vari->adj_ += S * 2.0 * sigma;
                  return;
            }
            //// (cut GQ1b: GQ1 and GQ1b take every case of one length scale, so nothing reaches the closed form below in
            ////  this build: a stop by name, as ZS5)
            throw std::logic_error("auto-chunking: the GP slot's closed-form reverse of one length scale was reached "
                                   "outside GQ1 and GQ1b (cut GQ1b)");
#endif
            double adjl = 0.0;
            double adjsigma = 0.0;
            const double* const dsq_ptr = owner.cached_dist_sq_low;
            if (dsq_ptr != nullptr && ok_ptr == nullptr) {
                  accumulate_gp_cov_sens_recompute(
                      N, G, dsq_ptr, sigma_sq, cov_slot.ls_scalar_val,
                      need_sigma, need_ls_scalar, adjsigma, adjl);
            } else if (dsq_ptr != nullptr) {
#ifdef NICO_HAND_WRITTEN_SIMD
                  using pkt = ::Eigen::internal::packet_traits<double>::type;
                  constexpr long P = ::Eigen::internal::unpacket_traits<pkt>::size;
                  pkt vsig = ::Eigen::internal::pset1<pkt>(0.0);
                  pkt vls = ::Eigen::internal::pset1<pkt>(0.0);
#endif
                  const long ldg = G.outerStride();
                  double ssig = 0.0;
                  double sls = 0.0;
                  long pos = 0;
                  for (long j = 0; j < N - 1; j++) {
                        const long len = N - 1 - j;
                        const double* const g_col = G.data() + (j + 1) + j * ldg;
                        const double* const ok_col = ok_ptr + pos;
                        const double* const dsq_col = dsq_ptr + pos;
                        long k = 0;
#ifdef NICO_HAND_WRITTEN_SIMD
                        if constexpr (P > 1) {
                              for (; k + P <= len; k += P) {
                                    const pkt gk = ::Eigen::internal::pmul(
                                        ::Eigen::internal::ploadu<pkt>(g_col + k),
                                        ::Eigen::internal::ploadu<pkt>(ok_col + k));
                                    if (need_sigma) vsig = ::Eigen::internal::padd(vsig, gk);
                                    if (need_ls_scalar) {
                                          vls = ::Eigen::internal::pmadd(
                                              gk, ::Eigen::internal::ploadu<pkt>(dsq_col + k), vls);
                                    }
                              }
                        }
#endif
                        for (; k < len; k++) {
                              const double gk = g_col[k] * ok_col[k];
                              if (need_sigma) ssig += gk;
                              if (need_ls_scalar) sls += gk * dsq_col[k];
                        }
                        pos += len;
                  }
#ifdef NICO_HAND_WRITTEN_SIMD
                  if constexpr (P > 1) {
                        if (need_sigma) ssig += ::Eigen::internal::predux(vsig);
                        if (need_ls_scalar) sls += ::Eigen::internal::predux(vls);
                  }
#endif
                  adjsigma += ssig;
                  adjl += sls;
            } else if (gp_has_sq_dist_source(owner)) {
                  const double l_val = cov_slot.ls_scalar_val;
                  const double neg_half_inv_l_sq = -0.5 / (l_val * l_val);
                  long pos = 0;
                  for (long j = 0; j < N - 1; j++) {
                        for (long i = j + 1; i < N; i++) {
                              const double sq_d = gp_sq_dist_of_pair(owner, i, j);
                              const double val = (ok_ptr != nullptr)
                                  ? ok_ptr[pos]
                                  : (sigma_sq * std::exp(sq_d * neg_half_inv_l_sq));
                              const double gk = G.coeff(i, j) * val;
                              if (need_sigma) adjsigma += gk;
                              if (need_ls_scalar) adjl += gk * sq_d;
                              pos += 1;
                        }
                  }
            }
            if (need_sigma) {
                  adjsigma += sigma_sq * untouched_diag_sum;
                  cov_slot.sigma_vari->adj_ += adjsigma * 2.0 / sigma;
            }
            if (need_ls_scalar) {
                  const double l_val = cov_slot.ls_scalar_val;
                  cov_slot.ls_scalar_vari->adj_ += adjl / (l_val * l_val * l_val);
            }
      } else {
#ifndef NICOSTAN_A4_FUSED
            //// (cut ZS5: stock's gp_exp_quad_cov with a length scale per dimension is divide_columns(x, l) and then
            ////  sigma_sq exp(-0.5 squared_distance) on its own nodes, so its reverse runs through those; the closed
            ////  form below is that derivative by another chain, built only with NICOSTAN_A4_FUSED: a stop by name)
            // throw std::logic_error("auto-chunking: gp_exp_quad_cov with a length scale per dimension reached the GP "
            //                        "slot's closed-form reverse, which only an A4 build has (cut ZS5)");
            //// (cut ZS5 b: stock's own chain, prim gp_exp_quad_cov.hpp :165-184 and :33-56, in reverse: z = x / l
            ////  (divide_columns, operator/ of a number by the length scale an element), then a pair's
            ////  sigma_sq exp(squared_distance(z_i, z_j) (-0.5)), the diagonal sigma_sq itself. sigma_sq's adjoint
            ////  starts with the diagonal's; the pairs in exactly the reverse of stock's blocks of 10: s the
            ////  squared_distance vari's value (the difference's squaredNorm, a sequential sum, as Eigen's redux of an
            ////  expression with no packets), the product's two lines, exp's adj val, times -0.5, then di = (2 adj) diff
            ////  into z_i and out of z_j; the divisions, n down and d down: l.adj -= z.adj x / (l l); square's
            ////  sigma.adj += adj 2.0 sigma)
            {
                  const long D = static_cast<long>(cov_slot.D);
                  const double* const l = cov_slot.ls_vec_val.data();
                  double* const zadj = need_ls_ard ? numbers_kept_for_a_read(std::max(1L, N * D)) : nullptr;
                  if (zadj != nullptr) std::fill(zadj, zadj + N * D, 0.0);
                  double* const diff = numbers_kept_for_a_read(std::max(1L, D));
                  double sigma_sq_adj = untouched_diag_sum;
                  constexpr long block_size = 10;
                  const long last_block = ((N - 1) / block_size) * block_size;
                  for (long jb = last_block; jb >= 0; jb -= block_size) {
                        const long j_end = std::min(N, jb + block_size);
                        for (long ib = last_block; ib >= jb; ib -= block_size) {
                              const long i_end = std::min(N, ib + block_size);
                              for (long j = j_end - 1; j >= jb; j--) {
                                    for (long i = i_end - 1; i >= std::max(ib, j + 1); i--) {
                                          for (long d = 0; d < D; d++) {
                                                diff[d] = owner.coords.coeff(i, d) / l[d] - owner.coords.coeff(j, d) / l[d];
                                          }
                                          double s = diff[0] * diff[0];
                                          for (long d = 1; d < D; d++) s += diff[d] * diff[d];
                                          const double e = std::exp(s * -0.5);
                                          const double g = G.coeff(i, j);
                                          sigma_sq_adj += g * e;
                                          if (zadj != nullptr) {
                                                const double e_adj = g * sigma_sq;
                                                const double t_adj = e_adj * e;
                                                const double s_adj = t_adj * -0.5;
                                                const double two_adj = 2 * s_adj;
                                                for (long d = 0; d < D; d++) {
                                                      const double di = two_adj * diff[d];
                                                      zadj[i * D + d] += di;
                                                      zadj[j * D + d] -= di;
                                                }
                                          }
                                    }
                              }
                        }
                  }
                  if (zadj != nullptr) {
                        for (long n = N - 1; n >= 0; n--) {
                              for (long d = D - 1; d >= 0; d--) {
                                    if (cov_slot.ls_vec_varis[d] == nullptr) continue;
                                    cov_slot.ls_vec_varis[d]->adj_
                                        -= zadj[n * D + d] * owner.coords.coeff(n, d) / (l[d] * l[d]);
                              }
                        }
                  }
                  if (need_sigma) cov_slot.sigma_vari->adj_ += sigma_sq_adj * 2.0 * sigma;
            }
            return;
#endif
            const double inv_sigma = sigma != 0.0 ? (2.0 / sigma) : 0.0;
            double d_sigma = need_sigma ? (untouched_diag_sum * (2.0 * sigma)) : 0.0;
            const int D = cov_slot.D;
            double* const inv_ld3 = numbers_kept_for_a_read(D > 0 ? D : 1);
            double* const d_ls_acc = numbers_kept_for_a_read(D > 0 ? D : 1);
            for (int d = 0; d < D; d++) {
                  const double inv_ld = 1.0 / cov_slot.ls_vec_val.coeff(d);
                  inv_ld3[d] = inv_ld * inv_ld * inv_ld;
                  d_ls_acc[d] = 0.0;
            }
            long pos = 0;
            for (long j = 0; j < N - 1; j++) {
                  const double* const g_col = G.data() + (j + 1) + j * G.outerStride();
                  const long len = N - 1 - j;
                  for (long k = 0; k < len; k++) {
                        const long i = j + 1 + k;
                        const double gk = g_col[k] * ok_ptr[pos++];
                        if (need_sigma) d_sigma += gk * inv_sigma;
                        if (need_ls_ard) {
                              for (int d = 0; d < D; d++) {
                                    const double diff
                                        = owner.coords.coeff(i, d) - owner.coords.coeff(j, d);
                                    d_ls_acc[d] += gk * (diff * diff);
                              }
                        }
                  }
            }
            if (need_ls_ard) {
                  for (int d = 0; d < D; d++) {
                        if (cov_slot.ls_vec_varis[d] != nullptr) {
                              cov_slot.ls_vec_varis[d]->adj_ += d_ls_acc[d] * inv_ld3[d];
                        }
                  }
            }
            if (need_sigma) cov_slot.sigma_vari->adj_ += d_sigma;
      }

}
inline void add_gp_rank1_to_dense_L_adj(gp_matrix_slot& chol,
                                        const double scale,
                                        const double inv_d_scale,
                                        const double* const g,
                                        const double* const u,
                                        const double* const diag,
                                        const bool overwrite) {

      const long N = chol.N;
      //// (sized by the sizing gradients before the seal; a new size after it is an error naming it)
      if ((chol.L_adj.rows() != N || chol.L_adj.cols() != N)
          && ::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
            throw std::runtime_error("auto-chunking: the adjoint of a GP Cholesky factor asked for a new size during"
                                     " sampling, outside the workspace of the chain made once before sampling");
      }
      if (chol.L_adj.rows() != N || chol.L_adj.cols() != N) chol.L_adj.resize(N, N);
      const bool has_outer = scale != 0.0 && g != nullptr && u != nullptr;
      if (has_outer) {
            const ::Eigen::Map<const ::Eigen::Matrix<double, -1, 1>> gv(g, N);
            for (long j = 0; j < N; j++) {
                  const double a_uj = scale * u[j];
                  if (a_uj != 0.0) {
                        if (overwrite) {
                              chol.L_adj.col(j).tail(N - j).noalias() = a_uj * gv.tail(N - j);
                        } else {
                              chol.L_adj.col(j).tail(N - j).noalias() += a_uj * gv.tail(N - j);
                        }
                  } else if (overwrite) {
                        chol.L_adj.col(j).tail(N - j).setZero();
                  }
            }
      } else if (overwrite) {
            for (long j = 0; j < N; j++) chol.L_adj.col(j).tail(N - j).setZero();
      }
      if (inv_d_scale != 0.0) {
            const bool use_lr_d = chol.lr_rank > 0 && (chol.lr_mat_initialized == false);
            if (chol.tiled_L_ready && (chol.tiled_mat_unpacked == false)) {
                  const long B = chol.tile_B;
                  const long B2 = B * B;
                  const double* const lbase = chol.L_tiles.data();
                  for (long j = 0; j < N; j++) {
                        const long tk = j / B;
                        const long local = j - tk * B;
                        const long bk = (B < (N - tk * B)) ? B : (N - tk * B);
                        const double d_val = lbase[gp_tile_index(tk, tk) * B2 + local + local * bk];
                        chol.L_adj.coeffRef(j, j) += inv_d_scale / d_val;
                  }
            } else {
                  for (long j = 0; j < N; j++) {
                        chol.L_adj.coeffRef(j, j) += inv_d_scale / (use_lr_d ? chol.lr_d[j] : chol.mat.coeff(j, j));
                  }
            }
      }
      if (diag != nullptr) {
            for (long j = 0; j < N; j++) chol.L_adj.coeffRef(j, j) += diag[j];
      }

}
inline void ensure_gp_chol_L_adj(gp_matrix_slot& chol) {

      const long N = chol.N;
      //// (sized by the sizing gradients before the seal; a new size after it is an error naming it)
      if ((chol.L_adj.rows() != N || chol.L_adj.cols() != N)
          && ::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
            throw std::runtime_error("auto-chunking: the adjoint of a GP Cholesky factor asked for a new size during"
                                     " sampling, outside the workspace of the chain made once before sampling");
      }
      if (chol.L_adj.rows() != N || chol.L_adj.cols() != N) chol.L_adj.resize(N, N);
      if (!chol.L_adj_initialized && (chol.mnc_adj != 0.0 || chol.rank1_head != nullptr)) {
            bool first = true;
            if (chol.mnc_adj != 0.0) {
                  add_gp_rank1_to_dense_L_adj(
                      chol, chol.mnc_adj, -chol.mnc_adj, chol.mnc_g, chol.mnc_u, nullptr, true);
                  chol.mnc_adj = 0.0;
                  chol.mnc_u = nullptr;
                  chol.mnc_g = nullptr;
                  first = false;
            }
            for (const gp_lr_rank1_node* rn = chol.rank1_head; rn != nullptr; rn = rn->next) {
                  add_gp_rank1_to_dense_L_adj(
                      chol, rn->scale, rn->inv_d_scale, rn->g, rn->u, rn->diag, first);
                  first = false;
            }
            chol.rank1_head = nullptr;
            chol.L_adj_initialized = true;
      }

}
inline void add_the_held_diagonal_of_L_adj(gp_matrix_slot& chol) {

      const double* const diag = chol.held_diagonal_of_L_adj;
      if (diag == nullptr) return;
      chol.held_diagonal_of_L_adj = nullptr;
      if (chol.L_adj_initialized) {
            for (long j = 0; j < chol.N; j++) chol.L_adj.coeffRef(j, j) += diag[j];
            return;
      }
      ensure_gp_chol_L_adj(chol);
      add_gp_rank1_to_dense_L_adj(chol, 0.0, 0.0, nullptr, nullptr, diag, !chol.L_adj_initialized);
      chol.L_adj_initialized = true;

}
inline void accumulate_gp_chol_rank1(gp_matrix_slot& chol,
                                     const double scale,
                                     const double* const g,
                                     const double* const u,
                                     const double* const diag) {

      if ((chol.L_adj_initialized == false) && (chol.lr_rank > 0 || chol.tiled_L_ready)) {
            auto* const node = new (bytes_on_the_arena(sizeof(gp_lr_rank1_node))) gp_lr_rank1_node;
            node->scale = scale;
            node->inv_d_scale = 0.0;
            node->g = g;
            node->u = u;
            node->diag = diag;
            node->next = chol.rank1_head;
            chol.rank1_head = node;
            return;
      }
      const bool has_outer = scale != 0.0 && g != nullptr && u != nullptr;
      if (!chol.L_adj_initialized && !has_outer && diag != nullptr && chol.held_diagonal_of_L_adj == nullptr) {
            chol.held_diagonal_of_L_adj = diag;
            return;
      }
      ensure_gp_chol_L_adj(chol);
      const bool overwrite = !chol.L_adj_initialized;
      add_gp_rank1_to_dense_L_adj(chol, scale, 0.0, g, u, diag, overwrite);
      chol.L_adj_initialized = true;
      add_the_held_diagonal_of_L_adj(chol);

}
#ifdef NICO_HAND_WRITTEN_SIMD
#define NICO_HAND_WRITTEN_SIMD_PART 5
#include "../../NicoSIMD/hand_written_SIMD_of_the_auto_chunking_engine.hpp"
#undef NICO_HAND_WRITTEN_SIMD_PART
#include "gp_blocking_of_a_thread.hpp"
#endif
inline void gp_gemm_update(::Eigen::Ref<::Eigen::Matrix<double, -1, -1>> C,
                           const ::Eigen::Ref<const ::Eigen::Matrix<double, -1, -1>>& A,
                           const ::Eigen::Ref<const ::Eigen::Matrix<double, -1, -1>>& B,
                           const bool transA,
                           const bool transB,
                           const double alpha) {

      const long M = C.rows();
      const long N = C.cols();
      const long K = transA ? A.rows() : A.cols();
      if (M <= 0 || N <= 0 || K <= 0) return;
#ifdef NICO_HAND_WRITTEN_SIMD
#define NICO_HAND_WRITTEN_SIMD_PART 6
#include "../../NicoSIMD/hand_written_SIMD_of_the_auto_chunking_engine.hpp"
#undef NICO_HAND_WRITTEN_SIMD_PART
#endif
      if (!transA && !transB) {
            C.noalias() += alpha * (A * B);
      } else if (!transA && transB) {
            C.noalias() += alpha * (A * B.transpose());
      } else if (transA && !transB) {
            C.noalias() += alpha * (A.transpose() * B);
      } else {
            C.noalias() += alpha * (A.transpose() * B.transpose());
      }

}
//// (GEN-3a: 2D matrix tile leaf dimension derived from one chunk's budget (4 active b x b tiles),
////  clamped to [32, 64] so dense Cholesky/TRSM/SYRK leaves stay L1/L2-resident and never collapse
////  to 2x2 when 1D chunk_size is small; returns max leaf 64L pre-seal so workspace sizing covers max carve)
inline long gp_matrix_tile_leaf_size() {

      if (the_bytes_of_one_chunk_are_set() == false) return 64L;
      const long budget = numbers_of_one_chunk() / 4L;
      if (budget >= 4096L) return 64L;
      if (budget >= 2304L) return 48L;
      return 32L;

}
//// (GEN-9: outer 2D tile grid dimension B in {32, 48, 64, 128} for tiled Cholesky forward/reverse,
////  L2-resident fitting 3-4 tiles in private L2 while keeping recursive diagonal/TRSM/SYRK leaves <= 64)
inline long gp_tiled_chol_block_size() {

      if (the_bytes_of_one_chunk_are_set() == false) return 128L;
      const long elems = numbers_of_one_chunk();
      if (elems >= 16384L) return 128L;
      if (elems >= 4096L) return 64L;
      if (elems >= 2304L) return 48L;
      return 32L;

}
inline void gp_trsm_left_lower_rec(const ::Eigen::Ref<const ::Eigen::Matrix<double, -1, -1>>& L,
                                   ::Eigen::Ref<::Eigen::Matrix<double, -1, -1>> B) {

      const long n = L.rows();
      if (n <= 1L || n <= gp_matrix_tile_leaf_size()) {
            for (long j0 = 0; j0 < B.cols(); j0 += 144L) {
                  const long jc = std::min(144L, B.cols() - j0);
                  L.triangularView<::Eigen::Lower>().solveInPlace(B.middleCols(j0, jc));
            }
            return;
      }
      const long half = ((n / 2L) + 7L) & ~7L;
      const long m1 = (half > 0L && half < n) ? half : (n / 2L);
      const long m2 = n - m1;
      gp_trsm_left_lower_rec(L.topLeftCorner(m1, m1), B.topRows(m1));
      gp_gemm_update(B.bottomRows(m2), L.bottomLeftCorner(m2, m1), B.topRows(m1),
                     false, false, -1.0);
      gp_trsm_left_lower_rec(L.bottomRightCorner(m2, m2), B.bottomRows(m2));

}
inline void gp_trsm_right_lower_rec(::Eigen::Ref<::Eigen::Matrix<double, -1, -1>> X,
                                    const ::Eigen::Ref<const ::Eigen::Matrix<double, -1, -1>>& L) {

      const long n = L.rows();
      if (n <= 1L || n <= gp_matrix_tile_leaf_size()) {
            for (long i0 = 0; i0 < X.rows(); i0 += 144L) {
                  const long ir = std::min(144L, X.rows() - i0);
                  L.triangularView<::Eigen::Lower>().solveInPlace<::Eigen::OnTheRight>(X.middleRows(i0, ir));
            }
            return;
      }
      const long half = ((n / 2L) + 7L) & ~7L;
      const long m1 = (half > 0L && half < n) ? half : (n / 2L);
      const long m2 = n - m1;
      gp_trsm_right_lower_rec(X.rightCols(m2), L.bottomRightCorner(m2, m2));
      gp_gemm_update(X.leftCols(m1), X.rightCols(m2), L.bottomLeftCorner(m2, m1),
                     false, false, -1.0);
      gp_trsm_right_lower_rec(X.leftCols(m1), L.topLeftCorner(m1, m1));

}
inline void gp_trsm_right_lower_trans_rec(::Eigen::Ref<::Eigen::Matrix<double, -1, -1>> X,
                                          const ::Eigen::Ref<const ::Eigen::Matrix<double, -1, -1>>& L) {

      const long n = L.rows();
      if (n <= 1L || n <= gp_matrix_tile_leaf_size()) {
            for (long i0 = 0; i0 < X.rows(); i0 += 144L) {
                  const long ir = std::min(144L, X.rows() - i0);
                  L.adjoint().triangularView<::Eigen::Upper>().solveInPlace<::Eigen::OnTheRight>(X.middleRows(i0, ir));
            }
            return;
      }
      const long half = ((n / 2L) + 7L) & ~7L;
      const long m1 = (half > 0L && half < n) ? half : (n / 2L);
      const long m2 = n - m1;
      gp_trsm_right_lower_trans_rec(X.leftCols(m1), L.topLeftCorner(m1, m1));
      gp_gemm_update(X.rightCols(m2), X.leftCols(m1), L.bottomLeftCorner(m2, m1),
                     false, true, -1.0);
      gp_trsm_right_lower_trans_rec(X.rightCols(m2), L.bottomRightCorner(m2, m2));

}
inline void gp_syrk_lower_rec(::Eigen::Ref<::Eigen::Matrix<double, -1, -1>> C,
                              const ::Eigen::Ref<const ::Eigen::Matrix<double, -1, -1>>& A) {

      const long n = C.rows();
      if (n <= 1L || n <= gp_matrix_tile_leaf_size()) {
            C.selfadjointView<::Eigen::Lower>().rankUpdate(A, -1.0);
            return;
      }
      const long half = ((n / 2L) + 7L) & ~7L;
      const long m1 = (half > 0L && half < n) ? half : (n / 2L);
      const long m2 = n - m1;
      gp_gemm_update(C.bottomLeftCorner(m2, m1), A.bottomRows(m2), A.topRows(m1),
                     false, true, -1.0);
      gp_syrk_lower_rec(C.topLeftCorner(m1, m1), A.topRows(m1));
      gp_syrk_lower_rec(C.bottomRightCorner(m2, m2), A.bottomRows(m2));

}
inline void gp_atb_lower_rec(::Eigen::Ref<::Eigen::Matrix<double, -1, -1>> C,
                             const ::Eigen::Ref<const ::Eigen::Matrix<double, -1, -1>>& A,
                             const ::Eigen::Ref<const ::Eigen::Matrix<double, -1, -1>>& B) {

      const long n = C.rows();
      if (n <= 0L) return;
      if (n == 1L) {
            C.coeffRef(0, 0) -= A.col(0).dot(B.col(0));
            return;
      }
      if (n <= gp_matrix_tile_leaf_size()) {
            if (A.rows() > 0L) {
                  double* const tmp = numbers_of_the_evaluation(n * n);
                  ::Eigen::Map<::Eigen::Matrix<double, -1, -1>> T(tmp, n, n);
                  T.noalias() = A.transpose() * B;
                  C.triangularView<::Eigen::Lower>() -= T;
                  give_back_the_last_numbers_of_the_evaluation(tmp, n * n);
            }
            return;
      }
      const long half = ((n / 2L) + 7L) & ~7L;
      const long m1 = (half > 0L && half < n) ? half : (n / 2L);
      const long m2 = n - m1;
      gp_gemm_update(C.bottomLeftCorner(m2, m1), A.rightCols(m2), B.leftCols(m1),
                     true, false, -1.0);
      gp_atb_lower_rec(C.topLeftCorner(m1, m1), A.leftCols(m1), B.leftCols(m1));
      gp_atb_lower_rec(C.bottomRightCorner(m2, m2), A.rightCols(m2), B.rightCols(m2));

}
inline void gp_ata_lower_rec(::Eigen::Ref<::Eigen::Matrix<double, -1, -1>> C,
                             const ::Eigen::Ref<const ::Eigen::Matrix<double, -1, -1>>& A) {

      const long n = C.rows();
      if (n <= 1L || !bigger_than_min_of_50_and_chunk_size(n)) {
            C.selfadjointView<::Eigen::Lower>().rankUpdate(A.transpose(), 1.0);
            return;
      }
      const long half = ((n / 2L) + 7L) & ~7L;
      const long m1 = (half > 0L && half < n) ? half : (n / 2L);
      const long m2 = n - m1;
      gp_gemm_update(C.bottomLeftCorner(m2, m1), A.rightCols(m2), A.leftCols(m1),
                     true, false, 1.0);
      gp_ata_lower_rec(C.topLeftCorner(m1, m1), A.leftCols(m1));
      gp_ata_lower_rec(C.bottomRightCorner(m2, m2), A.rightCols(m2));

}
inline void gp_trmm_left_lower_trans_rec(
    const ::Eigen::Ref<const ::Eigen::Matrix<double, -1, -1>>& L,
    ::Eigen::Ref<::Eigen::Matrix<double, -1, -1>> B) {

      const long n = L.rows();
      if (n <= 1L || !bigger_than_min_of_50_and_chunk_size(n)) {
            const long jc_max = std::min(144L, B.cols());
            //// (cut PB1: read only inside this call, so a number of the evaluation)
            double* const tmp = (n > 0 && jc_max > 0) ? numbers_of_the_evaluation(n * jc_max) : nullptr;
            for (long j0 = 0; j0 < B.cols(); j0 += 144L) {
                  const long jc = std::min(144L, B.cols() - j0);
                  ::Eigen::Map<::Eigen::Matrix<double, -1, -1>> T(tmp, n, jc);
                  T.noalias() = L.triangularView<::Eigen::Lower>().transpose()
                      * B.middleCols(j0, jc);
                  B.middleCols(j0, jc) = T;
            }
            return;
      }
      const long half = ((n / 2L) + 7L) & ~7L;
      const long m1 = (half > 0L && half < n) ? half : (n / 2L);
      const long m2 = n - m1;
      gp_trmm_left_lower_trans_rec(L.topLeftCorner(m1, m1), B.topRows(m1));
      gp_gemm_update(B.topRows(m1), L.bottomLeftCorner(m2, m1), B.bottomRows(m2),
                     true, false, 1.0);
      gp_trmm_left_lower_trans_rec(L.bottomRightCorner(m2, m2), B.bottomRows(m2));

}
inline void gp_trtri_lower_rec(::Eigen::Ref<::Eigen::Matrix<double, -1, -1>> L) {

      const long n = L.rows();
      if (n <= 1L || !bigger_than_min_of_50_and_chunk_size(n)) {
#ifdef NICO_HAND_WRITTEN_SIMD
            using pkt = ::Eigen::internal::packet_traits<double>::type;
            constexpr long P = ::Eigen::internal::unpacket_traits<pkt>::size;
#endif
            double* const base = L.data();
            const long ldl = L.outerStride();
            //// (cut PB1: read only inside this call, so a number of the evaluation)
            double* const v_tmp = numbers_of_the_evaluation(n);
            for (long j = n - 1; j >= 0; j--) {
                  double* const cj = base + j * ldl;
                  const double inv_d = 1.0 / cj[j];
                  cj[j] = inv_d;
                  const long rem = n - 1 - j;
                  if (rem > 0) {
                        for (long r = 0; r < rem; r++) {
                              v_tmp[r] = -inv_d * cj[j + 1 + r];
                              cj[j + 1 + r] = 0.0;
                        }
                        for (long k = 0; k < rem; k++) {
                              const double vk = v_tmp[k];
                              if (vk == 0.0) continue;
                              const long row0 = j + 1 + k;
                              const double* const ck = base + row0 * ldl + row0;
                              double* const dst = cj + row0;
                              const long len = rem - k;
                              long p = 0;
#ifdef NICO_HAND_WRITTEN_SIMD
                              if constexpr (P > 1) {
                                    const pkt pvk = ::Eigen::internal::pset1<pkt>(vk);
                                    for (; p + P <= len; p += P) {
                                          ::Eigen::internal::pstoreu(
                                              dst + p,
                                              ::Eigen::internal::pmadd(
                                                  pvk, ::Eigen::internal::ploadu<pkt>(ck + p),
                                                  ::Eigen::internal::ploadu<pkt>(dst + p)));
                                    }
                              }
#endif
                              for (; p < len; p++) dst[p] += vk * ck[p];
                        }
                  }
            }
            return;
      }
      const long half = ((n / 2L) + 7L) & ~7L;
      const long m1 = (half > 0L && half < n) ? half : (n / 2L);
      const long m2 = n - m1;
      auto L11 = L.topLeftCorner(m1, m1);
      auto L21 = L.bottomLeftCorner(m2, m1);
      auto L22 = L.bottomRightCorner(m2, m2);
      gp_trsm_left_lower_rec(L22, L21);
      L21 = -L21;
      gp_trsm_right_lower_rec(L21, L11);
      gp_trtri_lower_rec(L11);
      gp_trtri_lower_rec(L22);

}
inline void gp_lauum_lower_rec(::Eigen::Ref<::Eigen::Matrix<double, -1, -1>> M) {

      const long n = M.rows();
      if (n <= 1L || !bigger_than_min_of_50_and_chunk_size(n)) {
#ifdef NICO_HAND_WRITTEN_SIMD
            using pkt = ::Eigen::internal::packet_traits<double>::type;
            constexpr long P = ::Eigen::internal::unpacket_traits<pkt>::size;
#endif
            double* const base = M.data();
            const long ldm = M.outerStride();
            for (long j = 0; j < n; j++) {
                  double* const cj = base + j * ldm;
                  double diag_s = 0.0;
                  long r = j;
#ifdef NICO_HAND_WRITTEN_SIMD
                  if constexpr (P > 1) {
                        pkt acc = ::Eigen::internal::pset1<pkt>(0.0);
                        for (; r + P <= n; r += P) {
                              const pkt vj = ::Eigen::internal::ploadu<pkt>(cj + r);
                              acc = ::Eigen::internal::pmadd(vj, vj, acc);
                        }
                        diag_s = ::Eigen::internal::predux(acc);
                  }
#endif
                  for (; r < n; r++) diag_s += cj[r] * cj[r];
                  cj[j] = diag_s;
                  long i = j + 1;
                  for (; i + 1 < n; i += 2) {
                        const double* const ci0 = base + i * ldm;
                        const double* const ci1 = base + (i + 1) * ldm;
                        double d0 = 0.0;
                        double d1 = 0.0;
                        long q = i + 1;
#ifdef NICO_HAND_WRITTEN_SIMD
                        if constexpr (P > 1) {
                              pkt a0 = ::Eigen::internal::pset1<pkt>(0.0);
                              pkt a1 = ::Eigen::internal::pset1<pkt>(0.0);
                              for (; q + P <= n; q += P) {
                                    const pkt vj = ::Eigen::internal::ploadu<pkt>(cj + q);
                                    a0 = ::Eigen::internal::pmadd(::Eigen::internal::ploadu<pkt>(ci0 + q), vj, a0);
                                    a1 = ::Eigen::internal::pmadd(::Eigen::internal::ploadu<pkt>(ci1 + q), vj, a1);
                              }
                              d0 = ::Eigen::internal::predux(a0);
                              d1 = ::Eigen::internal::predux(a1);
                        }
#endif
                        for (; q < n; q++) {
                              const double vj = cj[q];
                              d0 += ci0[q] * vj;
                              d1 += ci1[q] * vj;
                        }
                        const double lead0 = ci0[i] * cj[i];
                        cj[i] = lead0 + d0;
                        cj[i + 1] = d1;
                  }
                  if (i < n) {
                        const double* const ci0 = base + i * ldm;
                        cj[i] = ci0[i] * cj[i];
                  }
            }
            return;
      }
      const long half = ((n / 2L) + 7L) & ~7L;
      const long m1 = (half > 0L && half < n) ? half : (n / 2L);
      const long m2 = n - m1;
      auto M11 = M.topLeftCorner(m1, m1);
      auto M21 = M.bottomLeftCorner(m2, m1);
      auto M22 = M.bottomRightCorner(m2, m2);
      gp_lauum_lower_rec(M11);
      gp_ata_lower_rec(M11, M21);
      gp_trmm_left_lower_trans_rec(M22, M21);
      gp_lauum_lower_rec(M22);

}
inline bool gp_llt_lower_recursive(::Eigen::Ref<::Eigen::Matrix<double, -1, -1>> A) {

      const long n = A.rows();
      if (n <= 1L || n <= gp_matrix_tile_leaf_size()) {
            ::Eigen::LLT<::Eigen::Ref<::Eigen::Matrix<double, -1, -1>>, ::Eigen::Lower> llt(A);
            return llt.info() == ::Eigen::Success;
      }
      const long half = ((n / 2L) + 7L) & ~7L;
      const long m = (half > 0L && half < n) ? half : (n / 2L);
      const long r = n - m;
      if (!gp_llt_lower_recursive(A.topLeftCorner(m, m))) return false;
      auto A11 = A.topLeftCorner(m, m);
      auto A21 = A.bottomLeftCorner(r, m);
      auto A22 = A.bottomRightCorner(r, r);
      gp_trsm_right_lower_trans_rec(A21, A11);
      gp_syrk_lower_rec(A22, A21);
      return gp_llt_lower_recursive(A22);

}
inline void gp_chol_reverse_colmajor_leaf(
    const ::Eigen::Ref<const ::Eigen::Matrix<double, -1, -1>>& L_A,
    ::Eigen::Ref<::Eigen::Matrix<double, -1, -1>> L_adj) {

#ifdef NICO_HAND_WRITTEN_SIMD
      using pkt = ::Eigen::internal::packet_traits<double>::type;
      constexpr long P = ::Eigen::internal::unpacket_traits<pkt>::size;
#endif
      const long n = L_A.rows();
      if (n <= 0) return;
      const double* const Lb = L_A.data();
      const long ldl = L_A.outerStride();
      double* const Gb = L_adj.data();
      const long ldg = L_adj.outerStride();
      for (long j = n - 1; j >= 0; j--) {
            const double* const lj = Lb + j * ldl;
            double* const gj = Gb + j * ldg;
            const double inv_d = 1.0 / lj[j];
            double dot_jj = 0.0;
            long s = j + 1;
#ifdef NICO_HAND_WRITTEN_SIMD
            if constexpr (P > 1) {
                  const pkt pinv = ::Eigen::internal::pset1<pkt>(inv_d);
                  pkt d_acc = ::Eigen::internal::pset1<pkt>(0.0);
                  for (; s + P <= n; s += P) {
                        const pkt g_sc = ::Eigen::internal::pmul(::Eigen::internal::ploadu<pkt>(gj + s), pinv);
                        ::Eigen::internal::pstoreu(gj + s, g_sc);
                        d_acc = ::Eigen::internal::pmadd(g_sc, ::Eigen::internal::ploadu<pkt>(lj + s), d_acc);
                  }
                  dot_jj = ::Eigen::internal::predux(d_acc);
            }
#endif
            for (; s < n; s++) {
                  const double g_sc = gj[s] * inv_d;
                  dot_jj += g_sc * lj[s];
                  gj[s] = g_sc;
            }
            const double two_adj_jj = (gj[j] - dot_jj) * inv_d;
            gj[j] = 0.5 * two_adj_jj;
            long k = 0;
            for (; k + 1 < j; k += 2) {
                  const double* const lk0 = Lb + k * ldl;
                  const double* const lk1 = Lb + (k + 1) * ldl;
                  double* const gk0 = Gb + k * ldg;
                  double* const gk1 = Gb + (k + 1) * ldg;
                  const double l_jk0 = lk0[j];
                  const double l_jk1 = lk1[j];
                  double d0 = two_adj_jj * l_jk0;
                  double d1 = two_adj_jj * l_jk1;
                  long p = j + 1;
#ifdef NICO_HAND_WRITTEN_SIMD
                  if constexpr (P > 1) {
                        const pkt nl0 = ::Eigen::internal::pset1<pkt>(-l_jk0);
                        const pkt nl1 = ::Eigen::internal::pset1<pkt>(-l_jk1);
                        pkt a0 = ::Eigen::internal::pset1<pkt>(0.0);
                        pkt a1 = ::Eigen::internal::pset1<pkt>(0.0);
                        for (; p + P <= n; p += P) {
                              const pkt vg = ::Eigen::internal::ploadu<pkt>(gj + p);
                              ::Eigen::internal::pstoreu(
                                  gk0 + p, ::Eigen::internal::pmadd(nl0, vg, ::Eigen::internal::ploadu<pkt>(gk0 + p)));
                              ::Eigen::internal::pstoreu(
                                  gk1 + p, ::Eigen::internal::pmadd(nl1, vg, ::Eigen::internal::ploadu<pkt>(gk1 + p)));
                              a0 = ::Eigen::internal::pmadd(vg, ::Eigen::internal::ploadu<pkt>(lk0 + p), a0);
                              a1 = ::Eigen::internal::pmadd(vg, ::Eigen::internal::ploadu<pkt>(lk1 + p), a1);
                        }
                        d0 += ::Eigen::internal::predux(a0);
                        d1 += ::Eigen::internal::predux(a1);
                  }
#endif
                  for (; p < n; p++) {
                        const double vg = gj[p];
                        gk0[p] -= l_jk0 * vg;
                        gk1[p] -= l_jk1 * vg;
                        d0 += vg * lk0[p];
                        d1 += vg * lk1[p];
                  }
                  gk0[j] -= d0;
                  gk1[j] -= d1;
            }
            if (k < j) {
                  const double* const lk0 = Lb + k * ldl;
                  double* const gk0 = Gb + k * ldg;
                  const double l_jk0 = lk0[j];
                  double d0 = two_adj_jj * l_jk0;
                  long p = j + 1;
#ifdef NICO_HAND_WRITTEN_SIMD
                  if constexpr (P > 1) {
                        const pkt nl0 = ::Eigen::internal::pset1<pkt>(-l_jk0);
                        pkt a0 = ::Eigen::internal::pset1<pkt>(0.0);
                        for (; p + P <= n; p += P) {
                              const pkt vg = ::Eigen::internal::ploadu<pkt>(gj + p);
                              ::Eigen::internal::pstoreu(
                                  gk0 + p, ::Eigen::internal::pmadd(nl0, vg, ::Eigen::internal::ploadu<pkt>(gk0 + p)));
                              a0 = ::Eigen::internal::pmadd(vg, ::Eigen::internal::ploadu<pkt>(lk0 + p), a0);
                        }
                        d0 += ::Eigen::internal::predux(a0);
                  }
#endif
                  for (; p < n; p++) {
                        const double vg = gj[p];
                        gk0[p] -= l_jk0 * vg;
                        d0 += vg * lk0[p];
                  }
                  gk0[j] -= d0;
            }
      }

}
inline void gp_chol_reverse_recursive(const ::Eigen::Ref<const ::Eigen::Matrix<double, -1, -1>>& L,
                                      ::Eigen::Ref<::Eigen::Matrix<double, -1, -1>> G) {

      const long n = L.rows();
      if (n <= 1L || n <= gp_matrix_tile_leaf_size()) {
            gp_chol_reverse_colmajor_leaf(L, G);
            return;
      }
      const long half = ((n / 2L) + 7L) & ~7L;
      const long m = (half > 0L && half < n) ? half : (n / 2L);
      const long r = n - m;
      const auto L11 = L.topLeftCorner(m, m);
      const auto L21 = L.bottomLeftCorner(r, m);
      const auto L22 = L.bottomRightCorner(r, r);
      auto G11 = G.topLeftCorner(m, m);
      auto G21 = G.bottomLeftCorner(r, m);
      auto G22 = G.bottomRightCorner(r, r);
      gp_chol_reverse_recursive(L22, G22);
      double* const g22_base = G22.data();
      const long ldg = G22.outerStride();
      constexpr long tile = 32L;
      for (long jb = 0; jb < r; jb += tile) {
            const long j_end = std::min(r, jb + tile);
            for (long ib = jb; ib < r; ib += tile) {
                  const long i_end = std::min(r, ib + tile);
                  for (long i = ib; i < i_end; i++) {
                        const long j_lim = std::min(j_end, i);
                        double* const dst_col = g22_base + i * ldg;
                        for (long j = jb; j < j_lim; j++) {
                              dst_col[j] = g22_base[i + j * ldg];
                        }
                  }
            }
      }
      G22.diagonal() *= 2.0;
      gp_gemm_update(G21, G22, L21, false, false, -1.0);
      G22.diagonal() *= 0.5;
      gp_trsm_right_lower_rec(G21, L11);
      gp_atb_lower_rec(G11, G21, L21);
      gp_chol_reverse_recursive(L11, G11);

}
inline void gp_atb_lower_rec_buf(::Eigen::Ref<::Eigen::Matrix<double, -1, -1>> C,
                                 const ::Eigen::Ref<const ::Eigen::Matrix<double, -1, -1>>& A,
                                 const ::Eigen::Ref<const ::Eigen::Matrix<double, -1, -1>>& B,
                                 double* const scratch) {

      const long n = C.rows();
      if (n <= 0L) return;
      if (n == 1L) {
            C.coeffRef(0, 0) -= A.col(0).dot(B.col(0));
            return;
      }
      if (n <= gp_matrix_tile_leaf_size()) {
            if (A.rows() > 0L) {
                  ::Eigen::Map<::Eigen::Matrix<double, -1, -1>> T(scratch, n, n);
                  T.noalias() = A.transpose() * B;
                  C.triangularView<::Eigen::Lower>() -= T;
            }
            return;
      }
      const long half = ((n / 2L) + 7L) & ~7L;
      const long m1 = (half > 0L && half < n) ? half : (n / 2L);
      const long m2 = n - m1;
      gp_gemm_update(C.bottomLeftCorner(m2, m1), A.rightCols(m2), B.leftCols(m1),
                     true, false, -1.0);
      gp_atb_lower_rec_buf(C.topLeftCorner(m1, m1), A.leftCols(m1), B.leftCols(m1), scratch);
      gp_atb_lower_rec_buf(C.bottomRightCorner(m2, m2), A.rightCols(m2), B.rightCols(m2), scratch);

}
inline void gp_chol_reverse_recursive_buf(const ::Eigen::Ref<const ::Eigen::Matrix<double, -1, -1>>& L,
                                          ::Eigen::Ref<::Eigen::Matrix<double, -1, -1>> G,
                                          double* const scratch) {

      const long n = L.rows();
      if (n <= 1L || n <= gp_matrix_tile_leaf_size()) {
            gp_chol_reverse_colmajor_leaf(L, G);
            return;
      }
      const long half = ((n / 2L) + 7L) & ~7L;
      const long m = (half > 0L && half < n) ? half : (n / 2L);
      const long r = n - m;
      const auto L11 = L.topLeftCorner(m, m);
      const auto L21 = L.bottomLeftCorner(r, m);
      const auto L22 = L.bottomRightCorner(r, r);
      auto G11 = G.topLeftCorner(m, m);
      auto G21 = G.bottomLeftCorner(r, m);
      auto G22 = G.bottomRightCorner(r, r);
      gp_chol_reverse_recursive_buf(L22, G22, scratch);
      double* const g22_base = G22.data();
      const long ldg = G22.outerStride();
      constexpr long tile = 32L;
      for (long jb = 0; jb < r; jb += tile) {
            const long j_end = std::min(r, jb + tile);
            for (long ib = jb; ib < r; ib += tile) {
                  const long i_end = std::min(r, ib + tile);
                  for (long i = ib; i < i_end; i++) {
                        const long j_lim = std::min(j_end, i);
                        double* const dst_col = g22_base + i * ldg;
                        for (long j = jb; j < j_lim; j++) {
                              dst_col[j] = g22_base[i + j * ldg];
                        }
                  }
            }
      }
      G22.diagonal() *= 2.0;
      gp_gemm_update(G21, G22, L21, false, false, -1.0);
      G22.diagonal() *= 0.5;
      gp_trsm_right_lower_rec(G21, L11);
      gp_atb_lower_rec_buf(G11, G21, L21, scratch);
      gp_chol_reverse_recursive_buf(L11, G11, scratch);

}
inline void gp_fill_cov_tile(const gp_matrix_slot& cov_slot,
                             const gp_matrix_slot& owner,
                             double* const dst,
                             const long i0,
                             const long k0,
                             const long bi,
                             const long bk,
                             const bool is_diag_tile) {

      const long N = cov_slot.N;
      const bool use_direct_sq = (owner.offdiag_ready == false)
                                 && (cov_slot.ard_length_scale == false)
                                 && gp_has_sq_dist_source(owner);
      if (use_direct_sq) {
            const double sigma_sq = cov_slot.sigma_val * cov_slot.sigma_val;
            const double neg_half_inv_l2 = -0.5 / (cov_slot.ls_scalar_val * cov_slot.ls_scalar_val);
            if (owner.cached_dist_sq_low == nullptr && owner.work_low_D == 2) {
                  const double* const wc = owner.work_low_coords.data();
                  for (long c = 0; c < bk; c++) {
                        const long j = k0 + c;
                        double* const col_p = dst + c * bi;
                        const double xj0 = wc[j * 2L];
                        const double xj1 = wc[j * 2L + 1L];
                        long r_start = 0L;
                        if (is_diag_tile) {
                              for (long r = 0; r < c; r++) col_p[r] = 0.0;
                              col_p[c] = cov_slot.has_diag_vec ? cov_slot.diag_vec.coeff(j) : cov_slot.diag_val;
                              r_start = c + 1L;
                        }
                        const long len = bi - r_start;
                        if (len <= 0L) continue;
                        for (long r = r_start; r < bi; r++) {
                              const long i = i0 + r;
                              const double d0 = wc[i * 2L] - xj0;
                              const double d1 = wc[i * 2L + 1L] - xj1;
                              col_p[r] = (d0 * d0 + d1 * d1) * neg_half_inv_l2;
                        }
                        ::Eigen::Map<::Eigen::Array<double, -1, 1>> arr(col_p + r_start, len);
                        arr = sigma_sq * arr.exp();
                  }
                  return;
            }
            if (owner.cached_dist_sq_low == nullptr && owner.work_low_D == 1) {
                  const double* const wc = owner.work_low_coords.data();
                  for (long c = 0; c < bk; c++) {
                        const long j = k0 + c;
                        double* const col_p = dst + c * bi;
                        const double xj0 = wc[j];
                        long r_start = 0L;
                        if (is_diag_tile) {
                              for (long r = 0; r < c; r++) col_p[r] = 0.0;
                              col_p[c] = cov_slot.has_diag_vec ? cov_slot.diag_vec.coeff(j) : cov_slot.diag_val;
                              r_start = c + 1L;
                        }
                        const long len = bi - r_start;
                        if (len <= 0L) continue;
                        for (long r = r_start; r < bi; r++) {
                              const double d0 = wc[i0 + r] - xj0;
                              col_p[r] = (d0 * d0) * neg_half_inv_l2;
                        }
                        ::Eigen::Map<::Eigen::Array<double, -1, 1>> arr(col_p + r_start, len);
                        arr = sigma_sq * arr.exp();
                  }
                  return;
            }
            for (long c = 0; c < bk; c++) {
                  const long j = k0 + c;
                  double* const col_p = dst + c * bi;
                  long r_start = 0L;
                  if (is_diag_tile) {
                        for (long r = 0; r < c; r++) col_p[r] = 0.0;
                        col_p[c] = cov_slot.has_diag_vec ? cov_slot.diag_vec.coeff(j) : cov_slot.diag_val;
                        r_start = c + 1L;
                  }
                  const long len = bi - r_start;
                  if (len <= 0L) continue;
                  for (long r = r_start; r < bi; r++) {
                        col_p[r] = gp_sq_dist_of_pair(owner, i0 + r, j) * neg_half_inv_l2;
                  }
                  ::Eigen::Map<::Eigen::Array<double, -1, 1>> arr(col_p + r_start, len);
                  arr = sigma_sq * arr.exp();
            }
            return;
      }
      const double* const ok = owner.offdiag_k.data();
      for (long c = 0; c < bk; c++) {
            const long j = k0 + c;
            double* const col_p = dst + c * bi;
            const long col_start = j * (N - 1L) - (j * (j - 1L)) / 2L;
            if (is_diag_tile) {
                  for (long r = 0; r < c; r++) col_p[r] = 0.0;
                  col_p[c] = cov_slot.has_diag_vec ? cov_slot.diag_vec.coeff(j) : cov_slot.diag_val;
                  const long rem = bi - 1L - c;
                  if (rem > 0L) {
                        std::memcpy(col_p + c + 1L, ok + col_start, static_cast<std::size_t>(rem) * sizeof(double));
                  }
            } else {
                  const long off = col_start + (i0 - j - 1L);
                  std::memcpy(col_p, ok + off, static_cast<std::size_t>(bi) * sizeof(double));
            }
      }

}
inline void gp_fill_plain_tile(const stan::math::var* const raw,
                               const long N,
                               double* const dst,
                               const long i0,
                               const long k0,
                               const long bi,
                               const long bk,
                               const bool is_diag_tile) {

      for (long c = 0; c < bk; c++) {
            const long j = k0 + c;
            double* const col_p = dst + c * bi;
            if (is_diag_tile) {
                  for (long r = 0; r < c; r++) col_p[r] = 0.0;
                  col_p[c] = raw[j + j * N].val();
                  for (long r = c + 1; r < bi; r++) {
                        const long i = i0 + r;
                        col_p[r] = 0.5 * (raw[i + j * N].val() + raw[j + i * N].val());
                  }
            } else {
                  for (long r = 0; r < bi; r++) {
                        const long i = i0 + r;
                        col_p[r] = 0.5 * (raw[i + j * N].val() + raw[j + i * N].val());
                  }
            }
      }

}
inline bool gp_chol_forward_tiled(gp_matrix_slot& chol,
                                  const gp_matrix_slot* const cov_slot,
                                  const gp_matrix_slot* const owner,
                                  const stan::math::var* const raw_plain,
                                  const long N) {

      if (N <= 0L) {
            chol.tile_B = 0;
            chol.tile_T = 0;
            chol.tiled_L_ready = true;
            chol.tiled_mat_unpacked = false;
            return true;
      }
      const long grid_B = gp_tiled_chol_block_size();
      const long B = (N < grid_B) ? N : grid_B;
      const long T = (N + B - 1L) / B;
      const long B2 = B * B;
      const long need = ((T * (T + 1L)) / 2L) * B2;
      gp_ensure_tile_buf(chol.L_tiles, N, need);
      gp_ensure_tile_work(chol, N);
      double* const lbase = chol.L_tiles.data();
      const long n_j = (B >= 128L) ? 2L : std::max(1L, 256L / B);
      const long n_i = (B >= 128L) ? 3L : std::max(1L, 49152L / B2);
      for (long tk = 0L; tk < T; tk += 1L) {
            const long k0 = tk * B;
            const long bk = (B < (N - k0)) ? B : (N - k0);
            double* const ptr_kk = lbase + gp_tile_index(tk, tk) * B2;
            if (cov_slot != nullptr) {
                  gp_fill_cov_tile(*cov_slot, *owner, ptr_kk, k0, k0, bk, bk, true);
            } else {
                  gp_fill_plain_tile(raw_plain, N, ptr_kk, k0, k0, bk, bk, true);
            }
            ::Eigen::Map<::Eigen::Matrix<double, -1, -1>> L_kk(ptr_kk, bk, bk);
            if (tk > 0L) {
                  if (bk == B) {
                        for (long j_start = 0L; j_start < tk; j_start += n_j) {
                              const long j_end = ((j_start + n_j) < tk) ? (j_start + n_j) : tk;
                              const long m_j = (j_end - j_start) * B;
                              const ::Eigen::Map<const ::Eigen::Matrix<double, -1, -1>> L_k_slab(lbase + gp_tile_index(tk, j_start) * B2, B, m_j);
                              gp_syrk_lower_rec(L_kk, L_k_slab);
                        }
                  } else {
                        for (long tj = 0L; tj < tk; tj += 1L) {
                              const ::Eigen::Map<const ::Eigen::Matrix<double, -1, -1>> L_kj(lbase + gp_tile_index(tk, tj) * B2, bk, B);
                              gp_syrk_lower_rec(L_kk, L_kj);
                        }
                  }
            }
            if (gp_llt_lower_recursive(L_kk) == false) return false;
            for (long c = 0L; c < bk; c += 1L) {
                  for (long r = 0L; r < c; r += 1L) L_kk.coeffRef(r, c) = 0.0;
                  const double dv = L_kk.coeff(c, c);
                  if (((dv > 0.0) == false) || (std::isfinite(dv) == false)) return false;
            }
            for (long i_start = tk + 1L; i_start < T; i_start += n_i) {
                  const long i_end = ((i_start + n_i) < T) ? (i_start + n_i) : T;
                  for (long ti = i_start; ti < i_end; ti += 1L) {
                        const long i0 = ti * B;
                        const long bi = (B < (N - i0)) ? B : (N - i0);
                        double* const ptr_ik = lbase + gp_tile_index(ti, tk) * B2;
                        if (cov_slot != nullptr) {
                              gp_fill_cov_tile(*cov_slot, *owner, ptr_ik, i0, k0, bi, bk, false);
                        } else {
                              gp_fill_plain_tile(raw_plain, N, ptr_ik, i0, k0, bi, bk, false);
                        }
                  }
                  if (tk > 0L) {
                        for (long j_start = 0L; j_start < tk; j_start += n_j) {
                              const long j_end = ((j_start + n_j) < tk) ? (j_start + n_j) : tk;
                              const long m_j = (j_end - j_start) * B;
                              if (bk == B) {
                                    const ::Eigen::Map<const ::Eigen::Matrix<double, -1, -1>> L_k_slab(lbase + gp_tile_index(tk, j_start) * B2, B, m_j);
                                    for (long ti = i_start; ti < i_end; ti += 1L) {
                                          const long i0 = ti * B;
                                          const long bi = (B < (N - i0)) ? B : (N - i0);
                                          ::Eigen::Map<::Eigen::Matrix<double, -1, -1>> L_ik(lbase + gp_tile_index(ti, tk) * B2, bi, B);
                                          if (bi == B) {
                                                const ::Eigen::Map<const ::Eigen::Matrix<double, -1, -1>> L_i_slab(lbase + gp_tile_index(ti, j_start) * B2, B, m_j);
                                                L_ik.noalias() -= L_i_slab * L_k_slab.transpose();
                                          } else {
                                                for (long tj = j_start; tj < j_end; tj += 1L) {
                                                      const ::Eigen::Map<const ::Eigen::Matrix<double, -1, -1>> L_ij(lbase + gp_tile_index(ti, tj) * B2, bi, B);
                                                      const ::Eigen::Map<const ::Eigen::Matrix<double, -1, -1>> L_kj(lbase + gp_tile_index(tk, tj) * B2, B, B);
                                                      L_ik.noalias() -= L_ij * L_kj.transpose();
                                                }
                                          }
                                    }
                              } else {
                                    for (long ti = i_start; ti < i_end; ti += 1L) {
                                          const long i0 = ti * B;
                                          const long bi = (B < (N - i0)) ? B : (N - i0);
                                          ::Eigen::Map<::Eigen::Matrix<double, -1, -1>> L_ik(lbase + gp_tile_index(ti, tk) * B2, bi, bk);
                                          for (long tj = j_start; tj < j_end; tj += 1L) {
                                                const ::Eigen::Map<const ::Eigen::Matrix<double, -1, -1>> L_ij(lbase + gp_tile_index(ti, tj) * B2, bi, B);
                                                const ::Eigen::Map<const ::Eigen::Matrix<double, -1, -1>> L_kj(lbase + gp_tile_index(tk, tj) * B2, bk, B);
                                                L_ik.noalias() -= L_ij * L_kj.transpose();
                                          }
                                    }
                              }
                        }
                  }
                  for (long ti = i_start; ti < i_end; ti += 1L) {
                        const long i0 = ti * B;
                        const long bi = (B < (N - i0)) ? B : (N - i0);
                        ::Eigen::Map<::Eigen::Matrix<double, -1, -1>> L_ik(lbase + gp_tile_index(ti, tk) * B2, bi, bk);
                        gp_trsm_right_lower_trans_rec(L_ik, L_kk);
                  }
            }
      }
      chol.tile_B = B;
      chol.tile_T = T;
      chol.tiled_L_ready = true;
      chol.tiled_mat_unpacked = false;
      return true;

}
inline void gp_tiled_tril_mul_vec(const gp_matrix_slot& chol,
                                  const double* const z,
                                  double* const out) {

      const long N = chol.N;
      const long B = chol.tile_B;
      const long T = chol.tile_T;
      const long B2 = B * B;
      const double* const lbase = chol.L_tiles.data();
      for (long ti = 0; ti < T; ti++) {
            const long i0 = ti * B;
            const long bi = (B < (N - i0)) ? B : (N - i0);
            ::Eigen::Map<::Eigen::Matrix<double, -1, 1>> out_i(out + i0, bi);
            const ::Eigen::Map<const ::Eigen::Matrix<double, -1, -1>> L_ii(lbase + gp_tile_index(ti, ti) * B2, bi, bi);
            out_i.noalias() = L_ii.triangularView<::Eigen::Lower>() * ::Eigen::Map<const ::Eigen::Matrix<double, -1, 1>>(z + i0, bi);
            for (long tj = 0; tj < ti; tj++) {
                  const long j0 = tj * B;
                  const ::Eigen::Map<const ::Eigen::Matrix<double, -1, -1>> L_ij(lbase + gp_tile_index(ti, tj) * B2, bi, B);
                  out_i.noalias() += L_ij * ::Eigen::Map<const ::Eigen::Matrix<double, -1, 1>>(z + j0, B);
            }
      }

}
inline void gp_tiled_tril_T_mul_add(const gp_matrix_slot& chol,
                                    const double* const f,
                                    double* const out,
                                    const bool overwrite) {

      const long N = chol.N;
      const long B = chol.tile_B;
      const long T = chol.tile_T;
      const long B2 = B * B;
      const double* const lbase = chol.L_tiles.data();
      if (overwrite) std::fill(out, out + N, 0.0);
      for (long ti = 0; ti < T; ti++) {
            const long i0 = ti * B;
            const long bi = (B < (N - i0)) ? B : (N - i0);
            const ::Eigen::Map<const ::Eigen::Matrix<double, -1, 1>> f_i(f + i0, bi);
            for (long tj = 0; tj < ti; tj++) {
                  const long j0 = tj * B;
                  const ::Eigen::Map<const ::Eigen::Matrix<double, -1, -1>> L_ij(lbase + gp_tile_index(ti, tj) * B2, bi, B);
                  ::Eigen::Map<::Eigen::Matrix<double, -1, 1>>(out + j0, B).noalias() += L_ij.transpose() * f_i;
            }
            const ::Eigen::Map<const ::Eigen::Matrix<double, -1, -1>> L_ii(lbase + gp_tile_index(ti, ti) * B2, bi, bi);
            ::Eigen::Map<::Eigen::Matrix<double, -1, 1>>(out + i0, bi).noalias() += L_ii.triangularView<::Eigen::Lower>().transpose() * f_i;
      }

}
inline void gp_tiled_tril_solve_vec(const gp_matrix_slot& chol,
                                    double* const x) {

      const long N = chol.N;
      const long B = chol.tile_B;
      const long T = chol.tile_T;
      const long B2 = B * B;
      const double* const lbase = chol.L_tiles.data();
      for (long ti = 0; ti < T; ti++) {
            const long i0 = ti * B;
            const long bi = (B < (N - i0)) ? B : (N - i0);
            ::Eigen::Map<::Eigen::Matrix<double, -1, 1>> x_i(x + i0, bi);
            for (long tj = 0; tj < ti; tj++) {
                  const long j0 = tj * B;
                  const ::Eigen::Map<const ::Eigen::Matrix<double, -1, -1>> L_ij(lbase + gp_tile_index(ti, tj) * B2, bi, B);
                  x_i.noalias() -= L_ij * ::Eigen::Map<const ::Eigen::Matrix<double, -1, 1>>(x + j0, B);
            }
            const ::Eigen::Map<const ::Eigen::Matrix<double, -1, -1>> L_ii(lbase + gp_tile_index(ti, ti) * B2, bi, bi);
            L_ii.triangularView<::Eigen::Lower>().solveInPlace(x_i);
      }

}
inline void gp_tiled_tril_T_solve_vec(const gp_matrix_slot& chol,
                                      double* const x) {

      const long N = chol.N;
      const long B = chol.tile_B;
      const long T = chol.tile_T;
      const long B2 = B * B;
      const double* const lbase = chol.L_tiles.data();
      for (long ti = T - 1; ti >= 0; ti--) {
            const long i0 = ti * B;
            const long bi = (B < (N - i0)) ? B : (N - i0);
            ::Eigen::Map<::Eigen::Matrix<double, -1, 1>> x_i(x + i0, bi);
            const ::Eigen::Map<const ::Eigen::Matrix<double, -1, -1>> L_ii(lbase + gp_tile_index(ti, ti) * B2, bi, bi);
            L_ii.triangularView<::Eigen::Lower>().transpose().solveInPlace(x_i);
            for (long tj = 0; tj < ti; tj++) {
                  const long j0 = tj * B;
                  const ::Eigen::Map<const ::Eigen::Matrix<double, -1, -1>> L_ij(lbase + gp_tile_index(ti, tj) * B2, bi, B);
                  ::Eigen::Map<::Eigen::Matrix<double, -1, 1>>(x + j0, B).noalias() -= L_ij.transpose() * x_i;
            }
      }

}
inline void gp_accumulate_hot_tile_cov_sens(const gp_matrix_slot& owner,
                                            const double* const g_tile,
                                            const long i0,
                                            const long k0,
                                            const long bi,
                                            const long bk,
                                            const bool is_diag_tile,
                                            const double neg_half_inv_l2,
                                            const bool need_sigma,
                                            const bool need_ls_scalar,
                                            double* const work,
                                            double& adjsigma_exp,
                                            double& adjl_exp) {

      if ((need_sigma == false) && (need_ls_scalar == false)) return;
      if (owner.cached_dist_sq_low == nullptr && owner.work_low_D == 2) {
            const double* const wc = owner.work_low_coords.data();
            for (long c = 0; c < bk; c++) {
                  const long j = k0 + c;
                  const double* const col_p = g_tile + c * bi;
                  const double xj0 = wc[j * 2L];
                  const double xj1 = wc[j * 2L + 1L];
                  const long r_start = is_diag_tile ? (c + 1L) : 0L;
                  const long len = bi - r_start;
                  if (len <= 0L) continue;
                  double* const sq_buf = work;
                  double* const exp_buf = work + len;
                  for (long r = r_start; r < bi; r++) {
                        const long i = i0 + r;
                        const double d0 = wc[i * 2L] - xj0;
                        const double d1 = wc[i * 2L + 1L] - xj1;
                        sq_buf[r - r_start] = d0 * d0 + d1 * d1;
                  }
                  const ::Eigen::Map<const ::Eigen::Array<double, -1, 1>> sq_arr(sq_buf, len);
                  const ::Eigen::Map<const ::Eigen::Array<double, -1, 1>> g_arr(col_p + r_start, len);
                  ::Eigen::Map<::Eigen::Array<double, -1, 1>> exp_arr(exp_buf, len);
                  exp_arr = (sq_arr * neg_half_inv_l2).exp() * g_arr;
                  if (need_sigma) adjsigma_exp += exp_arr.sum();
                  if (need_ls_scalar) adjl_exp += (exp_arr * sq_arr).sum();
            }
            return;
      }
      if (owner.cached_dist_sq_low == nullptr && owner.work_low_D == 1) {
            const double* const wc = owner.work_low_coords.data();
            for (long c = 0; c < bk; c++) {
                  const long j = k0 + c;
                  const double* const col_p = g_tile + c * bi;
                  const double xj0 = wc[j];
                  const long r_start = is_diag_tile ? (c + 1L) : 0L;
                  const long len = bi - r_start;
                  if (len <= 0L) continue;
                  double* const sq_buf = work;
                  double* const exp_buf = work + len;
                  for (long r = r_start; r < bi; r++) {
                        const double d0 = wc[i0 + r] - xj0;
                        sq_buf[r - r_start] = d0 * d0;
                  }
                  const ::Eigen::Map<const ::Eigen::Array<double, -1, 1>> sq_arr(sq_buf, len);
                  const ::Eigen::Map<const ::Eigen::Array<double, -1, 1>> g_arr(col_p + r_start, len);
                  ::Eigen::Map<::Eigen::Array<double, -1, 1>> exp_arr(exp_buf, len);
                  exp_arr = (sq_arr * neg_half_inv_l2).exp() * g_arr;
                  if (need_sigma) adjsigma_exp += exp_arr.sum();
                  if (need_ls_scalar) adjl_exp += (exp_arr * sq_arr).sum();
            }
            return;
      }
      for (long c = 0; c < bk; c++) {
            const long j = k0 + c;
            const double* const col_p = g_tile + c * bi;
            const long r_start = is_diag_tile ? (c + 1L) : 0L;
            const long len = bi - r_start;
            if (len <= 0L) continue;
            double* const sq_buf = work;
            double* const exp_buf = work + len;
            for (long r = r_start; r < bi; r++) {
                  sq_buf[r - r_start] = gp_sq_dist_of_pair(owner, i0 + r, j);
            }
            const ::Eigen::Map<const ::Eigen::Array<double, -1, 1>> sq_arr(sq_buf, len);
            const ::Eigen::Map<const ::Eigen::Array<double, -1, 1>> g_arr(col_p + r_start, len);
            ::Eigen::Map<::Eigen::Array<double, -1, 1>> exp_arr(exp_buf, len);
            exp_arr = (sq_arr * neg_half_inv_l2).exp() * g_arr;
            if (need_sigma) adjsigma_exp += exp_arr.sum();
            if (need_ls_scalar) adjl_exp += (exp_arr * sq_arr).sum();
      }

}
inline void gp_chol_reverse_tiled(gp_matrix_slot& chol,
                                  gp_matrix_slot* const cov_slot,
                                  const gp_matrix_slot* const owner,
                                  const bool fuse_cov_sens) {

      const long N = chol.N;
      const long B = chol.tile_B;
      const long T = chol.tile_T;
      if (N <= 0L || B <= 0L || T <= 0L) return;
      const long B2 = B * B;
      const long need = ((T * (T + 1L)) / 2L) * B2;
      gp_ensure_tile_buf(chol.G_tiles, N, need);
      gp_ensure_tile_work(chol, N);
      const double* const lbase = chol.L_tiles.data();
      double* const gbase = chol.G_tiles.data();
      const long max_B = (N < 128L) ? N : 128L;
      double* const sbuf = chol.work.data();
      double* const lpanel_buf = sbuf + max_B * max_B;
      double* const gpanel_buf = lpanel_buf + N * max_B;
      const bool seed_from_dense_L_adj = chol.L_adj_initialized;
      const double* const held_diag = chol.held_diagonal_of_L_adj;
      const double mnc_a = chol.mnc_adj;
      const double* const mnc_g = chol.mnc_g;
      const double* const mnc_u = chol.mnc_u;
      const gp_lr_rank1_node* const r1_head = chol.rank1_head;
      const bool need_sigma = fuse_cov_sens && (cov_slot->sigma_vari != nullptr);
      const bool need_ls_scalar = fuse_cov_sens && (cov_slot->ard_length_scale == false) && (cov_slot->ls_scalar_vari != nullptr);
      const double l_val = fuse_cov_sens ? cov_slot->ls_scalar_val : 1.0;
      const double neg_half_inv_l2 = fuse_cov_sens ? (-0.5 / (l_val * l_val)) : 0.0;
      double adjsigma_exp = 0.0;
      double adjl_exp = 0.0;
      double untouched_diag_sum = 0.0;
      for (long tk = T - 1L; tk >= 0L; tk -= 1L) {
            const long k0 = tk * B;
            const long bk = (B < (N - k0)) ? B : (N - k0);
            const ::Eigen::Map<const ::Eigen::Matrix<double, -1, -1>> L_kk(lbase + gp_tile_index(tk, tk) * B2, bk, bk);
            double* const ptr_gkk = gbase + gp_tile_index(tk, tk) * B2;
            ::Eigen::Map<::Eigen::Matrix<double, -1, -1>> G_kk(ptr_gkk, bk, bk);
            if (seed_from_dense_L_adj) {
                  for (long c = 0L; c < bk; c += 1L) {
                        for (long r = 0L; r < c; r += 1L) G_kk.coeffRef(r, c) = 0.0;
                        for (long r = c; r < bk; r += 1L) G_kk.coeffRef(r, c) = chol.L_adj.coeff(k0 + r, k0 + c);
                  }
            } else {
                  G_kk.setZero();
            }
            for (const gp_lr_rank1_node* rn = r1_head; rn != nullptr; rn = rn->next) {
                  if (rn->scale != 0.0 && rn->g != nullptr && rn->u != nullptr) {
                        for (long c = 0L; c < bk; c += 1L) {
                              const double a_uj = rn->scale * rn->u[k0 + c];
                              if (a_uj != 0.0) {
                                    double* const col_p = ptr_gkk + c * bk;
                                    for (long r = c; r < bk; r += 1L) col_p[r] += a_uj * rn->g[k0 + r];
                              }
                        }
                  }
                  if (rn->inv_d_scale != 0.0) {
                        for (long c = 0L; c < bk; c += 1L) G_kk.coeffRef(c, c) += rn->inv_d_scale / L_kk.coeff(c, c);
                  }
                  if (rn->diag != nullptr) {
                        for (long c = 0L; c < bk; c += 1L) G_kk.coeffRef(c, c) += rn->diag[k0 + c];
                  }
            }
            if (held_diag != nullptr) {
                  for (long c = 0L; c < bk; c += 1L) G_kk.coeffRef(c, c) += held_diag[k0 + c];
            }
            if (mnc_a != 0.0) {
                  if (mnc_g != nullptr && mnc_u != nullptr) {
                        for (long c = 0L; c < bk; c += 1L) {
                              const double a_uj = mnc_a * mnc_u[k0 + c];
                              double* const col_p = ptr_gkk + c * bk;
                              for (long r = c; r < bk; r += 1L) col_p[r] += a_uj * mnc_g[k0 + r];
                        }
                  }
                  for (long c = 0L; c < bk; c += 1L) G_kk.coeffRef(c, c) += (-mnc_a) / L_kk.coeff(c, c);
            }
            const long i_start = k0 + bk;
            const long m_col = N - i_start;
            if (m_col > 0L) {
                  ::Eigen::Map<::Eigen::Matrix<double, -1, -1>> L_panel_k(lpanel_buf, m_col, bk);
                  ::Eigen::Map<::Eigen::Matrix<double, -1, -1>> G_panel_k(gpanel_buf, m_col, bk);
                  for (long ti = tk + 1L; ti < T; ti += 1L) {
                        const long i0 = ti * B;
                        const long bi = (B < (N - i0)) ? B : (N - i0);
                        const ::Eigen::Map<const ::Eigen::Matrix<double, -1, -1>> L_ik(lbase + gp_tile_index(ti, tk) * B2, bi, bk);
                        L_panel_k.middleRows(i0 - i_start, bi) = L_ik;
                  }
                  if (seed_from_dense_L_adj) {
                        G_panel_k = chol.L_adj.block(i_start, k0, m_col, bk);
                  } else {
                        G_panel_k.setZero();
                  }
                  for (const gp_lr_rank1_node* rn = r1_head; rn != nullptr; rn = rn->next) {
                        if (rn->scale != 0.0 && rn->g != nullptr && rn->u != nullptr) {
                              G_panel_k.noalias() += rn->scale * (::Eigen::Map<const ::Eigen::Matrix<double, -1, 1>>(rn->g + i_start, m_col)
                                                                  * ::Eigen::Map<const ::Eigen::Matrix<double, -1, 1>>(rn->u + k0, bk).transpose());
                        }
                  }
                  if (mnc_a != 0.0 && mnc_g != nullptr && mnc_u != nullptr) {
                        G_panel_k.noalias() += mnc_a * (::Eigen::Map<const ::Eigen::Matrix<double, -1, 1>>(mnc_g + i_start, m_col)
                                                        * ::Eigen::Map<const ::Eigen::Matrix<double, -1, 1>>(mnc_u + k0, bk).transpose());
                  }
                  const long n_slab = (B >= 128L) ? 2L : std::max(1L, 256L / B);
                  for (long b_start = tk + 1L; b_start < T; b_start += n_slab) {
                        const long b_end = ((b_start + n_slab) < T) ? (b_start + n_slab) : T;
                        const long b0_off = (b_start - (tk + 1L)) * B;
                        for (long a = b_start; a < b_end; a += 1L) {
                              const long a0 = a * B;
                              const long ba = (B < (N - a0)) ? B : (N - a0);
                              const long a_off = a0 - i_start;
                              auto G_ak = G_panel_k.middleRows(a_off, ba);
                              const auto L_ak = L_panel_k.middleRows(a_off, ba);
                              const long m_intra = (a - b_start) * B;
                              if (m_intra > 0L) {
                                    if (ba == B) {
                                          const ::Eigen::Map<const ::Eigen::Matrix<double, -1, -1>> G_row_intra(gbase + gp_tile_index(a, b_start) * B2, B, m_intra);
                                          G_ak.noalias() -= G_row_intra * L_panel_k.middleRows(b0_off, m_intra);
                                          G_panel_k.middleRows(b0_off, m_intra).noalias() -= G_row_intra.transpose() * L_ak;
                                    } else {
                                          for (long b = b_start; b < a; b += 1L) {
                                                const long b_off = (b - (tk + 1L)) * B;
                                                const ::Eigen::Map<const ::Eigen::Matrix<double, -1, -1>> G_ab(gbase + gp_tile_index(a, b) * B2, ba, B);
                                                G_ak.noalias() -= G_ab * L_panel_k.middleRows(b_off, B);
                                                G_panel_k.middleRows(b_off, B).noalias() -= G_ab.transpose() * L_ak;
                                          }
                                    }
                              }
                              const ::Eigen::Map<const ::Eigen::Matrix<double, -1, -1>> G_aa(gbase + gp_tile_index(a, a) * B2, ba, ba);
                              ::Eigen::Map<::Eigen::Matrix<double, -1, -1>> S_aa(sbuf, ba, ba);
                              for (long c = 0L; c < ba; c += 1L) {
                                    S_aa.coeffRef(c, c) = 2.0 * G_aa.coeff(c, c);
                                    for (long r = c + 1L; r < ba; r += 1L) {
                                          const double v = G_aa.coeff(r, c);
                                          S_aa.coeffRef(r, c) = v;
                                          S_aa.coeffRef(c, r) = v;
                                    }
                              }
                              G_ak.noalias() -= S_aa * L_ak;
                        }
                        if (b_end < T) {
                              const long m_b = (b_end - b_start) * B;
                              const auto L_b = L_panel_k.middleRows(b0_off, m_b);
                              auto G_b = G_panel_k.middleRows(b0_off, m_b);
                              for (long a = b_end; a < T; a += 1L) {
                                    const long a0 = a * B;
                                    const long ba = (B < (N - a0)) ? B : (N - a0);
                                    const long a_off = a0 - i_start;
                                    auto G_ak = G_panel_k.middleRows(a_off, ba);
                                    const auto L_ak = L_panel_k.middleRows(a_off, ba);
                                    if (ba == B) {
                                          const ::Eigen::Map<const ::Eigen::Matrix<double, -1, -1>> G_slab(gbase + gp_tile_index(a, b_start) * B2, B, m_b);
                                          G_ak.noalias() -= G_slab * L_b;
                                          G_b.noalias() -= G_slab.transpose() * L_ak;
                                    } else {
                                          for (long b = b_start; b < b_end; b += 1L) {
                                                const long b_off = (b - (tk + 1L)) * B;
                                                const ::Eigen::Map<const ::Eigen::Matrix<double, -1, -1>> G_ab(gbase + gp_tile_index(a, b) * B2, ba, B);
                                                G_ak.noalias() -= G_ab * L_panel_k.middleRows(b_off, B);
                                                G_panel_k.middleRows(b_off, B).noalias() -= G_ab.transpose() * L_ak;
                                          }
                                    }
                              }
                        }
                  }
                  gp_trsm_right_lower_rec(G_panel_k, L_kk);
                  gp_atb_lower_rec_buf(G_kk, G_panel_k, L_panel_k, sbuf);
                  for (long ti = tk + 1L; ti < T; ti += 1L) {
                        const long i0 = ti * B;
                        const long bi = (B < (N - i0)) ? B : (N - i0);
                        double* const ptr_gik = gbase + gp_tile_index(ti, tk) * B2;
                        ::Eigen::Map<::Eigen::Matrix<double, -1, -1>> G_ik(ptr_gik, bi, bk);
                        G_ik = G_panel_k.middleRows(i0 - i_start, bi);
                        if (fuse_cov_sens) {
                              gp_accumulate_hot_tile_cov_sens(*owner, ptr_gik, i0, k0, bi, bk, false, neg_half_inv_l2, need_sigma, need_ls_scalar, sbuf, adjsigma_exp, adjl_exp);
                        }
                  }
            }
            gp_chol_reverse_recursive_buf(L_kk, G_kk, sbuf);
            for (long c = 0; c < bk; c++) {
                  for (long r = 0; r < c; r++) G_kk.coeffRef(r, c) = 0.0;
            }
            if (fuse_cov_sens) {
                  gp_accumulate_hot_tile_cov_sens(*owner, ptr_gkk, k0, k0, bk, bk, true, neg_half_inv_l2, need_sigma, need_ls_scalar, sbuf, adjsigma_exp, adjl_exp);
                  for (long c = 0; c < bk; c++) {
                        const long idx = k0 + c;
                        const double gi = G_kk.coeff(c, c);
                        if (cov_slot->diag_varis != nullptr && cov_slot->diag_varis[idx] != nullptr) {
                              if (reinterpret_cast<std::uintptr_t>(cov_slot->diag_varis[idx]) > 1U) {
                                    cov_slot->diag_varis[idx]->adj_ += gi;
                              }
                        } else {
                              untouched_diag_sum += gi;
                              for (const gp_jitter_node* jn = cov_slot->jitter_head; jn != nullptr; jn = jn->next) {
                                    if (jn->mode == 2 && jn->vec_varis != nullptr && jn->vec_varis[idx] != nullptr) {
                                          jn->vec_varis[idx]->adj_ += gi;
                                    }
                              }
                        }
                  }
            }
      }
      chol.held_diagonal_of_L_adj = nullptr;
      chol.rank1_head = nullptr;
      chol.mnc_adj = 0.0;
      chol.mnc_u = nullptr;
      chol.mnc_g = nullptr;
      if (fuse_cov_sens) {
            for (const gp_jitter_node* jn = cov_slot->jitter_head; jn != nullptr; jn = jn->next) {
                  if (jn->mode == 1 && jn->scalar_vari != nullptr) {
                        jn->scalar_vari->adj_ += untouched_diag_sum;
                  }
            }
            const double sigma = cov_slot->sigma_val;
            if (need_sigma) {
                  cov_slot->sigma_vari->adj_ += 2.0 * sigma * (adjsigma_exp + untouched_diag_sum);
            }
            if (need_ls_scalar) {
                  cov_slot->ls_scalar_vari->adj_ += ((sigma * sigma) / (l_val * l_val * l_val)) * adjl_exp;
            }
            cov_slot->sensitivities_fused_done = true;
            cov_slot->L_adj_initialized = true;
      }

}
inline void gp_cholesky_reverse_blocked(const ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1,-1>& L_A,
                                        ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1,-1>& L_adj,
                                        ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1,1>& work) {

      using col_map = Eigen::Map<Eigen::Matrix<double, -1, -1>, Eigen::AlignedMax>;
      using row_map
          = Eigen::Map<Eigen::Matrix<double, -1, -1, Eigen::RowMajor>, Eigen::AlignedMax>;
      const long M_ = L_A.rows();
      if (M_ <= 35) {
            const long m2 = ((M_ * M_ + 7L) & ~7L);
            gp_resize_persistent_vec(work, std::max<long>(work.size(), 2 * m2));
            row_map adjL(work.data(), M_, M_);
            col_map adjA(work.data() + m2, M_, M_);
            adjA.setZero();
            adjL.setZero();
            adjL.triangularView<Eigen::Lower>() = L_adj.triangularView<Eigen::Lower>();
            for (long i = M_ - 1; i >= 0; i--) {
                  for (long j = i; j >= 0; j--) {
                        if (i == j) {
                              adjA.coeffRef(i, j)
                                  = 0.5 * adjL.coeff(i, j) / L_A.coeff(i, j);
                        } else {
                              adjA.coeffRef(i, j) = adjL.coeff(i, j) / L_A.coeff(j, j);
                              adjL.coeffRef(j, j) -= adjL.coeff(i, j)
                                  * L_A.coeff(i, j) / L_A.coeff(j, j);
                        }
                        for (long k = j - 1; k >= 0; k--) {
                              adjL.coeffRef(i, k) -= adjA.coeff(i, j) * L_A.coeff(j, k);
                              adjL.coeffRef(j, k) -= adjA.coeff(i, j) * L_A.coeff(i, k);
                        }
                  }
            }
            L_adj.triangularView<Eigen::Lower>() = adjA.triangularView<Eigen::Lower>();
            return;
      }
      const long bs = std::min(std::max(M_ / 8L, 8L), 128L);
      const long stride2 = ((bs * bs + 7L) & ~7L);
      //// (cut BS1: two b x b blocks, then the b x rem block of stock's solve of C_adj's transpose)
      const long need = 2 * stride2 + ((bs * M_ + 7L) & ~7L);
      gp_resize_persistent_vec(work, std::max<long>(work.size(), need));
      for (long k = M_; k > 0; k -= bs) {
            const long j = std::max(0L, k - bs);
            const long b = k - j;
            const long rem = M_ - k;
            auto R = L_A.block(j, 0, b, j);
            col_map D(work.data(), b, b);
            D = L_A.block(j, j, b, b).triangularView<Eigen::Lower>().transpose();
            auto B = L_A.block(k, 0, rem, j);
            auto C = L_A.block(k, j, rem, b);
            auto R_adj = L_adj.block(j, 0, b, j);
            auto D_adj = L_adj.block(j, j, b, b);
            auto B_adj = L_adj.block(k, 0, rem, j);
            auto C_adj = L_adj.block(k, j, rem, b);
            if (rem > 0) {
                  //// (cut BS1: stock's C_adj = D.triangularView<Upper>().solve(C_adj.transpose()).transpose(), its
                  ////  left solve on a column-major b x rem copy, here a carve of work)
                  col_map T(work.data() + 2 * stride2, b, rem);
                  T = C_adj.transpose();
                  D.triangularView<Eigen::Upper>().solveInPlace(T);
                  C_adj = T.transpose();
                  B_adj.noalias() -= C_adj * R;
                  D_adj.noalias() -= C_adj.transpose() * C;
            }
            col_map M_tmp(work.data() + stride2, b, b);
            M_tmp.noalias() = D * D_adj.triangularView<Eigen::Lower>();
            D_adj = M_tmp;
            D_adj.triangularView<Eigen::StrictlyUpper>()
                = D_adj.adjoint().triangularView<Eigen::StrictlyUpper>();
            D.triangularView<Eigen::Upper>().solveInPlace(D_adj);
            D.triangularView<Eigen::Upper>().solveInPlace(D_adj.transpose());
            if (rem > 0) R_adj.noalias() -= C_adj.transpose() * B;
            R_adj.noalias() -= D_adj.selfadjointView<Eigen::Lower>() * R;
            D_adj.diagonal() *= 0.5;
      }

}
//// (the points of a covariance of one dimension, from the distance cache that holds them)
inline const double* gp_points_of_a_covariance(const gp_chol_thread_state& st,
                                               const gp_matrix_slot& owner) {

      if (owner.cached_dist_sq_low != nullptr) {
            for (const gp_dist_cache* const ref : st.dist_refs) {
                  if (ref->dist_sq_low.data() == owner.cached_dist_sq_low && ref->D == 1 && ref->N == owner.N) {
                        return ref->coords.data();
                  }
            }
      }
      if (owner.work_low_D == 1 && owner.work_low_N == owner.N && owner.work_low_coords.size() == owner.N) {
            return owner.work_low_coords.data();
      }
      return nullptr;

}
//// (the least rank r with 2 (z + r + 1) z^r / factorial(r) <= 2^-62, or -1 above the most)
inline long gp_rank_of_the_expansion(const double z,
                                     const long most) {

      double term = 1.0;
      for (long r = 0; r <= most; r++) {
            if (2.0 * term * (z + static_cast<double>(r) + 1.0) <= 0x1p-62) return r > 0 ? r : 1;
            term *= z / static_cast<double>(r + 1);
      }
      return -1;

}
//// (C C^T + v v^T: the rank-one update of a lower factor of size r using orthogonal Givens, v overwritten)
inline void gp_rank_one_update_of_a_factor(double* const C,
                                           double* const v,
                                           const long r) {

      for (long k = 0; k < r; k++) {
            double* const ck = C + k * r;
            const double ckk = ck[k];
            const double vk = v[k];
            const double rr = (ckk < 1e150 && vk > -1e150 && vk < 1e150)
                ? std::sqrt(ckk * ckk + vk * vk)
                : std::hypot(ckk, vk);
            const double inv_r = 1.0 / rr;
            const double cg = ckk * inv_r;
            const double sg = vk * inv_r;
            ck[k] = rr;
            for (long q = k + 1; q < r; q++) {
                  const double cq = ck[q];
                  const double vq = v[q];
                  ck[q] = cg * cq + sg * vq;
                  v[q] = cg * vq - sg * cq;
            }
      }

}
//// (the factor of U U^T + D, kept in low-rank expansion form; chol.mat is only materialized lazily if needed)
inline bool gp_factor_from_the_expansion(const gp_chol_thread_state& st,
                                         const gp_matrix_slot& cov,
                                         gp_matrix_slot& chol,
                                         const long N) {

      chol.lr_rank = 0;
      //// (a switch for a like-for-like line: NICO_GP_EXPANSION=0 turns this low-rank factor off, read once)
      static const bool the_expansion_is_off = [] {
            const char* v = std::getenv("NICO_GP_EXPANSION");
            return v != nullptr && v[0] == '0' && v[1] == '\0';
      }();
      if (the_expansion_is_off) return false;
      //// (stays: A1 never reaches it; its one caller, operations_piece_10.hpp gp_cholesky of a held covariance, calls
      ////  it only under #if defined(NICOSTAN_A4_FUSED) || defined(NICO_HAND_WRITTEN_SIMD))
      if (N < 128L || cov.ard_length_scale || cov.D != 1 || cov.diag_varis != nullptr) return false;
      const gp_matrix_slot& owner = gp_offdiag_owner(st, cov);
      const double* const x = gp_points_of_a_covariance(st, owner);
      if (x == nullptr) return false;
      const double sigma = cov.sigma_val;
      const double l = cov.ls_scalar_val;
      if (!(sigma > 0.0) || !std::isfinite(sigma) || !(l > 0.0) || !std::isfinite(l)) return false;
      double lo = x[0];
      double hi = x[0];
      for (long i = 1; i < N; i++) {
            lo = std::min(lo, x[i]);
            hi = std::max(hi, x[i]);
      }
      if (!std::isfinite(lo) || !std::isfinite(hi)) return false;
      const double centre = 0.5 * (lo + hi);
      const double half = 0.5 * (hi - lo) / l;
      //// (taken only where r <= N / 16: its cost, about 8 N^2 r against the dense factor's N^3, at least twice
      ////  as low)
      const long r = gp_rank_of_the_expansion(half * half, std::min(N / 16, 256L));
      if (r <= 0) return false;
      const double sigma_sq = sigma * sigma;
      const double least = 1e-12 * sigma_sq;
      double* const delta = numbers_kept_for_a_read(N);
      for (long i = 0; i < N; i++) {
            const double di = (cov.has_diag_vec ? cov.diag_vec.coeff(i) : cov.diag_val) - sigma_sq;
            if (!(di >= least) || !std::isfinite(di)) return false;
            delta[i] = di;
      }
      double* const t = numbers_kept_for_a_read(N);
      double* const Ut = numbers_kept_for_a_read(r * N);
      double* const Wt = numbers_kept_for_a_read(r * N);
      double* const d = numbers_kept_for_a_read(N);
      double* const C = numbers_kept_for_a_read(r * r);
      double* const y = numbers_kept_for_a_read(r);
      double* const v = numbers_kept_for_a_read(r);
      double* const inv_root = numbers_kept_for_a_read(r);
      for (long k = 0; k < r; k++) inv_root[k] = k == 0 ? 1.0 : 1.0 / std::sqrt(static_cast<double>(k));
      const double inv_l = 1.0 / l;
      for (long i = 0; i < N; i++) {
            const double ti = x[i] - centre;
            t[i] = ti;
            const double s = ti * inv_l;
            double phi = sigma * std::exp(-0.5 * s * s);
            double* const u = Ut + i * r;
            u[0] = phi;
            for (long k = 1; k < r; k++) {
                  phi *= s * inv_root[k];
                  u[k] = phi;
            }
      }
      std::fill(C, C + r * r, 0.0);
      for (long k = 0; k < r; k++) C[k + k * r] = 1.0;
      for (long j = 0; j < N; j++) {
            const double* const u = Ut + j * r;
            //// (y = C^-1 u, by columns)
            for (long q = 0; q < r; q++) y[q] = u[q];
            for (long b = 0; b < r; b++) {
                  y[b] /= C[b + b * r];
                  const double yb = y[b];
                  const double* const cb = C + b * r;
                  for (long q = b + 1; q < r; q++) y[q] -= cb[q] * yb;
            }
            double yy = 0.0;
            for (long q = 0; q < r; q++) yy += y[q] * y[q];
            const double dj = std::sqrt(delta[j] + yy);
            if (!(dj > 0.0) || !std::isfinite(dj)) return false;
            d[j] = dj;
            //// (w = C^-T y / d)
            double* const w = Wt + j * r;
            for (long q = r - 1; q >= 0; q--) {
                  const double* const cq = C + q * r;
                  double s = y[q];
                  for (long b = q + 1; b < r; b++) s -= cq[b] * w[b];
                  w[q] = s / cq[q];
            }
            const double inv_d = 1.0 / dj;
            for (long q = 0; q < r; q++) w[q] *= inv_d;
            //// (C C^T + v v^T, v = u / sqrt(delta_j): the rank-one update of the factor)
            const double inv_root_delta = 1.0 / std::sqrt(delta[j]);
            for (long q = 0; q < r; q++) v[q] = u[q] * inv_root_delta;
            gp_rank_one_update_of_a_factor(C, v, r);
      }
      chol.lr_rank = r;
      chol.lr_mat_initialized = false;
      chol.lr_sigma = sigma;
      chol.lr_ls = l;
      chol.lr_Ut = Ut;
      chol.lr_t = t;
      chol.lr_delta = delta;
      chol.lr_C = C;
      chol.lr_Wt = Wt;
      chol.lr_d = d;
      chol.lr_ckpt = nullptr;
      chol.lr_seg = 0;
      return true;

}
inline void ensure_gp_chol_mat(gp_matrix_slot& chol) {

      if (chol.tiled_L_ready && (chol.tiled_mat_unpacked == false)) {
            const long N = chol.N;
            if ((chol.mat.rows() != N || chol.mat.cols() != N)
                && ::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
                  throw std::runtime_error("auto-chunking: a GP Cholesky dense matrix asked for a new size during"
                                           " sampling, outside the workspace of the chain made once before sampling");
            }
            if (chol.mat.rows() != N || chol.mat.cols() != N) {
                  chol.mat.setZero(N, N);
            } else {
                  chol.mat.setZero();
            }
            const long B = chol.tile_B;
            const long T = chol.tile_T;
            const long B2 = B * B;
            const double* const lbase = chol.L_tiles.data();
            for (long ti = 0; ti < T; ti++) {
                  const long i0 = ti * B;
                  const long bi = (B < (N - i0)) ? B : (N - i0);
                  for (long tj = 0; tj <= ti; tj++) {
                        const long j0 = tj * B;
                        const long bj = (B < (N - j0)) ? B : (N - j0);
                        const ::Eigen::Map<const ::Eigen::Matrix<double, -1, -1>> L_ij(lbase + gp_tile_index(ti, tj) * B2, bi, bj);
                        if (ti == tj) {
                              for (long c = 0; c < bj; c++) {
                                    for (long r = c; r < bi; r++) {
                                          chol.mat.coeffRef(i0 + r, j0 + c) = L_ij.coeff(r, c);
                                    }
                              }
                        } else {
                              chol.mat.block(i0, j0, bi, bj) = L_ij;
                        }
                  }
            }
            chol.tiled_mat_unpacked = true;
            return;
      }
      if (chol.lr_rank <= 0 || chol.lr_mat_initialized) return;
      const long N = chol.N;
      const long r = chol.lr_rank;
      const double* const Ut = chol.lr_Ut;
      const double* const Wt = chol.lr_Wt;
      const double* const d = chol.lr_d;
      if (chol.mat.rows() != N || chol.mat.cols() != N) chol.mat.setZero(N, N);
      const Eigen::Map<const Eigen::Matrix<double, -1, -1>> Um(Ut, r, N);
      const Eigen::Map<const Eigen::Matrix<double, -1, -1>> Wm(Wt, r, N);
      for (long j0 = 0; j0 < N; j0 += 144L) {
            const long nb = std::min(144L, N - j0);
            chol.mat.block(j0, j0, N - j0, nb).setZero();
            gp_gemm_update(chol.mat.block(j0, j0, N - j0, nb), Um.middleCols(j0, N - j0),
                           Wm.middleCols(j0, nb), true, false, 1.0);
            for (long jj = 0; jj < nb; jj++) {
                  for (long ii = 0; ii < jj; ii++) chol.mat.coeffRef(j0 + ii, j0 + jj) = 0.0;
                  chol.mat.coeffRef(j0 + jj, j0 + jj) = d[j0 + jj];
            }
      }
      chol.lr_mat_initialized = true;

}
inline void gp_lr_tril_mul_vec(const gp_matrix_slot& chol,
                               const double* const z,
                               double* const out) {

      const long N = chol.N;
      const long r = chol.lr_rank;
      const double* const Ut = chol.lr_Ut;
      const double* const Wt = chol.lr_Wt;
      const double* const d = chol.lr_d;
      double* const acc = numbers_kept_for_a_read(r);
      std::fill(acc, acc + r, 0.0);
      for (long i = 0; i < N; i++) {
            const double* const ui = Ut + i * r;
            const double* const wi = Wt + i * r;
            double s = 0.0;
            for (long q = 0; q < r; q++) s += ui[q] * acc[q];
            const double zi = z[i];
            out[i] = d[i] * zi + s;
            for (long q = 0; q < r; q++) acc[q] += zi * wi[q];
      }

}
inline void gp_lr_tril_T_mul_add(const gp_matrix_slot& chol,
                                 const double* const d_in,
                                 double* const adj_out,
                                 const bool overwrite) {

      const long N = chol.N;
      const long r = chol.lr_rank;
      const double* const Ut = chol.lr_Ut;
      const double* const Wt = chol.lr_Wt;
      const double* const d = chol.lr_d;
      double* const acc = numbers_kept_for_a_read(r);
      std::fill(acc, acc + r, 0.0);
      for (long j = N - 1; j >= 0; j--) {
            const double* const Uj = Ut + j * r;
            const double* const Wj = Wt + j * r;
            double s = 0.0;
            for (long q = 0; q < r; q++) s += Wj[q] * acc[q];
            const double val = d[j] * d_in[j] + s;
            if (overwrite) {
                  adj_out[j] = val;
            } else {
                  adj_out[j] += val;
            }
            const double dj = d_in[j];
            for (long q = 0; q < r; q++) acc[q] += dj * Uj[q];
      }

}
//// (M^-1 = C^-T C^-1 for lower triangular r x r factor C stored in columns)
inline void gp_inverse_from_lower_factor(const double* const C,
                                         double* const Minv,
                                         const long r) {

      double* const X = numbers_kept_for_a_read(r * r);
      std::fill(X, X + r * r, 0.0);
      for (long c = 0; c < r; c++) {
            double* const xc = X + c * r;
            xc[c] = 1.0;
            for (long b = c; b < r; b++) {
                  xc[b] /= C[b + b * r];
                  const double xb = xc[b];
                  const double* const cb = C + b * r;
                  for (long q = b + 1; q < r; q++) xc[q] -= cb[q] * xb;
            }
      }
      for (long m = 0; m < r; m++) {
            for (long k = 0; k < r; k++) {
                  const double* const xk = X + k * r;
                  const double* const xm = X + m * r;
                  double s = 0.0;
                  for (long q = std::max(k, m); q < r; q++) s += xk[q] * xm[q];
                  Minv[k + m * r] = s;
            }
      }

}
//// (multi_normal_cholesky the only reader of a factor from the expansion: the sensitivities of sigma, l and the
////  jitter in closed form, from alpha = K^-1 (y - mu) and the adjoint a of the density)
inline void gp_sensitivities_from_the_expansion(const gp_chol_thread_state& st,
                                                const gp_matrix_slot& chol) {

      const gp_matrix_slot& cov = st.slots[static_cast<std::size_t>(chol.source_cov_slot)];
      const long N = chol.N;
      const long r = chol.lr_rank;
      const double a = chol.mnc_adj;
      const double* const alpha = chol.mnc_g;
      const double* const Ut = chol.lr_Ut;
      const double* const t = chol.lr_t;
      const double* const delta = chol.lr_delta;
      const double* const C = chol.lr_C;
      const double sigma = chol.lr_sigma;
      const double inv_l = 1.0 / chol.lr_ls;
      const double inv_l3 = inv_l * inv_l * inv_l;
      double* const S1 = numbers_kept_for_a_read(r);
      double* const S1t = numbers_kept_for_a_read(r);
      double* const A0 = numbers_kept_for_a_read(r * r);
      double* const A2 = numbers_kept_for_a_read(r * r);
      double* const E = numbers_kept_for_a_read(r * r);
      std::fill(S1, S1 + r, 0.0);
      std::fill(S1t, S1t + r, 0.0);
      std::fill(A0, A0 + r * r, 0.0);
      std::fill(A2, A2 + r * r, 0.0);
      std::fill(E, E + r * r, 0.0);
      double alpha_sq = 0.0;
      double sum_inv_delta = 0.0;
      for (long i = 0; i < N; i++) {
            const double* const u = Ut + i * r;
            const double ai = alpha[i];
            const double ti2 = t[i] * t[i];
            const double inv_di = 1.0 / delta[i];
            alpha_sq += ai * ai;
            sum_inv_delta += inv_di;
            for (long k = 0; k < r; k++) {
                  S1[k] += u[k] * ai;
                  S1t[k] += u[k] * ai * ti2;
            }
            for (long m = 0; m < r; m++) {
                  const double w0 = u[m] * inv_di;
                  const double w2 = w0 * ti2;
                  const double we = w0 * inv_di;
                  double* const a0 = A0 + m * r;
                  double* const a2 = A2 + m * r;
                  double* const e = E + m * r;
                  for (long k = 0; k < r; k++) {
                        a0[k] += w0 * u[k];
                        a2[k] += w2 * u[k];
                        e[k] += we * u[k];
                  }
            }
      }
      //// (M^-1 = C^-T C^-1)
      double* const Minv = numbers_kept_for_a_read(r * r);
      gp_inverse_from_lower_factor(C, Minv, r);
      double tr_minv = 0.0;
      for (long k = 0; k < r; k++) tr_minv += Minv[k + k * r];
      double tr_minv_b = 0.0;
      double tr_minv_e = 0.0;
      for (long m = 0; m < r; m++) {
            for (long k = 0; k < r; k++) {
                  const double b_km = A2[k + m * r] * inv_l3 - A0[k + m * r] * static_cast<double>(m) * inv_l;
                  tr_minv_b += Minv[m + k * r] * b_km;
                  tr_minv_e += Minv[m + k * r] * E[k + m * r];
            }
      }
      double s1s1 = 0.0;
      double s1p_s1 = 0.0;
      for (long k = 0; k < r; k++) {
            s1s1 += S1[k] * S1[k];
            s1p_s1 += (S1t[k] * inv_l3 - static_cast<double>(k) * inv_l * S1[k]) * S1[k];
      }
      if (cov.sigma_vari != nullptr) {
            cov.sigma_vari->adj_ += (a / sigma) * (s1s1 - (static_cast<double>(r) - tr_minv));
      }
      if (cov.ls_scalar_vari != nullptr) cov.ls_scalar_vari->adj_ += a * (s1p_s1 - tr_minv_b);
      const double diag_sum = 0.5 * a * (alpha_sq - (sum_inv_delta - tr_minv_e));
      for (const gp_jitter_node* jn = cov.jitter_head; jn != nullptr; jn = jn->next) {
            if (jn->mode == 1 && jn->scalar_vari != nullptr) {
                  jn->scalar_vari->adj_ += diag_sum;
            } else if (jn->mode == 2 && jn->vec_varis != nullptr) {
                  for (long i = 0; i < N; i++) {
                        if (jn->vec_varis[i] == nullptr) continue;
                        const double* const u = Ut + i * r;
                        double q = 0.0;
                        for (long m = 0; m < r; m++) {
                              double s = 0.0;
                              for (long k = 0; k < r; k++) s += Minv[k + m * r] * u[k];
                              q += s * u[m];
                        }
                        const double kinv_ii = 1.0 / delta[i] - q / (delta[i] * delta[i]);
                        jn->vec_varis[i]->adj_ += 0.5 * a * (alpha[i] * alpha[i] - kinv_ii);
                  }
            }
      }

}
//// (x = (C C^T)^-1 b for a lower factor C of size r, b overwritten by x)
inline void gp_solve_with_a_factor_and_its_transpose(const double* const C,
                                                    double* const b,
                                                    const long r) {

      for (long q = 0; q < r; q++) {
            b[q] /= C[q + q * r];
            const double bq = b[q];
            const double* const cq = C + q * r;
            for (long a = q + 1; a < r; a++) b[a] -= cq[a] * bq;
      }
      for (long q = r - 1; q >= 0; q--) {
            const double* const cq = C + q * r;
            double s = b[q];
            for (long a = q + 1; a < r; a++) s -= cq[a] * b[a];
            b[q] = s / cq[q];
      }

}
inline void gp_reverse_of_a_factor_from_the_expansion(const gp_chol_thread_state& st,
                                                      const gp_matrix_slot& chol) {

      const gp_matrix_slot& cov = st.slots[static_cast<std::size_t>(chol.source_cov_slot)];
      const long N = chol.N;
      const long r = chol.lr_rank;
      const double* const Ut = chol.lr_Ut;
      const double* const Wt = chol.lr_Wt;
      const double* const d = chol.lr_d;
      const double* const delta = chol.lr_delta;
      const double* const t = chol.lr_t;
      const Eigen::Matrix<double, -1, -1>& Lb = chol.L_adj;
      double* const Wb = numbers_kept_for_a_read(r * N);
      double* const Ub = numbers_kept_for_a_read(r * N);
      double* const delta_b = numbers_kept_for_a_read(N);
      std::fill(Wb, Wb + r * N, 0.0);
      std::fill(Ub, Ub + r * N, 0.0);
      std::fill(delta_b, delta_b + N, 0.0);
      //// (wb_j = sum_{i>j} Lb_ij u_i and ub_i = sum_{j<i} Lb_ij w_j: when L_adj was kept as rank-1 factors
      ////  and diagonals, two O(N r) running sums avoid building L_adj or running dense GEMMs; otherwise
      ////  blocks below the diagonal by one product, the diagonal blocks below the diagonal)
      double* diag_b = nullptr;
      if (chol.L_adj_initialized) {
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> Um(Ut, r, N);
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> Wm(Wt, r, N);
            Eigen::Map<Eigen::Matrix<double, -1, -1>> WbM(Wb, r, N);
            Eigen::Map<Eigen::Matrix<double, -1, -1>> UbM(Ub, r, N);
            for (long j0 = 0; j0 < N; j0 += 144L) {
                  const long nb = std::min(144L, N - j0);
                  const long below = N - j0 - nb;
                  if (below > 0) {
                        gp_gemm_update(WbM.middleCols(j0, nb), Um.middleCols(j0 + nb, below),
                                       Lb.block(j0 + nb, j0, below, nb), false, false, 1.0);
                  }
                  if (j0 > 0) {
                        gp_gemm_update(UbM.middleCols(j0, nb), Wm.leftCols(j0),
                                       Lb.block(j0, 0, nb, j0), false, true, 1.0);
                  }
                  for (long jj = 0; jj < nb; jj++) {
                        for (long ii = jj + 1; ii < nb; ii++) {
                              const double lb = Lb.coeff(j0 + ii, j0 + jj);
                              if (lb == 0.0) continue;
                              const double* const ui = Ut + (j0 + ii) * r;
                              const double* const wj = Wt + (j0 + jj) * r;
                              double* const wbj = Wb + (j0 + jj) * r;
                              double* const ubi = Ub + (j0 + ii) * r;
                              for (long q = 0; q < r; q++) {
                                    wbj[q] += lb * ui[q];
                                    ubi[q] += lb * wj[q];
                              }
                        }
                  }
            }
      } else {
            diag_b = numbers_kept_for_a_read(N);
            std::fill(diag_b, diag_b + N, 0.0);
            double* const acc = numbers_kept_for_a_read(r);
            const auto add_rank1 = [&](const double scale,
                                       const double inv_d_scale,
                                       const double* const g,
                                       const double* const u,
                                       const double* const diag) {
                  if (scale != 0.0 && g != nullptr && u != nullptr) {
                        std::fill(acc, acc + r, 0.0);
                        for (long j = N - 1; j >= 0; j--) {
                              const double uj = scale * u[j];
                              if (uj != 0.0) {
                                    double* const wbj = Wb + j * r;
                                    for (long q = 0; q < r; q++) wbj[q] += uj * acc[q];
                              }
                              const double gj = g[j];
                              const double* const Uj = Ut + j * r;
                              for (long q = 0; q < r; q++) acc[q] += gj * Uj[q];
                        }
                        std::fill(acc, acc + r, 0.0);
                        for (long i = 0; i < N; i++) {
                              const double gi = scale * g[i];
                              if (gi != 0.0) {
                                    double* const ubi = Ub + i * r;
                                    for (long q = 0; q < r; q++) ubi[q] += gi * acc[q];
                              }
                              const double ui = u[i];
                              const double* const Wi = Wt + i * r;
                              for (long q = 0; q < r; q++) acc[q] += ui * Wi[q];
                        }
                        for (long j = 0; j < N; j++) diag_b[j] += scale * g[j] * u[j];
                  }
                  if (inv_d_scale != 0.0) {
                        for (long j = 0; j < N; j++) diag_b[j] += inv_d_scale / d[j];
                  }
                  if (diag != nullptr) {
                        for (long j = 0; j < N; j++) diag_b[j] += diag[j];
                  }
            };
            if (chol.mnc_adj != 0.0) {
                  add_rank1(chol.mnc_adj, -chol.mnc_adj, chol.mnc_g, chol.mnc_u, nullptr);
            }
            for (const gp_lr_rank1_node* rn = chol.rank1_head; rn != nullptr; rn = rn->next) {
                  add_rank1(rn->scale, rn->inv_d_scale, rn->g, rn->u, rn->diag);
            }
      }
      //// (backward Sherman-Morrison recursion: M_j^-1 = M_{j+1}^-1 + w_j w_j^T from M_N^-1 = C_N^-T C_N^-1,
      ////  adding PSD outer products so neither checkpoint recomputation nor triangular solves are needed)
      double* const Q = numbers_kept_for_a_read(r * r);
      double* const Minv = numbers_kept_for_a_read(r * r);
      double* const rhs = numbers_kept_for_a_read(r);
      double* const Qu = numbers_kept_for_a_read(r);
      double* const qv = numbers_kept_for_a_read(r);
      double* const p = numbers_kept_for_a_read(r);
      std::fill(Q, Q + r * r, 0.0);
      gp_inverse_from_lower_factor(chol.lr_C, Minv, r);
      for (long j = N - 1; j >= 0; j--) {
            const double* const u = Ut + j * r;
            const double* const w = Wt + j * r;
            const double* const wb = Wb + j * r;
            double* const ub = Ub + j * r;
            const double dj = d[j];
            const double inv_delta = 1.0 / delta[j];
            double wbw = 0.0;
            for (long a = 0; a < r; a++) wbw += wb[a] * w[a];
            const double lb_jj = chol.L_adj_initialized ? Lb.coeff(j, j) : diag_b[j];
            const double db = lb_jj - wbw / dj;
            const double eb = 0.5 * db / dj;
            delta_b[j] += eb;
            const double inv_dj = 1.0 / dj;
            for (long a = 0; a < r; a++) {
                  rhs[a] = wb[a] * inv_dj + eb * u[a];
                  p[a] = w[a] * dj;
            }
            for (long b = 0; b < r; b++) {
                  double* __restrict__ const mb = Minv + b * r;
                  const double* __restrict__ const qb = Q + b * r;
                  const double w_b = w[b];
                  double d_qv = 0.0;
                  double d_qu = 0.0;
                  for (long a = 0; a < r; a++) {
                        const double mab = mb[a] + w[a] * w_b;
                        mb[a] = mab;
                        d_qv += mab * rhs[a];
                        d_qu += qb[a] * u[a];
                  }
                  qv[b] = d_qv;
                  Qu[b] = d_qu;
            }
            double uQu = 0.0;
            for (long a = 0; a < r; a++) {
                  uQu += u[a] * Qu[a];
                  ub[a] += 2.0 * Qu[a] * inv_delta + eb * p[a] + qv[a];
            }
            delta_b[j] -= uQu * inv_delta * inv_delta;
            for (long b = 0; b < r; b++) {
                  double* __restrict__ const qb = Q + b * r;
                  const double p_b = p[b];
                  const double q_b = qv[b];
                  for (long a = 0; a < r; a++) qb[a] -= 0.5 * (qv[a] * p_b + p[a] * q_b);
            }
      }
      //// (U[i, k] = sigma e^(-t_i^2/2l^2) (t_i/l)^k / sqrt(factorial(k)): dU/dsigma = U / sigma,
      ////  dU/dl = U (t_i^2 / l^3 - k / l); the jitter is delta)
      const double inv_l = 1.0 / chol.lr_ls;
      const double inv_l3 = inv_l * inv_l * inv_l;
      double sb = 0.0;
      double lb = 0.0;
      for (long i = 0; i < N; i++) {
            const double* const u = Ut + i * r;
            const double* const ub = Ub + i * r;
            const double ti2 = t[i] * t[i] * inv_l3;
            for (long k = 0; k < r; k++) {
                  const double g = ub[k] * u[k];
                  sb += g;
                  lb += g * (ti2 - static_cast<double>(k) * inv_l);
            }
      }
      if (cov.sigma_vari != nullptr) cov.sigma_vari->adj_ += sb / chol.lr_sigma;
      if (cov.ls_scalar_vari != nullptr) cov.ls_scalar_vari->adj_ += lb;
      double delta_b_sum = 0.0;
      for (long i = 0; i < N; i++) delta_b_sum += delta_b[i];
      for (const gp_jitter_node* jn = cov.jitter_head; jn != nullptr; jn = jn->next) {
            if (jn->mode == 1 && jn->scalar_vari != nullptr) {
                  jn->scalar_vari->adj_ += delta_b_sum;
            } else if (jn->mode == 2 && jn->vec_varis != nullptr) {
                  for (long i = 0; i < N; i++) {
                        if (jn->vec_varis[i] != nullptr) jn->vec_varis[i]->adj_ += delta_b[i];
                  }
            }
      }

}
class gp_cholesky_vari final : public stan::math::vari_base {

      const long slot_idx_;
      const long evaluation_;

 public:
      explicit gp_cholesky_vari(const long slot_idx)
          : slot_idx_(slot_idx),
            evaluation_(state_of_this_thread().evaluations) {
            stan::math::ChainableStack::instance_->var_stack_.push_back(this);
      }
      void chain() final {

            if (evaluation_ != state_of_this_thread().evaluations) {
                  return;
            }
            gp_chol_thread_state& st = gp_chol_state();
            if (slot_idx_ < 0 || slot_idx_ >= st.used_slots) {
                  return;
            }
            gp_matrix_slot& chol_slot = st.slots[static_cast<std::size_t>(slot_idx_)];
            if (chol_slot.eval != evaluation_) {
                  return;
            }
            //// (cut PR1: in a loop chunk's probe pass the GP slot's change is no add, so the undo cannot mirror it)
            if (__builtin_expect(::nico::auto_chunking::off_tls_aux().c09_probe_pass_of_the_evaluation
                                     == ::nico::auto_chunking::state_of_this_thread().evaluations, 0)) {
                  ::nico::auto_chunking::off_tls_aux().c09_probe_reached_an_unmirrored_site = true;
            }
            //// (cut SA1: a loop chunk's seeded pass would change the GP slot, which the pass never sets back)
            if (__builtin_expect(off_tls_aux().c09_seeded_pass_of_the_evaluation == state_of_this_thread().evaluations, 0)) {
                  never_run_unchunked("a loop chunk's seeded pass runs gp_cholesky_vari (its adds change the GP slot)", 0);
            }
            if (chol_slot.tiled_L_ready) {
                  if (chol_slot.materialized_tri_varis != nullptr) {
                        add_the_held_diagonal_of_L_adj(chol_slot);
                        ensure_gp_chol_L_adj(chol_slot);
                        const long N = chol_slot.N;
                        long k = 0;
                        if (chol_slot.L_adj_initialized == false) {
                              for (long j = 0; j < N; j++) {
                                    for (long i = j; i < N; i++) {
                                          chol_slot.L_adj.coeffRef(i, j)
                                              = chol_slot.materialized_tri_varis[k]->adj_;
                                          k += 1;
                                    }
                              }
                              chol_slot.L_adj_initialized = true;
                        } else {
                              for (long j = 0; j < N; j++) {
                                    for (long i = j; i < N; i++) {
                                          chol_slot.L_adj.coeffRef(i, j)
                                              += chol_slot.materialized_tri_varis[k]->adj_;
                                          k += 1;
                                    }
                              }
                        }
                  }
                  if ((chol_slot.L_adj_initialized == false)
                      && (chol_slot.mnc_adj == 0.0)
                      && (chol_slot.rank1_head == nullptr)
                      && (chol_slot.held_diagonal_of_L_adj == nullptr)) {
                        return;
                  }
                  gp_matrix_slot* cov_ptr = nullptr;
                  const gp_matrix_slot* owner_ptr = nullptr;
                  bool fuse_cov_sens = false;
                  if (chol_slot.source_cov_slot >= 0) {
                        cov_ptr = &st.slots[static_cast<std::size_t>(chol_slot.source_cov_slot)];
                        owner_ptr = &gp_offdiag_owner(st, *cov_ptr);
                        fuse_cov_sens = (cov_ptr->readers_of_the_covariance == 1)
                                        && (cov_ptr->materialized_tri_varis == nullptr)
                                        && (cov_ptr->L_adj_initialized == false)
                                        && (cov_ptr->direct_G_slot < 0)
                                        && (cov_ptr->ard_length_scale == false)
                                        && (cov_ptr->N == chol_slot.N)
                                        && gp_has_sq_dist_source(*owner_ptr);
                  }
                  gp_chol_reverse_tiled(chol_slot, cov_ptr, owner_ptr, fuse_cov_sens);
                  if (fuse_cov_sens) {
                        return;
                  }
                  const long N = chol_slot.N;
                  const long B = chol_slot.tile_B;
                  const long T = chol_slot.tile_T;
                  const long B2 = B * B;
                  const double* const gbase = chol_slot.G_tiles.data();
                  if (chol_slot.source_cov_slot >= 0) {
                        ensure_gp_chol_L_adj(*cov_ptr);
                        const bool the_first_reader = (cov_ptr->L_adj_initialized == false);
                        for (long tj = 0; tj < T; tj++) {
                              const long j0 = tj * B;
                              const long bj = (B < (N - j0)) ? B : (N - j0);
                              for (long ti = tj; ti < T; ti++) {
                                    const long i0 = ti * B;
                                    const long bi = (B < (N - i0)) ? B : (N - i0);
                                    const double* const gptr = gbase + gp_tile_index(ti, tj) * B2;
                                    for (long c = 0; c < bj; c++) {
                                          const long r_start = (ti == tj) ? c : 0L;
                                          const double* const col_p = gptr + c * bi;
                                          for (long r = r_start; r < bi; r++) {
                                                const double before = the_first_reader
                                                    ? 0.0
                                                    : cov_ptr->L_adj.coeff(i0 + r, j0 + c);
                                                cov_ptr->L_adj.coeffRef(i0 + r, j0 + c) = before + col_p[r];
                                          }
                                    }
                              }
                        }
                        cov_ptr->L_adj_initialized = true;
                  } else if (chol_slot.plain_A_varis != nullptr) {
                        for (long tj = 0; tj < T; tj++) {
                              const long j0 = tj * B;
                              const long bj = (B < (N - j0)) ? B : (N - j0);
                              for (long ti = tj; ti < T; ti++) {
                                    const long i0 = ti * B;
                                    const long bi = (B < (N - i0)) ? B : (N - i0);
                                    const double* const gptr = gbase + gp_tile_index(ti, tj) * B2;
                                    for (long c = 0; c < bj; c++) {
                                          const long r_start = (ti == tj) ? c : 0L;
                                          const double* const col_p = gptr + c * bi;
                                          const long col_off = (j0 + c) * N;
                                          for (long r = r_start; r < bi; r++) {
                                                stan::math::vari* const vi = chol_slot.plain_A_varis[(i0 + r) + col_off];
                                                if (vi != nullptr) vi->adj_ += col_p[r];
                                          }
                                    }
                              }
                        }
                  }
                  return;
            }
            add_the_held_diagonal_of_L_adj(chol_slot);
            if (chol_slot.materialized_tri_varis != nullptr) {
                  ensure_gp_chol_L_adj(chol_slot);
                  const long N = chol_slot.N;
                  long k = 0;
                  if (!chol_slot.L_adj_initialized) {
                        for (long j = 0; j < N; j++) {
                              for (long i = j; i < N; i++) {
                                    chol_slot.L_adj.coeffRef(i, j)
                                        = chol_slot.materialized_tri_varis[k++]->adj_;
                              }
                        }
                        chol_slot.L_adj_initialized = true;
                  } else {
                        for (long j = 0; j < N; j++) {
                              for (long i = j; i < N; i++) {
                                    chol_slot.L_adj.coeffRef(i, j)
                                        += chol_slot.materialized_tri_varis[k++]->adj_;
                              }
                        }
                  }
            }
            const ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1,-1>* G_ptr = nullptr;
            if (!chol_slot.L_adj_initialized) {
                  if (chol_slot.mnc_adj == 0.0 && chol_slot.rank1_head == nullptr) return;
                  if (chol_slot.lr_rank > 0 && chol_slot.source_cov_slot >= 0) {
                        if (chol_slot.rank1_head == nullptr) {
                              gp_sensitivities_from_the_expansion(st, chol_slot);
                        } else {
                              gp_reverse_of_a_factor_from_the_expansion(st, chol_slot);
                        }
                        return;
                  }
                  if (chol_slot.rank1_head != nullptr) {
                        ensure_gp_chol_L_adj(chol_slot);
                  } else {
#ifndef NICOSTAN_A4_FUSED
                        //// (cut ZS1: the closed form below, G = a/2 (g g' - (L L')^-1), is a rewrite of Stan's reverse of
                        ////  cholesky_decompose, built only with NICOSTAN_A4_FUSED; in A1 multi_normal_cholesky always builds
                        ////  Stan's L_adj (operations_piece_10, mnc_adj is never set), so this is a stop by name, never a route)
                        throw std::logic_error("auto-chunking: multi_normal_cholesky's deferred adjoint reached the closed "
                                               "form of the factor's reverse, which only an A4 build has (cut ZS1)");
#endif
                        const long N = chol_slot.N;
                        chol_slot.upper_holds_cov_k = false;
                        gp_trtri_lower_rec(chol_slot.mat);
                        gp_lauum_lower_rec(chol_slot.mat);
                        const ::Eigen::Map<const ::Eigen::Matrix<double, -1, 1>> g(chol_slot.mnc_g, N);
                        const double a = chol_slot.mnc_adj;
                        for (long j = 0; j < N; j++) {
                              const double gj = g.coeff(j);
                              chol_slot.mat.coeffRef(j, j)
                                  = 0.5 * a * (gj * gj - chol_slot.mat.coeff(j, j));
                              const long rem = N - 1 - j;
                              if (rem > 0) {
                                    chol_slot.mat.col(j).tail(rem)
                                        = a * (gj * g.tail(rem) - chol_slot.mat.col(j).tail(rem));
                              }
                        }
                        G_ptr = &chol_slot.mat;
                  }
            }
            if (chol_slot.L_adj_initialized) {
                  if (chol_slot.lr_rank > 0 && chol_slot.source_cov_slot >= 0) {
                        gp_reverse_of_a_factor_from_the_expansion(st, chol_slot);
                        return;
                  }
                  //// (GEN-2a: pure-scalar cache-oblivious chunked reverse of cholesky_decompose at every N)
                  gp_chol_reverse_recursive(chol_slot.mat, chol_slot.L_adj);
                  G_ptr = &chol_slot.L_adj;
            }
            const ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1,-1>& G = *G_ptr;
            if (chol_slot.source_cov_slot >= 0) {
                  //// (cut CV1 (b) + GEN-2b: when a covariance has a single direct reader and no materialized
                  ////  varis, forward chol_slot.L_adj directly by index (zero allocation, zero copy); multi-reader
                  ////  covariances accumulate into cov_slot.L_adj in exact tape order as before)
                  gp_matrix_slot& cov_slot = st.slots[static_cast<std::size_t>(chol_slot.source_cov_slot)];
                  if (G_ptr == &chol_slot.L_adj && cov_slot.readers_of_the_covariance == 1
                      && cov_slot.materialized_tri_varis == nullptr
                      && cov_slot.L_adj_initialized == false && cov_slot.direct_G_slot < 0
                      && cov_slot.N == chol_slot.N) {
                        cov_slot.direct_G_slot = slot_idx_;
                        cov_slot.L_adj_initialized = true;
                  } else {
                        ensure_gp_chol_L_adj(cov_slot);
                        const bool the_first_reader = (cov_slot.L_adj_initialized == false);
                        const long N_of_the_covariance = cov_slot.N;
                        for (long j = 0; j < N_of_the_covariance; j++) {
                              for (long i = j; i < N_of_the_covariance; i++) {
                                    const double before = the_first_reader ? 0.0 : cov_slot.L_adj.coeff(i, j);
                                    cov_slot.L_adj.coeffRef(i, j) = before + G.coeff(i, j);
                              }
                        }
                        cov_slot.L_adj_initialized = true;
                  }
            } else if (chol_slot.plain_A_varis != nullptr) {
                  const long N = chol_slot.N;
                  for (long j = 0; j < N; j++) {
                        stan::math::vari* const d_vi = chol_slot.plain_A_varis[j + j * N];
                        if (d_vi != nullptr) d_vi->adj_ += G.coeff(j, j);
                        for (long i = j + 1; i < N; i++) {
                              //// (cut SY1: stock's A.adj().triangularView<Lower>() += L_adj, the lower element only,
                              ////  column by column; the upper element takes nothing)
                              stan::math::vari* const lo_vi = chol_slot.plain_A_varis[i + j * N];
                              if (lo_vi != nullptr) lo_vi->adj_ += G.coeff(i, j);
                        }
                  }
            }

      }
      void set_zero_adjoint() noexcept final {

            if (evaluation_ != state_of_this_thread().evaluations) {
                  return;
            }
            gp_chol_thread_state& st = gp_chol_state();
            if (slot_idx_ < 0 || slot_idx_ >= st.used_slots) {
                  return;
            }
            gp_matrix_slot& s = st.slots[static_cast<std::size_t>(slot_idx_)];
            if (s.eval != evaluation_) {
                  return;
            }
            s.L_adj_initialized = false;
            s.held_diagonal_of_L_adj = nullptr;
            s.mnc_adj = 0.0;
            s.mnc_u = nullptr;
            s.mnc_g = nullptr;
            s.rank1_head = nullptr;
            if (s.materialized_tri_varis != nullptr) {
                  const long n_tri = s.N * (s.N + 1) / 2;
                  for (long k = 0; k < n_tri; k++) s.materialized_tri_varis[k]->adj_ = 0.0;
            }

      }

};
class gp_cov_vari final : public stan::math::vari_base {

      const long slot_idx_;
      const long evaluation_;

 public:
      explicit gp_cov_vari(const long slot_idx)
          : slot_idx_(slot_idx),
            evaluation_(state_of_this_thread().evaluations) {
            stan::math::ChainableStack::instance_->var_stack_.push_back(this);
      }
      void chain() final {

            if (evaluation_ != state_of_this_thread().evaluations) {
                  return;
            }
            gp_chol_thread_state& st = gp_chol_state();
            if (slot_idx_ < 0 || slot_idx_ >= st.used_slots) {
                  return;
            }
            gp_matrix_slot& slot = st.slots[static_cast<std::size_t>(slot_idx_)];
            //// (cut CV1 (a): the covariance's reverse runs here, ONCE, on the sum its readers left: a materialized
            ////  covariance's shared varis, or the L_adj its direct readers (cholesky_decompose, multi_normal_lpdf, trace)
            ////  added into; stock's one reverse of the covariance's node after all its readers)
            const bool materialized = slot.materialized_tri_varis != nullptr;
            if (slot.eval != evaluation_ || (!materialized && !slot.L_adj_initialized)) {
                  return;
            }
            //// (cut PR1: in a loop chunk's probe pass the GP slot's change is no add, so the undo cannot mirror it)
            if (__builtin_expect(::nico::auto_chunking::off_tls_aux().c09_probe_pass_of_the_evaluation
                                     == ::nico::auto_chunking::state_of_this_thread().evaluations, 0)) {
                  ::nico::auto_chunking::off_tls_aux().c09_probe_reached_an_unmirrored_site = true;
            }
            //// (cut SA1: a loop chunk's seeded pass would change the GP slot, which the pass never sets back)
            if (__builtin_expect(off_tls_aux().c09_seeded_pass_of_the_evaluation == state_of_this_thread().evaluations, 0)) {
                  never_run_unchunked("a loop chunk's seeded pass runs gp_cov_vari (its adds change the GP slot)", 0);
            }
            if (slot.sensitivities_fused_done) {
                  return;
            }
            const long N = slot.N;
            if (materialized) {
                  //// (cut CV1 (2): materialized readers and direct readers of one covariance add in two channels, not in
                  ////  stock's tape order: a named stop until they are put in it)
                  if (slot.L_adj_initialized) {
                        never_run_unchunked("a GP covariance read both by its materialized elements and directly "
                                            "(cholesky_decompose, multi_normal_lpdf or trace)", N * N);
                  }
                  ensure_gp_chol_L_adj(slot);
                  long k = 0;
                  for (long j = 0; j < N; j++) {
                        for (long i = j; i < N; i++) {
                              slot.L_adj.coeffRef(i, j) = slot.materialized_tri_varis[k++]->adj_;
                        }
                  }
            }
            const bool use_direct_G = (materialized == false)
                && (slot.direct_G_slot >= 0) && (slot.direct_G_slot < st.used_slots)
                && (st.slots[static_cast<std::size_t>(slot.direct_G_slot)].eval == evaluation_);
            if (use_direct_G) {
                  const gp_matrix_slot& src_chol = st.slots[static_cast<std::size_t>(slot.direct_G_slot)];
                  const bool has_upper_k = src_chol.upper_holds_cov_k
                      && (src_chol.mat.rows() == N) && (src_chol.mat.cols() == N);
                  const double* const upper_k_mat = has_upper_k ? src_chol.mat.data() : nullptr;
                  const long upper_k_ld = has_upper_k ? static_cast<long>(src_chol.mat.outerStride()) : 0L;
                  accumulate_gp_cov_sensitivities(st, slot, src_chol.L_adj, upper_k_mat, upper_k_ld);
            } else {
                  accumulate_gp_cov_sensitivities(st, slot, slot.L_adj, nullptr, 0L);
            }

      }
      void set_zero_adjoint() noexcept final {

            if (evaluation_ != state_of_this_thread().evaluations) {
                  return;
            }
            gp_chol_thread_state& st = gp_chol_state();
            if (slot_idx_ < 0 || slot_idx_ >= st.used_slots) {
                  return;
            }
            gp_matrix_slot& slot = st.slots[static_cast<std::size_t>(slot_idx_)];
            if (slot.eval != evaluation_) {
                  return;
            }
            if (slot.materialized_tri_varis != nullptr) {
                  const long n_tri = slot.N * (slot.N + 1) / 2;
                  for (long k = 0; k < n_tri; k++) slot.materialized_tri_varis[k]->adj_ = 0.0;
            }
            //// (cut CV1 (d): the direct readers' sum starts again from 0 in the next reverse)
            slot.L_adj_initialized = false;
            slot.direct_G_slot = -1;
            slot.sensitivities_fused_done = false;

      }

};
inline void materialize_gp_matrix_whole(stan::math::var* x,
                                        const long slot_idx,
                                        const Eigen::Index rows,
                                        const Eigen::Index cols) {

      gp_chol_thread_state& st = gp_chol_state();
      if (slot_idx < 0 || slot_idx >= st.used_slots || rows != cols) {
            write_not_a_number(x, rows * cols);
            return;
      }
      gp_matrix_slot& slot = st.slots[static_cast<std::size_t>(slot_idx)];
      const long N = static_cast<long>(rows);
      const long n_tri = N * (N + 1) / 2;
      stan::math::vari** tri_varis = slot.materialized_tri_varis;
      const bool first_mat = (tri_varis == nullptr);
      if (first_mat) {
            tri_varis = pointers_kept_for_a_read<stan::math::vari*>(n_tri);
            slot.materialized_tri_varis = tri_varis;
      }
      if (slot.kind == gp_slot_cov) {
#ifdef NICOSTAN_A4_FUSED
            //// (stays: A4 only, under the #ifdef NICOSTAN_A4_FUSED above; A1 never reaches it)
            if (first_mat && N < 128L) (void)(new gp_cov_vari(slot_idx));
#else
#endif
            gp_matrix_slot& owner = gp_offdiag_owner_mut(st, slot);
            ensure_gp_offdiag_k(owner);
            const double* const ok = owner.offdiag_k.data();
            long k = 0;
            long pos = 0;
            for (long j = 0; j < N; j++) {
                  const double dv = slot.has_diag_vec ? slot.diag_vec.coeff(j) : slot.diag_val;
                  stan::math::vari* const d_vi
                      = first_mat ? new stan::math::vari(dv, false) : tri_varis[k];
                  tri_varis[k++] = d_vi;
                  x[j + j * N] = stan::math::var(d_vi);
                  for (long i = j + 1; i < N; i++) {
                        const double kv = ok[pos++];
                        stan::math::vari* const vi
                            = first_mat ? new stan::math::vari(kv, false) : tri_varis[k];
                        tri_varis[k++] = vi;
                        x[i + j * N] = stan::math::var(vi);
                        x[j + i * N] = stan::math::var(vi);
                  }
            }
      } else {
            ensure_gp_chol_mat(slot);
            stan::math::vari* const upper_zero = new stan::math::vari(0.0, false);
            long k = 0;
            for (long j = 0; j < N; j++) {
                  for (long i = 0; i < j; i++) x[i + j * N] = stan::math::var(upper_zero);
                  for (long i = j; i < N; i++) {
                        stan::math::vari* const vi = first_mat
                            ? new stan::math::vari(slot.mat.coeff(i, j), false)
                            : tri_varis[k];
                        tri_varis[k++] = vi;
                        x[i + j * N] = stan::math::var(vi);
                  }
            }
      }

}
class gp_lt_mv_vari final : public stan::math::vari_base {

      const long mv_idx_;
      const long evaluation_;

 public:
      explicit gp_lt_mv_vari(const long mv_idx)
          : mv_idx_(mv_idx),
            evaluation_(state_of_this_thread().evaluations) {
            stan::math::ChainableStack::instance_->var_stack_.push_back(this);
      }
      void chain() final {

            if (evaluation_ != state_of_this_thread().evaluations) {
                  return;
            }
            gp_chol_thread_state& st = gp_chol_state();
            if (mv_idx_ < 0 || mv_idx_ >= st.used_mv_slots) {
                  return;
            }
            gp_lt_mv_slot& mv = st.mv_slots[static_cast<std::size_t>(mv_idx_)];
            if (mv.chol_slot < 0 || mv.chol_slot >= st.used_slots) {
                  return;
            }
            gp_matrix_slot& chol = st.slots[static_cast<std::size_t>(mv.chol_slot)];
            if (chol.eval != evaluation_) {
                  return;
            }
            //// (cut PR1: in a loop chunk's probe pass the GP slot's change is no add, so the undo cannot mirror it)
            if (__builtin_expect(::nico::auto_chunking::off_tls_aux().c09_probe_pass_of_the_evaluation
                                     == ::nico::auto_chunking::state_of_this_thread().evaluations, 0)) {
                  ::nico::auto_chunking::off_tls_aux().c09_probe_reached_an_unmirrored_site = true;
            }
            //// (cut SA1: a loop chunk's seeded pass would change the GP slot, which the pass never sets back)
            if (__builtin_expect(off_tls_aux().c09_seeded_pass_of_the_evaluation == state_of_this_thread().evaluations, 0)) {
                  never_run_unchunked("a loop chunk's seeded pass runs gp_lt_mv_vari (its adds change the GP slot)", 0);
            }
            const long N = mv.N;
            if (mv.replay_varis != nullptr) {
                  for (long i = 0; i < N; i++) {
                        if (mv.replay_varis[i] != nullptr) {
                              mv.f_adj.coeffRef(i) += mv.replay_varis[i]->adj_;
                        }
                  }
            }
            if (mv.mode == 2) {
                  if (chol.kind == gp_slot_cov) {
                        double untouched_sum = 0.0;
                        if (chol.diag_varis == nullptr) {
                              untouched_sum = mv.f_adj.sum();
                              for (const gp_jitter_node* jn = chol.jitter_head; jn != nullptr;
                                   jn = jn->next) {
                                    if (jn->mode == 1 && jn->scalar_vari != nullptr) {
                                          jn->scalar_vari->adj_ += untouched_sum;
                                    } else if (jn->mode == 2 && jn->vec_varis != nullptr) {
                                          for (long i = 0; i < N; i++) {
                                                if (jn->vec_varis[i] != nullptr) {
                                                      jn->vec_varis[i]->adj_ += mv.f_adj.coeff(i);
                                                }
                                          }
                                    }
                              }
                        } else {
                              for (long i = 0; i < N; i++) {
                                    stan::math::vari* const dv = chol.diag_varis[i];
                                    const double gi = mv.f_adj.coeff(i);
                                    if (dv != nullptr) {
                                          if (reinterpret_cast<std::uintptr_t>(dv) > 1) {
                                                dv->adj_ += gi;
                                          }
                                    } else {
                                          untouched_sum += gi;
                                          for (const gp_jitter_node* jn = chol.jitter_head;
                                               jn != nullptr; jn = jn->next) {
                                                if (jn->mode == 1 && jn->scalar_vari != nullptr) {
                                                      jn->scalar_vari->adj_ += gi;
                                                } else if (jn->mode == 2 && jn->vec_varis != nullptr
                                                           && jn->vec_varis[i] != nullptr) {
                                                      jn->vec_varis[i]->adj_ += gi;
                                                }
                                          }
                                    }
                              }
                        }
                        if (chol.sigma_vari != nullptr) {
                              chol.sigma_vari->adj_ += 2.0 * chol.sigma_val * untouched_sum;
                        }
                        return;
                  }
                  accumulate_gp_chol_rank1(chol, 0.0, nullptr, nullptr, mv.f_adj.data());
                  return;
            }
            if (mv.mode == 1) {
                  mv.tmp_z_adj = mv.f_adj;
                  if (chol.tiled_L_ready) {
                        gp_tiled_tril_T_solve_vec(chol, mv.tmp_z_adj.data());
                  } else {
                        ensure_gp_chol_mat(chol);
                        chol.mat.triangularView<Eigen::Lower>().transpose().solveInPlace(mv.tmp_z_adj);
                  }
                  if (mv.z_adjoints != nullptr) {
                        Eigen::Map<Eigen::Matrix<double, -1, 1>>(mv.z_adjoints, N).noalias()
                            += mv.tmp_z_adj;
                  }
                  if (mv.z_varis != nullptr) {
                        for (long j = 0; j < N; j++) {
                              if (mv.z_varis[j] != nullptr) {
                                    mv.z_varis[j]->adj_ += mv.tmp_z_adj.coeff(j);
                              }
                        }
                  }
                  accumulate_gp_chol_rank1(chol, -1.0, mv.tmp_z_adj.data(), mv.f_vals.data(), nullptr);
                  return;
            }
            if (mv.z_adjoints != nullptr) {
                  if (chol.tiled_L_ready) {
                        gp_tiled_tril_T_mul_add(chol, mv.f_adj.data(), mv.z_adjoints, false);
                  } else if (chol.lr_rank > 0 && (chol.lr_mat_initialized == false)) {
                        gp_lr_tril_T_mul_add(chol, mv.f_adj.data(), mv.z_adjoints, false);
                  } else {
                        mv.tmp_z_adj.noalias()
                            = chol.mat.triangularView<Eigen::Lower>().transpose() * mv.f_adj;
                        Eigen::Map<Eigen::Matrix<double, -1, 1>>(mv.z_adjoints, N).noalias()
                            += mv.tmp_z_adj;
                  }
            }
            if (mv.z_varis != nullptr) {
                  if (chol.tiled_L_ready) {
                        gp_tiled_tril_T_mul_add(chol, mv.f_adj.data(), mv.tmp_z_adj.data(), true);
                  } else if (chol.lr_rank > 0 && (chol.lr_mat_initialized == false)) {
                        gp_lr_tril_T_mul_add(chol, mv.f_adj.data(), mv.tmp_z_adj.data(), true);
                  } else {
                        mv.tmp_z_adj.noalias()
                            = chol.mat.triangularView<Eigen::Lower>().transpose() * mv.f_adj;
                  }
                  for (long j = 0; j < N; j++) {
                        if (mv.z_varis[j] != nullptr) mv.z_varis[j]->adj_ += mv.tmp_z_adj.coeff(j);
                  }
            }
            accumulate_gp_chol_rank1(chol, 1.0, mv.f_adj.data(), mv.z_val.data(), nullptr);

      }
      void set_zero_adjoint() noexcept final {

            if (evaluation_ != state_of_this_thread().evaluations) {
                  return;
            }
            gp_chol_thread_state& st = gp_chol_state();
            if (mv_idx_ < 0 || mv_idx_ >= st.used_mv_slots) {
                  return;
            }
            gp_lt_mv_slot& mv = st.mv_slots[static_cast<std::size_t>(mv_idx_)];
            mv.f_adj.setZero();
            if (mv.replay_varis != nullptr) {
                  for (long i = 0; i < mv.N; i++) {
                        if (mv.replay_varis[i] != nullptr) mv.replay_varis[i]->adj_ = 0.0;
                  }
            }

      }

};
inline stan::math::var ensure_gp_mv_replay_var(gp_lt_mv_slot& mv,
                                               const long r) {

      if (mv.replay_varis == nullptr) {
            mv.replay_varis = pointers_kept_for_a_read<stan::math::vari*>(mv.N);
            std::memset(mv.replay_varis, 0, static_cast<std::size_t>(mv.N) * sizeof(stan::math::vari*));
      }
      if (mv.replay_varis[r] == nullptr) {
            mv.replay_varis[r] = new stan::math::vari(mv.f_vals.coeff(r), false);
      }
      return stan::math::var(mv.replay_varis[r]);

}
inline const stan::math::var* replay_of_a_gp_lt_mv_at_rows(operation& op,
                                                           const long* rows,
                                                           const long n) {

      gp_lt_mv_slot& mv = gp_chol_state().mv_slots[op.position];
      stan::math::var_value<double>* out = vars_kept_for_a_read(n);
      for (long i = 0; i < n; i++) {
            const long r = rows == nullptr ? i : rows[i];
            new (&out[i]) stan::math::var_value<double>(ensure_gp_mv_replay_var(mv, r));
      }
      return out;

}
inline const stan::math::var* replay_of_a_gp_lt_mv(operation& op) {

      return replay_of_a_gp_lt_mv_at_rows(op, nullptr, op.R);

}
inline std::uintptr_t hold_gp_lt_mv_operation(const long mv_idx,
                                              const long N) {

      gp_lt_mv_slot& mv = gp_chol_state().mv_slots[static_cast<std::size_t>(mv_idx)];
      const long k = next_operation();
      operation& op = state_of_this_thread().pool[k];
      op.name = -1;
      op.n_operands = 0;
      op.R = N;
      op.whole = nullptr;
      op.part = nullptr;
      op.gathers = false;
      op.scans = false;
      op.rows = nullptr;
      op.reads_the_nuisance_block = true;
      op.position = static_cast<std::size_t>(mv_idx);
      op.nuisance_stride = 1;
      op.one_piece = !rows_are_cut(N);
      op.folds = false;
      op.selects_one_row = false;
      op.nuisance_values = mv.f_vals.data();
      op.nuisance_gradient = mv.f_adj.data();
      op.forward = &forward_of_a_nuisance_column;
      op.reverse = &reverse_of_a_nuisance_column;
      op.replay = &replay_of_a_gp_lt_mv;
      size_the_workspace(op, 0, 0);
      op.replay_at_rows = &replay_of_a_gp_lt_mv_at_rows;
      op.replay_at_rows_of = &replay_of_a_gp_lt_mv;
      return static_cast<std::uintptr_t>(k + 1);

}
class gp_cov_diag_elem_vari final : public stan::math::vari {

      const long slot_idx_;
      const long diag_i_;
      const long evaluation_;

 public:
      gp_cov_diag_elem_vari(
          const long slot_idx,
          const long diag_i,
          const double val)
          : stan::math::vari(val),
            slot_idx_(slot_idx),
            diag_i_(diag_i),
            evaluation_(state_of_this_thread().evaluations) {}
      void chain() final {

            if (evaluation_ != state_of_this_thread().evaluations) {
                  return;
            }
            gp_chol_thread_state& st = gp_chol_state();
            if (slot_idx_ < 0 || slot_idx_ >= st.used_slots) {
                  return;
            }
            const gp_matrix_slot& slot = st.slots[static_cast<std::size_t>(slot_idx_)];
            if (slot.eval != evaluation_) {
                  return;
            }
            //// (cut PR1: in a loop chunk's probe pass the GP slot's change is no add, so the undo cannot mirror it)
            if (__builtin_expect(::nico::auto_chunking::off_tls_aux().c09_probe_pass_of_the_evaluation
                                     == ::nico::auto_chunking::state_of_this_thread().evaluations, 0)) {
                  ::nico::auto_chunking::off_tls_aux().c09_probe_reached_an_unmirrored_site = true;
            }
            //// (cut SA1: a loop chunk's seeded pass would add onto the GP slot's own nodes, outside the nodes it sets back)
            if (__builtin_expect(off_tls_aux().c09_seeded_pass_of_the_evaluation == state_of_this_thread().evaluations, 0)) {
                  never_run_unchunked("a loop chunk's seeded pass runs gp_cov_diag_elem_vari (its adds change the GP slot)", 0);
            }
            if (slot.sigma_vari != nullptr) {
                  slot.sigma_vari->adj_ += adj_ * (2.0 * slot.sigma_val);
            }
            for (const gp_jitter_node* jn = slot.jitter_head; jn != nullptr; jn = jn->next) {
                  if (jn->mode == 1 && jn->scalar_vari != nullptr) {
                        jn->scalar_vari->adj_ += adj_;
                  } else if (jn->mode == 2 && jn->vec_varis != nullptr
                             && jn->vec_varis[diag_i_] != nullptr) {
                        jn->vec_varis[diag_i_]->adj_ += adj_;
                  }
            }

      }

};
inline bool gp_element_raw_is_read(const var_matrix& x,
                                   const Eigen::Index row,
                                   const Eigen::Index col,
                                   std::uintptr_t& out_raw) {

      if (row != col) return false;
      const var_matrix_storage& storage = reinterpret_cast<const var_matrix_storage&>(x);
      if (!storage.nico_in_columns()) return false;
      if (state_of_this_thread().inside != 0 || !evaluation_runs()) return false;
      const long idx = gp_matrix_slot_index(storage, x.rows(), x.cols());
      if (idx < 0 || row != col || row < 0 || row >= x.rows()) return false;
      const gp_matrix_slot& slot = gp_chol_state().slots[static_cast<std::size_t>(idx)];
      if (slot.kind != gp_slot_cov) return false;
      const double dv = slot.has_diag_vec ? slot.diag_vec.coeff(row) : slot.diag_val;
      if (slot.diag_varis != nullptr && slot.diag_varis[row] != nullptr) {
            stan::math::vari* const dv_vi = slot.diag_varis[row];
            out_raw = reinterpret_cast<std::uintptr_t>(dv_vi) > 1
                          ? reinterpret_cast<std::uintptr_t>(dv_vi)
                          : stan::math::var_value<double>(dv).vi_.raw();
            return true;
      }
      stan::math::vari_value<double>* const made_node = new gp_cov_diag_elem_vari(idx, row, dv);
      out_raw = reinterpret_cast<std::uintptr_t>(made_node);
      return true;

}
inline bool gp_element_is_read(const var_matrix& x,
                               const Eigen::Index row,
                               const Eigen::Index col,
                               stan::math::var_value<double>& out) {

      std::uintptr_t raw = 0;
      if (!gp_element_raw_is_read(x, row, col, raw)) return false;
      out = stan::math::var_value<double>(reinterpret_cast<stan::math::vari_value<double>*>(raw));
      return true;

}
inline bool clone_gp_matrix_if_tagged(var_matrix& dst,
                                      const var_matrix& src) {

      const auto& s = reinterpret_cast<const var_matrix_storage&>(src);
      if (!is_gp_tagged_storage(s)) return false;
      const long src_idx = gp_matrix_slot_index(s, src.rows(), src.cols());
      if (src_idx < 0) return false;
      const long N = static_cast<long>(src.rows());
      const long dst_idx = alloc_gp_matrix_slot(N);
      gp_chol_thread_state& st = gp_chol_state();
      const gp_matrix_slot& s_slot = st.slots[static_cast<std::size_t>(src_idx)];
      gp_matrix_slot& d_slot = st.slots[static_cast<std::size_t>(dst_idx)];
      d_slot.kind = s_slot.kind;
      d_slot.D = s_slot.D;
      d_slot.source_cov_slot = s_slot.source_cov_slot;
      d_slot.offdiag_owner_slot
          = s_slot.offdiag_owner_slot >= 0 ? s_slot.offdiag_owner_slot : src_idx;
      d_slot.sigma_val = s_slot.sigma_val;
      d_slot.sigma_vari = s_slot.sigma_vari;
      d_slot.ard_length_scale = s_slot.ard_length_scale;
      d_slot.ls_scalar_val = s_slot.ls_scalar_val;
      d_slot.ls_scalar_vari = s_slot.ls_scalar_vari;
      if (s_slot.ard_length_scale) {
            d_slot.ls_vec_val = s_slot.ls_vec_val;
            d_slot.ls_vec_varis = s_slot.ls_vec_varis;
            d_slot.coords = s_slot.coords;
      }
      d_slot.jitter_head = s_slot.jitter_head;
      d_slot.has_diag_vec = s_slot.has_diag_vec;
      d_slot.diag_val = s_slot.diag_val;
      if (s_slot.has_diag_vec) {
            gp_resize_persistent_vec(d_slot.diag_vec, N);
            d_slot.diag_vec = s_slot.diag_vec;
      }
      if (s_slot.diag_varis != nullptr) {
            d_slot.diag_varis = pointers_kept_for_a_read<stan::math::vari*>(N);
            std::memcpy(d_slot.diag_varis, s_slot.diag_varis,
                        static_cast<std::size_t>(N) * sizeof(stan::math::vari*));
      }
      if (s_slot.kind == gp_slot_chol) {
            if (s_slot.source_cov_slot >= 0 && s_slot.source_cov_slot < st.used_slots) {
                  st.slots[static_cast<std::size_t>(s_slot.source_cov_slot)].readers_of_the_covariance += 1;
            }
            if (s_slot.tiled_L_ready) {
                  d_slot.upper_holds_cov_k = false;
                  d_slot.lr_mat_initialized = false;
                  d_slot.tile_B = s_slot.tile_B;
                  d_slot.tile_T = s_slot.tile_T;
                  d_slot.tiled_L_ready = true;
                  d_slot.tiled_mat_unpacked = false;
                  const long tile_elems = gp_tile_storage_elems(N, s_slot.tile_B);
                  if (tile_elems > 0L) {
                        gp_ensure_tile_buf(d_slot.L_tiles, N, tile_elems);
                        gp_ensure_tile_work(d_slot, N);
                        std::memcpy(d_slot.L_tiles.data(), s_slot.L_tiles.data(), static_cast<std::size_t>(tile_elems) * sizeof(double));
                  }
            } else {
            d_slot.upper_holds_cov_k = (s_slot.lr_rank <= 0 || s_slot.lr_mat_initialized)
                ? s_slot.upper_holds_cov_k
                : false;
            d_slot.lr_mat_initialized = s_slot.lr_mat_initialized;
            //// (sized by the sizing gradients before the seal; a new size after it is an error naming it)
            if (::nico::made_once_per_chain::state_of_this_chain().is_sealed
                && ((((s_slot.lr_rank <= 0) || s_slot.lr_mat_initialized)
                     && ((d_slot.mat.rows() != N) || (d_slot.mat.cols() != N)))
                    || (!bigger_than_min_of_50_and_chunk_size(N)
                        && ((d_slot.L_adj.rows() != N) || (d_slot.L_adj.cols() != N))))) {
                  throw std::runtime_error("auto-chunking: a copied GP matrix slot asked for a new size during"
                                           " sampling, outside the workspace of the chain made once before sampling");
            }
            if (s_slot.lr_rank <= 0 || s_slot.lr_mat_initialized) {
                  if (d_slot.mat.rows() != N || d_slot.mat.cols() != N) d_slot.mat.resize(N, N);
                  d_slot.mat = s_slot.mat;
            }
            if (!bigger_than_min_of_50_and_chunk_size(N) && (d_slot.L_adj.rows() != N || d_slot.L_adj.cols() != N)) d_slot.L_adj.resize(N, N);
            }
            d_slot.L_adj_initialized = false;
            d_slot.held_diagonal_of_L_adj = nullptr;
            d_slot.plain_A_varis = s_slot.plain_A_varis;
            d_slot.lr_rank = s_slot.lr_rank;
            d_slot.lr_sigma = s_slot.lr_sigma;
            d_slot.lr_ls = s_slot.lr_ls;
            d_slot.lr_Ut = s_slot.lr_Ut;
            d_slot.lr_t = s_slot.lr_t;
            d_slot.lr_delta = s_slot.lr_delta;
            d_slot.lr_Wt = s_slot.lr_Wt;
            d_slot.lr_d = s_slot.lr_d;
            d_slot.lr_ckpt = s_slot.lr_ckpt;
            d_slot.lr_seg = s_slot.lr_seg;
            d_slot.lr_C = s_slot.lr_C;
      }
      if (d_slot.kind == gp_slot_chol) {
            (void)(new gp_cholesky_vari(dst_idx));
#ifdef NICOSTAN_A4_FUSED
      //// (stays: A4 only, under the #ifdef NICOSTAN_A4_FUSED above; A1 takes the #else branch below)
      } else if (d_slot.kind == gp_slot_cov && N >= 128L) {
#else
      } else if (d_slot.kind == gp_slot_cov) {
#endif
            (void)(new gp_cov_vari(dst_idx));
      }
      tag_var_matrix_with_gp_slot(dst, N, dst_idx);
      return true;

}
inline std::uintptr_t* columns_on_the_arena(const Eigen::Index cols) {

      std::uintptr_t* table = pointers_kept_for_a_read<std::uintptr_t>(cols);
      for (Eigen::Index j = 0; j < cols; j++) table[j] = 0;
      return table;

}
inline bool fill_simple_written_columns(stan::math::var* x,
                                        const std::uintptr_t* table,
                                        const Eigen::Index rows,
                                        const Eigen::Index cols) {

      state_of_the_thread& s = state_of_this_thread();
      const auto is_trivial_base = [&](const operation& base,
                                       bool& is_nan_base,
                                       double& const_val,
                                       stan::math::vari*& const_node) -> bool {
            const_node = nullptr;
            if (base.whole != nullptr) return false;
            if (base.replay == &replay_of_unwritten_values) {
                  is_nan_base = true;
                  return true;
            }
            if (base.name == static_cast<int>(::nico::chunked_var::call::of_multiply) && base.n_operands == 2
                && base.operands[1].kind == one_number && base.operands[1].number == 1.0) {
                  const operand& o0 = base.operands[0];
                  if (o0.kind == one_number || o0.kind == one_integer) {
                        is_nan_base = false;
                        const_val = o0.number;
                        return true;
                  }
                  if (o0.kind == one_var && o0.node != nullptr) {
                        is_nan_base = false;
                        const_node = o0.node;
                        return true;
                  }
            }
            return false;
      };
      for (Eigen::Index j = 0; j < cols; j++) {
            if (table[j] == 0) continue;
            long cur = static_cast<long>(table[j] >> 3) - 1;
            int depth = 0;
            while (depth <= 16) {
                  if (cur < 0 || cur >= static_cast<long>(s.pool.size())) return false;
                  const operation& op = s.pool[static_cast<std::size_t>(cur)];
                  if (op.whole != nullptr || op.R != rows) return false;
                  if (op.replay == &replay_of_a_written_element && op.n_operands == 2) {
                        if (op.shared) return false;
                        const operand& t = op.operands[1];
                        if (t.kind != one_var && t.kind != one_number && t.kind != one_integer) return false;
                        if (op.winning_row < 0 || op.winning_row >= rows) return false;
                        const operand& o0 = op.operands[0];
                        if (o0.kind != held_operation || o0.operation < 0
                            || o0.operation >= static_cast<long>(s.pool.size()) || o0.operation == cur) {
                              return false;
                        }
                        cur = o0.operation;
                        ++depth;
                        continue;
                  }
                  bool is_nan_base = false;
                  double const_val = 0.0;
                  stan::math::vari* const_node = nullptr;
                  if (!is_trivial_base(op, is_nan_base, const_val, const_node)) return false;
                  break;
            }
            if (depth > 16) return false;
      }
      if (x == nullptr) return true;
      for (Eigen::Index j = 0; j < cols; j++) {
            stan::math::var* column = x + j * rows;
            if (table[j] == 0) {
                  write_not_a_number(column, rows);
                  continue;
            }
            const operation* links[16];
            int depth = 0;
            long cur = static_cast<long>(table[j] >> 3) - 1;
            bool is_nan_base = true;
            double const_val = 0.0;
            stan::math::vari* const_node = nullptr;
            while (true) {
                  const operation& op = s.pool[static_cast<std::size_t>(cur)];
                  if (op.replay == &replay_of_a_written_element && op.n_operands == 2) {
                        links[depth++] = &op;
                        cur = op.operands[0].operation;
                  } else {
                        (void)is_trivial_base(op, is_nan_base, const_val, const_node);
                        break;
                  }
            }
            if (is_nan_base) {
                  write_not_a_number(column, rows);
            } else {
                  const stan::math::var fill_v = const_node != nullptr
                      ? stan::math::var(const_node) : stan::math::var(const_val);
                  for (Eigen::Index i = 0; i < rows; i++) column[i] = fill_v;
            }
            for (int d = depth - 1; d >= 0; d--) {
                  const operation& w = *links[d];
                  const operand& t = w.operands[1];
                  column[w.winning_row] = t.kind == one_var
                      ? stan::math::var(t.node) : stan::math::var(t.number);
            }
      }
      return true;

}
template <typename M>
inline bool can_materialize_simple_written_matrix(const M& m) {

      if constexpr (!std::is_same<std::decay_t<M>, var_matrix>::value) {
            return false;
      } else {
            const auto& st = reinterpret_cast<const var_matrix_storage&>(m);
            if (!st.nico_in_columns() || is_gp_tagged_storage(st)
                || m.rows() <= 0 || m.cols() <= 0
                || (more_than_one_chunk() && rows_are_cut(static_cast<long>(m.rows())))) {
                  return false;
            }
            return fill_simple_written_columns(nullptr, st.nico_table(), m.rows(), m.cols());
      }

}
inline void make_the_columns_whole(stan::math::var* x,
                                   const std::uintptr_t* table,
                                   const Eigen::Index rows,
                                   const Eigen::Index cols) {

      if (more_than_one_chunk() && rows_are_cut(static_cast<long>(rows))) {
            //// (columns that hold no operation have nothing to run: they are made as a block of the storage made
            ////  once, through vars_on_the_arena, and nothing runs unchunked)
            bool all_empty = true;
            for (Eigen::Index j = 0; j < cols; j++) {
                  if (table[j] != 0) { all_empty = false; break; }
            }
            if (!all_empty) {
                  never_run_unchunked("make_the_columns_whole", static_cast<long>(rows));
            }
      }
      if (cols > 0 && ((table[0] >> 3) & gp_matrix_tag_bit) != 0) {
            const long slot_idx
                = static_cast<long>(((table[0] >> 3) & (gp_matrix_tag_bit - 1))) - 1;
            materialize_gp_matrix_whole(x, slot_idx, rows, cols);
            return;
      }

      if (fill_simple_written_columns(x, table, rows, cols)) return;
      whole_together_through_closings(table, cols, rows);
      for (Eigen::Index j = 0; j < cols; j++) {
            stan::math::var* column = x + j * rows;
            if (table[j] == 0) {
                  write_not_a_number(column, rows);
                  continue;
            }
            const stan::math::var* whole = whole_vars_of_the_operation(table[j] >> 3);
            for (Eigen::Index i = 0; i < rows; i++) column[i] = whole[i];
      }

}
inline const stan::math::var* replay_of_an_affine_view(operation& op);
inline bool fill_simple_affine_rows(stan::math::var_value<double>* x,
                                    const std::uintptr_t* table,
                                    const Eigen::Index rows,
                                    const Eigen::Index cols) {

      if (rows <= 0 || cols <= 0) return false;
      const state_of_the_thread& s = state_of_this_thread();
      const long pool_n = static_cast<long>(s.pool.size());
      for (Eigen::Index i = 0; i < rows; i++) {
            if (table[i] == 0) continue;
            const long cur = static_cast<long>(table[i] >> 3) - 1;
            if (cur < 0 || cur >= pool_n) return false;
            const operation& rop = s.pool[static_cast<std::size_t>(cur)];
            if (rop.whole != nullptr || rop.replay != &replay_of_an_affine_view
                || rop.R != cols || rop.n_operands < 2) {
                  return false;
            }
            const long first = static_cast<long>(rop.operands[1].number);
            const long stride = rop.operands[1].stride;
            if (first < 0 || stride < 1) return false;
            const long last = first + (static_cast<long>(cols) - 1L) * stride;
            const operand& base = rop.operands[0];
            if ((base.kind == small_vars || base.kind == cut_vars)
                && base.vars != nullptr && base.stride == 1) {
                  if (last >= base.rows) return false;
                  continue;
            }
            if (base.kind == held_operation && base.operation >= 0 && base.operation < pool_n) {
                  const operation& gop = s.pool[static_cast<std::size_t>(base.operation)];
                  if (gop.whole != nullptr || gop.replay != &replay_of_a_gather
                      || gop.n_operands < 2 || last >= gop.R) {
                        return false;
                  }
                  const operand& gv = gop.operands[0];
                  const int* const idx = gop.operands[1].integers;
                  if ((gv.kind != small_vars && gv.kind != cut_vars)
                      || gv.vars == nullptr || gv.stride != 1 || idx == nullptr) {
                        return false;
                  }
                  for (Eigen::Index j = 0; j < cols; j++) {
                        const int g = idx[first + static_cast<long>(j) * stride];
                        if (g < 1 || g > gv.rows) return false;
                  }
                  continue;
            }
            return false;
      }
      for (Eigen::Index i = 0; i < rows; i++) {
            if (table[i] == 0) {
                  for (Eigen::Index j = 0; j < cols; j++) write_not_a_number(x + j * rows + i, 1);
                  continue;
            }
            const operation& rop
                = s.pool[static_cast<std::size_t>((table[i] >> 3) - 1)];
            const long first = static_cast<long>(rop.operands[1].number);
            const long stride = rop.operands[1].stride;
            const operand& base = rop.operands[0];
            if (base.kind == small_vars || base.kind == cut_vars) {
                  const stan::math::var* const sv = base.vars;
                  for (Eigen::Index j = 0; j < cols; j++) {
                        x[j * rows + i] = sv[first + static_cast<long>(j) * stride];
                  }
            } else {
                  const operation& gop = s.pool[static_cast<std::size_t>(base.operation)];
                  const stan::math::var* const sv = gop.operands[0].vars;
                  const int* const idx = gop.operands[1].integers;
                  for (Eigen::Index j = 0; j < cols; j++) {
                        x[j * rows + i] = sv[idx[first + static_cast<long>(j) * stride] - 1];
                  }
            }
      }
      return true;

}
inline void make_the_rows_whole(stan::math::var_value<double>* x,
                                const std::uintptr_t* table,
                                const Eigen::Index rows,
                                const Eigen::Index cols) {

      if (more_than_one_chunk() && rows_are_cut(static_cast<long>(cols))) {
            never_run_unchunked("make_the_rows_whole", static_cast<long>(cols));
      }
      if (fill_simple_affine_rows(x, table, rows, cols)) return;
      whole_together_through_closings(table, rows, cols);
      for (Eigen::Index i = 0; i < rows; i++) {
            const stan::math::var_value<double>* whole = table[i] == 0
                ? nullptr : whole_vars_of_the_operation(table[i] >> 3);
            for (Eigen::Index j = 0; j < cols; j++) {
                  if (whole == nullptr) write_not_a_number(x + j * rows + i, 1);
                  else x[j * rows + i] = whole[j];
            }
      }

}
__attribute__((noinline)) inline void rows_of_an_affine_view_cold(operation& op,
                                                           const long b,
                                                           const long n,
                                                           const long first,
                                                           const long stride,
                                                           const bool slices) {

      long* __restrict__ dst = op.list_of_the_source;
      const long* __restrict__ given = op.rows;
      if (stride == 1) {
            if (given != nullptr && slices && n > 0 && given[n - 1] - given[0] == n - 1) {
                  bool cont = true;
                  const long g0 = given[0];
                  for (long i = 1; i < n; i++) {
                        if (given[i] != g0 + i) {
                              cont = false;
                              break;
                        }
                  }
                  if (cont) {
                        op.rows_of_the_source = nullptr;
                        op.first_of_the_source = first + g0;
                        return;
                  }
            }
            op.rows_of_the_source = dst;
            if (given == nullptr) {
                  for (long i = 0; i < n; i++) dst[i] = first + b + i;
            } else {
                  for (long i = 0; i < n; i++) dst[i] = first + given[i];
            }
            return;
      }
      long low = std::numeric_limits<long>::max();
      long high = std::numeric_limits<long>::min();
      for (long i = 0; i < n; i++) {
            const long row = given == nullptr ? b + i : given[i];
            const long s = first + row * stride;
            dst[i] = s;
            const long d = s - i;
            if (d < low) low = d;
            if (d > high) high = d;
      }
      if (slices && n > 0 && low == high) {
            op.rows_of_the_source = nullptr;
            op.first_of_the_source = low;
      } else {
            op.rows_of_the_source = dst;
      }

}
inline void rows_of_an_affine_view(operation& op,
                                    const long b,
                                    const long n) {

      const long first = static_cast<long>(op.operands[1].number);
      const long stride = op.operands[1].stride;
      const bool slices = rows_as_slices;
      if (__builtin_expect(slices && op.rows == nullptr && stride == 1, 1)) {
            op.rows_of_the_source = nullptr;
            op.first_of_the_source = first + b;
            return;
      }
      rows_of_an_affine_view_cold(op, b, n, first, stride, slices);

}
//// (rows first + i stride of its source: the source's vars of all rows, made once, at those rows)
inline const stan::math::var* replay_of_an_affine_view_at_rows(operation& op,
                                                   const long* rows,
                                                   const long n) {

      inside_the_engine inside;
      const operand& o = op.operands[0];
      const long first = static_cast<long>(op.operands[1].number);
      const long stride = op.operands[1].stride;
      long* source = rows_kept_for_a_read(n);
      for (long i = 0; i < n; i++) source[i] = first + (rows == nullptr ? i : rows[i]) * stride;
      if (o.kind == held_operation || o.kind == cut_numbers_with_adjoints) return vars_at_rows(o, source, n);
      stan::math::var_value<double>* x = vars_kept_for_a_read(n);
      for (long i = 0; i < n; i++) {
            new (&x[i]) stan::math::var_value<double>(o.vars[source[i]]);
      }
      return x;

}
inline const stan::math::var* replay_of_an_affine_view(operation& op) {

      return replay_of_an_affine_view_at_rows(op, nullptr, op.R);

}
//// (cut RP2 p2: number_to_make_fresh -1 is today's path exactly. A number given (a freed block's view, RP2's arm,
////  after the sweep of that number) makes the plain of_an_index view at that number: no whole-range return, no
////  range_cse lookup, no pointwise rebuild; it is still recorded in range_cse as today)
inline operand range_of_an_operand(const operand& source,
                                    const long first,
                                    const long count,
                                    const long stride,
                                    const long number_to_make_fresh) {

      const bool at_a_given_number = number_to_make_fresh >= 0;
      if (!at_a_given_number
          && (source.kind == held_operation
              || (source.kind == cut_numbers_with_adjoints && source.operation >= 0))
          && first == 0 && stride == 1 && count == source.rows) {
            return source;
      }
      state_of_the_thread& st = state_of_this_thread();
      operand base = source;
      long eff_first = first;
      long eff_stride = stride;
      const auto op_is_open_rec = [&](const operation& rop) noexcept {
            return rop.recurrence >= 0 && rop.recurrence < st.recurrences_taken
                && st.recurrences[rop.recurrence].open;
      };
      for (int depth = 0; !at_a_given_number && depth < 8 && base.kind == held_operation && base.operation >= 0
                          && base.operation < static_cast<long>(st.pool.size()); depth++) {
            const operation& s_op = st.pool[static_cast<std::size_t>(base.operation)];
            if (s_op.replay == &replay_of_an_affine_view && s_op.n_operands >= 2) {
                  const long f0 = static_cast<long>(s_op.operands[1].number);
                  const long st0 = s_op.operands[1].stride;
                  eff_first = f0 + eff_first * st0;
                  eff_stride = st0 * eff_stride;
                  base = s_op.operands[0];
                  if (base.kind == held_operation && eff_first == 0 && eff_stride == 1
                      && count == base.rows) {
                        return base;
                  }
                  continue;
            }
            if (eff_stride == 1 && eff_first >= 0 && count > 0
                && s_op.source_rows_of == &rows_of_concatenated_columns && s_op.n_operands == 2
                && s_op.operands[0].leading <= 0 && !op_is_open_rec(s_op)) {
                  const long r0 = s_op.operands[0].rows;
                  if (eff_first + count <= r0) {
                        base = s_op.operands[0];
                        if (base.kind == held_operation && eff_first == 0 && count == base.rows) {
                              return base;
                        }
                        continue;
                  }
                  if (eff_first >= r0 && eff_first + count <= s_op.R) {
                        eff_first -= r0;
                        base = s_op.operands[1];
                        if (base.kind == held_operation && eff_first == 0 && count == base.rows) {
                              return base;
                        }
                        continue;
                  }
            }
            break;
      }
      const bool can_cse = base.kind == held_operation && base.operation >= 0
          && base.operation < static_cast<long>(st.pool.size())
          && base.stride == 1 && base.positions == nullptr && count > 0 && eff_first >= 0
          && !op_is_open_rec(st.pool[static_cast<std::size_t>(base.operation)]);
      std::size_t cse_slot = 0;
      if (can_cse) {
            auto& rc_tbl = off_tls_aux().range_cse;
            const std::uintptr_t h
                = (static_cast<std::uintptr_t>(base.operation) * 11400714819323198485ULL)
                ^ (static_cast<std::uintptr_t>(eff_first) * 0x9E3779B97F4A7C15ULL)
                ^ (static_cast<std::uintptr_t>(count) * 0xBF58476D1CE4E5B9ULL)
                ^ static_cast<std::uintptr_t>(eff_stride);
            cse_slot = static_cast<std::size_t>((h >> 11) ^ h) & (rc_tbl.size() - 1U);
            for (std::size_t probe = 0; !at_a_given_number && probe < 2U; probe++) {
                  const auto& e = rc_tbl[(cse_slot + probe) & (rc_tbl.size() - 1U)];
                  if (e.evaluation == st.evaluations && e.src_op == base.operation
                      && e.first == eff_first && e.count == count && e.stride == eff_stride
                      && e.out_op >= 0 && e.out_op < st.taken
                      && st.pool[static_cast<std::size_t>(e.out_op)].R == count) {
                        operation_is_shared(static_cast<std::uintptr_t>(e.out_op + 1));
                        operand hit;
                        hit.kind = held_operation;
                        hit.operation = e.out_op;
                        hit.rows = count;
                        return hit;
                  }
            }
      }
      const auto record_range_cse = [&](const long out_op) {
            if (!can_cse) return;
            auto& rc_tbl = off_tls_aux().range_cse;
            std::size_t dst = cse_slot;
            if (rc_tbl[dst].evaluation == st.evaluations) {
                  dst = (cse_slot + 1U) & (rc_tbl.size() - 1U);
            }
            rc_tbl[dst] = off_tls_aux_tables::range_cse_entry{
                st.evaluations, base.operation, eff_first, count, eff_stride, out_op};
      };
      if (!at_a_given_number && can_cse && eff_stride == 1 && rows_are_cut(count)) {
            const long base_op_idx = base.operation;
            const operation& s_op = st.pool[static_cast<std::size_t>(base_op_idx)];
            if (s_op.n_operands == 1 && s_op.chain == nullptr && !s_op.gathers && !s_op.concatenates
                && !s_op.scans && !s_op.folds && !s_op.selects_one_row && s_op.recurrence < 0
                && s_op.connected_closing == nullptr && !s_op.reads_the_nuisance_block
                && s_op.original < 0 && s_op.replay != nullptr && s_op.forward_is_pointwise_of_one
                && eff_first + count <= s_op.R) {
                  const operand in0 = s_op.operands[0];
                  operand sliced_in0;
                  bool has_sliced = false;
                  if (in0.kind == cut_numbers_with_adjoints && in0.stride == 1
                      && in0.positions == nullptr && in0.operation >= 0
                      && in0.operation < static_cast<long>(st.pool.size())
                      && stan::math::internal::nicostan_nuisance_block_of_this_chain() != nullptr) {
                        const operation& np = st.pool[static_cast<std::size_t>(in0.operation)];
                        if (np.reads_the_nuisance_block && np.nuisance_stride == 1
                            && eff_first + count <= np.R) {
                              const std::uintptr_t nh = hold_a_read_of_the_nuisance_block(
                                  np.position + static_cast<std::size_t>(eff_first), count);
                              sliced_in0.kind = held_operation;
                              sliced_in0.operation = static_cast<long>(nh - 1);
                              sliced_in0.rows = count;
                              sliced_in0.leading = count;
                              bind_a_read_of_the_nuisance_block(sliced_in0);
                              has_sliced = true;
                        }
                  } else if ((in0.kind == cut_vars || in0.kind == small_vars)
                             && in0.positions == nullptr && in0.cols == 1 && in0.vars != nullptr
                             && eff_first + count <= in0.rows) {
                        sliced_in0 = in0;
                        sliced_in0.vars = in0.vars + eff_first * in0.stride;
                        sliced_in0.rows = count;
                        sliced_in0.leading = count;
                        sliced_in0.kind = rows_are_cut(count) ? cut_vars : small_vars;
                        has_sliced = true;
                  } else if ((in0.kind == cut_numbers || in0.kind == small_numbers)
                             && in0.positions == nullptr && in0.cols == 1 && in0.numbers != nullptr
                             && eff_first + count <= in0.rows) {
                        sliced_in0 = in0;
                        sliced_in0.numbers = in0.numbers + eff_first * in0.stride;
                        sliced_in0.rows = count;
                        sliced_in0.leading = count;
                        sliced_in0.kind = rows_are_cut(count) ? cut_numbers : small_numbers;
                        has_sliced = true;
                  }
                  if (has_sliced) {
                        const long k_pw = next_operation();
                        const operation& src_pw = st.pool[static_cast<std::size_t>(base_op_idx)];
                        operation& op_pw = st.pool[static_cast<std::size_t>(k_pw)];
                        op_pw.name = src_pw.name;
                        op_pw.propto = src_pw.propto;
                        op_pw.reads_the_nuisance_block = false;
                        op_pw.gathers = false;
                        op_pw.source = 0;
                        op_pw.source_rows_of = nullptr;
                        op_pw.folds = false;
                        op_pw.selects_one_row = false;
                        op_pw.scans = false;
                        op_pw.rows = nullptr;
                        op_pw.n_operands = 1;
                        op_pw.operands[0] = sliced_in0;
                        op_pw.R = count;
                        op_pw.one_piece = !rows_are_cut(count);
                        op_pw.whole = nullptr;
                        op_pw.part = nullptr;
                        op_pw.forward = src_pw.forward;
                        op_pw.reverse = src_pw.reverse;
                        op_pw.replay = src_pw.replay;
                        op_pw.replay_at_rows = src_pw.replay_at_rows;
                        op_pw.replay_at_rows_of = src_pw.replay_at_rows_of;
                        op_pw.forward_is_pointwise_of_one = true;
                        op_pw.scratch_columns = src_pw.scratch_columns;
                        std::memcpy(op_pw.call_object, src_pw.call_object, sizeof(op_pw.call_object));
                        size_the_workspace(op_pw, src_pw.small_values.rows(), 0);
                        record_range_cse(k_pw);
                        operand out_pw;
                        out_pw.kind = held_operation;
                        out_pw.operation = k_pw;
                        out_pw.rows = count;
                        return out_pw;
                  }
            }
      }
      operand index;
      index.rows = count;
      index.number = static_cast<double>(eff_first);
      index.stride = eff_stride;
      const long k = next_operation(number_to_make_fresh);
      operation& op = st.pool[static_cast<std::size_t>(k)];
      op.name = static_cast<int>(::nico::chunked_var::call::of_an_index);
      op.propto = false;
      op.reads_the_nuisance_block = false;
      op.gathers = true;
      op.source = 0;
      op.source_rows_of = &rows_of_an_affine_view;
      op.folds = false;
      op.selects_one_row = false;
      op.scans = false;
      op.rows = nullptr;
      op.n_operands = 2;
      op.operands[0] = base;
      bind_a_read_of_the_nuisance_block(op.operands[0]);
      op.operands[1] = index;
      op.R = count;
      op.one_piece = !rows_are_cut(op.R);
      op.whole = nullptr;
      op.part = nullptr;
      op.forward = &kernel_of_one_operand<values_of_an_index>::forward;
      op.reverse = &kernel_of_one_operand<values_of_an_index>::reverse;
      op.replay = &replay_of_an_affine_view;
      op.forward_only_reads_its_operands = base.rows > numbers_of_one_chunk();
      size_the_workspace(op, 0, 0);
      record_range_cse(k);
      operand out;
      out.kind = held_operation;
      out.operation = k;
      out.rows = count;
      return out;

}
//// (RP2 p2: every caller takes the next number, as it always has)
inline operand range_of_an_operand(const operand& source,
                                    const long first,
                                    const long count,
                                    const long stride) {

      return range_of_an_operand(source, first, count, stride, -1);

}
template <typename V>
//// (cut RS1, for RV2: the range's stride, so reverse is the range (n - 1, n, -1) of its source, a held view with no
////  stores of its own; every other caller passes 1)
inline var_vector range_of_a_vector(const V& v,
                                     const Eigen::Index first,
                                     const Eigen::Index count,
                                     const Eigen::Index stride) {

      //// (an empty range: an empty vector, no element and no buffer; it was var_vector(0))
      if (count == 0) return {};
      //// (the segment of a vector the engine does not hold, copied whole, is a container made during sampling,
      ////  whatever its size: stopped by name whenever this route runs; it was: if (not element_is_the_engines(v))
      ////  return var_vector(v.segment(first, count)))
      //// (now: its count vars copied into the store made once (vars_kept_for_a_read), each placed by new, and read
      ////  there by the vector returned (nico_view); never v's own storage, so a write to the result never reaches v)
      if (!element_is_the_engines(v)) {
            // never_run_unchunked("range_of_a_vector (a segment of a vector the engine does not hold, copied whole)",
            //                     static_cast<long>(count));
            // return {};
            stan::math::var_value<double>* const kept_of_v = vars_kept_for_a_read(static_cast<long>(count));
            for (Eigen::Index r = 0; r < count; r++) {
                  new (&kept_of_v[r]) stan::math::var_value<double>(v.coeff(first + r * stride));
            }
            var_vector viewed_of_v;
            storage_of(viewed_of_v).nico_view(kept_of_v, count);
            return viewed_of_v;
      }
      operand source;
      (void)bind(source, v);
      //// (cut RS1: the zero-op rows below are read at first + r, so only a range of stride 1 takes them)
      if (stride == 1 && more_than_one_chunk() && !rows_are_cut(static_cast<long>(count))
          && state_of_this_thread().inside == 0 && !state_of_this_thread().reverse_ran && evaluation_runs()) {
            //// (the count vars of the slice: the store made once (vars_kept_for_a_read), filled in place and viewed
            ////  by the vector returned; no buffer of the vector's own; it was var_vector out(count))
            stan::math::var_value<double>* const kept = vars_kept_for_a_read(static_cast<long>(count));
            for (Eigen::Index r = 0; r < count; r++) new (&kept[r]) stan::math::var_value<double>();
            bool all_zero_op = true;
            for (Eigen::Index r = 0; r < count; r++) {
                  if (!try_zero_op_single_row_var(source, static_cast<long>(first + r), 0, kept[r])) {
                        all_zero_op = false;
                        break;
                  }
            }
            if (all_zero_op) {
                  var_vector viewed;
                  storage_of(viewed).nico_view(kept, count);
                  return viewed;
            }
      }
      source = range_of_an_operand(source, first, count, stride);
      var_vector out;
      storage_of(out).nico_hold(static_cast<std::uintptr_t>(source.operation + 1), count);
      return out;

}
inline std::vector<stan::math::var_value<double>> range_of_a_held_array(
    const std::vector<stan::math::var_value<double>>& x,
    const Eigen::Index first,
    const Eigen::Index count) {

      if (count == 0) return {};
      operand source;
      (void)bind(source, x);
      source = range_of_an_operand(source, first, count);
      return held_array(static_cast<std::uintptr_t>(source.operation + 1), count);

}

////

