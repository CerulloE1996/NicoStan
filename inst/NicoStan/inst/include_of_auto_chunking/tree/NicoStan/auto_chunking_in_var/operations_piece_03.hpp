#pragma once
//// -------------------------------------------------------------------------------------
//// Return a valid 1-based held operation handle for an operand, wrapping non-held
//// operands (such as unwrapped parameter columns or nuisance slices) into a single
//// held identity operation so callers never pass 0 to nico_hold or held_array.
inline std::uintptr_t held_operation_handle_of(
    const operand& source,
    const long rows) {

      if ((source.kind == held_operation || source.kind == cut_numbers_with_adjoints)
          && source.operation >= 0) {
            return static_cast<std::uintptr_t>(source.operation + 1);
      }
      const operand zero;
      const long op_idx = connect_two_operands(
          source,
          zero,
          rows,
          false);
      return static_cast<std::uintptr_t>(op_idx + 1);

}
//// (cut RP2 p3, defined in operations_piece_07.hpp: a matrix every view word of which holds
////  the evaluation's completed-fill mark, with that fill's entry still at its address, gives the entry to the vector
////  made of all of it; the mark's number + 1 then, else 0)
inline std::uintptr_t vec_collapse_vector_takes_a_completed_matrix_fill(const var_matrix_storage& storage,
                                                                        const long rows,
                                                                        const long cols,
                                                                        const void* matrix,
                                                                        const void* out);
template <typename V, typename M>
inline bool vector_from_held_columns(V& out,
                                     const M& matrix) {

      if constexpr (!std::is_same<V, var_vector>::value) {
            return false;
      } else if constexpr (!std::is_same<M, var_matrix>::value) {
            if (state_of_this_thread().inside != 0 || !evaluation_runs()
            || !vector_has_a_connection(matrix)) return false;
            operand source;
            if (!bind_a_connected_vector(source, matrix)) return false;
            if (source.kind == held_operation) {
                  const operation& op = state_of_this_thread().pool[source.operation];
                  if (op.whole != nullptr && op.recurrence < 0 && op.R == matrix.size()) {
                        storage_of(out).nico_view(const_cast<stan::math::var*>(op.whole), matrix.size());
                        return true;
                  }
            } else {
                  source = range_of_an_operand(source, 0, matrix.size(), 1);
            }
            storage_of(out).nico_hold(static_cast<std::uintptr_t>(source.operation + 1), matrix.size());
            return true;
      } else {
            if (state_of_this_thread().inside != 0 || !evaluation_runs() || matrix.rows() <= 0
            || matrix.cols() <= 0) return false;
            const auto& storage = reinterpret_cast<const var_matrix_storage&>(matrix);
            if (is_gp_tagged_storage(storage)) {
                  (void)matrix.data();
                  return false;
            }
            {
                  //// (cut RP2 p3: a matrix filled whole and completed, held now by the mark: its entry goes to out, the
                  ////  vector made of all of it, so the closing on out meets it by &out)
                  const std::uintptr_t mark_number = vec_collapse_vector_takes_a_completed_matrix_fill(storage,
                                                                                                       matrix.rows(),
                                                                                                       matrix.cols(),
                                                                                                       static_cast<const void*>(&matrix),
                                                                                                       static_cast<const void*>(&out));
                  if (mark_number != 0) {
                        storage_of(out).nico_hold(mark_number, matrix.rows() * matrix.cols());
                        return true;
                  }
            }
            {
                  //// (a matrix that is a stretch of one vector: that vector's rows, no list at a stride)
                  operand stretch;
                  long base = 0;
                  if (matrix_is_a_stretch_of_one_vector(storage, matrix.rows(), matrix.cols(), stretch, base)) {
                        const long count = matrix.rows() * matrix.cols();
                        const bool all_of_it
                            = base == 0 && count == state_of_this_thread().pool[stretch.operation].R;
                        const operand source = all_of_it ? stretch : range_of_an_operand(stretch, base, count);
                        operation_is_shared(static_cast<std::uintptr_t>(source.operation + 1));
                        storage_of(out).nico_hold(static_cast<std::uintptr_t>(source.operation + 1), count);
                        return true;
                  }
            }
            if (storage.nico_in_rows()) {
                  const auto& pool = state_of_this_thread().pool;
                  bool all_whole = true;
                  for (Eigen::Index r = 0; all_whole && r < matrix.rows(); r++) {
                        const std::uintptr_t num = storage.nico_operation_of_the_row(r);
                        if (num == 0 || static_cast<long>(num) - 1 >= static_cast<long>(pool.size())) {
                              all_whole = false;
                        } else {
                              const operation& rop = pool[static_cast<std::size_t>(num - 1)];
                              all_whole = rop.whole != nullptr && rop.recurrence < 0
                                          && rop.R == matrix.cols();
                        }
                  }
                  if (all_whole) {
                        (void)matrix.data();
                        return false;
                  }
                  const operand source = connect_rows_of_a_vector(
                      storage,
                      matrix.cols(),
                      0,
                      matrix.rows());
                  storage_of(out).nico_hold(
                      held_operation_handle_of(
                          source,
                          matrix.size()),
                      matrix.size());
                  return true;
            }
            if (!storage.nico_in_columns() || is_gp_tagged_storage(storage)) {
                  return false;
            }
            const operand source = connect_columns_of_a_vector(
                storage,
                matrix.rows(),
                0,
                matrix.cols());
            storage_of(out).nico_hold(
                held_operation_handle_of(
                    source,
                    matrix.size()),
                matrix.size());
            return true;
      }

}

inline const char* name_of_an_operation(const operation& op) {

      if (op.chain != nullptr) return "a chain of arithmetic";
      return op.name >= 0 ? ::nico::chunked_var::names_of_the_calls[op.name] : "a read of the nuisance block";

}

//// (a closing that reads values only: an operation whose values of every row this evaluation keeps is read
//// there, as numbers, and is not run again)
inline bool values_are_kept(const operation& h) {

      return h.R > 0 && !is_open_recurrence(h)
          && h.evaluation_of_the_kept_rows == state_of_this_thread().evaluations && h.rows_kept == h.R;

}
//// (row i of an operation is among the rows whose values it has kept in this evaluation)
inline bool row_is_kept_of(const operation& h,
                           const long i) {

      const operation& keeper = h.original >= 0 ? state_of_this_thread().pool[h.original] : h;
      if (is_open_recurrence(h) || is_open_recurrence(keeper)
          || keeper.evaluation_of_the_kept_rows != state_of_this_thread().evaluations || keeper.rows_kept == 0
          || i < 0 || i >= keeper.R) return false;
      if (keeper.rows_kept == keeper.R) return true;
      if (h.scans || h.folds || h.selects_one_row || h.recurrence >= 0
          || h.connected_closing != nullptr) return false;
      return keeper.row_is_kept == nullptr ? i < keeper.rows_kept : keeper.row_is_kept[i] != 0;

}
inline void give_the_kept_values(const operation& reader,
                                 operand& o) {

      operation& h = state_of_this_thread().pool[o.operation];
      h.kept_values_were_read = true;
      h.evaluation_its_kept_values_were_last_read = state_of_this_thread().evaluations;
      the_vector_of_the_engine_may_grow(state_of_this_thread().given_kept_values, state_of_this_thread().given_kept_values.size() + 1, "the given kept values of the thread");
      state_of_this_thread().given_kept_values.emplace_back(&o, o);
      o.kind = rows_are_cut(h.R) ? cut_numbers : small_numbers;
      o.operation = -1;
      o.vars = nullptr;
      o.adjoints = nullptr;
      o.numbers = h.kept_values;
      o.rows = h.R;
      o.cols = 1;
      o.stride = 1;
      o.object = nullptr;
      //// (a concatenation keeps its layout in the leading of its operands)
      if (!reader.concatenates) o.leading = h.R;

}
//// (operation number of the pool keeps the values it makes in the closing that runs: numbers on the arena of the
//// evaluation, taken at the first closing of the evaluation that keeps them)
inline void keep_the_values_of(operation& h,
                               const long number) {

      if (h.keeps_its_values || h.R <= 0 || is_open_recurrence(h)) return;
      if (h.evaluation_of_the_kept_rows != state_of_this_thread().evaluations) {
            h.evaluation_of_the_kept_rows = state_of_this_thread().evaluations;
            h.rows_kept = 0;
            int columns = 0;
            if (h.chain != nullptr) {
                  const chain_of_arithmetic& steps = *h.chain;
                  for (int s = 0; s + 1 < steps.steps; s++) {
                        if (steps.step[s].kind == chain_function && steps.column_of_step[s] >= columns) {
                              columns = steps.column_of_step[s] + 1;
                        }
                  }
            }
            h.kept_values = numbers_kept_for_values(h.R * (1 + columns));
            if (columns > 0) {
                  kept_steps_of_a_chain* const e = kept_steps_at(h.kept_values, true);
                  if (e != nullptr) {
                        e->columns = columns;
                        e->rows = 0;
                  }
            } else {
                  forget_the_kept_steps_at(h.kept_values);
            }
            the_vector_of_the_engine_may_grow(state_of_this_thread().shared_temps->kept_op_ids, state_of_this_thread().shared_temps->kept_op_ids.size() + 1, "the kept operation ids of the thread");
            state_of_this_thread().shared_temps->kept_op_ids.push_back(number);
            h.row_is_kept = nullptr;
            state_of_this_thread().reported_numbers_kept += h.R;
            ++state_of_this_thread().reported_operations_that_kept;
      }
      h.keeps_its_values = true;
      the_vector_of_the_engine_may_grow(state_of_this_thread().keepers, state_of_this_thread().keepers.size() + 1, "the value keepers of the thread");
      state_of_this_thread().keepers.push_back(number);

}

inline void rows_of_an_index(operation& op,
                             const long b,
                             const long n);
//// (with the report on: why n rows given as a list are no slice: 0 they are one, 1 the rows of a slice in
////  another order, 2 going up in at most 4 runs, 3 going up in more runs, 4 at most 4 runs not all going up,
////  5 scattered)
inline int why_a_list_is_no_slice(const long* rows,
                                  const long n) {

      long runs = 1;
      bool going_up = true;
      long lowest = rows[0];
      long highest = rows[0];
      for (long i = 1; i < n; i++) {
            runs += rows[i] != rows[i - 1] + 1;
            going_up = going_up && rows[i] > rows[i - 1];
            lowest = std::min(lowest, rows[i]);
            highest = std::max(highest, rows[i]);
      }
      if (going_up && runs == 1) return 0;
      if (!going_up && highest - lowest + 1 == n) {
            std::vector<unsigned char>& marks = more_reported().marks;
            marks.assign(n, 0);
            long distinct = 0;
            for (long i = 0; i < n; i++) {
                  distinct += marks[rows[i] - lowest] == 0;
                  marks[rows[i] - lowest] = 1;
            }
            if (distinct == n) return 1;
      }
      if (going_up) return runs <= 4 ? 2 : 3;
      return runs <= 4 ? 4 : 5;

}
//// (with the report on: a list of n rows counted under what reads it and why it is no slice)
inline void count_a_list(const char* what,
                         const operation& x,
                         const long* rows,
                         const long n) {

      std::string key(what);
      key += name_of_an_operation(x);
      lists_of_a_kind& kind = more_reported().lists_by_kind[key];
      const int why = why_a_list_is_no_slice(rows, n);
      kind.times[why] += 1;
      kind.rows[why] += n;

}
inline void rows_of_an_indexed_write(operation& op,
                                      const long b,
                                      const long n);
inline void reverse_of_an_indexed_write(operation& op,
                                         const long b,
                                         const long n);
inline void reverse_of_multi_write(operation& op,
                                    const long b,
                                    const long n);
inline void reverse_of_the_element_reads(operation& op,
                                         const long b,
                                         const long n,
                                         const double seed);
inline bool compute_kept_values_of_gathered_scan(const long scan_op);
inline void reverse_gathered_scan(const long scan_op,
                                  double* const scan_adj);
inline constexpr off_tls_val_proxy<bool, &off_tls_aux_tables::skip_closing_val>
    skipping_closing_value{};
struct closing_value_skip_scope {

      bool previous = false;
      explicit closing_value_skip_scope(const bool enable)
          : previous(skipping_closing_value) {
            if (enable) skipping_closing_value = true;
      }
      ~closing_value_skip_scope() {
            skipping_closing_value = previous;
      }

};
inline bool closing_skips_value_in_reverse_pass(const operation& c,
                                                const bool has_seed) {

      if (!has_seed || !skipping_closing_value || !state_of_this_thread().reverse_ran) return false;
      return c.forward_of_the_closing == &kernel_of_a_closing<closing_sum, 1>::forward
          || c.reverse_of_the_closing == &reverse_of_the_element_reads;

}
inline constexpr bool is_stan_density_fallback_call(const ::nico::chunked_var::call name) {

      return name == ::nico::chunked_var::call::of_normal_lpdf || name == ::nico::chunked_var::call::of_std_normal_lpdf || name == ::nico::chunked_var::call::of_student_t_lpdf
          || name == ::nico::chunked_var::call::of_binomial_lpmf || name == ::nico::chunked_var::call::of_bernoulli_logit_lpmf
          || name == ::nico::chunked_var::call::of_poisson_log_lpmf || name == ::nico::chunked_var::call::of_weibull_lpdf || name == ::nico::chunked_var::call::of_weibull_lccdf
          || name == ::nico::chunked_var::call::of_normal_sufficient_lpdf;

}
inline constexpr bool is_stan_glm_fallback_call(const ::nico::chunked_var::call name) {

      return name == ::nico::chunked_var::call::of_bernoulli_logit_glm_lpmf || name == ::nico::chunked_var::call::of_poisson_log_glm_lpmf
          || name == ::nico::chunked_var::call::of_normal_id_glm_lpdf || name == ::nico::chunked_var::call::of_ordered_logistic_glm_lpmf
          || name == ::nico::chunked_var::call::of_neg_binomial_2_log_glm_lpmf || name == ::nico::chunked_var::call::of_binomial_logit_glm_lpmf;

}
//// (unary minus is NOT in this list: it is Stan's operator-(var), arithmetic as subtract is, and it stays a step of a
////  chain of arithmetic under the chunking-only switch as add, subtract, multiply, divide and fma do. In the list
////  it ran by Stan's own body as an operation of its own and broke the chains around it: the 32 negations of
////  NMA-2LC took a divide, an index read and half an fma out of a chain each, 6 per cent of its time)
//// (Phi and log are NOT in this list: kernel_of_one_operand runs Stan's scalar Phi / std::log and Stan's own
////  adjoint a * INV_SQRT_TWO_PI * exp(-0.5 * x^2) / a / x chunk by chunk, without nested autodiff in reverse)
inline constexpr bool is_stan_pointwise_fallback_call(const ::nico::chunked_var::call name) {

      (void)name;
      //// (Group A + Group B all 38 exact Stan Math scalar kernels restored in kernels_on_numbers.hpp via
      ////  NICO_ONE_OPERAND: log1p, log1m, Phi_approx, logit, sqrt, inv, inv_sqrt, inv_square, abs, asinh, acosh,
      ////  atanh, asin, acos, std_normal_log_qf, ceil, floor, round, trunc all run chunk-by-chunk with exact
      ////  Stan Math formulas and derivatives, eliminating false B03/G04 throws on held VVecs)
      return false;

}
//// (false for an operation whose reverse reads none of its own values)
inline bool reverse_reads_its_values(const operation& x) {

      if (x.chain != nullptr) {
            const int t = x.chain->steps - 1;
            const int last_kind = x.chain->step[t].kind;
            return last_kind == chain_divide
                || (last_kind == chain_function && ((x.chain->adjoint_skips_output_mask >> t) & 1u) == 0u);
      }
      switch (static_cast<::nico::chunked_var::call>(x.name)) {
      case ::nico::chunked_var::call::of_log1p:
      case ::nico::chunked_var::call::of_log1m:
      case ::nico::chunked_var::call::of_log1m_exp:
      case ::nico::chunked_var::call::of_log_inv_logit:
      case ::nico::chunked_var::call::of_log1m_inv_logit:
      case ::nico::chunked_var::call::of_log1p_exp:
      case ::nico::chunked_var::call::of_erfc:
      case ::nico::chunked_var::call::of_logit:
      case ::nico::chunked_var::call::of_tanh:
      case ::nico::chunked_var::call::of_lgamma:
      case ::nico::chunked_var::call::of_abs:
      case ::nico::chunked_var::call::of_nico_Phi:
      case ::nico::chunked_var::call::of_nico_log_Phi:
      case ::nico::chunked_var::call::of_nico_log:
      case ::nico::chunked_var::call::of_nico_log1m:
      case ::nico::chunked_var::call::of_nico_log1p:
      case ::nico::chunked_var::call::of_nico_log1p_exp:
      case ::nico::chunked_var::call::of_nico_log_inv_logit:
      case ::nico::chunked_var::call::of_nico_log1m_inv_logit:
      case ::nico::chunked_var::call::of_nico_logit:
      case ::nico::chunked_var::call::of_nico_square:
      case ::nico::chunked_var::call::of_nico_sinh:
      case ::nico::chunked_var::call::of_nico_cosh:
      case ::nico::chunked_var::call::of_nico_asinh:
      case ::nico::chunked_var::call::of_nico_acosh:
      case ::nico::chunked_var::call::of_nico_erfc:
      case ::nico::chunked_var::call::of_sinh:
      case ::nico::chunked_var::call::of_cosh:
      case ::nico::chunked_var::call::of_asinh:
      case ::nico::chunked_var::call::of_acosh:
      case ::nico::chunked_var::call::of_atanh:
      case ::nico::chunked_var::call::of_sin:
      case ::nico::chunked_var::call::of_cos:
      case ::nico::chunked_var::call::of_asin:
      case ::nico::chunked_var::call::of_acos:
      case ::nico::chunked_var::call::of_atan:
            return false;
      default:
            break;
      }
      const auto reverse = x.reverse;
      return !(reverse == &kernel_of_two_operands<values_of_sum_of_two>::reverse
               || reverse == &kernel_of_two_operands<values_of_difference_of_two>::reverse
               || reverse == &kernel_of_two_operands<values_of_product_of_two>::reverse
               || reverse == &kernel_of_fma::reverse
               || reverse == &kernel_of_one_operand<values_of_minus>::reverse
               || reverse == &kernel_of_one_operand<values_of_an_index>::reverse
               || reverse == &kernel_of_one_operand<values_of_Phi>::reverse
               || reverse == &kernel_of_one_operand<values_of_log>::reverse
               || reverse == &kernel_of_one_operand<values_of_square>::reverse
               || reverse == &rows_of_a_matrix_times_a_vector::reverse
               || reverse == &rows_at_an_index_of_a_matrix_times_a_vector::reverse
               || reverse == &reverse_of_an_indexed_write
               || reverse == &reverse_of_multi_write);

}
inline bool is_unit_numerator_quotient(const operation& x) {

      if (x.reverse != &kernel_of_two_operands<values_of_quotient_of_two>::reverse) return false;
      if (x.operands[0].kind != one_number) return false;
      const double s0 = x.operands[0].number;
      return s0 == 1.0 || s0 == -1.0;

}
//// (false for a reader whose reverse reads none of the values of its operands)
inline bool reverse_reads_the_values_of_its_operands(const operation& reader) {

      if (reader.chain != nullptr) return reader.chain->rev_reads_operand_mask != 0;
      if (stan_formulas_fall_back_to_own_body()
          && (is_stan_pointwise_fallback_call(static_cast<::nico::chunked_var::call>(reader.name))
              || is_stan_density_fallback_call(static_cast<::nico::chunked_var::call>(reader.name)))) {
            return true;
      }
      if (call_reverse_ignores_operand_0(reader.name)) return false;
      if (is_unit_numerator_quotient(reader)) return false;
      const auto reverse = reader.reverse;
      return !(reverse == &kernel_of_two_operands<values_of_sum_of_two>::reverse
               || reverse == &kernel_of_two_operands<values_of_difference_of_two>::reverse
               || reverse == &kernel_of_one_operand<values_of_minus>::reverse
               || reverse == &kernel_of_one_operand<values_of_an_index>::reverse
               || reverse == &kernel_of_one_operand<values_of_exp>::reverse
               || reverse == &kernel_of_one_operand<values_of_expm1>::reverse
               || reverse == &kernel_of_one_operand<values_of_inv_logit>::reverse
               || reverse == &kernel_of_one_operand<values_of_inv_Phi>::reverse
               || reverse == &kernel_of_one_operand<values_of_sqrt>::reverse
               || reverse == &rows_of_a_matrix_times_a_vector::reverse
               || reverse == &rows_at_an_index_of_a_matrix_times_a_vector::reverse
               || reverse == &reverse_of_an_indexed_write
               || reverse == &reverse_of_multi_write);

}
inline bool plan_reverse_reads_operand(const operation& x,
                                       const int j) {

      if (x.chain != nullptr) {
            return j >= 0 && j < 16 && ((x.chain->rev_reads_operand_mask >> j) & 1) != 0;
      }
      if (!reverse_reads_the_values_of_its_operands(x)) return false;
      if (x.reverse == &kernel_of_two_operands<values_of_quotient_of_two>::reverse) {
            return j == 1 && (adjoints_go_to(x, 0) || adjoints_go_to(x, 1));
      }
      if (x.reverse == &kernel_of_two_operands<values_of_product_of_two>::reverse
          || x.reverse == &kernel_of_fma::reverse) {
            return (j == 0 && adjoints_go_to(x, 1))
                || (j == 1 && adjoints_go_to(x, 0));
      }
      return true;

}

////
//// ---- The closing: the chunk loop around the whole connected computation -----------------------------------------
////
inline double run_the_closing(const long k,
                              const double seed,
                              const long only_row_asked) {

      //// (cut PL2: a closing with stock's plain LOG_ZERO return reads its deciding operands first. When they meet it, or
      ////  one is held, its values route runs every chunk's checks in stock's order and marks the whole call; a marked
      ////  call is stock's LOG_ZERO with no partials, so no gradient route follows. Not met: the gradient route as before)
      if (seed != 0.0) {
            operation& d = state_of_this_thread().pool[k];
            if (d.meets_a_whole_call_return_of_the_closing != nullptr
                && d.meets_a_whole_call_return_of_the_closing(d) != 0) {
                  const double value_of_the_values_route = run_the_closing(k, 0.0, only_row_asked);
                  if (state_of_this_thread().pool[k].log_zero_of_stocks_call == 1) return value_of_the_values_route;
            }
      }
      //// (cut PR1: a closing of an operation taken before the chunk, run in a loop chunk's probe pass, sets that
      ////  operation's written state from earlier chunks' reverses, which the probe's undo cannot mirror)
      if (__builtin_expect(off_tls_aux().c09_probe_pass_of_the_evaluation == state_of_this_thread().evaluations, 0)
          && k < off_tls_aux().c09_pool_at_open) {
            off_tls_aux().c09_probe_reached_an_unmirrored_site = true;
      }
      //// (a gathered cut scan [e.g., cumulative_sum(a)[idx] or ordered[idx]] cannot run at arbitrary row subsets
      ////  in a single pass; compute its kept values once via a 1-pass chunked forward before this closing's BFS,
      ////  rewrite the gathered operand slots to cut_numbers / cut_numbers_with_adjoints for the duration of this
      ////  closing, and propagate any accumulated adjoints back in one chunked 2-pass reverse after unwinding)
      struct gathered_scan_guard {
            std::size_t base_e = 0;
            std::size_t base_r = 0;
            std::size_t end_e = 0;
            bool active = false;
            bool run_reverse = false;
            void prepare(const long root_k, const double closing_seed) {
                  if (!chunking_is_on()) return;
                  state_of_the_thread& st = state_of_this_thread();
                  if (root_k < 0 || root_k >= st.taken) return;
                  auto& aux = off_tls_aux();
                  base_e = aux.gs_entries.size();
                  base_r = aux.gs_restores.size();
                  std::vector<char>& mk = st.marked;
                  std::vector<long>& q_buf = st.connected;
                  q_buf.clear();
                  if (static_cast<std::size_t>(root_k) >= mk.size()) return;
                  mk[root_k] = 1; // bit 0: visited non-gathered; bit 1: visited gathered
                  the_vector_of_the_engine_may_grow(q_buf, q_buf.size() + 1, "the connected operations");
                  q_buf.push_back(root_k << 1);
                  for (std::size_t q_head = 0; q_head < q_buf.size(); q_head++) {
                        const long packed = q_buf[q_head];
                        const long cur = packed >> 1;
                        const bool cur_gath = (packed & 1L) != 0L;
                        operation& x = st.pool[cur];
                        for (int i = 0; i < x.n_operands; i++) {
                              operand& o = x.operands[i];
                              if (o.kind != held_operation || o.operation < 0 || o.operation >= st.taken) continue;
                              const bool is_gathered_src = x.gathers
                                  && (x.multi_sources > 0 ? (i < x.multi_sources)
                                      : (x.concatenates ? (i < 2) : (i == x.source)));
                              const bool edge_gath = cur_gath || is_gathered_src;
                              operation& h = st.pool[o.operation];
                              if (edge_gath && h.scans && rows_are_cut(h.R) && !is_open_recurrence(h)) {
                                    bool found_e = false;
                                    for (std::size_t e = base_e; e < aux.gs_entries.size(); e++) {
                                          if (aux.gs_entries[e].scan_op == o.operation) { found_e = true; break; }
                                    }
                                    if (!found_e) {
                                          the_vector_of_the_engine_may_grow(aux.gs_entries, aux.gs_entries.size() + 1, "the gathered scan entries");
                                          aux.gs_entries.push_back(
                                              off_tls_aux_tables::gathered_scan_entry{o.operation, nullptr});
                                    }
                                    bool dup_slot = false;
                                    for (std::size_t r = base_r; r < aux.gs_restores.size(); r++) {
                                          if (aux.gs_restores[r].slot == &o) { dup_slot = true; break; }
                                    }
                                    if (!dup_slot) {
                                          the_vector_of_the_engine_may_grow(aux.gs_restores, aux.gs_restores.size() + 1, "the gathered scan restores");
                                          aux.gs_restores.push_back(
                                              off_tls_aux_tables::gathered_scan_restore{&o, o, x.concatenates});
                                    }
                                    continue;
                              }
                              const char bit = edge_gath ? 2 : 1;
                              if (static_cast<std::size_t>(o.operation) < mk.size() && (mk[o.operation] & bit) == 0) {
                                    mk[o.operation] = static_cast<char>(mk[o.operation] | bit);
                                    the_vector_of_the_engine_may_grow(q_buf, q_buf.size() + 1, "the connected operations");
                                    q_buf.push_back((o.operation << 1) | (edge_gath ? 1L : 0L));
                              }
                        }
                  }
                  for (const long packed : q_buf) mk[packed >> 1] = 0;
                  q_buf.clear();
                  end_e = aux.gs_entries.size();
                  if (end_e == base_e) {
                        aux.gs_restores.resize(base_r);
                        return;
                  }
                  for (std::size_t e = base_e; e < end_e; e++) {
                        const long sop = aux.gs_entries[e].scan_op;
                        if (!compute_kept_values_of_gathered_scan(sop)) {
                              aux.gs_entries.resize(base_e);
                              aux.gs_restores.resize(base_r);
                              return;
                        }
                  }
                  for (std::size_t e = base_e; e < end_e; e++) {
                        operation& h = st.pool[aux.gs_entries[e].scan_op];
                        ++h.holders;
                        if (closing_seed != 0.0) {
                              double* adj = numbers_kept_for_a_read(h.R);
                              std::fill(adj, adj + h.R, 0.0);
                              aux.gs_entries[e].scan_adj = adj;
                        }
                  }
                  const std::size_t end_r = aux.gs_restores.size();
                  for (std::size_t r = base_r; r < end_r; r++) {
                        operand& o = *aux.gs_restores[r].slot;
                        const long sop = aux.gs_restores[r].saved.operation;
                        const bool is_cat = aux.gs_restores[r].is_concat;
                        double* sadj = nullptr;
                        for (std::size_t e = base_e; e < end_e; e++) {
                              if (aux.gs_entries[e].scan_op == sop) { sadj = aux.gs_entries[e].scan_adj; break; }
                        }
                        operation& h = st.pool[sop];
                        o.kind = (closing_seed != 0.0 && sadj != nullptr)
                            ? cut_numbers_with_adjoints : cut_numbers;
                        o.numbers = h.kept_values;
                        o.adjoints = sadj;
                        o.operation = -1;
                        o.rows = h.R;
                        o.cols = 1;
                        o.stride = 1;
                        if (!is_cat) o.leading = h.R;
                  }
                  active = true;
                  run_reverse = (closing_seed != 0.0);
            }
            ~gathered_scan_guard() {
                  if (!active) return;
                  state_of_the_thread& st = state_of_this_thread();
                  auto& aux = off_tls_aux();
                  for (std::size_t r = aux.gs_restores.size(); r > base_r; r--) {
                        *aux.gs_restores[r - 1].slot = aux.gs_restores[r - 1].saved;
                  }
                  aux.gs_restores.resize(base_r);
                  for (std::size_t e = base_e; e < end_e; e++) {
                        --st.pool[aux.gs_entries[e].scan_op].holders;
                  }
                  if (run_reverse && std::uncaught_exceptions() == 0) {
                        for (std::size_t e = base_e; e < end_e; e++) {
                              const long sop = aux.gs_entries[e].scan_op;
                              double* const sadj = aux.gs_entries[e].scan_adj;
                              if (sadj != nullptr) {
                                    reverse_gathered_scan(sop, sadj);
                              }
                        }
                  }
                  aux.gs_entries.resize(base_e);
            }
      } gs_guard;
      gs_guard.prepare(k, seed);
      inside_the_engine inside;
      struct the_kind_of_the_closing_in_hand {
            const bool around;
            explicit the_kind_of_the_closing_in_hand(const bool with_adjoints)
                : around(closing_has_adjoints_now_of_this_chain()) {
                  closing_has_adjoints_now_of_this_chain() = with_adjoints;
            }
            ~the_kind_of_the_closing_in_hand() { closing_has_adjoints_now_of_this_chain() = around; }
      } kind_of_this_closing(seed != 0.0);
      state_of_the_thread& st = state_of_this_thread();
      ++st.closings_entered;
      ++chunks_begun_in_the_thread;
      //// (a closing that starts inside another's chunk can bind that one's operations again: from here on no operand
      ////  reads a column where a plan that runs bound it; that plan is left at its next chunk)
      for (const list_of_the_plan& e : st.lists) {
            e.o->column_in_the_plan = nullptr;
            e.o->held_in_the_plan = nullptr;
            if (e.i >= operands_in_the_first_lines) continue;
            e.reader->columns_in_the_plan[e.i] = nullptr;
            e.reader->helds_in_the_plan[e.i] = nullptr;
      }
      records_on_large_pages<operation>& pool = st.pool;
      operation& c = pool[k];
      //// (cut MF1 (ii): no check failure kept from an earlier run of this record)
      clear_the_kept_failure_of_a_check(c);
      //// (cut GLM1 b: this call makes the closing's value once after the last chunk, at each pass end below)
      operation* const the_closing_made_once = &c;
      const the_value_is_made_once_in_this_call value_of_the_closing_made_once(&the_closing_made_once, 1);
      //// (a closing that reads values only: the operands given kept values given back, and the operations that
      ////  keep theirs stop keeping them, at its end)
      struct kept_values_given_back {

            state_of_the_thread& st_ref;
            const std::size_t first_given;
            const std::size_t first_keeper;
            explicit kept_values_given_back(state_of_the_thread& s)
                : st_ref(s),
                  first_given(s.given_kept_values.size()),
                  first_keeper(s.keepers.size()) {}
            ~kept_values_given_back() {

                  while (st_ref.given_kept_values.size() > first_given) {
                        const auto& g = st_ref.given_kept_values.back();
                        *g.first = g.second;
                        st_ref.given_kept_values.pop_back();
                  }
                  while (st_ref.keepers.size() > first_keeper) {
                        st_ref.pool[st_ref.keepers.back()].keeps_its_values = false;
                        st_ref.keepers.pop_back();
                  }

            }

      } kept_values_end(st);
      //// (the operations it is connected to: those its operands hold, and theirs, each reached once from its readers;
      //// then in order, operands before, and their marks cleared)
      const bool signs = !c.one_piece && kept_set_ups_of_this_thread != nullptr
          && st.inside == 1;
      std::vector<char>& marked = st.marked;
      std::vector<int>& rel_id = st.rel_id;
      if (signs && rel_id.size() < marked.size()) {
            the_vector_of_the_engine_may_grow(rel_id, marked.size(), "the relative ids of the operations");
      }
      if (signs && rel_id.size() < marked.size()) rel_id.resize(marked.size(), 0);
      std::vector<long>& connected = st.connected;
      connected.clear();
      struct rel_id_clear_guard {
            state_of_the_thread& st_ref;
            const long root_k;
            const bool active;
            ~rel_id_clear_guard() {
                  if (!active) return;
                  if (root_k >= 0 && static_cast<std::size_t>(root_k) < st_ref.rel_id.size()) {
                        st_ref.rel_id[root_k] = 0;
                  }
                  for (const long j : st_ref.connected) {
                        if (j >= 0 && static_cast<std::size_t>(j) < st_ref.rel_id.size()) st_ref.rel_id[j] = 0;
                  }
            }
      } rel_id_guard{st, k, signs};
      marked[k] = 1;
      if (signs) rel_id[k] = 1;
      std::size_t next = 0;
      //// (and the signature of what the set-up reads: each operation reached by its relative BFS id,
      ////  independent of global pool shifts; for a closing no other closing runs around)
      //// (the largest chunk of any length, from the bytes of one chunk; never the model's N)
      //// (cut MW1: the numbers of one chunk of his calculator's bytes, in place of the constant)
      const long max_small_once_cap
          = std::max(numbers_of_one_chunk(), most_rows_of_a_chunk_of_any_length());
      const sig_regime_bounds sig_reg{
          max_small_once_cap,
          std::max(most_rows_of_a_chunk_of_any_length(), 2L),
          c.R,
          numbers_of_one_chunk(),
          signs && c.connected_closing == nullptr
      };
      const long sig_once_cap = sig_reg.enabled ? std::min(256L, c.R / 4L) : 0L;
      signature_of_a_closing signature;
      for (long j = k;;) {
            operation& reached = pool[j];
            if (signs) add_the_operation(signature, reached, rel_id[j], sig_reg);
            for (int i = 0; i < reached.n_operands; i++) {
                  operand& o = reached.operands[i];
                  if (o.kind == held_operation && !marked[o.operation]) {
                        if (seed == 0.0 && values_are_kept(pool[o.operation])) {
                              give_the_kept_values(reached, o);
                        } else {
                              marked[o.operation] = 1;
                              if (signs) rel_id[o.operation] = static_cast<int>(connected.size() + 2);
                              the_vector_of_the_engine_may_grow(connected, connected.size() + 1, "the connected operations");
                              connected.push_back(o.operation);
                              //// (cut PR1 b: an operation taken before the chunk that this closing reverses in a loop
                              ////  chunk's probe pass has its written state from earlier chunks, which the undo cannot
                              ////  mirror, as for the closing's own operation above)
                              if (__builtin_expect(off_tls_aux().c09_probe_pass_of_the_evaluation
                                                       == state_of_this_thread().evaluations, 0)
                                  && o.operation < off_tls_aux().c09_pool_at_open) {
                                    off_tls_aux().c09_probe_reached_an_unmirrored_site = true;
                              }
                        }
                  }
                  const int op_rel = (signs && o.kind == held_operation) ? rel_id[o.operation] : 0;
                  if (signs) add_an_operand(signature, o, op_rel, sig_reg);
            }
            if (next == connected.size()) break;
            j = connected[next++];
      }
      unsigned long dag_key_0 = signature.value[0] ^ (seed != 0.0 ? 0x5555555555555555UL : 0xAAAAAAAAAAAAAAAAUL);
      //// (a closing of one row keeps one set-up for whichever row it is asked: the row a value-dependent read asks
      ////  changes from one evaluation to the next, and a set-up for each row would carve new room at each)
      unsigned long dag_key_1 = signature.value[1] ^ static_cast<unsigned long>(only_row_asked >= 0 ? 0 : 1);
      //// (the signature of what the closing reads, before the words of its seed, rows and chunks are added below:
      ////  the order is tested against these two words, so they are the two kept for it)
      const unsigned long order_signature_0 = signature.value[0];
      const unsigned long order_signature_1 = signature.value[1];
      kept_set_up_of_a_closing* const kept
          = signs ? kept_set_ups_of_this_thread->at_signature(dag_key_0, dag_key_1) : nullptr;
      //// (in order: relative BFS permutation from the closing's run before when strictly ascending in pool indices;
      ////  else sorted)
      bool order_is_kept = kept != nullptr && signature.same_as(kept->order_signature)
          && kept->order_count == static_cast<long>(connected.size());
      if (order_is_kept && kept->order_count > 1) {
            long prev_j = -1;
            for (long p = 0; p < kept->order_count; p++) {
                  const int bfs_idx = kept->order[p] >> 2;
                  if (bfs_idx < 0 || bfs_idx >= kept->order_count) {
                        order_is_kept = false;
                        break;
                  }
                  const long cur_j = connected[bfs_idx];
                  if (cur_j <= prev_j) {
                        order_is_kept = false;
                        break;
                  }
                  prev_j = cur_j;
            }
      }
      if (order_is_kept) {
            if (kept->order_count > 0) {
                  //// (a list for this moment only, whatever its length, no array on the stack: the place of the
                  ////  connected blocks given back after it, so the closing's workspaces are carved where they were at
                  ////  its run before)
                  blocks_of_the_thread& cb = connected_blocks();
                  const int current_before = cb.current;
                  const long used_before = cb.used;
                  long* tmp_conn = reinterpret_cast<long*>(carve_from(cb, kept->order_count));
                  for (long p = 0; p < kept->order_count; p++) {
                        tmp_conn[p] = connected[kept->order[p] >> 2];
                  }
                  std::memcpy(connected.data(), tmp_conn, kept->order_count * sizeof(long));
                  cb.current = current_before;
                  cb.used = used_before;
            }
            ++kept_set_ups_of_this_thread->orders_taken;
      } else {
            std::sort(connected.begin(), connected.end());
            if (kept != nullptr) ++kept_set_ups_of_this_thread->orders_sorted;
      }
      for (const long j : connected) marked[j] = 0;
      marked[k] = 0;
      //// (cut SA1 c, NL2's form in place of G12s's stop: in a loop chunk's seeded pass, a closing whose walk reaches an
      ////  operation taken before the chunk is not run (its adds there are in no slot's table, and that operation's
      ////  written state is the real reverse's): the seed reached it, so the slot the pass seeds is noted; nothing has
      ////  run yet, the marks are back, and the scan guard is told not to reverse)
      //// (cut PR1 c: a gathered scan taken before the chunk, made a numbers operand by the scan guard's prepare before
      ////  the walk (so never in connected), is reversed by the guard's end: in the probe's pass that is a site the
      ////  undo cannot mirror)
      if (__builtin_expect(off_tls_aux().c09_probe_pass_of_the_evaluation == st.evaluations, 0) && gs_guard.active) {
            for (std::size_t e = gs_guard.base_e; e < gs_guard.end_e; e++) {
                  if (off_tls_aux().gs_entries[e].scan_op < off_tls_aux().c09_pool_at_open) {
                        off_tls_aux().c09_probe_reached_an_unmirrored_site = true;
                        break;
                  }
            }
      }
      if (__builtin_expect(off_tls_aux().c09_seeded_pass_of_the_evaluation == st.evaluations, 0)) {
            const long pool_at_open = off_tls_aux().c09_pool_at_open;
            bool reaches_an_operation_before_the_chunk = k < pool_at_open;
            for (const long j : connected) {
                  if (j < pool_at_open) {
                        reaches_an_operation_before_the_chunk = true;
                        break;
                  }
            }
            //// (and a gathered scan taken before the chunk, which the scan guard took out of the walk and would
            ////  reverse at its end)
            if (gs_guard.active) {
                  for (std::size_t e = gs_guard.base_e; e < gs_guard.end_e; e++) {
                        if (off_tls_aux().gs_entries[e].scan_op < pool_at_open) {
                              reaches_an_operation_before_the_chunk = true;
                              break;
                        }
                  }
            }
            if (reaches_an_operation_before_the_chunk) {
                  off_tls_aux().c09_seeded_pass_reached_an_array = true;
                  gs_guard.run_reverse = false;
                  return 0.0;
            }
      }
      if (reports() && state_of_this_thread().evaluations == 2
          && (state_of_this_thread().given_kept_values.size() > kept_values_end.first_given
              || state_of_this_thread().keepers.size() > kept_values_end.first_keeper)) {
            std::fprintf(stderr, "KEPT VALUES %s (operation %ld): %zu operands read as numbers, %zu operations "
                         "keep theirs\n", name_of_an_operation(c), k,
                         state_of_this_thread().given_kept_values.size() - kept_values_end.first_given,
                         state_of_this_thread().keepers.size() - kept_values_end.first_keeper);
      }
      //// (a closing that reads values only, where it meets the earlier ones of the evaluation: an operation one of them
      //// ran, read by an operation this closing runs first; it keeps its values in them from then on, so a later one
      //// reads them there and does not run what is under it again; a closing with adjoints keeps nothing, as nothing
      //// reads its values)
      if (seed == 0.0) {
            const long evaluation = state_of_this_thread().evaluations;
            const long this_closing = ++state_of_this_thread().closings_run;
            place_the_operations_made();
            const auto ran_before = [&](const operation& x) {

                  return x.run_in_evaluation == evaluation && x.run_by_closing != this_closing;

            };
            std::vector<long>& meet_visited = off_tls_aux().meet_vis;
            meet_visited.clear();
            const auto meet = [&](const auto& self, const operation& x) -> void {

                  if (ran_before(x) && (!x.kept_for_later_closings || values_are_kept(x)
                        || (x.evaluation_of_the_kept_rows == evaluation && x.rows_kept > 0)))
                        return;
                  for (int i = 0; i < x.n_operands; i++) {
                        const operand& o = x.operands[i];
                        if (o.kind != held_operation) continue;
                        operation& h = pool[o.operation];
                        if (!ran_before(h)) continue;
                        if (!h.kept_for_later_closings) {
                              if (!is_open_recurrence(h)) {
                                    mark_to_keep_its_values(o.operation);
                                    h.kept_values_were_read = true;
                              }
                        } else if (!values_are_kept(h) && !marked[o.operation]
                                   && (h.evaluation_of_the_kept_rows != evaluation
                                       || h.rows_kept == 0)) {
                              marked[o.operation] = 1;
                              the_vector_of_the_engine_may_grow(meet_visited, meet_visited.size() + 1, "the meet-visited operations");
                              meet_visited.push_back(o.operation);
                              self(self, h);
                        }
                  }

            };
            if (reports() && evaluation == 2 && connected.size() >= 50) {
                  for (int i = 0; i < c.n_operands; i++) {
                        const operand& o = c.operands[i];
                        if (o.kind != held_operation) continue;
                        const operation& h = pool[o.operation];
                        std::fprintf(stderr, "OPERAND %d of %s (operation %ld): %s (operation %ld, %ld rows), "
                                     "run before %d, marked %d, rows kept in this evaluation %ld\n", i,
                                     name_of_an_operation(c), k, name_of_an_operation(h), o.operation, h.R,
                                     static_cast<int>(ran_before(h)),
                                     static_cast<int>(h.kept_for_later_closings),
                                     h.evaluation_of_the_kept_rows == evaluation ? h.rows_kept : 0L);
                        //// (and what that operation reads)
                        for (int q = 0; q < h.n_operands; q++) {
                              const operand& u = h.operands[q];
                              if (u.kind != held_operation) continue;
                              const operation& g = pool[u.operation];
                              std::fprintf(stderr, "   its operand %d: %s (operation %ld, %ld rows), run before "
                                           "%d, marked %d, rows kept in this evaluation %ld\n", q,
                                           name_of_an_operation(g), u.operation, g.R,
                                           static_cast<int>(ran_before(g)),
                                           static_cast<int>(g.kept_for_later_closings),
                                           g.evaluation_of_the_kept_rows == evaluation ? g.rows_kept : 0L);
                        }
                  }
            }
            meet(meet, c);
            for (const long j : connected) meet(meet, pool[j]);
            for (const long mv_op : meet_visited) marked[mv_op] = 0;
            ++state_of_this_thread().reported_closings_of_values;
            //// (a closing that reads every row of its operand, a sort of the indices or rank, which reads its row and
            ////  then counts: the same vector is asked again at once and by the calls that follow, so the operations
            ////  the closing reads keep their values from this first run on; and through one that only reads rows of
            ////  another (to_vector, append_row, an index read), that other too)
            if (only_row_asked < 0 || c.name == static_cast<int>(::nico::chunked_var::call::of_rank)) {
                  const auto keeps_from_its_first_run = [&](const auto& self, const operation& x, const int depth,
                                                            const bool readers_only) -> void {

                        for (int i = 0; i < x.n_operands; i++) {
                              const operand& o = x.operands[i];
                              if (o.kind != held_operation) continue;
                              operation& h = pool[o.operation];
                              const bool was_marked = h.kept_for_later_closings;
                              //// (below one marked already: only an index read, whose copy in a closing with
                              ////  adjoints replaces a gather)
                              //// (one marked and not read in the two evaluations before, or kept no more
                              ////  since: not marked)
                              const bool unread = h.marks_before == 6 || h.marks_before == 4;
                              if (unread && !h.kept_for_later_closings) {
                                    if (marks_of_this_thread != nullptr) {
                                          the_vector_of_the_engine_may_grow(marks_of_this_thread->skipped, marks_of_this_thread->skipped.size() + 1, "the skipped operations of the thread");
                                          marks_of_this_thread->skipped.push_back(static_cast<int>(o.operation));
                                    }
                              } else if (!readers_only || h.forward_only_reads_its_operands) {
                                    mark_to_keep_its_values(o.operation);
                              }
                              //// (below one marked already too, once in each evaluation: its mark came
                              ////  from the evaluation before, and those under it may have kept nothing)
                              const bool pass_through = h.forward_only_reads_its_operands
                                  || h.name == static_cast<int>(::nico::chunked_var::call::of_to_vector)
                                  || h.name == static_cast<int>(::nico::chunked_var::call::of_append_row);
                              const bool below_it_already = was_marked
                                  && h.evaluation_its_operands_were_marked == evaluation;
                              if (!below_it_already && depth < 16 && pass_through
                                  && !h.scans && !h.folds && !h.selects_one_row
                                  && h.recurrence < 0 && h.connected_closing == nullptr) {
                                    h.evaluation_its_operands_were_marked = evaluation;
                                    self(self, h, depth + 1, readers_only || was_marked);
                              }
                        }

                  };
                  keeps_from_its_first_run(keeps_from_its_first_run, c, 0, false);
            }
            if (reports() && evaluation == 2 && connected.size() >= 50) {
                  long again = 0;
                  long in_part = 0;
                  const operation* first_in_part = nullptr;
                  for (const long j : connected) {
                        const operation& x = pool[j];
                        if (!ran_before(x)) continue;
                        ++again;
                        if (x.evaluation_of_the_kept_rows == evaluation && x.rows_kept > 0 && x.rows_kept < x.R) {
                              ++in_part;
                              if (first_in_part == nullptr) first_in_part = &x;
                        }
                  }
                  std::fprintf(stderr, "VALUES AGAIN %s (operation %ld, %ld rows): %zu operations under it, %ld of them "
                               "run by an earlier closing of the evaluation, %ld of those have kept some of their rows "
                               "(the first: %s, %ld of %ld rows)\n", name_of_an_operation(c), k, c.R, connected.size(),
                               again, in_part, first_in_part == nullptr ? "none" : name_of_an_operation(*first_in_part),
                               first_in_part == nullptr ? 0L : first_in_part->rows_kept,
                               first_in_part == nullptr ? 0L : first_in_part->R);
            }
            bool has_open_recurrence = false;
            if (only_row_asked >= 0) {
                  for (const long j : connected) {
                        if (is_open_recurrence(pool[j])) {
                              has_open_recurrence = true;
                              break;
                        }
                  }
            }
            const bool allow_keeping_now = !(only_row_asked >= 0 && has_open_recurrence);
            for (const long j : connected) {
                  if (reports()) {
                        pool[j].ran_before_this_closing = ran_before(pool[j]);
                        pool[j].rows_kept_before_this_closing
                            = pool[j].evaluation_of_the_kept_rows == evaluation ? pool[j].rows_kept : 0;
                  }
                  pool[j].run_in_evaluation = evaluation;
                  pool[j].run_by_closing = this_closing;
                  if (pool[j].holders > 0) pool[j].was_held_at_seed0 = true;
                  bool read_by_the_closing = false;
                  for (int q = 0; q < c.n_operands && !read_by_the_closing; q++) {
                        read_by_the_closing = c.operands[q].kind == held_operation && c.operands[q].operation == j;
                  }
                  if (pool[j].kept_for_later_closings && allow_keeping_now && !is_open_recurrence(pool[j])
                      && (forward_calls_a_maths_function(pool[j]) || read_by_the_closing)) {
                        keep_the_values_of(pool[j], j);
                  }
            }
      } else {
            const long evaluation = state_of_this_thread().evaluations;
            place_the_operations_made();
            const auto mark_seed0_shared = [&](const operation& x) {
                  for (int i = 0; i < x.n_operands; i++) {
                        const operand& o = x.operands[i];
                        if (o.kind != held_operation) continue;
                        operation& h = pool[o.operation];
                        if (!h.was_held_at_seed0 || h.run_in_evaluation != evaluation
                            || h.run_by_closing <= 0) continue;
                        if (!is_open_recurrence(h)) {
                              if (!h.kept_for_later_closings) mark_to_keep_its_values(o.operation);
                              h.kept_values_were_read = true;
                        }
                  }
            };
            mark_seed0_shared(c);
            for (const long j : connected) mark_seed0_shared(pool[j]);
            //// (an operation marked to keep its values whose reverse reads the values of an index read run by an
            ////  earlier closing of the evaluation: the index read keeps its values too, so this closing reads them
            ////  in order and does not gather again; only from a source larger than a closing's chunk of numbers)
            const auto mark_the_index_reads_of_a_kept = [&](const operation& x) {
                  if (!x.kept_for_later_closings) return;
                  for (int i = 0; i < x.n_operands; i++) {
                        const operand& o = x.operands[i];
                        if (o.kind != held_operation || !plan_reverse_reads_operand(x, i)) continue;
                        operation& g = pool[o.operation];
                        if (g.forward != &kernel_of_one_operand<values_of_an_index>::forward || !g.gathers
                            || !g.forward_only_reads_its_operands || g.once || g.run_in_evaluation != evaluation
                            || g.run_by_closing <= 0 || is_open_recurrence(g)) continue;
                        if (!g.kept_for_later_closings) mark_to_keep_its_values(o.operation);
                        g.kept_values_were_read = true;
                  }
            };
            mark_the_index_reads_of_a_kept(c);
            for (const long j : connected) mark_the_index_reads_of_a_kept(pool[j]);
            //// (a chain with a function step that an earlier closing of the evaluation ran for all its rows keeps
            ////  its values, so this closing reads them and does not call the function again for its rows; a closing
            ////  that ran one row or one chunk alone is not counted)
            for (const long j : connected) {
                  operation& x = pool[j];
                  if (x.chain == nullptr || x.kept_for_later_closings || x.run_in_evaluation != evaluation
                      || x.run_all_rows_in_evaluation != evaluation
                      || x.run_by_closing <= 0 || is_open_recurrence(x)) continue;
                  const chain_of_arithmetic& steps = *x.chain;
                  bool calls_a_function = false;
                  for (int s = 0; s < steps.steps && !calls_a_function; s++) {
                        calls_a_function = steps.step[s].kind == chain_function;
                  }
                  if (!calls_a_function) continue;
                  mark_to_keep_its_values(j);
                  x.kept_values_were_read = true;
            }
            for (const long j : connected) marked[j] = 1;
            reclaim_unused_kept_value_blocks(evaluation, pool, state_of_this_thread().taken, marked);
            for (const long j : connected) marked[j] = 0;
      }
      //// (a closing of one row that reads values only and keeps an operation's values: all its rows, so that every
      //// row is kept and the later reads of one row read them; only for an operation not kept whole yet in this
      //// evaluation, and not for one whose rows, kept whole for a read of one row the last time, nothing read
      //// since: a read of the first row of a cumulative sum after a max over the same rows, say, then runs the
      //// first chunk alone)
      long only_row = only_row_asked;
      if (seed == 0.0 && only_row >= 0 && state_of_this_thread().keepers.size() > kept_values_end.first_keeper) {
            const std::vector<long>& keepers_now = state_of_this_thread().keepers;
            bool all_rows = false;
            for (std::size_t q = kept_values_end.first_keeper; q < keepers_now.size() && !all_rows; q++) {
                  const operation& h = pool[keepers_now[q]];
                  const bool kept_whole = h.evaluation_of_the_kept_rows == state_of_this_thread().evaluations
                      && h.rows_kept >= h.R;
                  const bool unread_last_time = h.evaluation_all_its_rows_were_kept_for_one_row >= 0
                      && h.evaluation_its_kept_values_were_last_read
                             < h.evaluation_all_its_rows_were_kept_for_one_row;
                  all_rows = !kept_whole && !unread_last_time;
            }
            if (all_rows) {
                  only_row = -1;
                  for (std::size_t q = kept_values_end.first_keeper; q < keepers_now.size(); q++) {
                        pool[keepers_now[q]].evaluation_all_its_rows_were_kept_for_one_row
                            = state_of_this_thread().evaluations;
                  }
            }
      }
      if (seed == 0.0 && only_row < 0) {
            const long evaluation = state_of_this_thread().evaluations;
            for (const long j : connected) pool[j].run_all_rows_in_evaluation = evaluation;
      }
      std::vector<operation*>& order = state_of_this_thread().order;
      order.clear();
      the_vector_of_the_engine_may_grow(order, connected.size(), "the operation order of the closing");
      for (const long j : connected) order.push_back(&pool[j]);
      const long rows_of_a_chunk = c.name == static_cast<int>(::nico::chunked_var::call::of_a_sum_over_rows)
          ? c.workspace_rows : (c.one_piece ? c.R : chunk_size_of(c.R));
      bool any_scan_in_order = c.scans || c.connected_closing != nullptr;
      if (!c.one_piece && only_row < 0 && c.name != static_cast<int>(::nico::chunked_var::call::of_a_sum_over_rows)) {
            for (const operation* x : order) {
                  if (x->scans || x->connected_closing != nullptr || x->recurrence >= 0) {
                        any_scan_in_order = true;
                        break;
                  }
            }
      }
      //// (cut MW1: the closing's chunk from his calculator's bytes, M_bytes_per_chain / N_chunks, over the bytes that ONE
      ////  row of its result reads or makes: each operation run at its rows, its value and, when the reverse runs, its
      ////  adjoint; and each operand read at those rows that is no operation of the closing, 8 bytes a number and 16 an
      ////  autodiff variable for each of its columns, counted once however many operations read it. No number of our own
      ////  and no machine read: the share of the cache is in the calculator's bytes already. The self-tiled GLMs and the
      ////  wide matrix reads take the same count, which counts their columns)
      //// (a value and its adjoint, 16, on EVERY pass: a values-only pass (seed 0) must cut the same rows as the gradient
      ////  that sized the workspaces before the seal, or it would ask for more rows than were made)
      const long bytes_of_a_value_of_a_row = 16L;
      //// (an autodiff variable's value and, when the reverse runs, its adjoint, whether its variables are nodes or a
      ////  structure of arrays or the nuisance block (has_adjoints); a number 8 bytes, an integer 4; each for every column)
      const auto bytes_of_an_outside_operand = [&](const operand& o) -> long {
            if (o.kind == held_operation || o.kind == held_clone || o.kind == held_columns || o.rows != c.R) return 0L;
            if (o.vars != nullptr || has_adjoints(o)) return bytes_of_a_value_of_a_row * std::max(1L, o.cols);
            if (o.numbers != nullptr) return 8L * std::max(1L, o.cols);
            if (o.integers != nullptr) return 4L * std::max(1L, o.cols);
            return 0L;
      };
      //// (an operand is counted already when an earlier one reads the same storage with at least its bytes; a narrower
      ////  earlier read of that storage, a row or a column of it, never stands for this one)
      const auto counted_before = [&](const operand& o, const operation* const reader, const int at) -> bool {
            const long bytes_of_o = bytes_of_an_outside_operand(o);
            const auto same = [&o, bytes_of_o, &bytes_of_an_outside_operand](const operand& p) -> bool {
                  const bool same_storage = (o.vars != nullptr && p.vars == o.vars)
                                            || (o.numbers != nullptr && p.numbers == o.numbers)
                                            || (o.integers != nullptr && p.integers == o.integers);
                  return same_storage && bytes_of_an_outside_operand(p) >= bytes_of_o;
            };
            for (int i = 0; i < c.n_operands; i++) {
                  if (reader == &c && i == at) return false;
                  if (same(c.operands[i])) return true;
            }
            for (const operation* x : order) {
                  if (x == &c || x->R != c.R) continue;
                  for (int i = 0; i < x->n_operands; i++) {
                        if (x == reader && i == at) return false;
                        if (same(x->operands[i])) return true;
                  }
            }
            return false;
      };
      const auto sum_of_the_bytes_of_a_row = [&]() -> long {
            long bytes = bytes_of_a_value_of_a_row;
            for (int i = 0; i < c.n_operands; i++) {
                  const long b = bytes_of_an_outside_operand(c.operands[i]);
                  if (b > 0 && !counted_before(c.operands[i], &c, i)) bytes += b;
            }
            for (const operation* x : order) {
                  if (x == &c || x->R != c.R) continue;
                  bytes += bytes_of_a_value_of_a_row;
                  for (int i = 0; i < x->n_operands; i++) {
                        const long b = bytes_of_an_outside_operand(x->operands[i]);
                        if (b > 0 && !counted_before(x->operands[i], x, i)) bytes += b;
                  }
            }
            return bytes;
      };
      //// (the rows of the closing's own chunks: a sum over rows, one piece, or a closing with a scan (its checkpoints are
      ////  made for the model's chunk) keep the model's chunk, as do the bytes not set (one chunk); any other, the bytes of
      ////  one chunk over the bytes of its row, worked out only then. Every workspace it binds is given room for them
      ////  before its chunks run)
      //// (and one chunk, and a list of first rows given for these rows (whole groups to a chunk, its workspaces sized to
      ////  its largest), each of which chunk_size_of keeps as its own)
      const bool keeps_the_models_chunk
          = c.name == static_cast<int>(::nico::chunked_var::call::of_a_sum_over_rows) || c.one_piece || any_scan_in_order
            || !the_bytes_of_one_chunk_are_set() || chunks.N_chunks <= 1 || first_rows_given_for(c.R) != nullptr;
      const long bytes_of_a_row_of_the_closing = keeps_the_models_chunk ? 0L : sum_of_the_bytes_of_a_row();
      const auto rows_of_the_bytes = [&]() -> long {
            //// (the division in doubles first, so a byte count beyond a long, or not finite, gives all c.R rows)
            const double rows = chunks.bytes_of_one_chunk / static_cast<double>(bytes_of_a_row_of_the_closing);
            if (!(rows < static_cast<double>(c.R))) return c.R;
            //// (cut EQ1: the count taken down to a multiple of 4 at this source, as at chunk_size_of; it is below c.R here)
            const long n = std::max(1L, static_cast<long>(rows));
            return n > 4 ? n & ~3L : n;
      };
      const long rows_of_its_own_chunks = keeps_the_models_chunk ? rows_of_a_chunk : rows_of_the_bytes();
      //// (the rows its chunks cut: the model's chunk for a sum over rows, whose own buffers are made for the
      ////  model's chunks of its rows; the closing's own otherwise)
      const long rows_cut_by_its_chunks = c.name == static_cast<int>(::nico::chunked_var::call::of_a_sum_over_rows)
          ? chunk_size_of(c.R) : rows_of_its_own_chunks;
      //// (the rows every workspace it binds is given: whole cache lines, so that each column of a workspace
      ////  begins on a boundary a kernel's aligned loads and stores ask for)
      const long rows_of_its_workspaces = rows_bound_at(rows_of_its_own_chunks);
      //// (and what the closing is asked: its seed, its rows, the chunks)
      bool like_its_run_before = false;
      if (kept != nullptr) {
            signature.add(seed == 0.0 ? 1UL : 2UL);
            signature.add(static_cast<unsigned long>(only_row_asked >= 0 ? 1 : 0));
            signature.add(static_cast<unsigned long>(only_row >= 0 ? 1 : 0));
            //// (the chunks it was run at: their bytes, count and list; never the model's N)
            signature.add(static_cast<unsigned long>(chunks.bytes_of_one_chunk > 0.0 && chunks.bytes_of_one_chunk < 1.8e19
                                                         ? chunks.bytes_of_one_chunk : 0.0));
            signature.add(static_cast<unsigned long>(count_and_list_of_the_chunks()));
            signature.add(static_cast<unsigned long>(rows_of_a_chunk));
            signature.add(static_cast<unsigned long>(rows_of_its_own_chunks));
            signature.add(static_cast<unsigned long>(bytes_of_a_row_of_the_closing));
            signature.add(static_cast<unsigned long>(connected.size()));
            like_its_run_before = kept->signed_before && signature.same_as(kept->signature);
            if (like_its_run_before) {
                  ++kept_set_ups_of_this_thread->like_before;
            } else {
                  ++kept_set_ups_of_this_thread->unlike_before;
            }
            kept->signature[0] = signature.value[0];
            kept->signature[1] = signature.value[1];
            kept->signed_before = true;
      }
      //// (the operations smaller than a chunk whose operands are too: run once; a reader reads one at its rows, or
      //// a one-row one at every row)
      struct operations_run_once {

            ~operations_run_once() {

                  for (const long j : state_of_this_thread().connected) {
                        state_of_this_thread().pool[j].once = false;
                        state_of_this_thread().pool[j].reads_a_cut_one_once = false;
                  }

            }

      } run_once_ends;
      bool scans_in_the_closing = false;
      for (const operation* x : order) scans_in_the_closing = scans_in_the_closing || x->scans;
      const bool small_ones_once = !c.one_piece && c.connected_closing == nullptr && only_row < 0;
      //// (a read of a few rows of an operation that is cut, at an index: once too when every row of the closing
      ////  runs and neither that operation nor one under it is a scan, a fold, a choice of one row, a recurrence
      ////  or a closing of its own, marked here; then what reads it runs once as well)
      const bool few_rows_once = small_ones_once && !scans_in_the_closing && only_row < 0;
      bool reads_of_cut_ones_once = false;
      unsigned long cur_once_r_sig = 0x9E3779B97F4A7C15UL;
      if (small_ones_once) {
            const long max_once_r = std::max(rows_of_its_own_chunks, most_rows_of_a_chunk_of_any_length());
            const long once_budget
                = numbers_of_one_chunk();
            long total_cand_cost = 0;
            for (const operation* x : order) {
                  const bool sc = smaller_than_a_chunk(x->R);
                  if (sc ? (!bigger_than_min_of_50_and_chunk_size(x->R) || x->R > max_once_r)
                         : (4L * x->R > c.R || x->R > rows_of_its_own_chunks)) {
                        continue;
                  }
                  if (x->folds || x->scans || x->selects_one_row || x->connected_closing != nullptr) continue;
                  total_cand_cost += x->R * (2L + std::max<long>(x->n_operands, 1L) + x->scratch_columns);
            }
            const bool exact_r_needed = total_cand_cost > once_budget;
            for (const operation* x : order) {
                  const bool sc = smaller_than_a_chunk(x->R);
                  const bool elig = !(x->folds || x->scans || x->selects_one_row
                                      || x->connected_closing != nullptr)
                      && (sc ? (bigger_than_min_of_50_and_chunk_size(x->R) && x->R <= max_once_r)
                             : (4L * x->R <= c.R && x->R <= rows_of_its_own_chunks));
                  if (elig) {
                        const unsigned long tok = exact_r_needed
                            ? static_cast<unsigned long>(x->R)
                            : static_cast<unsigned long>(sc ? 1UL : 2UL);
                        cur_once_r_sig ^= tok * 0xBF58476D1CE4E5B9UL
                            + (cur_once_r_sig << 6) + (cur_once_r_sig >> 2);
                  }
            }
      }
      //// (the marks the closing's run before gave, when it read what it reads now)
      //// (the order is kept on what the closing reads alone; its marks also on its seed, rows and chunks, through the
      ////  full signature's own test against the run before, like_its_run_before (:1095): marks are stored only on a run
      ////  where they were not kept, so the marks kept belong to the signature kept->signature holds)
      const bool once_is_kept = order_is_kept && like_its_run_before && kept->order_r_sig == cur_once_r_sig;
      if (once_is_kept) {
            for (std::size_t p = 0; p < connected.size(); p++) {
                  operation* x = order[p];
                  x->once = (kept->order[p] & 1) != 0;
                  x->reads_a_cut_one_once = (kept->order[p] & 2) != 0;
                  reads_of_cut_ones_once = reads_of_cut_ones_once || x->reads_a_cut_one_once;
            }
            ++kept_set_ups_of_this_thread->once_taken;
      }
      //// (the operations of few rows that run once hold together, in values, adjoints, operands and scratch,
      ////  from 2 MB for small N up to 8 MB for large N: smallest R first, cheapest within a tier; on overflow
      ////  only the costliest ops leave once one by one, never an entire row tier at once)
      const long max_small_once_rows
          = std::max(rows_of_its_own_chunks, most_rows_of_a_chunk_of_any_length());
      if (small_ones_once && !once_is_kept) {
            std::vector<std::pair<long, std::pair<long, long>>>& few = off_tls_aux().once_few_r;
            few.clear();
            for (std::size_t p = 0; p < connected.size(); p++) {
                  const operation* x = order[p];
                  const bool small_cut = smaller_than_a_chunk(x->R);
                  if (small_cut && !bigger_than_min_of_50_and_chunk_size(x->R)) continue;
                  if (small_cut && x->R > max_small_once_rows) continue;
                  if (!small_cut && (4 * x->R > c.R || x->R > rows_of_its_own_chunks)) {
                        continue;
                  }
                  if (x->folds || x->scans || x->selects_one_row || x->connected_closing != nullptr) {
                        continue;
                  }
                  const long cost
                      = x->R * (2 + std::max(x->n_operands, 1) + x->scratch_columns);
                  the_vector_of_the_engine_may_grow(few, few.size() + 1, "the run-once candidates of the closing");
                  few.emplace_back(x->R, std::make_pair(cost, static_cast<long>(p)));
            }
            std::sort(few.begin(), few.end());
            long numbers = 0;
            const long budget
                = numbers_of_one_chunk();
            for (const auto& item : few) {
                  if (numbers + item.second.first <= budget) {
                        numbers += item.second.first;
                        marked[connected[item.second.second]] = 2;
                  } else {
                        break;
                  }
            }
      }
      for (std::size_t p = 0; p < connected.size() && !once_is_kept; p++) {
            operation* x = order[p];
            const bool fits_once = marked[connected[p]] == 2;
            marked[connected[p]] = 0;
            //// (fewer rows than a chunk, or than the closing: once; rows written that read no row before
            ////  are no scan and run at any rows)
            const bool written_rows_of_a_scan = x->recurrence >= 0 && x->scans;
            //// (the few rows of a closing: within the 2-8 MB per-op budget; an operation of rows of the same
            ////  order as its closing runs in the chunks)
            const bool few_rows_of_the_closing
                = (smaller_than_a_chunk(x->R) || 4 * x->R <= c.R) && fits_once;
            bool once = small_ones_once
                && ((!bigger_than_min_of_50_and_chunk_size(x->R) && smaller_than_a_chunk(x->R)) || few_rows_of_the_closing)
                && !x->folds
                && !x->scans && !x->selects_one_row && !written_rows_of_a_scan
                && x->connected_closing == nullptr;
            bool rows_only = !x->scans && !x->folds && !x->selects_one_row && !written_rows_of_a_scan
                && x->connected_closing == nullptr;
            bool reads_a_cut_one = false;
            const bool cut_read_fits_chunk_cache = 4 * x->R <= rows_of_its_own_chunks;
            for (int i = 0; i < x->n_operands; i++) {
                  const operand& o = x->operands[i];
                  if (o.kind != held_operation || pool[o.operation].once) continue;
                  rows_only = rows_only && marked[o.operation] == 0;
                  if (!once) continue;
                  //// (any operation not run once that can run at the rows given: at the rows this one reads,
                  ////  in the chunk of their own, within 4 * R <= numbers_of_a_chunk_of_a_closing cache)
                  if (few_rows_once && marked[o.operation] == 0 && cut_read_fits_chunk_cache) {
                        reads_a_cut_one = true;
                  } else {
                        once = false;
                  }
            }
            x->once = once;
            x->reads_a_cut_one_once = once && reads_a_cut_one;
            reads_of_cut_ones_once = reads_of_cut_ones_once || x->reads_a_cut_one_once;
            if (!once && !rows_only) marked[connected[p]] = 1;
      }
      for (const long j : connected) marked[j] = 0;
      //// (the order and the marks kept for the closing's next run)
      if (kept != nullptr && !once_is_kept) {
            if (room_in_the_kept_set_up(kept->order, kept->order_room, static_cast<long>(connected.size()))) {
                  for (std::size_t p = 0; p < connected.size(); p++) {
                        const int bfs_idx = rel_id[connected[p]] - 2;
                        kept->order[p] = (bfs_idx << 2) | (order[p]->once ? 1 : 0)
                                         | (order[p]->reads_a_cut_one_once ? 2 : 0);
                  }
                  kept->order_count = static_cast<long>(connected.size());
                  kept->order_signature[0] = order_signature_0;
                  kept->order_signature[1] = order_signature_1;
                  kept->order_r_sig = cur_once_r_sig;
                  ++kept_set_ups_of_this_thread->once_found;
            } else {
                  kept->order_count = -1;
            }
      }
      if (signs) {
            for (const long j : connected) rel_id[j] = 0;
            rel_id[k] = 0;
      }
      for (operation* x : order) {
            if (!x->once && x->workspace_rows < rows_of_its_workspaces) {
                  size_the_workspace(*x, x->small_values.rows(), rows_of_its_workspaces);
            }
            //// (each scan with the checkpoints its passes save into, however it became a scan)
            if (x->scans) size_the_checkpoints_of_a_scan(*x, x->small_values.rows());
      }
      //// (cut RP2: the report's map of reasons is made only before the seal)
      if (reports() && order.size() > 1000 && ::nico::made_once_per_chain::this_thread_has_a_chain()
          && !::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
            long n_once = 0, rows_once = 0, rows_chunked = 0, cols_chunked = 0, n_reads_of_cut_ones = 0;
            for (const operation* x : order) {
                  const long cols = 2 + std::max(x->n_operands, 1) + x->scratch_columns;
                  n_reads_of_cut_ones += x->reads_a_cut_one_once;
                  if (x->once) {
                        ++n_once;
                        rows_once += x->R * cols;
                  } else {
                        rows_chunked += x->workspace_rows * cols;
                        cols_chunked += cols;
                  }
            }
            std::fprintf(stderr, "ONCE %ld of %zu (%ld of them read a few rows of an operation that is cut), "
                         "doubles once %ld, doubles chunked %ld (columns %ld), reserved %ld + %ld\n",
                         n_once, order.size(), n_reads_of_cut_ones, rows_once, rows_chunked, cols_chunked,
                         blocks().reserved, connected_blocks().reserved);
            //// (the operations smaller than a chunk that run in every chunk, by what stops them: a fold, a closing of
            ////  their own, a scan in the closing, or the first operand that does not run once; counted where that
            ////  operand is not smaller than a chunk itself, the others as "after one of these")
            std::map<std::string, long> stopped;
            long after_another = 0;
            for (const operation* x : order) {
                  if (x->once || !smaller_than_a_chunk(x->R)) continue;
                  //// (the text of one line of the report, made only with the report on: 256 bytes, the chain's vector
                  ////  of this place (32 numbers), made once; no array on the stack)
                  constexpr std::size_t bytes_of_the_key = 256;
                  char* const key = reinterpret_cast<char*>(
                      ::nico::made_once_per_chain::vector_of_the_chain<
                          double, std::integral_constant<long, 2611240015L>>(bytes_of_the_key / sizeof(double)).data());
                  if (!small_ones_once) {
                        std::snprintf(key, bytes_of_the_key,"the closing: one piece %d, own closing %d, scans %d",
                                      static_cast<int>(c.one_piece), static_cast<int>(c.connected_closing != nullptr),
                                      static_cast<int>(scans_in_the_closing));
                  } else if (x->folds || x->connected_closing != nullptr) {
                        std::snprintf(key, bytes_of_the_key,"%s (%ld rows): folds %d, own closing %d", name_of_an_operation(*x),
                                      x->R, static_cast<int>(x->folds), static_cast<int>(x->connected_closing != nullptr));
                  } else {
                        const operation* held = nullptr;
                        int at = -1;
                        for (int i = 0; i < x->n_operands && held == nullptr; i++) {
                              const operand& o = x->operands[i];
                              if (o.kind == held_operation && !pool[o.operation].once) {
                                    held = &pool[o.operation];
                                    at = i;
                              }
                        }
                        if (held == nullptr) continue;
                        if (smaller_than_a_chunk(held->R)) {
                              ++after_another;
                              continue;
                        }
                        std::snprintf(key, bytes_of_the_key,"%s (%ld rows, gathers %d) reads as operand %d: %s (%ld rows)",
                                      name_of_an_operation(*x), x->R, static_cast<int>(x->gathers), at,
                                      name_of_an_operation(*held), held->R);
                  }
                  ++stopped[key];
            }
            std::fprintf(stderr, "NOT ONCE though smaller than a chunk: after one of these %ld\n", after_another);
            for (const auto& entry : stopped) {
                  std::fprintf(stderr, "NOT ONCE %ld: %s\n", entry.second, entry.first.c_str());
            }
      }
      c.rows = nullptr;
      c.count_of_the_rows = nullptr;
      if (state_of_this_thread().inside < shared_closing_temps_of_the_thread::max_depths) {
            shared_closing_temps().with_adjoints[state_of_this_thread().inside] = (seed != 0.0);
      }
      connected_workspace_scope workspace_scope;
      bool closing_has_gather_now = false;
      for (const operation* x : order) {
            if (x->gathers || x->concatenates || x->keeps_every_row
                || x->multi_sources > 0 || x->source_rows_of != nullptr) {
                  closing_has_gather_now = true;
                  break;
            }
      }
      struct closing_has_gather_scope {
            bool prev;
            explicit closing_has_gather_scope(const bool now) : prev(off_tls_aux().closing_has_gather) {
                  off_tls_aux().closing_has_gather = now;
            }
            ~closing_has_gather_scope() { off_tls_aux().closing_has_gather = prev; }
      } closing_gather_guard(closing_has_gather_now);
      if (state_of_this_thread().inside < shared_closing_temps_of_the_thread::max_depths
          && rows_of_its_workspaces > 0) {
            long need_max = rows_bound_at(rows_of_its_workspaces) * 6L;
            const long cb = (!c.one_piece && only_row < 0)
                ? rows_bound_at(rows_of_its_workspaces) : 0L;
            auto& mk = state_of_this_thread().marked;
            const auto add_readers = [&](const operation& op) {
                  for (int i = 0; i < op.n_operands; i++) {
                        const operand& o = op.operands[i];
                        if (o.kind == held_operation && o.operation >= 0
                            && static_cast<std::size_t>(o.operation) < mk.size()) {
                              const unsigned char v = static_cast<unsigned char>(mk[o.operation]);
                              if (v < 16) mk[o.operation] = static_cast<char>(v + 1);
                        }
                  }
            };
            add_readers(c);
            for (const operation* x : order) add_readers(*x);
            const long base_r = std::max(
                c.workspace_rows, std::max(rows_of_its_workspaces, rows_of_its_own_chunks));
            const bool has_keepers_now = !state_of_this_thread().keepers.empty();
            const auto check_need = [&](const operation& op,
                                      const long in_readers,
                                      const bool is_c) {
                  if (op.gathers || op.concatenates || op.scans || op.folds || op.selects_one_row
                      || op.recurrence >= 0 || op.connected_closing != nullptr
                      || op.forward_of_the_closing != nullptr || op.multi_sources != 0
                      || op.scratch_columns > 3) return;
                  const long g_need = op_needs_gathered(op, state_of_this_thread(), closing_has_gather_now, has_keepers_now)
                      ? (op.n_operands > 0 ? static_cast<long>(op.n_operands) : 1L) : 0L;
                  const long cols_op = g_need + std::max(static_cast<long>(op.scratch_columns), 1L);
                  const long mr = is_c
                      ? std::max(c.workspace_rows, rows_of_its_workspaces)
                      : (op.R > 0
                             ? std::min(op.R, std::max(op.most_rows, base_r * in_readers))
                             : base_r);
                  const long r_need = is_c
                      ? mr
                      : (cb > 0 ? quantized_bound_rows(mr, op.R, cb) : rows_bound_at(mr));
                  need_max = std::max(need_max, r_need * cols_op);
            };
            check_need(c, 1L, true);
            for (const long j : connected) {
                  const long nr = std::max<long>(1L, static_cast<unsigned char>(mk[j]));
                  check_need(pool[j], nr, false);
                  mk[j] = 0;
            }
            mk[k] = 0;
            (void)acquire_shared_closing_temp(state_of_this_thread().inside, need_max);
      }
      for (operation* x : order) {
            if (x->once) {
                  const long once_rows = (sig_once_cap >= 2L && x->R >= 2L && x->R <= sig_once_cap)
                      ? rows_bound_at(sig_once_cap)
                      : std::max(x->R, 8L);
                  bind_the_connected_workspace(*x, once_rows);
            }
      }
      if (c.workspace_rows < rows_of_its_workspaces) {
            size_the_workspace(c, c.small_values.rows(), rows_of_its_workspaces);
      }
      bind_the_connected_workspace(c, c.workspace_rows);
      struct requests_of_a_chunk {

            const std::size_t first = state_of_this_thread().given_a_copy.size();
            const std::size_t first_given_positions = state_of_this_thread().given_positions.size();
            const long first_copy = state_of_this_thread().clones_taken;
            bool prepared = false;
            const int current = connected_blocks().current;
            const long used = connected_blocks().used;
            void* previous_requests = state_of_this_thread().row_requests;
            void (*previous_prepare)(void*, operation&, long, long, bool) = state_of_this_thread().prepare_rows;
            //// (the plan, made at the first chunk prepared in full with no copy and followed by the later ones: a
            ////  chunk that follows it gives no rows, binds nothing and lists nothing again; it counts each
            ////  operation's rows from its readers' lists, an operation with no row left out, one read at lists
            ////  that differ run at their union, and reads its indices; every workspace stays bound where it is)
            const std::size_t first_step = state_of_this_thread().steps.size();
            const std::size_t first_list = state_of_this_thread().lists.size();
            const std::size_t first_read_step = state_of_this_thread().read_steps.size();
            long steps_of_the_plan = 0;
            long steps_of_one_source = 0;
            long index_reads_of_the_plan = 0;
            long index_reads_like_one_before = 0;
            //// (with the report on, the index reads of the plan by whose list of rows they take: a reader's own
            ////  list, the rows another index read reads, the rows an indexed write leaves as they were, the rows
            ////  it writes, the rows it writes at this same index, the chunk's own rows with no list)
            //// (stays: six counters of the report, one for each kind of list of rows; never data of the model)
            long index_reads_by_their_rows[6] = {0, 0, 0, 0, 0, 0};
            long capacity = 0;
            bool plans = false;
            bool plan_holds = false;
            bool plan_made = false;
            int current_after_the_plan = 0;
            long used_after_the_plan = 0;
            long closings_at_the_plan = 0;
            long chunks_that_followed = 0;
            long chunks_in_full = 0;
            //// (the chunk that runs followed the plan: its operations with rows, in the thread's active ones)
            const long first_active = state_of_this_thread().active_used;
            long end_active = first_active;
            bool followed = false;
            bool values_only = false;
            long runs_in_the_chunks_that_followed = 0;
            long reads_of_kept_values = 0;
            //// (the walk of the plan's steps a chunk made, run again by the chunks after it: whether it can be,
            ////  at which plan, the last step it reached, the chunks that ran it again and those that walked
            ////  again after a step took another branch)
            bool walk_is_replayed = false;
            bool walk_cannot_be_replayed = false;
            long chunks_in_full_at_the_walk = -1;
            long last_step_walked = -1;
            long chunks_that_replayed_the_walk = 0;
            long walks_after_another_branch = 0;
            bool dead_fwd_valid = false;
            bool dead_fwd_rev_ran = false;
            long dead_fwd_n_act = -1;
            std::uint64_t dead_fwd_kf_hash = 0;
            bool straight_replay_ready = false;
            long straight_replay_min_bound = 0;
            const std::size_t first_bypass_cand = off_tls_aux().bypass_candidates.size();
            const std::size_t first_bypass_undo = off_tls_aux().bypass_undos.size();
            const std::size_t first_bypass_entry = off_tls_aux().active_bypasses.size();
            const std::size_t first_bypass_target = off_tls_aux().bypass_target_of_step.size();
            const std::size_t first_recipe_subkind = off_tls_aux().bypass_recipe_subkinds.size();
            const std::size_t first_recipe_bind = off_tls_aux().bypass_recipe_binds.size();
            const std::size_t first_kept_active = off_tls_aux().bypass_kept_active.size();
            bool bypass_enabled = false;
            bool bypass_recipe_valid = false;
            bool bypass_recipe_keeping = false;
            long bypass_recipe_n_act = -1;
            std::size_t bypass_recipe_multi_slots = 0;
            long bypasses_decided = 0;
            long bypasses_decided_reads = 0;
            long bypasses_decided_writes = 0;
            long bypasses_replayed = 0;
            static int bypass_cand_kind(const operation& w) {

                  if (w.scans || w.folds || w.selects_one_row || w.recurrence >= 0
                      || w.connected_closing != nullptr) {
                        return 0;
                  }
                  if (w.forward == &kernel_of_one_operand<values_of_an_index>::forward
                      && w.reverse == &kernel_of_one_operand<values_of_an_index>::reverse
                      && !w.concatenates && w.multi_sources == 0 && w.source == 0 && w.n_operands >= 1) {
                        return 1;
                  }
                  if (w.source_rows_of == &rows_of_an_indexed_write
                      && w.concatenates && w.multi_sources == 0 && w.winning_row == 0 && w.n_operands >= 2) {
                        return 2;
                  }
                  return 0;

            }
            void undo_bypasses() {

                  off_tls_aux_tables& aux = off_tls_aux();
                  for (std::size_t u = aux.bypass_undos.size(); u > first_bypass_undo; u--) {
                        const bypass_cache_undo& item = aux.bypass_undos[u - 1];
                        *item.col_slot = item.old_col;
                        *item.held_slot = item.old_held;
                  }
                  aux.bypass_undos.resize(first_bypass_undo);

            }
            //// (with the report on: the steps of the plan that run row by row, and the links of their chains)
            long steps_row_by_row = 0;
            long links_row_by_row = 0;
            //// (the rows of the closing's own chunks, none when it runs the model's)
            long rows_of_its_chunks = 0;
            long chunk_bound_rows = 0;
            //// (cut EQ1, his separate remainder: the chunk being prepared is the partition's one remainder (it ends at
            ////  the closing's last row and holds fewer rows than its chunks), its rows, and the plan made for it; the
            ////  remainder is set up in full from requests.current at its own rows, in either order, never follows a
            ////  plan of the full chunks nor leaves one for them, and is never kept for the next run)
            bool chunk_is_the_remainder = false;
            long rows_of_the_remainder = 0;
            bool plan_is_of_the_remainder = false;
            //// (a closing with adjoints: the slices of the plan that hold the adjoints of its operations, lent
            ////  in turn, and the operations lent one)
            bool with_adjoints = false;
            long slices_of_adjoints = 0;
            long operations_lent_a_slice = 0;
            long steps_of_lists_that_differ = 0;
            long steps_with_lists_end_to_end = 0;
            //// (the indexed writes of the plan, those that keep every row they are given, and those of them
            ////  that hold their first operand's own values)
            //// (the values the plan holds side by side, and of how many of its operations)
            long numbers_side_by_side = 0;
            long operations_side_by_side = 0;
            //// (the slices of the plan that hold values lent in turn, and the operations lent one)
            long slices_of_values = 0;
            long operations_lent_values = 0;
            long writes_of_the_plan = 0;
            long writes_that_keep_every_row = 0;
            long writes_in_place = 0;
            //// (the index reads of the plan that hold the values of the vector they read)
            long index_reads_in_place = 0;
            //// (the chunk of the operations run once, no row of the closing in it: each of them at all its
            ////  rows, a read of a few rows of a cut operation giving that operation those rows)
            bool chunk_of_those_run_once = false;
            //// (its first chunk tried to take all of its set-up; the last plan made was the kept one; what it
            ////  took: 1 all of it, else why not: 2 not signed, 3 no plan kept, 4 other reads, 5 the plan did not
            ////  fit, 6 its first chunk left the plan, 0 never asked)
            bool tried_the_kept_set_up = false;
            bool plan_was_taken = false;
            int why_not = 0;
            //// (the closing's kept set-up and the signature of what it reads now; the plans taken from it and
            ////  made)
            kept_set_up_of_a_closing* kept = nullptr;
            const unsigned long* signature = nullptr;
            long plans_taken = 0;
            long plans_made = 0;

            static bool same_lists(const list_of_the_plan& e,
                                   const list_of_the_plan& f) {

                  if (e.count != f.count) return false;
                  if (e.rows == f.rows && (e.rows != nullptr || e.first == f.first)) return true;
                  for (long i = 0; i < e.count; i++) {
                        const long of_e = e.rows == nullptr ? e.first + i : e.rows[i];
                        if (of_e != (f.rows == nullptr ? f.first + i : f.rows[i])) return false;
                  }
                  return true;

            }
            //// (with the report on, in the chunks that followed the plan: the times an operation ran at a slice
            ////  of rows, at the chunk's own among them, and at a list, with their rows; the same for the sources
            ////  of the operations that read rows of their own; the slices written out as lists)
            long runs_at_a_slice = 0;
            long rows_at_a_slice = 0;
            long runs_at_the_chunks_own = 0;
            long runs_at_a_list = 0;
            long rows_at_a_list = 0;
            long sources_at_a_slice = 0;
            long source_rows_at_a_slice = 0;
            long sources_at_a_list = 0;
            long source_rows_at_a_list = 0;
            long slices_written_as_lists = 0;
            void count_the_slices(const long b) {

                  state_of_the_thread& s = state_of_this_thread();
                  for (long a = first_active; a < end_active; a++) {
                        const operation_with_rows& with_rows = s.active[a];
                        if (with_rows.count <= 0) continue;
                        const operation& x = *with_rows.x;
                        if (x.rows == nullptr) {
                              ++runs_at_a_slice;
                              rows_at_a_slice += with_rows.count;
                              runs_at_the_chunks_own += with_rows.first == b;
                        } else {
                              ++runs_at_a_list;
                              rows_at_a_list += with_rows.count;
                              count_a_list("its own rows, ", x, x.rows, with_rows.count);
                        }
                        if (!x.gathers) continue;
                        const int n_src = x.multi_sources > 0 ? x.multi_sources : (x.concatenates ? 2 : 1);
                        for (int j = 0; j < n_src; j++) {
                              const int i = (x.multi_sources > 0 || x.concatenates) ? j : x.source;
                              if (x.concatenates && j == 0 && x.keeps_every_row) continue;
                              const long* const size = count_for(x, i);
                              const long count = size == nullptr ? with_rows.count : *size;
                              if (count <= 0) continue;
                              if (rows_for(x, i) == nullptr) {
                                    ++sources_at_a_slice;
                                    source_rows_at_a_slice += count;
                              } else {
                                    ++sources_at_a_list;
                                    source_rows_at_a_list += count;
                                    count_a_list("the rows of the source of ", x, rows_for(x, i), count);
                              }
                        }
                  }

            }
            static bool try_partial_kept_narrowing(operation& x,
                                                   blocks_of_the_thread& storage,
                                                   const long b,
                                                   const long count,
                                                   const bool keeping,
                                                   const long min_count) {

                  const operation& keeper = x.original >= 0 ? state_of_this_thread().pool[x.original] : x;
                  if (!keeping || keeper.rows_kept <= 0 || keeper.rows_kept >= keeper.R || count < min_count
                      || !keeper.keeps_its_values || keeper.kept_values == nullptr
                      || x.once || x.scans || x.folds || x.selects_one_row || x.recurrence >= 0
                      || x.connected_closing != nullptr
                      || (x.concatenates && x.source_rows_of != &rows_of_an_indexed_write)
                      || (x.multi_sources != 0 && x.source_rows_of != &rows_of_multi_write)
                      || (x.keeps_every_row && x.columns_in_the_plan[0] == x.values.data())
                      || keeper.evaluation_of_the_kept_rows != state_of_this_thread().evaluations) {
                        return false;
                  }
                  const long* const r = x.rows;
                  const long first_r = x.first_of_its_rows;
                  const unsigned char* const is_k = keeper.row_is_kept;
                  const long rk = keeper.rows_kept;
                  const bool expensive = !x.keeps_every_row
                      && (!x.forward_only_reads_its_operands || x.gathers || x.multi_sources != 0);
                  const long max_unkept = x.keeps_every_row ? count / 2L
                      : (expensive ? (7L * count) / 8L : (3L * count) / 4L);
                  long n_unkept = 0;
                  if (r == nullptr && is_k == nullptr) {
                        if (first_r < 0 || first_r + count > keeper.R) return false;
                        const long start_unkept = std::max(first_r, std::min(first_r + count, rk));
                        n_unkept = (first_r + count) - start_unkept;
                  } else if (r == nullptr) {
                        if (first_r < 0 || first_r + count > keeper.R) return false;
                        const unsigned char* const kp = is_k + first_r;
                        for (long i = 0; i < count; i++) n_unkept += (kp[i] == 0);
                  } else {
                        for (long i = 0; i < count; i++) {
                              const long row = r[i];
                              if (row < 0 || row >= keeper.R) return false;
                              const bool k_ok = is_k == nullptr ? row < rk : is_k[row] != 0;
                              if (!k_ok && ++n_unkept > max_unkept) return false;
                        }
                  }
                  if (n_unkept == 0 || n_unkept > max_unkept) return false;
                  long* const unkept = reinterpret_cast<long*>(carve_from(storage, n_unkept));
                  long u = 0;
                  for (long i = 0; i < count; i++) {
                        const long row = r == nullptr ? first_r + i : r[i];
                        const bool k_ok = is_k == nullptr ? row < rk : is_k[row] != 0;
                        if (!k_ok) unkept[u++] = row;
                  }
                  x.partial_saved_rows = r;
                  x.partial_saved_first = first_r;
                  x.partial_saved_count = count;
                  x.has_partial_restore = true;
                  x.rows = unkept;
                  x.first_of_its_rows = b;
                  x.requested_rows = n_unkept;
                  return true;

            }
            bool follows_the_plan(operation& closing,
                                  const long b,
                                  const long n) {

                  state_of_the_thread& s = state_of_this_thread();
                  if (s.closings_entered != closings_at_the_plan) return false;
                  if (__builtin_expect(straight_replay_ready
                                       && chunks_in_full_at_the_walk == chunks_in_full
                                       && s.keepers.empty()
                                       && values_only == false
                                       && n > 0
                                       && n <= straight_replay_min_bound
                                       && closing.rows == nullptr
                                       && s.reverse_ran == dead_fwd_rev_ran,
                                       1)) {
                        closing.first_of_its_rows = b;
                        const long chunk = s.chunks_prepared + 1;
                        s.chunks_prepared = chunk;
                        s.active_used = end_active;
                        operation_with_rows* const act = s.active.data();
                        for (long a = first_active; a < end_active; a++) {
                              act[a].first = b;
                              act[a].count = n;
                              operation& x = *act[a].x;
                              x.chunk_of_its_rows = chunk;
                              x.rows = nullptr;
                              x.first_of_its_rows = b;
                              x.requested_rows = n;
                        }
                        chunks_that_replayed_the_walk += 1;
                        runs_in_the_chunks_that_followed += (end_active - first_active);
                        return true;
                  }
                  undo_bypasses();
                  const rows_as_slices_while_a_chunk_follows_a_plan slices;
                  closing.first_of_its_rows = b;
                  blocks_of_the_thread& storage = connected_blocks();
                  storage.current = current_after_the_plan;
                  storage.used = used_after_the_plan;
                  //// (one whose rows stay a list, given rows that follow one another from a row that is not the
                  ////  chunk's first: those rows written out as a list, as it was given them before)
                  const auto its_rows_as_a_list_when_they_must_be = [&](operation& x,
                                                                         const long count) {

                        if (x.rows != nullptr || x.first_of_its_rows == b || !rows_stay_a_list(x)) return;
                        long* const list = reinterpret_cast<long*>(carve_from(storage, count));
                        for (long i = 0; i < count; i++) list[i] = x.first_of_its_rows + i;
                        x.rows = list;
                        x.first_of_its_rows = b;
                        ++slices_written_as_lists;

                  };
                  long chunk = ++s.chunks_prepared;
                  std::uint64_t* const waiting = s.waiting_steps.data();
                  const long first_word = static_cast<long>(first_step) >> 6;
                  const long last_word = (static_cast<long>(s.steps.size()) - 1) >> 6;
                  s.active_used = first_active;
                  operation_with_rows* next_active = s.active.data() + first_active;
                  //// (the operations an operation with rows reads wait their turn: each comes after all its readers;
                  ////  their steps are listed in the plan, so no operand is read for them)
                  const int* const read = s.read_steps.data();
                  const auto its_operands_wait = [&](const step_of_the_plan& step) {

                        const int* const last_read = read + step.first_read_step + step.read_steps;
                        for (const int* at = read + step.first_read_step; at != last_read; at++) {
                              const long k = *at;
                              waiting[k >> 6] |= std::uint64_t{1} << (k & 63);
                        }

                  };
                  const auto clear_partial_restores = [&]() {
                        for (const operation_with_rows* p = s.active.data() + first_active;
                             p != next_active; p++) {
                              p->x->has_partial_restore = false;
                        }
                  };
                  const auto leaves_the_plan = [&]() {

                        undo_bypasses();
                        off_tls_aux().active_bypasses.resize(first_bypass_entry);
                        bypass_recipe_valid = false;
                        clear_partial_restores();
                        for (long w = first_word; w <= last_word; w++) waiting[w] = 0;
                        walk_is_replayed = false;
                        dead_fwd_valid = false;
                        straight_replay_ready = false;
                        return false;

                  };
                  //// (a step of one list from all its readers, the same one at every chunk, read where it is
                  ////  with no walk of its readers: 1 its operands wait their turn, 2 it has no row in this
                  ////  chunk, 3 it reads its kept values, less than none the chunk leaves the plan)
                  const auto walk_one_source = [&](const step_of_the_plan& step,
                                                   operation& x) -> int {

                        const long count = step.count_from == nullptr ? n : *step.count_from;
                        //// (no row in this chunk: its count only, in its first line; what reads it sees it was
                        ////  given no rows by this chunk)
                        if (count == 0) {
                              x.requested_rows = 0;
                              return 2;
                        }
                        x.chunk_of_its_rows = chunk;
                        x.reads_its_kept_values = false;
                        x.has_partial_restore = false;
                        x.rows = *step.rows_from;
                        x.first_of_its_rows = x.rows == nullptr ? *step.first_from : b;
                        //// (a scan read at a list of rows reads the whole operation's vars: no plan)
                        if (x.scans && (x.rows != nullptr || x.first_of_its_rows != b)) return -1;
                        if (count > x.bound_rows) {
                              most_rows_with(x, count);
                              return -1;
                        }
                        its_rows_as_a_list_when_they_must_be(x, count);
                        x.requested_rows = count;
                        *next_active++ = operation_with_rows{&x, count, x.first_of_its_rows};
                        ++runs_in_the_chunks_that_followed;
                        const operation& keeper = x.original >= 0 ? s.pool[x.original] : x;
                        const bool pure_idx_gather
                            = x.forward == &kernel_of_one_operand<values_of_an_index>::forward;
                        const bool kept_fwd_ok = keeper.rows_kept > 0
                            && (x.forward_is_pointwise_of_one
                                || (x.forward_only_reads_its_operands && (!x.gathers || pure_idx_gather)
                                    && !x.concatenates && x.multi_sources == 0 && !x.keeps_every_row)
                                || ((!x.gathers || pure_idx_gather) && !x.concatenates && !x.scans && !x.folds
                                    && !x.selects_one_row && x.recurrence < 0
                                    && x.connected_closing == nullptr
                                    && x.multi_sources == 0 && !x.keeps_every_row));
                        x.forward_reads_its_kept_values = !values_only && kept_fwd_ok
                            && forward_calls_a_maths_function(x)
                            && asked_rows_are_kept(x, x.first_of_its_rows, count);
                        reads_of_kept_values += x.forward_reads_its_kept_values ? 1 : 0;
                        if (values_only) {
                              if (asked_rows_are_kept(x, x.first_of_its_rows, count)) {
                                    x.reads_its_kept_values = true;
                                    next_active[-1].count = -count - 1;
                                    ++reads_of_kept_values;
                                    return 3;
                              }
                              const long min_partial
                                  = (x.gathers || x.concatenates || x.multi_sources != 0
                                     || !x.forward_only_reads_its_operands) ? 16L : 32L;
                              if (try_partial_kept_narrowing(
                                      x, storage, b, count, !s.keepers.empty(), min_partial)) {
                                    next_active[-1].first = b;
                                    next_active[-1].count = x.requested_rows;
                                    if (x.gathers) x.source_rows_of(x, b, x.requested_rows);
                                    return 1;
                              }
                        }
                        if (x.gathers) x.source_rows_of(x, x.first_of_its_rows, count);
                        return 1;

                  };
                  //// (a step of more than one list: its rows those of its readers in this chunk, one list
                  ////  when they hold the same rows, else their union; the same answers as a step of one list)
                  const auto walk_lists = [&](step_of_the_plan& step,
                                              operation& x) -> int {

                        list_of_the_plan* const first = s.lists.data() + step.first_list;
                        list_of_the_plan* const last = first + step.lists;
                        const list_of_the_plan* given = nullptr;
                        bool one_list = true;
                        long total = 0;
                        for (list_of_the_plan* e = first; e != last; e++) {
                              const operation& reader = *e->reader;
                              if (e->o->positions != nullptr) e->o->positions = nullptr;
                              e->count = 0;
                              //// (a stretch of the operation's values given at the chunk before: none now)
                              {
                                    if (e->o->column_in_the_plan != nullptr) {
                                          e->o->column_in_the_plan = nullptr;
                                    }
                                    if (e->i < operands_in_the_first_lines
                                        && e->reader->columns_in_the_plan[e->i] != nullptr) {
                                          e->reader->columns_in_the_plan[e->i] = nullptr;
                                    }
                              }
                              long of_the_reader = n;
                              if (&reader != &closing) {
                                    //// (a reader with no rows in this chunk, or one that reads its kept values)
                                    if (reader.chunk_of_its_rows != chunk
                                        || reader.reads_its_kept_values) continue;
                                    of_the_reader = reader.requested_rows;
                              }
                              if (of_the_reader == 0) continue;
                              const long* size = count_for(reader, e->i);
                              const long count = size == nullptr ? of_the_reader : *size;
                              if (count == 0) continue;
                              e->rows = rows_for(reader, e->i);
                              e->first = e->rows == nullptr
                                  ? first_for(reader, e->i, reader.first_of_its_rows) : b;
                              e->count = count;
                              //// (a scan read at a list of rows reads the whole operation's vars: no plan)
                              if (x.scans && (e->rows != nullptr || e->first != b)) {
                                    return -1;
                              }
                              if (given == nullptr) {
                                    given = e;
                              } else if (e->rows != given->rows || e->first != given->first
                                         || count != given->count) {
                                    one_list = false;
                              }
                              total += count;
                        }
                        x.chunk_of_its_rows = chunk;
                        x.reads_its_kept_values = false;
                        x.has_partial_restore = false;
                        if (given == nullptr) {
                              x.rows = nullptr;
                              x.requested_rows = 0;
                              return 2;
                        }
                        //// (lists that differ by their place: one list when they hold the same rows)
                        if (!one_list) {
                              one_list = true;
                              for (const list_of_the_plan* e = given + 1; e != last && one_list; e++) {
                                    one_list = e->count == 0 || same_lists(*e, *given);
                              }
                        }
                        long count = given->count;
                        if (one_list) {
                              x.rows = given->rows;
                              x.first_of_its_rows = given->first;
                        } else {
                              //// (a scan, a fold, a choice of one row, a recurrence or a closing of its own
                              ////  would take a copy: no plan)
                              if (x.scans || x.folds || x.selects_one_row || x.recurrence >= 0
                                  || x.connected_closing != nullptr) return -1;
                              //// (the union of its readers' rows, in order; each reader given the positions
                              ////  of its own. Rows that lie close together, as the lists of an indexed write
                              ////  and of the index reads under it do: each marked at its place between the
                              ////  first and the last of them, the union read off the marks in order, a
                              ////  reader's positions read from them; no sort and no search)
                              long* all = reinterpret_cast<long*>(carve_from(storage, total));
                              const bool end_to_end = step.lists_end_to_end;
                              long lowest = std::numeric_limits<long>::max();
                              long highest = std::numeric_limits<long>::min();
                              for (const list_of_the_plan* e = given; e != last && !end_to_end; e++) {
                                    if (e->count == 0) continue;
                                    if (e->rows == nullptr) {
                                          lowest = std::min(lowest, e->first);
                                          highest = std::max(highest, e->first + e->count - 1);
                                          continue;
                                    }
                                    for (long i = 0; i < e->count; i++) {
                                          lowest = std::min(lowest, e->rows[i]);
                                          highest = std::max(highest, e->rows[i]);
                                    }
                              }
                              const long span = highest - lowest + 1;
                              //// (the union covers [lowest, highest] with no gap: a slice from lowest)
                              bool covers_a_stretch = false;
                              if (end_to_end) {
                                    //// (its lists one after the other, each reader at its own stretch)
                                    count = 0;
                                    for (const list_of_the_plan* e = given; e != last; e++) {
                                          if (e->count == 0) continue;
                                          long* __restrict__ positions
                                              = reinterpret_cast<long*>(carve_from(storage, e->count));
                                          long* __restrict__ rows_of_the_list = all + count;
                                          if (e->rows == nullptr) {
                                                for (long i = 0; i < e->count; i++) {
                                                      rows_of_the_list[i] = e->first + i;
                                                }
                                          } else {
                                                std::memcpy(rows_of_the_list, e->rows,
                                                            e->count * sizeof(long));
                                          }
                                          for (long i = 0; i < e->count; i++) positions[i] = count + i;
                                          e->o->positions = positions;
                                          //// (its values read where they are, at its own stretch)
                                          const double* const stretch = x.values.data() + count;
                                          e->o->column_in_the_plan = stretch;
                                          if (e->i < operands_in_the_first_lines) {
                                                e->reader->columns_in_the_plan[e->i] = stretch;
                                          }
                                          count += e->count;
                                    }
                              } else {
                                    long* pos_cursor
                                        = reinterpret_cast<long*>(carve_from(storage, total));
                                    const int save_cur = storage.current;
                                    const long save_used = storage.used;
                                    long hi_inner = std::numeric_limits<long>::min();
                                    long lo_inner = std::numeric_limits<long>::max();
                                    bool single_hi_outlier = false;
                                    if (!(span <= 12 * total + 128 && span <= 524288) && highest > lowest) {
                                          for (const list_of_the_plan* e = given; e != last; e++) {
                                                if (e->count == 0) continue;
                                                if (e->rows == nullptr) {
                                                      const long last_e = e->first + e->count - 1;
                                                      if (e->first < highest) {
                                                            lo_inner = std::min(lo_inner, e->first);
                                                            hi_inner = std::max(
                                                                hi_inner,
                                                                last_e == highest ? highest - 1 : last_e);
                                                      }
                                                } else {
                                                      const long* const __restrict__ rptr = e->rows;
                                                      for (long i = 0; i < e->count; i++) {
                                                            const long rv = rptr[i];
                                                            if (rv < highest) {
                                                                  lo_inner = std::min(lo_inner, rv);
                                                                  hi_inner = std::max(hi_inner, rv);
                                                            }
                                                      }
                                                }
                                          }
                                          if (hi_inner >= lo_inner) {
                                                const long span_in = hi_inner - lo_inner + 1;
                                                single_hi_outlier
                                                    = span_in <= 12 * total + 128 && span_in <= 524288;
                                          }
                                    }
                                    if (span <= 12 * total + 128 && span <= 524288) {
                                          int* place = reinterpret_cast<int*>(
                                              carve_from(storage, (span + 1) / 2));
                                          std::memset(place, 0xff, static_cast<std::size_t>(span) * sizeof(int));
                                          for (const list_of_the_plan* e = given; e != last; e++) {
                                                if (e->rows == nullptr) {
                                                      if (e->count > 0) {
                                                            std::memset(place + (e->first - lowest), 0,
                                                                        static_cast<std::size_t>(e->count) * sizeof(int));
                                                      }
                                                } else {
                                                      const long* const __restrict__ rptr = e->rows;
                                                      for (long i = 0; i < e->count; i++) {
                                                            place[rptr[i] - lowest] = 0;
                                                      }
                                                }
                                          }
                                          count = 0;
                                          long r = 0;
#ifdef NICO_HAND_WRITTEN_SIMD
#define NICO_HAND_WRITTEN_SIMD_PART 3
#include "../../NicoSIMD/hand_written_SIMD_of_the_auto_chunking_engine.hpp"
#undef NICO_HAND_WRITTEN_SIMD_PART
#endif
                                          for (; r < span; r++) {
                                                if (place[r] < 0) continue;
                                                all[count] = lowest + r;
                                                place[r] = static_cast<int>(count++);
                                          }
                                          covers_a_stretch = count == span;
                                          for (const list_of_the_plan* e = given; e != last; e++) {
                                                if (e->count == 0) continue;
                                                long* __restrict__ positions = pos_cursor;
                                                pos_cursor += e->count;
                                                if (e->rows == nullptr) {
                                                      const int* const __restrict__ pl = place + (e->first - lowest);
                                                      for (long i = 0; i < e->count; i++) positions[i] = pl[i];
                                                } else {
                                                      const long* const __restrict__ rptr = e->rows;
                                                      for (long i = 0; i < e->count; i++) {
                                                            positions[i] = place[rptr[i] - lowest];
                                                      }
                                                }
                                                e->o->positions = positions;
                                          }
                                    } else if (single_hi_outlier) {
                                          const long span_in = hi_inner - lo_inner + 1;
                                          int* place = reinterpret_cast<int*>(
                                              carve_from(storage, (span_in + 1) / 2));
                                          std::memset(place, 0xff, static_cast<std::size_t>(span_in) * sizeof(int));
                                          for (const list_of_the_plan* e = given; e != last; e++) {
                                                if (e->count == 0) continue;
                                                if (e->rows == nullptr) {
                                                      const long end_in = std::min(e->first + e->count, highest);
                                                      if (end_in > e->first) {
                                                            std::memset(
                                                                place + (e->first - lo_inner), 0,
                                                                static_cast<std::size_t>(end_in - e->first)
                                                                    * sizeof(int));
                                                      }
                                                } else {
                                                      const long* const __restrict__ rptr = e->rows;
                                                      for (long i = 0; i < e->count; i++) {
                                                            const long rv = rptr[i];
                                                            if (rv < highest) place[rv - lo_inner] = 0;
                                                      }
                                                }
                                          }
                                          count = 0;
                                          for (long r = 0; r < span_in; r++) {
                                                if (place[r] < 0) continue;
                                                all[count] = lo_inner + r;
                                                place[r] = static_cast<int>(count++);
                                          }
                                          const int hi_pos = static_cast<int>(count);
                                          all[count++] = highest;
                                          covers_a_stretch = count == span;
                                          for (const list_of_the_plan* e = given; e != last; e++) {
                                                if (e->count == 0) continue;
                                                long* __restrict__ positions = pos_cursor;
                                                pos_cursor += e->count;
                                                if (e->rows == nullptr) {
                                                      for (long i = 0; i < e->count; i++) {
                                                            const long rv = e->first + i;
                                                            positions[i] = rv == highest ? hi_pos : place[rv - lo_inner];
                                                      }
                                                } else {
                                                      const long* const __restrict__ rptr = e->rows;
                                                      for (long i = 0; i < e->count; i++) {
                                                            const long rv = rptr[i];
                                                            positions[i] = rv == highest ? hi_pos : place[rv - lo_inner];
                                                      }
                                                }
                                                e->o->positions = positions;
                                          }
                                    } else {
                                          long places = 16;
                                          while (places < 2 * total) places *= 2;
                                          const unsigned long mask
                                              = static_cast<unsigned long>(places - 1);
                                          long* const __restrict__ all_rows = all;
                                          long count_local = 0;
                                          if (highest <= std::numeric_limits<int>::max()
                                              && lowest >= 0
                                              && total <= std::numeric_limits<int>::max()) {
                                                int* __restrict__ row_at = reinterpret_cast<int*>(
                                                    carve_from(storage, places));
                                                int* __restrict__ position_at = row_at + places;
                                                std::memset(row_at, 0xff,
                                                            static_cast<std::size_t>(places) * sizeof(int));
                                                for (const list_of_the_plan* e = given; e != last; e++) {
                                                      if (e->count == 0) continue;
                                                      long* __restrict__ positions = pos_cursor;
                                                      pos_cursor += e->count;
                                                      const long* __restrict__ asked = e->rows;
                                                      for (long i = 0; i < e->count; i++) {
                                                            const long row = asked == nullptr ? e->first + i : asked[i];
                                                            const int r32 = static_cast<int>(row);
                                                            unsigned long at
                                                                = ((static_cast<unsigned long>(row)
                                                                    * 0x9E3779B97F4A7C15UL) >> 32) & mask;
                                                            int cur_r = row_at[at];
                                                            while (cur_r >= 0 && cur_r != r32) {
                                                                  at = (at + 1) & mask;
                                                                  cur_r = row_at[at];
                                                            }
                                                            long pos_val;
                                                            if (cur_r < 0) {
                                                                  row_at[at] = r32;
                                                                  pos_val = count_local;
                                                                  position_at[at] = static_cast<int>(count_local);
                                                                  all_rows[count_local++] = row;
                                                            } else {
                                                                  pos_val = position_at[at];
                                                            }
                                                            positions[i] = pos_val;
                                                      }
                                                      e->o->positions = positions;
                                                }
                                          } else {
                                                long* __restrict__ row_at
                                                    = reinterpret_cast<long*>(carve_from(storage, 2 * places));
                                                long* __restrict__ position_at = row_at + places;
                                                std::fill(row_at, row_at + places, -1L);
                                                for (const list_of_the_plan* e = given; e != last; e++) {
                                                      if (e->count == 0) continue;
                                                      long* __restrict__ positions = pos_cursor;
                                                      pos_cursor += e->count;
                                                      const long* __restrict__ asked = e->rows;
                                                      for (long i = 0; i < e->count; i++) {
                                                            const long row = asked == nullptr ? e->first + i : asked[i];
                                                            unsigned long at
                                                                = ((static_cast<unsigned long>(row)
                                                                    * 0x9E3779B97F4A7C15UL) >> 32) & mask;
                                                            while (row_at[at] >= 0 && row_at[at] != row) {
                                                                  at = (at + 1) & mask;
                                                            }
                                                            long pos_val;
                                                            if (row_at[at] < 0) {
                                                                  row_at[at] = row;
                                                                  pos_val = count_local;
                                                                  position_at[at] = count_local;
                                                                  all_rows[count_local++] = row;
                                                            } else {
                                                                  pos_val = position_at[at];
                                                            }
                                                            positions[i] = pos_val;
                                                      }
                                                      e->o->positions = positions;
                                                }
                                          }
                                          count = count_local;
                                    }
                                    storage.current = save_cur;
                                    storage.used = save_used;
                              }
                              //// (no row held twice: from the next chunk on its lists are put end to end)
                              if (covers_a_stretch) {
                                    //// (its readers at a slice read their own stretch of its values where they
                                    ////  are)
                                    for (const list_of_the_plan* e = given; e != last; e++) {
                                          if (e->count == 0 || e->rows != nullptr) continue;
                                          const double* const stretch = x.values.data() + (e->first - lowest);
                                          e->o->column_in_the_plan = stretch;
                                          if (e->i < operands_in_the_first_lines) {
                                                e->reader->columns_in_the_plan[e->i] = stretch;
                                          }
                                    }
                                    x.rows = nullptr;
                                    x.first_of_its_rows = lowest;
                              } else {
                                    if (!values_only && count == total) step.lists_end_to_end = true;
                                    x.rows = all;
                                    x.first_of_its_rows = b;
                              }
                        }
                        if (count > x.bound_rows) {
                              most_rows_with(x, count);
                              return -1;
                        }
                        its_rows_as_a_list_when_they_must_be(x, count);
                        x.requested_rows = count;
                        *next_active++ = operation_with_rows{&x, count, x.first_of_its_rows};
                        ++runs_in_the_chunks_that_followed;
                        const operation& keeper = x.original >= 0 ? s.pool[x.original] : x;
                        const bool pure_idx_gather
                            = x.forward == &kernel_of_one_operand<values_of_an_index>::forward;
                        const bool kept_fwd_ok = keeper.rows_kept > 0
                            && (x.forward_is_pointwise_of_one
                                || (x.forward_only_reads_its_operands && (!x.gathers || pure_idx_gather)
                                    && !x.concatenates && x.multi_sources == 0 && !x.keeps_every_row)
                                || ((!x.gathers || pure_idx_gather) && !x.concatenates && !x.scans && !x.folds
                                    && !x.selects_one_row && x.recurrence < 0
                                    && x.connected_closing == nullptr
                                    && x.multi_sources == 0 && !x.keeps_every_row));
                        x.forward_reads_its_kept_values = !values_only && kept_fwd_ok
                            && forward_calls_a_maths_function(x)
                            && asked_rows_are_kept(x, x.first_of_its_rows, count);
                        reads_of_kept_values += x.forward_reads_its_kept_values ? 1 : 0;

                        if (values_only) {
                              if (asked_rows_are_kept(x, x.first_of_its_rows, count)) {
                                    x.reads_its_kept_values = true;
                                    next_active[-1].count = -count - 1;
                                    ++reads_of_kept_values;
                                    return 3;
                              }
                              const long min_partial
                                  = (x.gathers || x.concatenates || x.multi_sources != 0
                                     || !x.forward_only_reads_its_operands) ? 16L : 32L;
                              if (try_partial_kept_narrowing(
                                      x, storage, b, count, !s.keepers.empty(), min_partial)) {
                                    next_active[-1].first = b;
                                    next_active[-1].count = x.requested_rows;
                                    if (x.gathers) x.source_rows_of(x, b, x.requested_rows);
                                    return 1;
                              }
                        }
                        if (x.gathers) x.source_rows_of(x, x.first_of_its_rows, count);
                        return 1;

                  };
                  if (closing.gathers) closing.source_rows_of(closing, b, n);
                  //// (the walk kept from a chunk before, of this same plan: its steps in their order, while each
                  ////  takes the branch it took then; one that takes another, and this chunk walks again as a
                  ////  chunk of its own)
                  const auto prune_dead_forwards_in_active = [&]() {
                        const long n_act = end_active - first_active;
                        if (values_only || n_act <= 1 || !state_of_this_thread().reverse_ran) {
                              for (long a = first_active; a < end_active; a++) {
                                    s.active[a].x->skips_its_dead_forward = false;
                              }
                              return;
                        }
                        unsigned char* values_live = reinterpret_cast<unsigned char*>(
                            carve_from(storage, (n_act + 7) / 8));
                        std::memset(values_live, 0, static_cast<std::size_t>(n_act));
                        const auto mark_op = [&](const operand& o) {
                              if ((o.kind == held_operation || o.kind == held_clone)
                                  && o.operation >= 0) {
                                    operation& held = held_by(o);
                                    if (!held.once) {
                                          const long rel = held.step_of_the_plan;
                                          if (rel >= 0 && rel < n_act
                                              && s.active[first_active + rel].x == &held) {
                                                values_live[rel] = 1;
                                          }
                                    }
                              }
                        };
                        for (long i = 0; i < n_act; i++) {
                              s.active[first_active + i].x->step_of_the_plan = i;
                              s.active[first_active + i].x->skips_its_dead_forward = false;
                        }
                        if (!closing_skips_value_in_reverse_pass(closing, !values_only)) {
                              for (int j = 0; j < closing.n_operands; j++) mark_op(closing.operands[j]);
                        }
                        const bool keeping_in_plan = !s.keepers.empty();
                        for (long i = 0; i < n_act; i++) {
                              operation& x = *s.active[first_active + i].x;
                              if (s.active[first_active + i].count < 0) continue;
                              const bool self_needs = (keeping_in_plan && x.keeps_its_values)
                                  || reverse_reads_its_values(x) || x.concatenates
                                  || x.scans || x.folds || x.selects_one_row
                                  || x.recurrence >= 0 || x.connected_closing != nullptr
                                  || x.original >= 0 || x.keeps_every_row
                                  || x.multi_sources > 0 || x.n_operands > 3;
                              if (self_needs) values_live[i] = 1;
                              if (values_live[i] == 0) {
                                    x.skips_its_dead_forward = true;
                                    x.forward_reads_its_kept_values = false;
                                    for (int j = 0; j < x.n_operands; j++) {
                                          if (plan_reverse_reads_operand(x, j)) mark_op(x.operands[j]);
                                    }
                              } else {
                                    for (int j = 0; j < x.n_operands; j++) {
                                          if (!x.forward_reads_its_kept_values
                                              || plan_reverse_reads_operand(x, j)) {
                                                mark_op(x.operands[j]);
                                          }
                                    }
                              }
                        }
                        for (long i = 0; i < n_act; i++) s.active[first_active + i].x->step_of_the_plan = -1;
                  };
                  const auto kf_hash_of_active = [&](const long kept_before_walk) -> std::uint64_t {
                        if (reads_of_kept_values == kept_before_walk) return 0ULL;
                        std::uint64_t h = 14695981039346656037ULL;
                        for (long a = first_active; a < end_active; a++) {
                              if (s.active[a].x->forward_reads_its_kept_values) {
                                    h = (h ^ static_cast<std::uint64_t>(a - first_active + 1L))
                                        * 1099511628211ULL;
                              }
                        }
                        return h == 0ULL ? 1ULL : h;
                  };
                  const auto eval_cand_subkind = [&](const bypass_candidate_step& cand,
                                                     const bool keeping, int& direct_src_out,
                                                     std::size_t& multi_slots) -> signed char {
                        const step_of_the_plan& step_w = s.steps[cand.step_w];
                        const operation& w = *step_w.x;
                        if (w.chunk_of_its_rows != chunk) return 0;
                        const long w_count = w.requested_rows;
                        if (w_count <= 0 || w.rows != nullptr || w.reads_its_kept_values
                            || w.forward_reads_its_kept_values || w.has_partial_restore
                            || (keeping && (w.keeps_its_values || w.original >= 0))) {
                              return 0;
                        }
                        int src_j = -1;
                        int direct_src = -1;
                        long src_first = 0;
                        signed char subkind = 0;
                        if (cand.kind == 1) {
                              if (w.source_rows_given_once || w.places_in_the_source != nullptr
                                  || w.rows_of_the_source != nullptr) {
                                    return 0;
                              }
                              if (w.source_rows_of == &rows_of_an_index
                                  && w.counts_of_the_sources[0] != w_count) {
                                    return 0;
                              }
                              if (cand.src0_step < 0) return 0;
                              src_j = 0;
                              direct_src = cand.src0_step;
                              src_first = w.first_of_the_source;
                              subkind = 1;
                        } else if (w.counts_of_the_sources[1] == 0) {
                              if (!w.keeps_every_row
                                  && (w.counts_of_the_sources[0] != w_count
                                      || w.rows_of_the_source != nullptr
                                      || w.first_of_the_source != w.first_of_its_rows)) {
                                    return 0;
                              }
                              if (cand.src0_step < 0) return 0;
                              src_j = 0;
                              direct_src = cand.src0_step;
                              src_first = w.first_of_its_rows;
                              subkind = 2;
                        } else if (w.counts_of_the_sources[1] == w_count
                                   && w.rows_of_the_second_source == nullptr) {
                              if (!w.keeps_every_row && w.counts_of_the_sources[0] != 0) return 0;
                              if (cand.src1_step < 0) return 0;
                              src_j = 1;
                              direct_src = cand.src1_step;
                              src_first = w.first_of_the_second_source;
                              subkind = 3;
                        } else {
                              return 0;
                        }
                        if (w.operands[src_j].positions != nullptr) return 0;
                        const operation& vd = *s.steps[direct_src].x;
                        if (vd.chunk_of_its_rows != chunk || vd.rows != nullptr
                            || vd.first_of_its_rows != src_first || vd.requested_rows != w_count
                            || vd.reads_its_kept_values || vd.has_partial_restore) {
                              return 0;
                        }
                        const list_of_the_plan* const f_l = s.lists.data() + step_w.first_list;
                        if (false) {
                              if (f_l[0].o->positions != nullptr) return 0;
                        } else {
                              const list_of_the_plan* const l_l = f_l + step_w.lists;
                              std::size_t n_act_rd = 0;
                              for (const list_of_the_plan* e = f_l; e != l_l; e++) {
                                    const operation& rd = *e->reader;
                                    if (rd.chunk_of_its_rows != chunk || rd.reads_its_kept_values) continue;
                                    const long rd_rows = rd.requested_rows;
                                    if (rd_rows <= 0) continue;
                                    const long* const sz = count_for(rd, e->i);
                                    const long cnt = sz == nullptr ? rd_rows : *sz;
                                    if (cnt <= 0) continue;
                                    if (e->o->positions != nullptr || cnt != w_count
                                        || rows_for(rd, e->i) != nullptr
                                        || first_for(rd, e->i, rd.first_of_its_rows) != w.first_of_its_rows) {
                                          return 0;
                                    }
                                    ++n_act_rd;
                              }
                              if (n_act_rd == 0) return 0;
                              multi_slots += n_act_rd;
                        }
                        direct_src_out = direct_src;
                        return subkind;
                  };
                  const auto apply_chunk_bypasses = [&](const bool walk_was_replayed,
                                                        const bool dead_fwd_reused) {
                        off_tls_aux_tables& aux = off_tls_aux();
                        if (!bypass_enabled || values_only || !with_adjoints
                            || end_active <= first_active) {
                              aux.active_bypasses.resize(first_bypass_entry);
                              bypass_recipe_valid = false;
                              return;
                        }
                        const bool keeping = !s.keepers.empty();
                        const std::size_t n_cands = aux.bypass_candidates.size() - first_bypass_cand;
                        if (n_cands == 0) return;
                        const long orig_n_act = end_active - first_active;
                        if (walk_was_replayed && dead_fwd_reused && bypass_recipe_valid
                            && bypass_recipe_keeping == keeping && bypass_recipe_n_act == orig_n_act) {
                              std::size_t multi_slots = 0;
                              bool same_fast = true;
                              for (std::size_t ci = n_cands; ci > 0; ci--) {
                                    int dummy_src = -1;
                                    const signed char sk = eval_cand_subkind(
                                        aux.bypass_candidates[first_bypass_cand + ci - 1],
                                        keeping, dummy_src, multi_slots);
                                    if (sk != aux.bypass_recipe_subkinds[first_recipe_subkind + ci - 1]) {
                                          same_fast = false;
                                          break;
                                    }
                              }
                              if (same_fast && multi_slots == bypass_recipe_multi_slots) {
                                    const std::size_t prev_count
                                        = aux.active_bypasses.size() - first_bypass_entry;
                                    if (prev_count == 0) return;
                                    const std::size_t end_rb = aux.bypass_recipe_binds.size();
                                    the_vector_of_the_engine_may_grow(aux.bypass_undos, aux.bypass_undos.size() + (end_rb - first_recipe_bind), "the bypass undos");
                                    for (std::size_t rb = first_recipe_bind; rb < end_rb; rb++) {
                                          const bypass_recipe_bind& item = aux.bypass_recipe_binds[rb];
                                          aux.bypass_undos.push_back(bypass_cache_undo{
                                              item.col_slot, *item.col_slot,
                                              item.held_slot, *item.held_slot});
                                          *item.col_slot = item.new_col;
                                          *item.held_slot = item.new_held;
                                    }
                                    const std::size_t kept_n
                                        = aux.bypass_kept_active.size() - first_kept_active;
                                    const int* const kept_idx
                                        = aux.bypass_kept_active.data() + first_kept_active;
                                    for (std::size_t ki = 0; ki < kept_n; ki++) {
                                          const long src_a = first_active + kept_idx[ki];
                                          const long dst_a = first_active + static_cast<long>(ki);
                                          if (dst_a != src_a) s.active[dst_a] = s.active[src_a];
                                    }
                                    const long new_end = first_active + static_cast<long>(kept_n);
                                    runs_in_the_chunks_that_followed -= (end_active - new_end);
                                    end_active = new_end;
                                    s.active_used = new_end;
                                    bypasses_replayed += static_cast<long>(prev_count);
                                    return;
                              }
                        }
                        const long first_s = static_cast<long>(first_step);
                        int* const target_of = aux.bypass_target_of_step.data() + first_bypass_target;
                        const std::size_t prev_count = aux.active_bypasses.size() - first_bypass_entry;
                        bool same_recipe = walk_was_replayed && prev_count > 0;
                        the_vector_of_the_engine_may_grow(aux.bypass_recipe_subkinds, first_recipe_subkind + n_cands, "the bypass recipe subkinds");
                        aux.bypass_recipe_subkinds.resize(first_recipe_subkind + n_cands);
                        aux.bypass_recipe_binds.resize(first_recipe_bind);
                        aux.bypass_kept_active.resize(first_kept_active);
                        std::size_t idx_b = 0;
                        std::size_t multi_slots_built = 0;
                        long n_reads = 0;
                        long n_writes = 0;
                        bool any_revived = false;
                        for (std::size_t ci = n_cands; ci > 0; ci--) {
                              const std::size_t c_abs = first_bypass_cand + ci - 1;
                              const bypass_candidate_step& cand = aux.bypass_candidates[c_abs];
                              int direct_src = -1;
                              std::size_t cand_multi = 0;
                              signed char subkind = eval_cand_subkind(
                                  cand, keeping, direct_src, cand_multi);
                              if (subkind != 0) {
                                    const int d_rel = direct_src - static_cast<int>(first_s);
                                    const int target_step
                                        = target_of[d_rel] >= 0 ? target_of[d_rel] : direct_src;
                                    operation& v = *s.steps[target_step].x;
                                    const step_of_the_plan& step_w = s.steps[cand.step_w];
                                    operation& w = *step_w.x;
                                    if (v.chunk_of_its_rows != chunk || v.rows != nullptr
                                        || v.requested_rows != w.requested_rows
                                        || v.reads_its_kept_values || v.has_partial_restore) {
                                          subkind = 0;
                                    } else {
                                          multi_slots_built += cand_multi;
                                          target_of[cand.step_w - static_cast<int>(first_s)] = target_step;
                                          const double* const v_col = v.values.data();
                                          list_of_the_plan* const f_l = s.lists.data() + step_w.first_list;
                                          list_of_the_plan* const l_l = f_l + step_w.lists;
                                          for (list_of_the_plan* e = f_l; e != l_l; e++) {
                                                operation& rd = *e->reader;
                                                if (rd.chunk_of_its_rows != chunk
                                                    || rd.reads_its_kept_values) {
                                                      continue;
                                                }
                                                const long rd_rows = rd.requested_rows;
                                                if (rd_rows <= 0) continue;
                                                const long* const sz = count_for(rd, e->i);
                                                const long cnt = sz == nullptr ? rd_rows : *sz;
                                                if (cnt <= 0) continue;
                                                the_vector_of_the_engine_may_grow(aux.bypass_undos, aux.bypass_undos.size() + 1, "the bypass undos");
                                                the_vector_of_the_engine_may_grow(aux.bypass_recipe_binds, aux.bypass_recipe_binds.size() + 1, "the bypass recipe binds");
                                                aux.bypass_undos.push_back(bypass_cache_undo{
                                                    &e->o->column_in_the_plan, e->o->column_in_the_plan,
                                                    &e->o->held_in_the_plan, e->o->held_in_the_plan});
                                                aux.bypass_recipe_binds.push_back(bypass_recipe_bind{
                                                    &e->o->column_in_the_plan, v_col,
                                                    &e->o->held_in_the_plan, &v});
                                                e->o->column_in_the_plan = v_col;
                                                e->o->held_in_the_plan = &v;
                                                if (e->i < operands_in_the_first_lines) {
                                                      the_vector_of_the_engine_may_grow(aux.bypass_undos, aux.bypass_undos.size() + 1, "the bypass undos");
                                                      the_vector_of_the_engine_may_grow(aux.bypass_recipe_binds, aux.bypass_recipe_binds.size() + 1, "the bypass recipe binds");
                                                      aux.bypass_undos.push_back(bypass_cache_undo{
                                                          &rd.columns_in_the_plan[e->i],
                                                          rd.columns_in_the_plan[e->i],
                                                          &rd.helds_in_the_plan[e->i],
                                                          rd.helds_in_the_plan[e->i]});
                                                      aux.bypass_recipe_binds.push_back(bypass_recipe_bind{
                                                          &rd.columns_in_the_plan[e->i], v_col,
                                                          &rd.helds_in_the_plan[e->i], &v});
                                                      rd.columns_in_the_plan[e->i] = v_col;
                                                      rd.helds_in_the_plan[e->i] = &v;
                                                }
                                                if (v.skips_its_dead_forward
                                                    && ((!rd.skips_its_dead_forward
                                                         && !rd.forward_reads_its_kept_values)
                                                        || plan_reverse_reads_operand(rd, e->i))) {
                                                      v.skips_its_dead_forward = false;
                                                      dead_fwd_valid = false;
                                                      any_revived = true;
                                                }
                                          }
                                          w.bypassed_in_chunk = true;
                                          if (cand.kind == 1) ++n_reads;
                                          else ++n_writes;
                                          const int ci_rel = static_cast<int>(ci - 1);
                                          if (same_recipe && idx_b < prev_count) {
                                                const active_bypass_entry& prev_e
                                                    = aux.active_bypasses[first_bypass_entry + idx_b];
                                                if (prev_e.cand_idx != ci_rel
                                                    || prev_e.target_step != target_step
                                                    || prev_e.subkind != subkind) {
                                                      same_recipe = false;
                                                }
                                          } else {
                                                same_recipe = false;
                                          }
                                          if (first_bypass_entry + idx_b < aux.active_bypasses.size()) {
                                                aux.active_bypasses[first_bypass_entry + idx_b]
                                                    = active_bypass_entry{ci_rel, target_step, subkind};
                                          } else {
                                                the_vector_of_the_engine_may_grow(aux.active_bypasses, aux.active_bypasses.size() + 1, "the active bypasses");
                                                aux.active_bypasses.push_back(
                                                    active_bypass_entry{ci_rel, target_step, subkind});
                                          }
                                          ++idx_b;
                                    }
                              }
                              aux.bypass_recipe_subkinds[first_recipe_subkind + ci - 1] = subkind;
                        }
                        for (std::size_t bi = 0; bi < idx_b; bi++) {
                              const active_bypass_entry& e = aux.active_bypasses[first_bypass_entry + bi];
                              const int sw = aux.bypass_candidates[first_bypass_cand + e.cand_idx].step_w;
                              target_of[sw - static_cast<int>(first_s)] = -1;
                        }
                        if (idx_b != prev_count) same_recipe = false;
                        aux.active_bypasses.resize(first_bypass_entry + idx_b);
                        bypass_recipe_valid = !any_revived && dead_fwd_valid;
                        bypass_recipe_keeping = keeping;
                        bypass_recipe_n_act = orig_n_act;
                        bypass_recipe_multi_slots = multi_slots_built;
                        if (idx_b == 0) return;
                        if (same_recipe) {
                              bypasses_replayed += static_cast<long>(idx_b);
                        } else {
                              bypasses_decided += static_cast<long>(idx_b);
                              bypasses_decided_reads += n_reads;
                              bypasses_decided_writes += n_writes;
                        }
                        long dst = first_active;
                        for (long a = first_active; a < end_active; a++) {
                              if (s.active[a].x->bypassed_in_chunk) {
                                    s.active[a].x->bypassed_in_chunk = false;
                                    continue;
                              }
                              the_vector_of_the_engine_may_grow(aux.bypass_kept_active, aux.bypass_kept_active.size() + 1, "the bypass kept-active indices");
                              aux.bypass_kept_active.push_back(static_cast<int>(a - first_active));
                              if (dst != a) s.active[dst] = s.active[a];
                              ++dst;
                        }
                        runs_in_the_chunks_that_followed -= (end_active - dst);
                        end_active = dst;
                        s.active_used = dst;
                  };
                  const bool records_the_walk = !walk_cannot_be_replayed;
                  long first_walk_word = first_word;
                  bool resumed_from_divergence = false;
                  long kept_before_walk = reads_of_kept_values;
                  if (walk_is_replayed && chunks_in_full_at_the_walk == chunks_in_full) {
                        bool same = true;
                        long k_div = -1;
                        int div_code = 0;
                        for (long k = static_cast<long>(first_step); k <= last_step_walked; k++) {
                              step_of_the_plan& step = s.steps[k];
                              if (step.walked == 0) continue;
                              const int code = step.one_source ? walk_one_source(step, *step.x)
                                                               : walk_lists(step, *step.x);
                              if (code < 0) return leaves_the_plan();
                              if (code != step.walked) {
                                    same = false;
                                    k_div = k;
                                    div_code = code;
                                    break;
                              }
                        }
                        if (same) {
                              ++chunks_that_replayed_the_walk;
                              end_active = static_cast<long>(next_active - s.active.data());
                              s.active_used = end_active;
                              const std::uint64_t kf_h = kf_hash_of_active(kept_before_walk);
                              bool df_reused = false;
                              if (dead_fwd_valid && dead_fwd_rev_ran == s.reverse_ran
                                  && dead_fwd_n_act == (end_active - first_active)
                                  && dead_fwd_kf_hash == kf_h) {
                                    df_reused = true;
                                    if (kf_h != 0ULL) {
                                          for (long a = first_active; a < end_active; a++) {
                                                operation& x = *s.active[a].x;
                                                if (x.skips_its_dead_forward) {
                                                      x.forward_reads_its_kept_values = false;
                                                }
                                          }
                                    }
                              } else {
                                    prune_dead_forwards_in_active();
                                    dead_fwd_valid = true;
                                    dead_fwd_rev_ran = s.reverse_ran;
                                    dead_fwd_n_act = end_active - first_active;
                                    dead_fwd_kf_hash = kf_h;
                              }
                              apply_chunk_bypasses(true, df_reused);
                              if (straight_replay_ready == false
                                  && s.keepers.empty()
                                  && values_only == false
                                  && dead_fwd_valid
                                  && dead_fwd_kf_hash == 0ULL
                                  && closing.rows == nullptr) {
                                    const off_tls_aux_tables& aux_sr = off_tls_aux();
                                    bool ok_sr = (aux_sr.bypass_candidates.size() == first_bypass_cand
                                                  && aux_sr.active_bypasses.size() == first_bypass_entry
                                                  && aux_sr.bypass_undos.size() == first_bypass_undo);
                                    long min_bound = std::numeric_limits<long>::max();
                                    for (long a = first_active; a < end_active && ok_sr; a++) {
                                          const operation_with_rows& w = s.active[a];
                                          const operation& x = *w.x;
                                          if (w.first != b || w.count != n
                                              || x.original >= 0 || x.rows_kept > 0
                                              || x.rows != nullptr || x.first_of_its_rows != b
                                              || x.requested_rows != n
                                              || x.reads_its_kept_values || x.forward_reads_its_kept_values
                                              || x.has_partial_restore || x.skips_its_dead_forward
                                              || x.gathers || x.concatenates || x.multi_sources != 0
                                              || x.connected_closing != nullptr || x.once) {
                                                ok_sr = false;
                                                break;
                                          }
                                          if (x.bound_rows < min_bound) min_bound = x.bound_rows;
                                    }
                                    for (long k = static_cast<long>(first_step); k <= last_step_walked && ok_sr; k++) {
                                          const step_of_the_plan& step = s.steps[k];
                                          if (step.walked == 0) continue;
                                          if (step.walked != 1 || step.one_source == false
                                              || step.count_from != nullptr
                                              || step.rows_from == nullptr || *step.rows_from != nullptr
                                              || step.first_from == nullptr || *step.first_from != b) {
                                                ok_sr = false;
                                                break;
                                          }
                                          bool rows_src_ok = (step.rows_from == &closing.rows);
                                          bool first_src_ok = (step.first_from == &closing.first_of_its_rows);
                                          for (long a = first_active; a < end_active && (rows_src_ok == false || first_src_ok == false); a++) {
                                                const operation* const y_op = s.active[a].x;
                                                if (step.rows_from == &y_op->rows) rows_src_ok = true;
                                                if (step.first_from == &y_op->first_of_its_rows) first_src_ok = true;
                                          }
                                          if (rows_src_ok == false || first_src_ok == false) {
                                                ok_sr = false;
                                                break;
                                          }
                                    }
                                    if (ok_sr) {
                                          straight_replay_min_bound = min_bound;
                                          straight_replay_ready = true;
                                    }
                              }
                              return true;
                        }
                        dead_fwd_valid = false;
                        ++walks_after_another_branch;
                        its_operands_wait(s.steps[first_step]);
                        for (long j = static_cast<long>(first_step) + 1; j < k_div; j++) {
                              if (s.steps[j].walked == 1) its_operands_wait(s.steps[j]);
                        }
                        if (div_code == 1) its_operands_wait(s.steps[k_div]);
                        const long div_word = k_div >> 6;
                        for (long w = first_word; w < div_word; w++) waiting[w] = 0;
                        const int div_bit = static_cast<int>(k_div & 63);
                        waiting[div_word] = (div_bit == 63)
                            ? std::uint64_t{0}
                            : (waiting[div_word] & (~std::uint64_t{0} << (div_bit + 1)));
                        if (records_the_walk) {
                              s.steps[k_div].walked = static_cast<signed char>(div_code);
                              for (std::size_t j = static_cast<std::size_t>(k_div) + 1; j < s.steps.size(); j++) {
                                    s.steps[j].walked = 0;
                              }
                        }
                        last_step_walked = k_div;
                        first_walk_word = div_word;
                        resumed_from_divergence = true;
                  }
                  //// (the walk of this chunk kept for the chunks after it: the branch of every step it reaches)
                  if (!resumed_from_divergence) {
                        if (records_the_walk) {
                              for (std::size_t k = first_step; k < s.steps.size(); k++) s.steps[k].walked = 0;
                        }
                        its_operands_wait(s.steps[first_step]);
                  }
                  for (long w = first_walk_word; w <= last_word; w++) {
                        while (waiting[w] != 0) {
                              const long k = (w << 6) + __builtin_ctzll(waiting[w]);
                              waiting[w] &= waiting[w] - 1;
                              step_of_the_plan& step = s.steps[k];
                              operation& x = *step.x;
                              if (k + records_asked_ahead < static_cast<long>(s.steps.size())) {
                                    __builtin_prefetch(&s.steps[k + records_asked_ahead].x->rows, 1);
                              }
                              //// (one list from all its readers, the same one at every chunk: read where it is, with
                              ////  no walk of its readers)
                              last_step_walked = k;
                              const int code = step.one_source ? walk_one_source(step, x) : walk_lists(step, x);
                              if (code < 0) return leaves_the_plan();
                              if (records_the_walk) step.walked = static_cast<signed char>(code);
                              if (code == 1) its_operands_wait(step);
                        }
                  }
                  end_active = static_cast<long>(next_active - s.active.data());
                  s.active_used = end_active;
                  const std::uint64_t kf_h_end = kf_hash_of_active(kept_before_walk);
                  prune_dead_forwards_in_active();
                  if (records_the_walk && !walk_cannot_be_replayed) {
                        dead_fwd_valid = true;
                        dead_fwd_rev_ran = s.reverse_ran;
                        dead_fwd_n_act = end_active - first_active;
                        dead_fwd_kf_hash = kf_h_end;
                  } else {
                        dead_fwd_valid = false;
                  }
                  apply_chunk_bypasses(false, false);
                  if (records_the_walk) {
                        walk_is_replayed = !walk_cannot_be_replayed;
                        chunks_in_full_at_the_walk = chunks_in_full;
                        if (reports()) {
                              const auto row_by_row = [](const operation& o) {

                                    using sum = kernel_of_two_operands<values_of_sum_of_two>;
                                    using difference = kernel_of_two_operands<values_of_difference_of_two>;
                                    using product = kernel_of_two_operands<values_of_product_of_two>;
                                    using quotient = kernel_of_two_operands<values_of_quotient_of_two>;
                                    return (o.forward_is_pointwise_of_one
                                            && o.forward != &kernel_of_one_operand<values_of_an_index>::forward)
                                        || o.forward == &sum::forward || o.forward == &difference::forward
                                        || o.forward == &product::forward || o.forward == &quotient::forward;

                              };
                              long steps = 0;
                              long links = 0;
                              for (std::size_t k = first_step; k < s.steps.size(); k++) {
                                    const step_of_the_plan& step = s.steps[k];
                                    if (step.walked != 1 || !row_by_row(*step.x)) continue;
                                    ++steps;
                                    if (!step.one_source || step.lists != 1) continue;
                                    const operation* reader = s.lists[step.first_list].reader;
                                    if (reader != &closing && row_by_row(*reader)) ++links;
                              }
                              steps_row_by_row = std::max(steps_row_by_row, steps);
                              links_row_by_row = std::max(links_row_by_row, links);
                        }
                  }
                  return true;

            }
            //// (the plan this closing made when it read what it reads now: position-independent DAG match)
            bool plan_is_kept(const long end) const {

                  const state_of_the_thread& s = state_of_this_thread();
                  if (kept == nullptr || signature == nullptr || kept->steps_count < 0
                      || kept->rel_sources == nullptr) return false;
                  if (kept->plan_signature[0] != signature[0] || kept->plan_signature[1] != signature[1]) {
                        return false;
                  }
                  if (kept->steps_count != end - static_cast<long>(first_step)) return false;
                  long cur_internal_edges = 0;
                  for (long q = 0; q < kept->steps_count; q++) {
                        const operation* cur_x = s.steps[first_step + q].x;
                        const operation* old_x = kept->steps[q].x;
                        if (old_x == nullptr || cur_x->name != old_x->name
                            || cur_x->n_operands != old_x->n_operands
                            || cur_x->once != old_x->once
                            || cur_x->R != old_x->R
                            || cur_x->one_piece != old_x->one_piece
                            || cur_x->forward != old_x->forward
                            || cur_x->reverse != old_x->reverse
                            || cur_x->forward_of_the_closing != old_x->forward_of_the_closing
                            || cur_x->reverse_of_the_closing != old_x->reverse_of_the_closing
                            || cur_x->winning_row != old_x->winning_row
                            || cur_x->reads_the_nuisance_block != old_x->reads_the_nuisance_block
                            || cur_x->multiplies_chunks != old_x->multiplies_chunks
                            || cur_x->gathers != old_x->gathers
                            || cur_x->concatenates != old_x->concatenates
                            || cur_x->scans != old_x->scans
                            || cur_x->folds != old_x->folds
                            || cur_x->selects_one_row != old_x->selects_one_row
                            || cur_x->keeps_every_row != old_x->keeps_every_row
                            || cur_x->recurrence != old_x->recurrence
                            || cur_x->source != old_x->source
                            || cur_x->source_rows_of != old_x->source_rows_of
                            || cur_x->multi_sources != old_x->multi_sources) {
                              return false;
                        }
                        for (int j = 0; j < cur_x->n_operands; j++) {
                              const operand& co = cur_x->operands[j];
                              const operand& oo = old_x->operands[j];
                              if (co.kind != oo.kind || co.rows != oo.rows || co.cols != oo.cols
                                  || co.stride != oo.stride
                                  || (co.positions != nullptr) != (oo.positions != nullptr)) {
                                    return false;
                              }
                              if (co.kind == held_operation) {
                                    const operation* const target_op = &s.pool[co.operation];
                                    for (long p = 0; p < kept->steps_count; p++) {
                                          if (s.steps[first_step + p].x == target_op) {
                                                ++cur_internal_edges;
                                                break;
                                          }
                                    }
                              }
                        }
                  }
                  if (cur_internal_edges != kept->lists_count) return false;
                  for (long q = 0; q < kept->steps_count; q++) {
                        const step_of_the_plan& from = kept->steps[q];
                        const operation* const prod_op = s.steps[first_step + q].x;
                        const long e_start = from.first_list - kept->first_list;
                        if (e_start < 0 || e_start + from.lists > kept->lists_count) return false;
                        for (long e = e_start; e < e_start + from.lists; e++) {
                              const long reader_q = kept->lists[2 * e];
                              const int op_i = kept->lists[2 * e + 1];
                              if (reader_q < 0 || reader_q >= kept->steps_count) return false;
                              const operation* const cur_reader = s.steps[first_step + reader_q].x;
                              if (op_i < 0 || op_i >= cur_reader->n_operands) return false;
                              const operand& ro = cur_reader->operands[op_i];
                              if (ro.kind != held_operation || &s.pool[ro.operation] != prod_op) return false;
                        }
                        const long r_start = from.first_read_step - kept->first_read_step;
                        if (r_start < 0 || r_start + from.read_steps > kept->read_steps_count) return false;
                        const operation* const cur_x = s.steps[first_step + q].x;
                        for (long r = r_start; r < r_start + from.read_steps; r++) {
                              const long prod_q = kept->read_steps[r] - kept->first_step;
                              if (prod_q < 0 || prod_q >= kept->steps_count) return false;
                              const operation* const p_op = s.steps[first_step + prod_q].x;
                              bool found = false;
                              for (int j = 0; j < cur_x->n_operands; j++) {
                                    if (cur_x->operands[j].kind == held_operation
                                        && &s.pool[cur_x->operands[j].operation] == p_op) {
                                          found = true;
                                          break;
                                    }
                              }
                              if (!found) return false;
                        }
                  }
                  return true;

            }
            //// (its lists, its steps' lists, read steps and rows, and the steps each reads, from the kept plan;
            ////  rebound cleanly to the current closing's operations even when pool indices or step offsets shift)
            void take_the_kept_plan(const long end) {

                  state_of_the_thread& s = state_of_this_thread();
                  ++plans_taken;
                  ++kept_set_ups_of_this_thread->plans_taken;
                  const long step_delta = static_cast<long>(first_step) - kept->first_step;
                  const long list_delta = static_cast<long>(first_list) - kept->first_list;
                  const long read_delta = static_cast<long>(first_read_step) - kept->first_read_step;
                  the_vector_of_the_engine_may_grow(s.lists, first_list + static_cast<std::size_t>(kept->lists_count), "the lists of the plan");
                  s.lists.resize(first_list + kept->lists_count);
                  for (long e = 0; e < kept->lists_count; e++) {
                        operation* const reader = s.steps[first_step + kept->lists[2 * e]].x;
                        const int i = kept->lists[2 * e + 1];
                        s.lists[first_list + e] = list_of_the_plan{reader, &reader->operands[i], i, nullptr, 0};
                  }
                  the_vector_of_the_engine_may_grow(s.read_steps, first_read_step + static_cast<std::size_t>(kept->read_steps_count), "the read steps of the plan");
                  s.read_steps.resize(first_read_step + kept->read_steps_count);
                  for (long r = 0; r < kept->read_steps_count; r++) {
                        s.read_steps[first_read_step + r] = static_cast<int>(kept->read_steps[r] + step_delta);
                  }
                  steps_of_the_plan = end - static_cast<long>(first_step);
                  steps_of_one_source = 0;
                  for (long k = static_cast<long>(first_step); k < end; k++) {
                        const long q = k - static_cast<long>(first_step);
                        const step_of_the_plan& from = kept->steps[q];
                        const kept_step_rel_source& rel = kept->rel_sources[q];
                        step_of_the_plan& step = s.steps[k];
                        step.first_list = from.first_list + list_delta;
                        step.lists = from.lists;
                        step.first_read_step = static_cast<int>(from.first_read_step + read_delta);
                        step.read_steps = from.read_steps;
                        step.one_source = from.one_source;
                        step.lists_end_to_end = false;
                        step.in_place = false;
                        step.has_in_place_reader = false;
                        step.rows_from = rel.rows_step >= 0
                            ? reinterpret_cast<const long* const*>(
                                  reinterpret_cast<const char*>(s.steps[first_step + rel.rows_step].x) + rel.rows_off)
                            : nullptr;
                        step.count_from = rel.count_step >= 0
                            ? reinterpret_cast<const long*>(
                                  reinterpret_cast<const char*>(s.steps[first_step + rel.count_step].x) + rel.count_off)
                            : nullptr;
                        step.first_from = rel.first_step_owner >= 0
                            ? reinterpret_cast<const long*>(
                                  reinterpret_cast<const char*>(s.steps[first_step + rel.first_step_owner].x)
                                  + rel.first_off)
                            : nullptr;
                        steps_of_one_source += step.one_source;
                        if (!step.one_source) continue;
                        const operation& x = *step.x;
                        for (long e = step.first_list; e < step.first_list + step.lists; e++) {
                              const list_of_the_plan& list = s.lists[e];
                              list.o->column_in_the_plan = x.values.data();
                              list.o->held_in_the_plan = step.x;
                              if (list.i >= operands_in_the_first_lines) continue;
                              list.reader->columns_in_the_plan[list.i] = x.values.data();
                              list.reader->helds_in_the_plan[list.i] = step.x;
                        }
                  }

            }
            //// (the plan just made, kept for the closing's next run with relative step owners and byte offsets)
            void keep_the_plan(const long end) {

                  ++plans_made;
                  if (kept == nullptr || signature == nullptr) return;
                  ++kept_set_ups_of_this_thread->plans_made;
                  const state_of_the_thread& s = state_of_this_thread();
                  const long steps = end - static_cast<long>(first_step);
                  const long lists = static_cast<long>(s.lists.size()) - static_cast<long>(first_list);
                  const long reads = static_cast<long>(s.read_steps.size()) - static_cast<long>(first_read_step);
                  if (!room_in_the_kept_set_up(kept->steps, kept->steps_room, steps)
                      || !room_in_the_kept_set_up(kept->rel_sources, kept->rel_sources_room, steps)
                      || !room_in_the_kept_set_up(kept->lists, kept->lists_room, 2 * lists)
                      || !room_in_the_kept_set_up(kept->read_steps, kept->read_steps_room, reads)) {
                        kept->steps_count = -1;
                        return;
                  }
                  const auto find_owner_step = [&](const void* ptr, int& out_step, int& out_off) -> bool {
                        out_step = -1;
                        out_off = 0;
                        if (ptr == nullptr) return true;
                        const char* cptr = reinterpret_cast<const char*>(ptr);
                        for (long u = 0; u < steps; u++) {
                              const char* base = reinterpret_cast<const char*>(s.steps[first_step + u].x);
                              const std::ptrdiff_t diff = cptr - base;
                              if (diff >= 0 && diff < static_cast<std::ptrdiff_t>(sizeof(operation))) {
                                    out_step = static_cast<int>(u);
                                    out_off = static_cast<int>(diff);
                                    return true;
                              }
                        }
                        return false;
                  };
                  for (long q = 0; q < steps; q++) {
                        const step_of_the_plan& cur = s.steps[first_step + q];
                        new (&kept->steps[q]) step_of_the_plan(cur);
                        kept_step_rel_source rel;
                        if (cur.one_source) {
                              if (!find_owner_step(cur.rows_from, rel.rows_step, rel.rows_off)
                                  || !find_owner_step(cur.count_from, rel.count_step, rel.count_off)
                                  || !find_owner_step(cur.first_from, rel.first_step_owner, rel.first_off)) {
                                    kept->steps_count = -1;
                                    return;
                              }
                        }
                        rel.bound_rows = cur.x->bound_rows > 0 ? cur.x->bound_rows : 0L;
                        kept->rel_sources[q] = rel;
                  }
                  for (long e = 0; e < lists; e++) {
                        const list_of_the_plan& list = s.lists[first_list + e];
                        kept->lists[2 * e]
                            = static_cast<int>(list.reader->step_of_the_plan - static_cast<long>(first_step));
                        kept->lists[2 * e + 1] = list.i;
                  }
                  std::copy(s.read_steps.data() + first_read_step, s.read_steps.data() + first_read_step + reads,
                            kept->read_steps);
                  kept->steps_count = steps;
                  kept->lists_count = lists;
                  kept->read_steps_count = reads;
                  kept->first_step = static_cast<long>(first_step);
                  kept->first_list = static_cast<long>(first_list);
                  kept->first_read_step = static_cast<long>(first_read_step);
                  kept->plan_signature[0] = signature[0];
                  kept->plan_signature[1] = signature[1];

            }
            //// (the plan of the chunk just prepared in full: every operation of the closing but those run once, the
            ////  ones with no row in this chunk bound too, and the lists each is given; false when an operand holds an
            ////  operation that is not one of them)
            bool make_the_plan(operation& closing) {

                  state_of_the_thread& s = state_of_this_thread();
                  s.steps.resize(first_step);
                  s.lists.resize(first_list);
                  closing.step_of_the_plan = static_cast<long>(s.steps.size());
                  the_vector_of_the_engine_may_grow(s.steps, s.steps.size() + 1, "the steps of the plan");
                  s.steps.push_back(step_of_the_plan{&closing, 0, 0});
                  for (std::size_t p = s.order.size(); p-- > 0;) {
                        operation& x = *s.order[p];
                        if (x.once) continue;
                        x.step_of_the_plan = static_cast<long>(s.steps.size());
                        the_vector_of_the_engine_may_grow(s.steps, s.steps.size() + 1, "the steps of the plan");
                        s.steps.push_back(step_of_the_plan{&x, 0, 0});
                  }
                  const long end = static_cast<long>(s.steps.size());
                  //// (cut EQ1: the remainder's plan is its own, never the kept plan of the full chunks)
                  const bool kept_plan = !chunk_is_the_remainder && plan_is_kept(end);
                  plan_was_taken = kept_plan;
                  for (long k = static_cast<long>(first_step) + 1; k < end; k++) {
                        operation& x = *s.steps[k].x;
                        if (!x.rows_given || x.requested_rows == 0) {
                              //// (cut EQ1: the one place the remainder's region is not its exact size. A step with no
                              ////  rows given keeps the high-water mark of the full chunks in the remainder too, since its
                              ////  rows are not known here and a smaller bind could be written past with no stop; the
                              ////  room is already made once. Every step whose rows the remainder asks is bound at them)
                              long mr = most_rows_with(x, 0);
                              if (kept_plan && kept->rel_sources != nullptr) {
                                    const long kbr
                                        = kept->rel_sources[k - static_cast<long>(first_step)].bound_rows;
                                    if (kbr > mr) mr = (x.R > 0 && kbr > x.R) ? x.R : kbr;
                              }
                              const long br = chunk_bound_rows > 0
                                  ? quantized_bound_rows(mr, x.R, chunk_bound_rows)
                                  : rows_bound_at(mr);
                              bind_the_connected_workspace(x, br);
                        }
                  }
                  bool every_operand_in_the_plan = true;
                  const auto step_of = [&](const operand& o) -> step_of_the_plan* {

                        if (o.kind != held_operation) return nullptr;
                        operation& held = s.pool[o.operation];
                        if (held.once) return nullptr;
                        const long k = held.step_of_the_plan;
                        if (k <= static_cast<long>(first_step) || k >= end || s.steps[k].x != &held) {
                              every_operand_in_the_plan = false;
                              return nullptr;
                        }
                        return &s.steps[k];

                  };
                  for (long k = static_cast<long>(first_step); k < end && !kept_plan; k++) {
                        const operation& x = *s.steps[k].x;
                        for (int i = 0; i < x.n_operands; i++) {
                              step_of_the_plan* held = step_of(x.operands[i]);
                              if (held != nullptr) ++held->lists;
                        }
                  }
                  if (!every_operand_in_the_plan) {
                        s.steps.resize(first_step);
                        return false;
                  }
                  //// (the values of its operations side by side, the first to run first; the plan's own, carved
                  ////  here once, given back to each operation's own column when the plan is forgotten)
                  {
                        const auto lies_side_by_side = [](const operation& y) {

                              return !y.scans && !y.folds && !y.selects_one_row && y.recurrence < 0
                                  && y.connected_closing == nullptr && y.original < 0 && y.bound_rows >= 8;

                        };
                        //// (a closing with adjoints and no closing inside it: the values no reverse reads are
                        ////  lent a slice in turn. The forward runs the steps from the last to the first, so the
                        ////  last to read an operation in the forward is its reader of the lowest step: that
                        ////  step for each one, none (0) when a reverse reads its values, when it holds or is
                        ////  held as the values of a write or an index read in place, or when it is not read)
                        using map_of_values = Eigen::Map<Eigen::Matrix<double, -1, -1>>;
                        const long first = static_cast<long>(first_step);
                        const long steps_here = end - first;
                        long n_side = 0;
                        long only_side_k = -1;
                        for (long k = end - 1; k > first; k--) {
                              if (lies_side_by_side(*s.steps[k].x)) {
                                    only_side_k = k;
                                    ++n_side;
                              }
                        }
                        numbers_side_by_side = 0;
                        operations_side_by_side = 0;
                        slices_of_values = 0;
                        operations_lent_values = 0;
                        if (n_side == 1) {
                              operation& y = *s.steps[only_side_k].x;
                              double* stretch = carve_from(connected_blocks(), y.bound_rows);
                              new (&y.values) map_of_values(stretch, y.bound_rows, 1);
                              y.values_lent_by = this;
                              numbers_side_by_side = y.bound_rows;
                              operations_side_by_side = 1;
                        } else if (n_side > 0) {
                        bool in_turn = with_adjoints;
                        for (long k = first + 1; k < end && in_turn; k++) {
                              in_turn = s.steps[k].x->connected_closing == nullptr;
                        }
                        //// (the sizes of rows the steps' values have and the values waiting at each: two blocks
                        ////  carved from the thread's blocks, one place for each step of the plan, no array on the stack)
                        const int most_sizes_of_values = static_cast<int>(std::max(1L, steps_here));
                        long* const rows_of_a_size_of_values
                            = reinterpret_cast<long*>(carve_from(connected_blocks(), most_sizes_of_values));
                        double** const waiting_values_of_a_size
                            = reinterpret_cast<double**>(carve_from(connected_blocks(), most_sizes_of_values));
                        int sizes_of_values = 0;
                        const auto size_of_values = [&](const long rows) {

                              for (int q = 0; q < sizes_of_values; q++) {
                                    if (rows_of_a_size_of_values[q] == rows) return q;
                              }
                              if (sizes_of_values == most_sizes_of_values) return -1;
                              rows_of_a_size_of_values[sizes_of_values] = rows;
                              waiting_values_of_a_size[sizes_of_values] = nullptr;
                              return sizes_of_values++;

                        };
                        long* last_reader = nullptr;
                        double** given_back = nullptr;
                        if (in_turn) {
                              last_reader = reinterpret_cast<long*>(carve_from(connected_blocks(), steps_here));
                              given_back = reinterpret_cast<double**>(carve_from(connected_blocks(), steps_here));
                              for (long j = 0; j < steps_here; j++) {
                                    last_reader[j] = 0;
                                    given_back[j] = nullptr;
                              }
                              for (long k = first; k < end; k++) {
                                    const operation& x = *s.steps[k].x;
                                    const int bk = k > first ? bypass_cand_kind(x) : 0;
                                    const bool holds_its_first = x.keeps_every_row
                                        || x.name == static_cast<int>(::nico::chunked_var::call::of_an_index);
                                    if (k > first && (holds_its_first || reverse_reads_its_values(x))) {
                                          last_reader[k - first] = -1;
                                    }
                                    for (int i = 0; i < x.n_operands; i++) {
                                          const step_of_the_plan* held = step_of(x.operands[i]);
                                          if (held == nullptr) continue;
                                          const long j = static_cast<long>(held - s.steps.data()) - first;
                                          const bool reads = k == first
                                              || plan_reverse_reads_operand(x, i);
                                          const bool bypass_src = (bk == 1 && i == 0)
                                              || (bk == 2 && (i == 0 || i == 1));
                                          if (reads || (holds_its_first && i == 0) || bypass_src) {
                                                last_reader[j] = -1;
                                          } else if (last_reader[j] == 0) {
                                                last_reader[j] = k;
                                          }
                                    }
                              }
                        }
                        numbers_side_by_side = 0;
                        operations_side_by_side = 0;
                        slices_of_values = 0;
                        operations_lent_values = 0;
                        for (long k = end - 1; k > first; k--) {
                              const operation& y = *s.steps[k].x;
                              if (!lies_side_by_side(y)) continue;
                              if (in_turn && last_reader[k - first] > 0 && size_of_values(y.bound_rows) >= 0) {
                                    continue;
                              }
                              if (in_turn) last_reader[k - first] = 0;
                              numbers_side_by_side += y.bound_rows;
                              ++operations_side_by_side;
                        }
                        long side_rem = numbers_side_by_side;
                        double* stretch = nullptr;
                        long stretch_left = 0;
                        const long max_batch = std::max(8L, connected_blocks().block_doubles);
                        for (long k = end - 1; k > first; k--) {
                              //// (the slices whose last reader ran just before this step wait again: each holds
                              ////  the next of its list and its size)
                              double* back = in_turn && k + 1 < end ? given_back[k + 1 - first] : nullptr;
                              while (back != nullptr) {
                                    double* next = nullptr;
                                    long q = 0;
                                    std::memcpy(&next, back, sizeof(double*));
                                    std::memcpy(&q, back + 1, sizeof(long));
                                    std::memcpy(back, &waiting_values_of_a_size[q], sizeof(double*));
                                    waiting_values_of_a_size[q] = back;
                                    back = next;
                              }
                              operation& y = *s.steps[k].x;
                              if (!lies_side_by_side(y)) continue;
                              const long reader = in_turn ? last_reader[k - first] : 0;
                              if (reader <= 0) {
                                    if (stretch_left < y.bound_rows) {
                                          blocks_of_the_thread& cb = connected_blocks();
                                          const long avail = cb.current < cb.n
                                              ? (cb.capacity[cb.current] - cb.used) : 0L;
                                          long batch = std::min(side_rem, max_batch);
                                          if (avail >= y.bound_rows && avail < batch) batch = avail;
                                          batch = std::max(batch, y.bound_rows);
                                          stretch = carve_from(cb, batch);
                                          stretch_left = batch;
                                    }
                                    new (&y.values) map_of_values(stretch, y.bound_rows, 1);
                                    y.values_lent_by = this;
                                    stretch += y.bound_rows;
                                    stretch_left -= y.bound_rows;
                                    side_rem -= y.bound_rows;
                                    continue;
                              }
                              const long q = size_of_values(y.bound_rows);
                              double* slice = waiting_values_of_a_size[q];
                              if (slice != nullptr) {
                                    std::memcpy(&waiting_values_of_a_size[q], slice, sizeof(double*));
                              } else {
                                    slice = carve_from(connected_blocks(), y.bound_rows);
                                    ++slices_of_values;
                              }
                              new (&y.values) map_of_values(slice, y.bound_rows, 1);
                              y.values_lent_by = this;
                              ++operations_lent_values;
                              std::memcpy(slice, &given_back[reader - first], sizeof(double*));
                              std::memcpy(slice + 1, &q, sizeof(long));
                              given_back[reader - first] = slice;
                        }
                        }
                  }
                  long at = static_cast<long>(first_list);
                  for (long k = static_cast<long>(first_step); k < end && !kept_plan; k++) {
                        s.steps[k].first_list = at;
                        at += s.steps[k].lists;
                        s.steps[k].lists = 0;
                  }
                  the_vector_of_the_engine_may_grow(s.lists, static_cast<std::size_t>(at), "the lists of the plan");
                  s.lists.resize(at);
                  for (long k = static_cast<long>(first_step); k < end && !kept_plan; k++) {
                        operation& x = *s.steps[k].x;
                        for (int i = 0; i < x.n_operands; i++) {
                              step_of_the_plan* held = step_of(x.operands[i]);
                              if (held == nullptr) continue;
                              s.lists[held->first_list + held->lists++] =
                                  list_of_the_plan{&x, &x.operands[i], i, nullptr, 0};
                        }
                  }
                  //// (the steps each step reads; and, its readers before it: a step whose readers all give it one list
                  ////  of rows, the same one at every chunk, takes where that list and its count are; a reader that
                  ////  gives its own rows and is given one list itself gives that list)
                  s.read_steps.resize(first_read_step);
                  steps_of_the_plan = end - static_cast<long>(first_step);
                  steps_of_one_source = 0;
                  for (long k = static_cast<long>(first_step); k < end && !kept_plan; k++) {
                        const operation& x = *s.steps[k].x;
                        const int first_read = static_cast<int>(s.read_steps.size());
                        for (int i = 0; i < x.n_operands; i++) {
                              const step_of_the_plan* held = step_of(x.operands[i]);
                              if (held != nullptr) the_vector_of_the_engine_may_grow(s.read_steps, s.read_steps.size() + 1, "the read steps of the plan");
                              if (held != nullptr) s.read_steps.push_back(static_cast<int>(held - s.steps.data()));
                        }
                        step_of_the_plan& step = s.steps[k];
                        step.first_read_step = first_read;
                        step.read_steps = static_cast<int>(s.read_steps.size()) - first_read;
                        step.one_source = false;
                        step.lists_end_to_end = false;
                        step.in_place = false;
                        step.has_in_place_reader = false;
                        step.rows_from = nullptr;
                        step.count_from = nullptr;
                        step.first_from = nullptr;
                        if (k == static_cast<long>(first_step) || step.lists == 0) continue;
                        const long* const* rows_from = nullptr;
                        const long* count_from = nullptr;
                        const long* first_from = nullptr;
                        bool one = !values_only || step.lists == 1;
                        for (long e = step.first_list; e < step.first_list + step.lists && one; e++) {
                              const list_of_the_plan& list = s.lists[e];
                              const operation& reader = *list.reader;
                              const step_of_the_plan& of_the_reader = s.steps[reader.step_of_the_plan];
                              const long* const* rows = where_the_rows_are_for(reader, list.i);
                              const long* count = count_for(reader, list.i);
                              const long* first = where_the_first_is_for(reader, list.i);
                              if (!values_only && rows == &reader.rows
                                  && count == reader.count_of_the_rows && of_the_reader.one_source) {
                                    rows = of_the_reader.rows_from;
                                    count = of_the_reader.count_from;
                                    first = of_the_reader.first_from;
                              }
                              if (e == step.first_list) {
                                    rows_from = rows;
                                    count_from = count;
                                    first_from = first;
                              } else {
                                    one = rows == rows_from && count == count_from && first == first_from;
                              }
                        }
                        step.one_source = one;
                        step.rows_from = rows_from;
                        step.count_from = count_from;
                        step.first_from = first_from;
                        steps_of_one_source += one;
                        //// (run at its readers' own rows in every chunk: each reads its values where they are bound)
                        if (!one) continue;
                        for (long e = step.first_list; e < step.first_list + step.lists; e++) {
                              const list_of_the_plan& list = s.lists[e];
                              list.o->column_in_the_plan = x.values.data();
                              list.o->held_in_the_plan = step.x;
                              if (list.i >= operands_in_the_first_lines) continue;
                              list.reader->columns_in_the_plan[list.i] = x.values.data();
                              list.reader->helds_in_the_plan[list.i] = step.x;
                        }
                  }
                  if (kept_plan) {
                        take_the_kept_plan(end);
                  } else {
                        for (long k = static_cast<long>(first_step) + 1; k < end; k++) {
                              const step_of_the_plan& step = s.steps[k];
                              if (step.x->scans
                                  && (!step.one_source || step.rows_from != &closing.rows
                                      || step.count_from != nullptr)) {
                                    forget_the_plan();
                                    return false;
                              }
                        }
                        //// (cut EQ1: only a plan of the full chunks is kept)
                        if (!chunk_is_the_remainder) keep_the_plan(end);
                  }
                  //// (with the report on: the index reads of the plan that take one list of rows, and how many
                  ////  of them read the same index at the same rows as one before them)
                  index_reads_of_the_plan = 0;
                  index_reads_like_one_before = 0;
                  if (reports()) {
                        const auto reads_an_index = [&](const long q) {

                              return s.steps[q].one_source && s.steps[q].x->source_rows_of == &rows_of_an_index;

                        };
                        const auto rows_come_from = [&](const step_of_the_plan& step) {

                              for (long q = static_cast<long>(first_step); q < end; q++) {
                                    const operation& w = *s.steps[q].x;
                                    using place = const long* const*;
                                    const bool first
                                        = static_cast<place>(&w.rows_of_the_source) == step.rows_from;
                                    const bool second
                                        = static_cast<place>(&w.rows_of_the_second_source) == step.rows_from;
                                    if (!first && !second) continue;
                                    if (w.source_rows_of == &rows_of_an_index) return 1;
                                    if (w.source_rows_of != &rows_of_an_indexed_write) break;
                                    if (first) return 2;
                                    const auto& mapping
                                        = *static_cast<const rows_of_a_write*>(w.operands[2].object);
                                    const int* const integers = step.x->operands[1].integers;
                                    if (mapping.increasing == integers) return 4;
                                    for (const kept_index& kept : kept_indices_vec_of_this_thread()) {
                                          if (kept.integers == integers && mapping.first != nullptr
                                              && kept.rows_written == mapping.first) return 4;
                                    }
                                    return 3;
                              }
                              return step.rows_from != nullptr && *step.rows_from == nullptr ? 5 : 0;

                        };
                        for (long& count : index_reads_by_their_rows) count = 0;
                        for (long k = static_cast<long>(first_step) + 1; k < end; k++) {
                              if (!reads_an_index(k)) continue;
                              ++index_reads_of_the_plan;
                              const step_of_the_plan& step = s.steps[k];
                              ++index_reads_by_their_rows[rows_come_from(step)];
                              for (long q = static_cast<long>(first_step) + 1; q < k; q++) {
                                    const step_of_the_plan& other = s.steps[q];
                                    if (reads_an_index(q) && other.rows_from == step.rows_from
                                        && other.count_from == step.count_from
                                        && other.x->operands[1].integers == step.x->operands[1].integers) {
                                          ++index_reads_like_one_before;
                                          break;
                                    }
                              }
                        }
                  }
                  //// (a closing with adjoints: an operation's adjoints are written from the reverse of its first
                  ////  reader to its own reverse, the steps in their order, readers first. Each takes a slice at
                  ////  its first reader and gives it back after its own reverse, for an operation whose first
                  ////  reader comes later: the adjoints of a chunk lie in the few slices in use at once, not in
                  ////  one for every operation. A slice that waits holds the one that waited before it; the
                  ////  slices are the plan's own, carved here once, and no chunk does anything for them. Not
                  ////  with an operation that runs a closing of its own among them, which would write adjoints
                  ////  out of that order)
                  slices_of_adjoints = 0;
                  operations_lent_a_slice = 0;
                  bool lends = with_adjoints;
                  for (long k = static_cast<long>(first_step); k < end && lends; k++) {
                        lends = s.steps[k].x->connected_closing == nullptr || k == static_cast<long>(first_step);
                  }
                  const auto takes_a_slice = [](const operation& y) {

                        return !y.scans && !y.folds && !y.selects_one_row && y.recurrence < 0
                            && y.connected_closing == nullptr && y.original < 0 && y.bound_rows >= 8;

                  };
                  using map_of_a_matrix = Eigen::Map<Eigen::Matrix<double, -1, -1>>;
                  //// (an indexed write that keeps every row it is given, alone to read its first operand, the
                  ////  two bound at the same rows: the step of that operand, which runs at the write's own rows
                  ////  in every chunk; else none)
                  writes_of_the_plan = 0;
                  writes_that_keep_every_row = 0;
                  writes_in_place = 0;
                  index_reads_in_place = 0;
                  const auto written_in_place = [&](const long k) -> step_of_the_plan* {

                        operation& w = *s.steps[k].x;
                        if (k == static_cast<long>(first_step)) return nullptr;
                        //// (or an index read: its first operand runs at the rows the index reads, in their
                        ////  order)
                        if (!w.keeps_every_row && w.name != static_cast<int>(::nico::chunked_var::call::of_an_index)) return nullptr;
                        if (!w.keeps_every_row && w.gave_its_source_rows_once) return nullptr;
                        step_of_the_plan* const held = step_of(w.operands[0]);
                        if (held == nullptr || held->lists != 1 || !held->one_source) return nullptr;
                        const operation& v = *held->x;
                        if (v.bound_rows != w.bound_rows || !takes_a_slice(v) || !takes_a_slice(w)) {
                              return nullptr;
                        }
                        return held;

                  };
                  for (long k = static_cast<long>(first_step) + 1; k < end; k++) {
                        const operation& w = *s.steps[k].x;
                        //// (a closing that reads values only has no adjoints: the values alone)
                        const bool skip_ip = values_only && w.keeps_every_row
                            && (w.keeps_its_values || w.rows_kept > 0 || w.original >= 0);
                        step_of_the_plan* const ip_onto = skip_ip ? nullptr : written_in_place(k);
                        if (ip_onto != nullptr) ip_onto->has_in_place_reader = true;
                        if (values_only && ip_onto != nullptr) s.steps[k].in_place = true;
                        if (w.source_rows_of != &rows_of_an_indexed_write) continue;
                        ++writes_of_the_plan;
                        writes_that_keep_every_row += w.keeps_every_row;
                  }
                  if (lends) {
                        //// (the sizes of rows and the values waiting at each: two blocks carved from the thread's
                        ////  blocks, one place for each step of the plan, no array on the stack)
                        const int most_sizes
                            = static_cast<int>(std::max(1L, end - static_cast<long>(first_step)));
                        long* const rows_of_a_size
                            = reinterpret_cast<long*>(carve_from(connected_blocks(), most_sizes));
                        double** const waiting_of_a_size
                            = reinterpret_cast<double**>(carve_from(connected_blocks(), most_sizes));
                        int sizes = 0;
                        const auto size_of = [&](const long rows) {

                              for (int q = 0; q < sizes; q++) {
                                    if (rows_of_a_size[q] == rows) return q;
                              }
                              if (sizes == most_sizes) return -1;
                              rows_of_a_size[sizes] = rows;
                              waiting_of_a_size[sizes] = nullptr;
                              return sizes++;

                        };
                        const long first_s = static_cast<long>(first_step);
                        const long n_steps = end - first_s;
                        long* const earliest_r = reinterpret_cast<long*>(
                            carve_from(connected_blocks(), n_steps));
                        int* const first_early = reinterpret_cast<int*>(
                            carve_from(connected_blocks(), n_steps));
                        int* const next_early = first_early + n_steps;
                        for (long u = 0; u < n_steps; u++) {
                              earliest_r[u] = end;
                              first_early[u] = -1;
                              next_early[u] = -1;
                        }
                        for (long k = first_s; k < end; k++) {
                              const operation& x = *s.steps[k].x;
                              const bool will_be_ip = k > first_s && written_in_place(k) != nullptr;
                              const int bk = (k > first_s && !will_be_ip
                                              && !s.steps[k].has_in_place_reader)
                                  ? bypass_cand_kind(x) : 0;
                              const long reach = (bk != 0 && earliest_r[k - first_s] < k)
                                  ? earliest_r[k - first_s] : k;
                              for (int i = 0; i < x.n_operands; i++) {
                                    const step_of_the_plan* held = step_of(x.operands[i]);
                                    if (held == nullptr) continue;
                                    const long j = static_cast<long>(held - s.steps.data()) - first_s;
                                    const bool prop = (bk == 1 && i == 0)
                                        || (bk == 2 && (i == 0 || i == 1));
                                    const long r_at = prop ? reach : k;
                                    if (r_at < earliest_r[j]) earliest_r[j] = r_at;
                              }
                        }
                        for (long u = 1; u < n_steps; u++) {
                              if (s.steps[first_s + u].has_in_place_reader) continue;
                              const long er = earliest_r[u];
                              if (er < first_s || er >= first_s + u) continue;
                              if (!takes_a_slice(*s.steps[first_s + u].x)) continue;
                              const long bucket = er - first_s;
                              next_early[u] = first_early[bucket];
                              first_early[bucket] = static_cast<int>(u);
                        }
                        for (long k = static_cast<long>(first_step); k < end; k++) {
                              for (int u = first_early[k - first_s]; u >= 0; u = next_early[u]) {
                                    operation& ey = *s.steps[first_s + u].x;
                                    if (ey.adjoints_lent_by != nullptr || !takes_a_slice(ey)) continue;
                                    const int eq = size_of(ey.bound_rows);
                                    if (eq < 0) continue;
                                    double* eslice = waiting_of_a_size[eq];
                                    if (eslice != nullptr) {
                                          std::memcpy(&waiting_of_a_size[eq], eslice, sizeof(double*));
                                    } else {
                                          eslice = carve_from(connected_blocks(), ey.bound_rows);
                                          ++slices_of_adjoints;
                                    }
                                    new (&ey.adjoints) map_of_a_matrix(eslice, ey.bound_rows, 1);
                                    ey.adjoints_lent_by = this;
                                    ++operations_lent_a_slice;
                              }
                              operation& x = *s.steps[k].x;
                              //// (a write in place, lent a slice of the plan: its first operand holds that
                              ////  slice from here to its own reverse, and gives it back in the write's stead)
                              step_of_the_plan* const onto
                                  = x.adjoints_lent_by == this ? written_in_place(k) : nullptr;
                              if (onto != nullptr) {
                                    s.steps[k].in_place = true;
                                    onto->has_in_place_reader = true;
                              }
                              for (int i = 0; i < x.n_operands; i++) {
                                    const step_of_the_plan* held = step_of(x.operands[i]);
                                    if (held == nullptr) continue;
                                    operation& y = *held->x;
                                    if (y.adjoints_lent_by != nullptr || !takes_a_slice(y)) continue;
                                    if (held == onto) {
                                          new (&y.adjoints) map_of_a_matrix(x.adjoints.data(), y.bound_rows, 1);
                                          y.adjoints_lent_by = this;
                                          continue;
                                    }
                                    const int q = size_of(y.bound_rows);
                                    if (q < 0) continue;
                                    double* slice = waiting_of_a_size[q];
                                    if (slice != nullptr) {
                                          std::memcpy(&waiting_of_a_size[q], slice, sizeof(double*));
                                    } else {
                                          slice = carve_from(connected_blocks(), y.bound_rows);
                                          ++slices_of_adjoints;
                                    }
                                    new (&y.adjoints) map_of_a_matrix(slice, y.bound_rows, 1);
                                    y.adjoints_lent_by = this;
                                    ++operations_lent_a_slice;
                              }
                              //// (its own reverse comes after those of all its readers: its slice waits again)
                              if (k == static_cast<long>(first_step) || x.adjoints_lent_by != this) continue;
                              if (onto != nullptr) continue;
                              const int q = size_of(x.bound_rows);
                              double* slice = x.adjoints.data();
                              std::memcpy(slice, &waiting_of_a_size[q], sizeof(double*));
                              waiting_of_a_size[q] = slice;
                        }
                  }
                  //// (the writes in place hold their first operand's values, the first written first: a write
                  ////  onto a write in place holds the values of the vector the two write onto; what reads a
                  ////  write's values where the plan bound them reads them where they are now)
                  for (long k = end - 1; k > static_cast<long>(first_step); k--) {
                        const step_of_the_plan& step = s.steps[k];
                        if (!step.in_place) continue;
                        operation& w = *step.x;
                        const operation& v = *step_of(w.operands[0])->x;
                        new (&w.values) map_of_a_matrix(const_cast<double*>(v.values.data()), w.bound_rows, 1);
                        w.values_lent_by = this;
                        ++(w.keeps_every_row ? writes_in_place : index_reads_in_place);
                        if (!step.one_source) continue;
                        for (long e = step.first_list; e < step.first_list + step.lists; e++) {
                              const list_of_the_plan& list = s.lists[e];
                              list.o->column_in_the_plan = w.values.data();
                              if (list.i >= operands_in_the_first_lines) continue;
                              list.reader->columns_in_the_plan[list.i] = w.values.data();
                        }
                  }
                  if (s.waiting_steps.size() * 64 < s.steps.size() + 64) {
                        the_vector_of_the_engine_may_grow(s.waiting_steps, s.steps.size() / 32 + 2, "the waiting steps of the plan");
                        s.waiting_steps.resize(s.steps.size() / 32 + 2, 0);
                  }
                  //// (room for every step of the plan after the active ones of the closings around it)
                  if (s.active.size() < first_active + s.steps.size()) {
                        the_vector_of_the_engine_may_grow(s.active, 2 * (first_active + s.steps.size()), "the active steps of the plan");
                        s.active.resize(2 * (first_active + s.steps.size()));
                  }
                  off_tls_aux_tables& aux_bp = off_tls_aux();
                  aux_bp.bypass_candidates.resize(first_bypass_cand);
                  aux_bp.bypass_undos.resize(first_bypass_undo);
                  aux_bp.active_bypasses.resize(first_bypass_entry);
                  aux_bp.bypass_target_of_step.resize(first_bypass_target);
                  aux_bp.bypass_recipe_subkinds.resize(first_recipe_subkind);
                  aux_bp.bypass_recipe_binds.resize(first_recipe_bind);
                  aux_bp.bypass_kept_active.resize(first_kept_active);
                  bypass_recipe_valid = false;
                  bypass_enabled = lends && !values_only;
                  if (bypass_enabled) {
                        const long first_s = static_cast<long>(first_step);
                        the_vector_of_the_engine_may_grow(aux_bp.bypass_target_of_step, first_bypass_target + static_cast<std::size_t>(end - first_s), "the bypass targets of the plan");
                        aux_bp.bypass_target_of_step.resize(
                            first_bypass_target + static_cast<std::size_t>(end - first_s), -1);
                        for (long k = first_s + 1; k < end; k++) {
                              const step_of_the_plan& step = s.steps[k];
                              if (step.in_place || step.has_in_place_reader || step.lists <= 0) continue;
                              const operation& w = *step.x;
                              const int bk = bypass_cand_kind(w);
                              if (bk == 0) continue;
                              bool readers_ok = true;
                              for (long e = step.first_list; e < step.first_list + step.lists; e++) {
                                    const list_of_the_plan& list = s.lists[e];
                                    if (list.reader == &closing) {
                                          readers_ok = false;
                                          break;
                                    }
                                    const long rk = list.reader->step_of_the_plan;
                                    if (rk <= first_s || rk >= end
                                        || (list.i == 0 && s.steps[rk].in_place)) {
                                          readers_ok = false;
                                          break;
                                    }
                              }
                              if (!readers_ok) continue;
                              const step_of_the_plan* h0 = step_of(w.operands[0]);
                              const step_of_the_plan* h1 = bk == 2 ? step_of(w.operands[1]) : nullptr;
                              const int s0 = (h0 != nullptr && !h0->has_in_place_reader
                                              && takes_a_slice(*h0->x))
                                  ? static_cast<int>(h0 - s.steps.data()) : -1;
                              const int s1 = (h1 != nullptr && !h1->has_in_place_reader
                                              && takes_a_slice(*h1->x))
                                  ? static_cast<int>(h1 - s.steps.data()) : -1;
                              if (s0 < 0 && s1 < 0) continue;
                              the_vector_of_the_engine_may_grow(aux_bp.bypass_candidates, aux_bp.bypass_candidates.size() + 1, "the bypass candidates of the plan");
                              aux_bp.bypass_candidates.push_back(bypass_candidate_step{
                                  static_cast<int>(k), s0, s1, static_cast<signed char>(bk)});
                        }
                        if (aux_bp.bypass_candidates.size() == first_bypass_cand) bypass_enabled = false;
                  }
                  return true;

            }
            //// (the positions a chunk that followed the plan gave are no more; the plan with them)
            void forget_the_plan() {

                  state_of_the_thread& s = state_of_this_thread();
                  undo_bypasses();
                  off_tls_aux_tables& aux_f = off_tls_aux();
                  aux_f.bypass_candidates.resize(first_bypass_cand);
                  aux_f.active_bypasses.resize(first_bypass_entry);
                  aux_f.bypass_target_of_step.resize(first_bypass_target);
                  aux_f.bypass_recipe_subkinds.resize(first_recipe_subkind);
                  aux_f.bypass_recipe_binds.resize(first_recipe_bind);
                  aux_f.bypass_kept_active.resize(first_kept_active);
                  bypass_recipe_valid = false;
                  bypass_enabled = false;
                  straight_replay_ready = false;
                  //// (with the report on: its steps read at lists that differ, and those with their lists put
                  ////  end to end; the most of the closing's plans)
                  if (plan_made && reports()) {
                        long differ = 0;
                        long end_to_end = 0;
                        for (std::size_t k = first_step; k < s.steps.size(); k++) {
                              differ += !s.steps[k].one_source && s.steps[k].lists > 1;
                              end_to_end += s.steps[k].lists_end_to_end;
                        }
                        steps_of_lists_that_differ = std::max(steps_of_lists_that_differ, differ);
                        steps_with_lists_end_to_end = std::max(steps_with_lists_end_to_end, end_to_end);
                        if (s.evaluations == 2 && s.steps.size() - first_step > 1000) {
                              std::fprintf(stderr, "VALUES of the plan of %zu steps: %ld numbers side by "
                                           "side, of %ld operations; the values of %ld operations in %ld "
                                           "slices lent in turn\n", s.steps.size() - first_step,
                                           numbers_side_by_side, operations_side_by_side,
                                           operations_lent_values, slices_of_values);
                        }
                  }
                  for (std::size_t k = first_list; k < s.lists.size(); k++) {
                        const list_of_the_plan& list = s.lists[k];
                        list.o->positions = nullptr;
                        list.o->column_in_the_plan = nullptr;
                        list.o->held_in_the_plan = nullptr;
                        if (list.i >= operands_in_the_first_lines) continue;
                        list.reader->columns_in_the_plan[list.i] = nullptr;
                        list.reader->helds_in_the_plan[list.i] = nullptr;
                  }
                  //// (the slices this plan lent: each operation's adjoints in its own slice again)
                  using map_of_a_matrix = Eigen::Map<Eigen::Matrix<double, -1, -1>>;
                  for (std::size_t k = first_step; k < s.steps.size(); k++) {
                        operation& x = *s.steps[k].x;
                        if (x.values_lent_by == this) {
                              new (&x.values) map_of_a_matrix(x.own_values, x.bound_rows, 1);
                              x.values_lent_by = nullptr;
                        }
                        if (x.adjoints_lent_by != this) continue;
                        new (&x.adjoints) map_of_a_matrix(x.own_adjoints, x.bound_rows, 1);
                        x.adjoints_lent_by = nullptr;
                  }
                  s.steps.resize(first_step);
                  s.lists.resize(first_list);
                  s.read_steps.resize(first_read_step);
                  plan_made = false;
                  plan_is_of_the_remainder = false;

            }
            void restore_operands() {

                  while (state_of_this_thread().given_a_copy.size() > first) {
                        const auto& g = state_of_this_thread().given_a_copy.back();
                        *g.first = g.second;
                        state_of_this_thread().given_a_copy.pop_back();
                  }
                  auto& given = state_of_this_thread().given_positions;
                  while (given.size() > first_given_positions) {
                        given.back()->positions = nullptr;
                        given.pop_back();
                  }
                  state_of_this_thread().clones_taken = first_copy;

            }
            ~requests_of_a_chunk() {

                  if (kept_set_ups_of_this_thread != nullptr) {
                        kept_set_ups_of_the_thread& t = *kept_set_ups_of_this_thread;
                        const int why = kept == nullptr ? 2 : why_not;
                        ++(why == 1 ? t.took_everything : why == 2 ? t.not_signed : why == 3 ? t.no_plan_kept
                           : why == 4 ? t.other_reads : why == 5 ? t.plan_unfit : why == 6 ? t.plan_left
                           : t.never_asked);
                  }
                  if (reports() && state_of_this_thread().evaluations == 2 && chunks_that_followed + chunks_in_full > 1) {
                        forget_the_plan();
                        std::fprintf(stderr, "LISTS of the plan of %zu operations: %ld steps with more than one "
                                     "list and not one source, %ld of them with their lists end to end\n",
                                     state_of_this_thread().order.size(), steps_of_lists_that_differ,
                                     steps_with_lists_end_to_end);
                        std::fprintf(stderr, "SLICES of the plan of %zu operations: in the chunks that followed "
                                     "it, %ld times an operation ran at a slice of rows (%ld rows; %ld of those "
                                     "times at the chunk's own rows), %ld times at a list (%ld rows); the source "
                                     "of an operation that reads rows of its own read %ld times at a slice (%ld "
                                     "rows), %ld times at a list (%ld rows); %ld slices written out as lists\n",
                                     state_of_this_thread().order.size(), runs_at_a_slice, rows_at_a_slice,
                                     runs_at_the_chunks_own, runs_at_a_list, rows_at_a_list, sources_at_a_slice,
                                     source_rows_at_a_slice, sources_at_a_list, source_rows_at_a_list,
                                     slices_written_as_lists);
                        std::fprintf(stderr, "PLAN of %zu operations: %ld chunks followed it, %ld prepared in full; in "
                                     "those that followed, %ld times an operation had rows, %ld of them read from its "
                                     "kept values; %ld of its %ld steps take one list of rows from all their "
                                     "readers; %ld index reads, %ld of them of the same index at the same rows "
                                     "as one before; the adjoints of %ld operations lie in %ld slices lent in "
                                     "turn; %ld indexed writes, %ld keep every row they are given, %ld of those "
                                     "write in place; %ld index reads hold the values of the vector they read\n",
                                     state_of_this_thread().order.size(), chunks_that_followed,
                                     chunks_in_full, runs_in_the_chunks_that_followed, reads_of_kept_values,
                                     steps_of_one_source, steps_of_the_plan,
                                     index_reads_of_the_plan, index_reads_like_one_before,
                                     operations_lent_a_slice, slices_of_adjoints,
                                     writes_of_the_plan, writes_that_keep_every_row, writes_in_place,
                                     index_reads_in_place);
                        std::fprintf(stderr, "WALKS of the plan of %zu operations: %ld chunks ran again "
                                     "the walk of a chunk before them, %ld walked again after a step took "
                                     "another branch%s; %ld steps run row by row, %ld links of their chains; "
                                     "chunks of %ld rows\n",
                                     state_of_this_thread().order.size(), chunks_that_replayed_the_walk,
                                     walks_after_another_branch,
                                     walk_cannot_be_replayed
                                         ? "; a step of more than one list: walked at every chunk" : "",
                                     steps_row_by_row, links_row_by_row, rows_of_its_chunks);
                        if (kept != nullptr) {
                              std::fprintf(stderr, "KEPT PLAN of %zu operations: %ld plans taken from the run "
                                           "before, %ld made\n", state_of_this_thread().order.size(), plans_taken,
                                           plans_made);
                        }
                        if (bypasses_decided + bypasses_replayed > 0) {
                              std::fprintf(stderr, "BY-PASSES of the plan of %zu operations: %ld decided "
                                           "(%ld index reads, %ld indexed writes), %ld replayed\n",
                                           state_of_this_thread().order.size(), bypasses_decided,
                                           bypasses_decided_reads, bypasses_decided_writes,
                                           bypasses_replayed);
                        }
                        if (index_reads_of_the_plan > 0) {
                              std::fprintf(stderr, "INDEX READS of the plan of %zu operations, by the rows they "
                                           "take: %ld the chunk's own, %ld a reader's list, %ld those another "
                                           "index read reads, %ld those an indexed write leaves as they were, "
                                           "%ld those it writes, %ld those it writes at the same index\n",
                                           state_of_this_thread().order.size(),
                                           index_reads_by_their_rows[5], index_reads_by_their_rows[0],
                                           index_reads_by_their_rows[1], index_reads_by_their_rows[2],
                                           index_reads_by_their_rows[3], index_reads_by_their_rows[4]);
                        }
                  }
                  state_of_this_thread().active_used = first_active;
                  forget_the_plan();
                  restore_operands();
                  state_of_this_thread().row_requests = previous_requests;
                  state_of_this_thread().prepare_rows = previous_prepare;

            }
            static bool same_rows(const operation& held,
                                  const long* rows,
                                  const long count,
                                  const long b) {

                  if (held.requested_rows != count) return false;
                  //// (the same rows: a chain of readers passes one list of rows down)
                  if (held.rows == rows) return true;
                  for (long i = 0; i < count; i++) {
                        if ((held.rows == nullptr ? b + i : held.rows[i])
                            != (rows == nullptr ? b + i : rows[i])) return false;
                  }
                  return true;

            }
            static bool same_list(const segment_of_the_rows& g,
                                  const long* rows,
                                  const long count,
                                  const long b) {

                  if (g.count != count) return false;
                  if (g.rows == rows) return true;
                  for (long i = 0; i < count; i++) {
                        if ((g.rows == nullptr ? b + i : g.rows[i])
                            != (rows == nullptr ? b + i : rows[i])) return false;
                  }
                  return true;

            }
            static long segment_given(operand* reader,
                                      const long* rows,
                                      const long count) {

                  auto& segments = state_of_this_thread().segments;
                  the_vector_of_the_engine_may_grow(segments, segments.size() + 1, "the row segments of the thread");
                  segments.push_back(segment_of_the_rows{reader, rows, count, -1});
                  return static_cast<long>(segments.size()) - 1;

            }
            void give_rows(operation& x,
                           const long b,
                           const long n) {

                  for (int i = 0; i < x.n_operands; i++) {
                        operand& o = x.operands[i];
                        if (o.kind != held_operation) continue;
                        operation& held = state_of_this_thread().pool[o.operation];
                        if (held.once) continue;
                        const long* rows = rows_for(x, i);
                        const long* size = count_for(x, i);
                        const long count = size == nullptr ? n : *size;
                        if (count == 0) continue;
                        if (held.scans && rows != nullptr) {
                              plan_holds = false;
                              const stan::math::var* whole = whole_vars_of_the_operation(
                                  static_cast<std::uintptr_t>(o.operation + 1));
                              the_vector_of_the_engine_may_grow(state_of_this_thread().given_a_copy, state_of_this_thread().given_a_copy.size() + 1, "the copied operands of the thread");
                              state_of_this_thread().given_a_copy.emplace_back(&o, o);
                              o.kind = cut_vars;
                              o.vars = whole;
                              o.rows = held.R;
                              o.cols = 1;
                              //// (a concatenation keeps its layout in the leading of its operands)
                              if (!x.concatenates) o.leading = held.R;
                              continue;
                        }
                        if (!held.rows_given) {
                              held.rows = rows;
                              held.requested_rows = count;
                              held.count_of_the_rows = &held.requested_rows;
                              held.rows_given = true;
                              held.first_segment = segment_given(&o, rows, count);
                              held.last_segment = held.first_segment;
                              continue;
                        }
                        //// (another list of rows: the operation runs once at the union of its readers' rows,
                        ////  each reader at the positions of its own; a scan, a fold, a choice of one row, a
                        ////  recurrence or a closing of its own: a copy)
                        if (!held.scans && !held.folds && !held.selects_one_row && held.recurrence < 0
                            && held.connected_closing == nullptr) {
                              auto& segments = state_of_this_thread().segments;
                              const long s = segment_given(&o, rows, count);
                              segments[held.last_segment].next = s;
                              held.last_segment = s;
                              if (!held.segmented && !same_list(segments[held.first_segment], rows, count, b)) {
                                    held.segmented = true;
                              }
                              continue;
                        }
                        if (same_rows(held, rows, count, b)) continue;
                        plan_holds = false;
                        //// (only the copies of this operation, made in this chunk)
                        long q = -1;
                        for (long p = held.last_copy; p >= 0; p = state_of_this_thread().clones[p].copy_before) {
                              if (same_rows(state_of_this_thread().clones[p], rows, count, b)) {
                                    q = p;
                                    break;
                              }
                        }
                        if (q < 0) {
                              q = state_of_this_thread().clones_taken++;
                              if (q >= static_cast<long>(state_of_this_thread().clones.size())) {
                                    if (state_of_this_thread().completed > 0)
            state_of_this_thread().made_after_the_first += 1;
                                    the_vector_of_the_engine_may_grow(state_of_this_thread().clones, state_of_this_thread().clones.size() + 1, "the operation clones of the thread");
                                    state_of_this_thread().clones.emplace_back();
                              }
                              operation& copy = state_of_this_thread().clones[q];
                              //// (cut G12p: its own place in the clones' list)
                              copy.index_in_its_list = q;
                              copy.in_the_clones = true;
                              copy.name = held.name;
                              copy.propto = held.propto;
                              copy.reads_the_nuisance_block = false;
                              copy.position = held.position;
                              copy.nuisance_stride = held.nuisance_stride;
                              copy.nuisance_values = held.nuisance_values;
                              copy.nuisance_gradient = held.nuisance_gradient;
                              copy.n_operands = held.n_operands;
                              for (int j = 0; j < held.n_operands; j++) copy.operands[j] = held.operands[j];
                              copy.R = held.R;
                              copy.one_piece = held.one_piece;
                              copy.once = false;
                              copy.reads_its_kept_values = false;
                              copy.evaluation_of_the_last_write = -1;
                              copy.gathers = held.gathers;
                              copy.concatenates = held.concatenates;
                              copy.multi_sources = held.multi_sources;
                              copy.keeps_every_row = held.keeps_every_row;
                              copy.writes_onto_one_value = held.writes_onto_one_value;
                              copy.source = held.source;
                              copy.source_rows_of = held.source_rows_of;
                              copy.index_of_the_gathered_operand = held.index_of_the_gathered_operand;
                              copy.folds = false;
                              copy.selects_one_row = false;
                              copy.scans = false;
                              copy.upstream = held.upstream;
                              copy.winning_row = held.winning_row;
                              copy.forward = held.forward;
                              copy.reverse = held.reverse;
                              copy.connected_closing = nullptr;
                              copy.replay = nullptr;
                              copy.whole = nullptr;
                              copy.part = nullptr;
                              copy.original = o.operation;
                              copy.scratch_columns = held.scratch_columns;
                              copy.recurrence = held.recurrence;
                              std::memcpy(copy.call_object, held.call_object, sizeof(copy.call_object));
                              copy.workspace_rows = count;
                              using vector_map = Eigen::Map<Eigen::Matrix<double, -1, 1>>;
                              const long small = held.small_values.rows();
                              new (&copy.small_values) vector_map(
                                  carve_from(connected_blocks(), small), small);
                              new (&copy.small_adjoints) vector_map(
                                  carve_from(connected_blocks(), small), small);
                              copy.rows = rows;
                              copy.first_of_its_rows = b;
                              copy.requested_rows = count;
                              copy.count_of_the_rows = &copy.requested_rows;
                              copy.rows_given = true;
                              copy.copy_before = held.last_copy;
                              held.last_copy = q;
                        }
                        the_vector_of_the_engine_may_grow(state_of_this_thread().given_a_copy, state_of_this_thread().given_a_copy.size() + 1, "the copied operands of the thread");
                        state_of_this_thread().given_a_copy.emplace_back(&o, o);
                        o.kind = held_clone;
                        o.operation = q;
                  }

            }
            //// (the first chunk of a closing that reads what it read when its plan was kept: every operation
            ////  set back as a prepared chunk sets it, the plan taken, and the chunk follows it; false, with why
            ////  not, when it cannot, and the chunk is prepared in full)
            bool takes_the_kept_set_up(operation& closing,
                                       const long b,
                                       const long n) {

                  if (kept == nullptr || signature == nullptr) {
                        why_not = 2;
                        return false;
                  }
                  if (kept->steps_count < 0) {
                        why_not = 3;
                        return false;
                  }
                  if (kept->plan_signature[0] != signature[0] || kept->plan_signature[1] != signature[1]) {
                        why_not = 4;
                        return false;
                  }
                  state_of_the_thread& s = state_of_this_thread();
                  forget_the_plan();
                  restore_operands();
                  connected_blocks().current = current;
                  connected_blocks().used = used;
                  auto& order = s.order;
                  if (prepared) order.swap(s.order_with_the_copies);
                  for (operation* x : order) {
                        x->rows = nullptr;
                        x->first_of_its_rows = b;
                        x->requested_rows = 0;
                        x->count_of_the_rows = &x->requested_rows;
                        x->rows_given = false;
                        x->reads_its_kept_values = false;
                        x->last_copy = -1;
                        x->segmented = false;
                        x->first_segment = -1;
                        x->last_segment = -1;
                        x->has_partial_restore = false;
                        //// (and its adjoints not written, as the forward of a chunk prepared in full leaves it)
                        x->written = false;
                  }
                  auto& with_the_copies = s.order_with_the_copies;
                  with_the_copies.clear();
                  the_vector_of_the_engine_may_grow(with_the_copies, order.size(), "the operation order with copies");
                  for (operation* x : order) with_the_copies.push_back(x);
                  order.swap(with_the_copies);
                  prepared = true;
                  plan_was_taken = false;
                  plan_made = make_the_plan(closing);
                  current_after_the_plan = connected_blocks().current;
                  used_after_the_plan = connected_blocks().used;
                  closings_at_the_plan = s.closings_entered;
                  if (!plan_made || !plan_was_taken) {
                        why_not = 5;
                        return false;
                  }
                  if (!follows_the_plan(closing, b, n)) {
                        why_not = 6;
                        return false;
                  }
                  why_not = 1;
                  return true;

            }
            static void prepare(void* context,
                                operation& closing,
                                const long b,
                                const long n,
                                const bool upstream_only) {

                  auto& requests = *static_cast<requests_of_a_chunk*>(context);
                  //// (cut EQ1: the remainder, in either order; it and the chunk after it are prepared in full, so
                  ////  each set-up is at its own rows from requests.current)
                  const bool the_remainder = requests.rows_of_its_chunks > 0 && n != requests.rows_of_its_chunks
                      && b + n == closing.R && first_rows_given_for(closing.R) == nullptr;
                  requests.chunk_is_the_remainder = the_remainder;
                  requests.rows_of_the_remainder = the_remainder ? n : 0L;
                  const bool may_follow = !the_remainder && !requests.plan_is_of_the_remainder;
                  if (may_follow && requests.plan_made && !upstream_only && requests.follows_the_plan(closing, b, n)) {
                        ++requests.chunks_that_followed;
                        requests.followed = true;
                        return;
                  }
                  if (!the_remainder && (!requests.plan_made || requests.plan_is_of_the_remainder) && !upstream_only
                      && requests.plans && !requests.chunk_of_those_run_once && !requests.tried_the_kept_set_up) {
                        requests.tried_the_kept_set_up = true;
                        if (requests.takes_the_kept_set_up(closing, b, n)) {
                              ++requests.chunks_that_followed;
                              requests.followed = true;
                              return;
                        }
                  }
                  requests.followed = false;
                  ++requests.chunks_in_full;
                  requests.forget_the_plan();
                  requests.plan_holds = requests.plans && !upstream_only;
                  requests.restore_operands();
                  connected_blocks().current = requests.current;
                  connected_blocks().used = requests.used;
                  auto& order = state_of_this_thread().order;
                  if (requests.prepared) order.swap(state_of_this_thread().order_with_the_copies);
                  //// (at most one list for each operand of the closing's operations: room for twice that,
                  ////  made once)
                  auto& segments = state_of_this_thread().segments;
                  segments.clear();
                  const std::size_t most = 2 * (order.size() + 1) * max_operands;
                  if (segments.capacity() < most / 2) the_vector_of_the_engine_may_grow(segments, most, "the row segments of the thread");
                  if (segments.capacity() < most / 2) segments.reserve(most);
                  if (state_of_this_thread().given_positions.capacity() < most / 2) {
                        the_vector_of_the_engine_may_grow(state_of_this_thread().given_positions, most, "the given positions of the thread");
                        state_of_this_thread().given_positions.reserve(most);
                  }
                  for (operation* x : order) {
                        x->rows = nullptr;
                        x->first_of_its_rows = b;
                        x->requested_rows = 0;
                        x->count_of_the_rows = &x->requested_rows;
                        x->rows_given = false;
                        x->reads_its_kept_values = false;
                        x->last_copy = -1;
                        x->segmented = false;
                        x->first_segment = -1;
                        x->last_segment = -1;
                        x->has_partial_restore = false;
                  }
                  if (!requests.chunk_of_those_run_once) {
                        if (closing.gathers) closing.source_rows_of(closing, b, n);
                        requests.give_rows(closing, b, n);
                  }
                  //// (the last first: an operation's readers all come after it, so its copies are all made when
                  ////  it is reached, and each is given its rows with it)
                  const auto rows_of = [&](operation& x) {

                        if (requests.chunk_of_those_run_once && x.once) {
                              x.requested_rows = x.R;
                              if (x.gathers) x.source_rows_of(x, 0, x.R);
                              if (x.reads_a_cut_one_once) requests.give_rows(x, 0, x.R);
                              return;
                        }
                        if (!x.rows_given || (upstream_only && !x.upstream)) return;
                        //// (read at more than one list of rows: the rows it runs at, the union of its readers'
                        ////  rows, sorted; each reader given the positions of its rows in it)
                        if (x.segmented) {
                              long total = 0;
                              long most = 0;
                              bool own = true;
                              for (long s = x.first_segment; s >= 0; s = segments[s].next) {
                                    total += segments[s].count;
                                    most = std::max(most, segments[s].count);
                                    own = own && segments[s].rows == nullptr;
                              }
                              if (own) {
                                    //// (every reader asks the chunk's own rows, some more of them than
                                    ////  others: it runs at the most asked, each reader's rows in turn
                                    ////  in it; nothing sorted)
                                    const long* const in_turn = places_in_turn_of_this_thread(most);
                                    for (long s = x.first_segment; s >= 0; s = segments[s].next) {
                                          segments[s].reader->positions = in_turn;
                                          the_vector_of_the_engine_may_grow(state_of_this_thread().given_positions, state_of_this_thread().given_positions.size() + 1, "the given positions of the thread");
                                          state_of_this_thread().given_positions.push_back(segments[s].reader);
                                    }
                                    x.rows = nullptr;
                                    x.first_of_its_rows = b;
                                    x.requested_rows = most;
                              } else {
                                    long* all = reinterpret_cast<long*>(carve_from(connected_blocks(), total));
                                    long* positions_of_all
                                        = reinterpret_cast<long*>(carve_from(connected_blocks(), total));
                                    long lowest = std::numeric_limits<long>::max();
                                    long highest_asked = -1;
                                    for (long s = x.first_segment; s >= 0; s = segments[s].next) {
                                          const segment_of_the_rows& g = segments[s];
                                          for (long i = 0; i < g.count; i++) {
                                                const long row = g.rows == nullptr ? b + i : g.rows[i];
                                                lowest = std::min(lowest, row);
                                                highest_asked = std::max(highest_asked, row);
                                          }
                                    }
                                    const long places = highest_asked - lowest + 1;
                                    long u = 0;
                                    if (places <= 4 * total) {
                                          //// (dense: each row marked at its place from the lowest, one walk
                                          ////  gives the union in order and the position of every place)
                                          int* const place_of = places_of_the_rows_of_this_thread(places);
                                          std::fill(place_of, place_of + places, -1);
                                          for (long s = x.first_segment; s >= 0; s = segments[s].next) {
                                                const segment_of_the_rows& g = segments[s];
                                                for (long i = 0; i < g.count; i++) {
                                                      place_of[(g.rows == nullptr ? b + i : g.rows[i]) - lowest] = 0;
                                                }
                                          }
                                          for (long r = 0; r < places; r++) {
                                                if (place_of[r] < 0) continue;
                                                all[u] = lowest + r;
                                                place_of[r] = static_cast<int>(u++);
                                          }
                                          long k = 0;
                                          for (long s = x.first_segment; s >= 0; s = segments[s].next) {
                                                const segment_of_the_rows& g = segments[s];
                                                for (long i = 0; i < g.count; i++) {
                                                      positions_of_all[k++]
                                                          = place_of[(g.rows == nullptr ? b + i : g.rows[i]) - lowest];
                                                }
                                          }
                                    } else {
                                          //// (each row a key: the row above, its place among all the readers' rows
                                          ////  below; sorted once by their rows, then one pass gives the union and the
                                          ////  position of every row in it: no search)
                                          std::uint64_t* const keys = keys_of_the_rows_of_this_thread(total);
                                          long k = 0;
                                          long highest = 0;
                                          for (long s = x.first_segment; s >= 0; s = segments[s].next) {
                                                const segment_of_the_rows& g = segments[s];
                                                for (long i = 0; i < g.count; i++) {
                                                      const long row = g.rows == nullptr ? b + i : g.rows[i];
                                                      highest = std::max(highest, row);
                                                      keys[k] = (static_cast<std::uint64_t>(row) << 32)
                                                          | static_cast<std::uint64_t>(k);
                                                      ++k;
                                                }
                                          }
                                          const std::uint64_t* const sorted = keys_sorted_by_their_rows(keys, total, highest);
                                          u = 0;
                                          long row_before = -1;
                                          for (long q = 0; q < total; q++) {
                                                const long row = static_cast<long>(sorted[q] >> 32);
                                                if (row != row_before) {
                                                      all[u++] = row;
                                                      row_before = row;
                                                }
                                                positions_of_all[sorted[q] & 0xFFFFFFFFUL] = u - 1;
                                          }
                                    }
                                    long k = 0;
                                    for (long s = x.first_segment; s >= 0; s = segments[s].next) {
                                          const segment_of_the_rows& g = segments[s];
                                          g.reader->positions = positions_of_all + k;
                                          k += g.count;
                                          the_vector_of_the_engine_may_grow(state_of_this_thread().given_positions, state_of_this_thread().given_positions.size() + 1, "the given positions of the thread");
                                          state_of_this_thread().given_positions.push_back(g.reader);
                                    }
                                    x.rows = all;
                                    x.requested_rows = u;
                              }
                        }
                        const long count = x.requested_rows;
                        if (count == 0) return;
                        //// (at the most rows a chunk has asked of it: bound at the same place in every chunk; cut EQ1,
                        ////  the remainder at the rows it asks itself, at its own bound, never the high-water mark of
                        ////  the full chunks, so its region is its own size)
                        const long br = requests.chunk_is_the_remainder
                            ? quantized_bound_rows(count, x.R, rows_bound_at(requests.rows_of_the_remainder))
                            : (requests.chunk_bound_rows > 0
                                   ? quantized_bound_rows(most_rows_with(x, count), x.R,
                                                          requests.chunk_bound_rows)
                                   : rows_bound_at(most_rows_with(x, count)));
                        bind_the_connected_workspace(x, br);
                        if (requests.values_only && !upstream_only && asked_rows_are_kept(x, b, count)) {
                              x.reads_its_kept_values = true;
                              return;
                        }
                        if (requests.values_only && !upstream_only
                            && try_partial_kept_narrowing(
                                x, connected_blocks(), b, count,
                                !state_of_this_thread().keepers.empty(),
                                (x.gathers || x.concatenates || x.multi_sources != 0
                                 || !x.forward_only_reads_its_operands) ? 16L : 32L)) {
                              if (x.gathers) x.source_rows_of(x, b, x.requested_rows);
                              requests.give_rows(x, b, x.requested_rows);
                              return;
                        }
                        if (x.gathers) x.source_rows_of(x, b, count);
                        requests.give_rows(x, b, count);

                  };
                  for (std::size_t p = order.size(); p-- > 0;) {
                        operation& x = *order[p];
                        rows_of(x);
                        for (long q = x.last_copy; q >= 0; q = state_of_this_thread().clones[q].copy_before) {
                              rows_of(state_of_this_thread().clones[q]);
                        }
                  }
                  //// (each copy right after the operation it copies)
                  auto& with_the_copies = state_of_this_thread().order_with_the_copies;
                  with_the_copies.clear();
                  for (operation* x : order) {
                        the_vector_of_the_engine_may_grow(with_the_copies, with_the_copies.size() + 1, "the operation order with copies");
                        with_the_copies.push_back(x);
                        for (long q = x->last_copy; q >= 0; q = state_of_this_thread().clones[q].copy_before) {
                              the_vector_of_the_engine_may_grow(with_the_copies, with_the_copies.size() + 1, "the operation order with copies");
                              with_the_copies.push_back(&state_of_this_thread().clones[q]);
                        }
                  }
                  order.swap(with_the_copies);
                  requests.prepared = true;
                  if (requests.plan_holds && state_of_this_thread().given_a_copy.size() == requests.first
                      && state_of_this_thread().clones_taken == requests.first_copy) {
                        requests.plan_made = requests.make_the_plan(closing);
                        requests.plan_is_of_the_remainder = requests.chunk_is_the_remainder;
                        requests.current_after_the_plan = connected_blocks().current;
                        requests.used_after_the_plan = connected_blocks().used;
                        requests.closings_at_the_plan = state_of_this_thread().closings_entered;
                  }

            }

      } requests;
      requests.capacity = rows_of_a_chunk;
      requests.kept = kept;
      requests.signature = kept != nullptr ? signature.value : nullptr;
      requests.values_only = seed == 0.0 && !scans_in_the_closing;
      //// (its plan lends slices for the adjoints only when no other closing runs around it)
      requests.with_adjoints = seed != 0.0 && state_of_this_thread().inside == 1;
      requests.chunk_bound_rows = (!c.one_piece && only_row < 0)
          ? rows_bound_at(rows_of_its_workspaces) : 0L;
      state_of_this_thread().row_requests = &requests;
      state_of_this_thread().prepare_rows = &requests_of_a_chunk::prepare;
      //// (with NICO_AUTO_CHUNKING_REPORT set, at the second gradient: the closing and what it runs, each with its rows
      //// and its operands' kinds)
      if (reports() && state_of_this_thread().evaluations == 2 && seed != 0.0) {
            const char* const record = reinterpret_cast<const char*>(&c);
            std::fprintf(stderr, "RECORD of an operation: %zu bytes; the line of its reverse at %ld, of its rows "
                         "at %ld, its first operand at %ld\n", sizeof(operation),
                         static_cast<long>(reinterpret_cast<const char*>(&c.reverse) - record),
                         static_cast<long>(reinterpret_cast<const char*>(&c.rows) - record),
                         static_cast<long>(reinterpret_cast<const char*>(&c.operands[0]) - record));
      }
      if (reports() && state_of_this_thread().evaluations == 2) {
            std::fprintf(stderr, "CLOSING %s (operation %ld, %ld rows%s%s):\n", name_of_an_operation(c), k, c.R,
                         c.one_piece ? ", one piece" : "", c.folds ? ", folds" : "");
            for (const operation* x : order) {
                  std::fprintf(stderr, "   %s (%ld rows%s%s%s), kinds", name_of_an_operation(*x), x->R,
                               x->scans ? ", scans" : "", x->gathers ? ", gathers" : "",
                               x->rows != nullptr ? ", rows given" : "");
                  for (int i = 0; i < x->n_operands; i++) std::fprintf(stderr, " %d", x->operands[i].kind);
                  std::fprintf(stderr, "\n");
            }
      }
      if (c.connected_closing != nullptr) return c.connected_closing(c, seed);
      const int previous_pass = state_of_this_thread().pass_of_the_scans;
      struct restore_pass {

            int value;
            ~restore_pass() {

                  state_of_this_thread().pass_of_the_scans = value;

            }

      } restore{previous_pass};
      double total = 0.0;
      //// (an operation whose adjoints nothing wrote in this chunk has none to give, a scan none of later chunks)
      const auto reverse_of = [&](operation& x, const long b, const long n) {

            if (x.once) return;
            const long count = rows_in_the_chunk(x, n);
            if (count == 0) return;
            if (x.scans) {
                  const double prefix = x.running;
                  x.running = x.scan_adjoint;
                  if (x.written || x.running != 0.0) x.reverse(x, b, count);
                  x.scan_adjoint = x.running;
                  x.running = prefix;
            } else if (x.written) {
                  x.reverse(x, b, count);
            }
            //// (its mark taken back: a chunk that follows the plan does not take it back before its forward)
            x.written = false;

      };
      ::nicostan::auto_chunking::chunk_workspace_struct& ws = workspace_of_the_chunks();
      if ((!ws.is_allocated || ws.allocated_chunk_size < rows_of_its_workspaces) && rows_of_its_workspaces > 0) {
            //// (the fourth argument is not read by allocate (model_workspace_of_the_chunks.hpp :36-39): the
            ////  operation's own length, never the model's N)
            ws.allocate(static_cast<int>(rows_of_its_workspaces), 128, 64,
                        static_cast<int>(c.R));
      }
      ws.reset_sizes();
      bool straight_slice_closing = (only_row < 0
                                     && c.one_piece == false
                                     && c.gathers == false
                                     && c.concatenates == false
                                     && c.selects_one_row == false
                                     && c.connected_closing == nullptr
                                     && c.multi_sources == 0
                                     && c.rows == nullptr
                                     && c.source_rows_of == nullptr
                                     && c.folds == false);
      if (straight_slice_closing) {
            for (int j = 0; j < c.n_operands; j++) {
                  const operand& oj = c.operands[j];
                  if (oj.positions != nullptr
                      || (oj.kind == cut_numbers_with_adjoints
                          && (oj.rows != c.R || oj.stride != 1 || oj.cols != 1))) {
                        straight_slice_closing = false;
                        break;
                  }
            }
      }
      if (straight_slice_closing) {
            const state_of_the_thread& st_ss = state_of_this_thread();
            for (std::size_t oi = 0; oi < order.size(); oi++) {
                  const operation* const x = order[oi];
                  if (x->gathers || x->concatenates || x->selects_one_row
                      || x->connected_closing != nullptr || x->multi_sources != 0
                      || x->once || x->rows != nullptr || x->R != c.R
                      || x->has_partial_restore || x->original >= 0
                      || x->source_rows_of != nullptr || x->folds
                      || (x->chain != nullptr && (x->chain->gather_table_mask | x->chain->gather_index_mask) != 0)
                      || (x->recurrence >= 0 && st_ss.recurrences[x->recurrence].pattern_of_row != nullptr)) {
                        straight_slice_closing = false;
                        break;
                  }
                  for (int j = 0; j < x->n_operands; j++) {
                        const operand& oj = x->operands[j];
                        if (oj.positions != nullptr
                            || (oj.kind == cut_numbers_with_adjoints
                                && (oj.rows != c.R || oj.stride != 1 || oj.cols != 1))) {
                              straight_slice_closing = false;
                              break;
                        }
                  }
                  if (straight_slice_closing == false) break;
            }
      }
      long clm1_pending_lo = -1;
      long clm1_pending_hi = -1;
      const auto flush_clm1_pending = [&]() {
            if (clm1_pending_hi > clm1_pending_lo && clm1_pending_lo >= 0) {
                  ::nico::auto_chunking::step_the_bound_nuisance_chunk(c.R, clm1_pending_lo, clm1_pending_hi - clm1_pending_lo);
            }
            clm1_pending_lo = -1;
            clm1_pending_hi = -1;
      };
      const auto enqueue_clm1_chunk = [&](const long b, const long n) {
            stan::math::internal::nicostan_nuisance_block_t* const blk = stan::math::internal::nicostan_nuisance_block;
            long pos = 0;
            if (blk != nullptr && blk->pending_count == 1
                && blk->pending_first[0] >= blk->gradient && blk->pending_first[0] < blk->gradient + blk->size) {
                  pos = static_cast<long>(blk->pending_first[0] - blk->gradient);
            }
            if (clm1_pending_lo < 0) {
                  clm1_pending_lo = b;
                  clm1_pending_hi = b + n;
                  return;
            }
            if (b + n == clm1_pending_lo) {
                  clm1_pending_lo = b;
                  const long step_block_lo = (pos + clm1_pending_lo + 63L) & ~63L;
                  const long step_lo = step_block_lo - pos;
                  if (step_lo < clm1_pending_hi && step_lo >= clm1_pending_lo) {
                        ::nico::auto_chunking::step_the_bound_nuisance_chunk(c.R, step_lo, clm1_pending_hi - step_lo);
                        clm1_pending_hi = step_lo;
                  }
                  return;
            }
            if (b == clm1_pending_hi) {
                  clm1_pending_hi = b + n;
                  const long step_block_hi = (pos + clm1_pending_hi) & ~63L;
                  const long step_hi = step_block_hi - pos;
                  if (clm1_pending_lo < step_hi && step_hi <= clm1_pending_hi) {
                        ::nico::auto_chunking::step_the_bound_nuisance_chunk(c.R, clm1_pending_lo, step_hi - clm1_pending_lo);
                        clm1_pending_lo = step_hi;
                  }
                  return;
            }
            flush_clm1_pending();
            clm1_pending_lo = b;
            clm1_pending_hi = b + n;
      };
      bool fast_straight_chunk = false;
      long fast_straight_first_active = -1;
      long fast_straight_end_active = -1;
      const auto chunk = [&](const long b, const long n) {

            if (ws.current_chunk_size != static_cast<int>(n)) {
                  ws.resize_for_chunk(static_cast<int>(n));
            }
            //// (an index read's rows in this chunk, read above it first)
            prepare_the_connected_rows(c, b, n, false);
            if constexpr (true) {
                  if (fast_straight_chunk) {
                        state_of_the_thread& s = state_of_this_thread();
                        if (requests.followed && requests.straight_replay_ready
                            && s.keepers.empty() && s.reports_on == false
                            && c.rows == nullptr && n <= requests.straight_replay_min_bound
                            && s.closings_entered == requests.closings_at_the_plan
                            && requests.chunks_in_full_at_the_walk == requests.chunks_in_full
                            && s.reverse_ran == requests.dead_fwd_rev_ran
                            && requests.first_active == fast_straight_first_active
                            && requests.end_active == fast_straight_end_active) {
                              const operation_with_rows* const listed = s.active.data();
                              for (long a = requests.end_active; a-- > requests.first_active;) {
                                    operation& x = *listed[a].x;
                                    x.forward(x, b, n);
                              }
                              c.first_row_of_the_chunk = b;
                              c.check_ordinal_of_the_chunk = 0;
                              double value_of_the_chunk = 0.0;
                              const bool the_chunk_passed_its_checks = forward_of_the_closing_in_stocks_order(c, b, n, value_of_the_chunk);
                              total += value_of_the_chunk;
                              ::nico::auto_chunking::zero_the_bound_reads_of_a_chunk_slice(c.R, b, n, true);
                              if (the_chunk_passed_its_checks) {
                                    c.reverse_of_the_closing(c, b, n, seed);
                              }
                              for (long a = requests.first_active; a < requests.end_active; a++) {
                                    operation& x = *listed[a].x;
                                    if (x.scans) {
                                          const double prefix = x.running;
                                          x.running = x.scan_adjoint;
                                          if (x.written || x.running != 0.0) x.reverse(x, b, n);
                                          x.scan_adjoint = x.running;
                                          x.running = prefix;
                                          x.written = false;
                                    } else if (x.written) {
                                          x.reverse(x, b, n);
                                          x.written = false;
                                    }
                              }
                              if (the_chunk_passed_its_checks && s.inside == 1
                                  && off_tls_aux().clm1_allow_piece03_step) {
                                    enqueue_clm1_chunk(b, n);
                              }
                              return;
                        }
                        fast_straight_chunk = false;
                  }
            }
            if (requests.followed) {
                  //// (a chunk that follows the plan: only the operations with rows in it, the operands of each before
                  ////  it; read from the thread's own, refreshed only after an inner closing)
                  state_of_the_thread& s = state_of_this_thread();
                  const bool keeping = !s.keepers.empty();
                  const long closings_here = s.closings_entered;
                  const auto rev_mask_of = [closings_here](operation& x) -> std::uint16_t {
                        if (x.rev_mask_closing == closings_here) return x.rev_op_mask;
                        std::uint16_t m = 0;
                        const std::uint16_t skip_chain = x.chain != nullptr
                            ? static_cast<std::uint16_t>(
                                  x.chain->gather_index_mask | x.chain->gather_table_mask)
                            : 0u;
                        for (int j = 0; j < x.n_operands; j++) {
                              const operand& oj = x.operands[j];
                              if (is_one(oj)) continue;
                              if (x.chain != nullptr
                                  && (oj.kind == small_vars || oj.kind == small_numbers
                                      || oj.kind == small_integers
                                      || ((skip_chain >> j) & 1u) != 0u)) {
                                    continue;
                              }
                              if (plan_reverse_reads_operand(x, j)) {
                                    m |= static_cast<std::uint16_t>(1u << j);
                              }
                        }
                        x.rev_mask_closing = closings_here;
                        x.rev_op_mask = m;
                        return m;
                  };
                  const operation_with_rows* listed = s.active.data();
                  for (long a = requests.end_active; a-- > requests.first_active;) {
                        const operation_with_rows with_rows = listed[a];
                        operation& x = *with_rows.x;
                        if (a - records_asked_ahead >= requests.first_active) {
                              const operation* const pf_op = listed[a - records_asked_ahead].x;
                              __builtin_prefetch(&pf_op->forward);
                              __builtin_prefetch(&pf_op->reverse);
                              __builtin_prefetch(&pf_op->rows);
                              __builtin_prefetch(listed[a - values_asked_ahead].x->values.data(), 1);
                        }
                        if (x.skips_its_dead_forward) {
                              std::uint16_t m = rev_mask_of(x);
                              while (m != 0) {
                                    const int j = __builtin_ctz(m);
                                    m &= static_cast<std::uint16_t>(m - 1u);
                                    if ((j < operands_in_the_first_lines
                                         && x.columns_in_the_plan[j] != nullptr)
                                        || x.operands[j].column_in_the_plan != nullptr) {
                                          continue;
                                    }
                                    (void)column_of(x, j, with_rows.first, with_rows.count, true);
                              }
                              continue;
                        }
                        if (with_rows.count < 0) {
                              values_from_the_kept(x, with_rows.first, -with_rows.count - 1);
                        } else if (x.forward_reads_its_kept_values) {
                              if (x.forward != &kernel_of_one_operand<values_of_an_index>::forward) {
                                    std::uint16_t m = rev_mask_of(x);
                                    while (m != 0) {
                                          const int j = __builtin_ctz(m);
                                          m &= static_cast<std::uint16_t>(m - 1u);
                                          (void)column_of(x, j, with_rows.first, with_rows.count, true);
                                    }
                              }
                              values_from_the_kept(x, with_rows.first, with_rows.count);
                        } else if (x.has_partial_restore) {
                              run_partial_restore_forward(x, with_rows.first, with_rows.count, keeping);
                        } else {
                              if (x.forward == &rows_of_a_matrix_times_a_vector::forward && x.rows == nullptr
                                  && with_rows.count > 0 && (!keeping || (!x.keeps_its_values && x.original < 0))) {
                                    //// (the batch: the chain's vector of this place, at most 48 places, a multiple
                                    ////  of 4 under chunk_size, made once and the same at every chunk)
                                    static_assert(sizeof(operation*) == sizeof(double), "a pointer fits in one number");
                                    const long most_in_a_batch = std::max(1L, std::min(48L, 4L * ((::nico::auto_chunking::chunk_size_of_the_model() - 1L) / 4L)));
                                    operation** const batch = reinterpret_cast<operation**>(
                                        ::nico::made_once_per_chain::vector_of_the_chain<
                                            double, std::integral_constant<long, 2611240004L>>(most_in_a_batch).data());
                                    batch[0] = &x;
                                    int nb = 1;
                                    while (nb < most_in_a_batch && a - nb >= requests.first_active) {
                                          const operation_with_rows nxt = listed[a - nb];
                                          operation& y = *nxt.x;
                                          if (nxt.first != with_rows.first || nxt.count != with_rows.count
                                              || y.skips_its_dead_forward || y.forward_reads_its_kept_values
                                              || y.has_partial_restore
                                              || (keeping && (y.keeps_its_values || y.original >= 0))
                                              || !rows_of_a_matrix_times_a_vector::same_dense_matrix(x, y)) {
                                                break;
                                          }
                                          batch[nb++] = &y;
                                    }
                                    if (nb >= 2) {
                                          rows_of_a_matrix_times_a_vector::forward_batch(
                                              batch, nb, with_rows.first, with_rows.count);
                                          a -= (nb - 1);
                                          continue;
                                    }
                              }
                              x.forward(x, with_rows.first, with_rows.count);
                              if (x.connected_closing != nullptr) listed = s.active.data();
                              if (keeping && (x.keeps_its_values || x.original >= 0)) {
                                    keep_the_values(x, with_rows.first, with_rows.count);
                              }
                        }
                  }
            } else {
                  forward_of_the_connected_chunk(b, n, false);
            }
            bool report_chunk = false;
            if constexpr (true) {
                  report_chunk = __builtin_expect(state_of_this_thread().reports_on, 0);
            } else {
            report_chunk = __builtin_expect(reports(), 0);
            }
            if (__builtin_expect(report_chunk, 0)) {
                  state_of_the_thread& s = state_of_this_thread();
                  long runs = 0, rows = 0, kept = 0;
                  const auto counted = [&](operation& x) {

                        const long count = rows_in_the_chunk(x, n);
                        if (count == 0 || x.once) return;
                        if (seed == 0.0 && !x.reads_its_kept_values) {
                              operation& of = x.original >= 0 ? s.pool[x.original] : x;
                              if (of.evaluation_of_the_rows_run != s.evaluations) {
                                    of.evaluation_of_the_rows_run = s.evaluations;
                                    of.rows_run_for_values
                                        = bytes_kept_for_a_read<unsigned char>(of.R);
                                    std::memset(of.rows_run_for_values, 0, of.R);
                              }
                              long twice = 0;
                              for (long i = 0; i < count; i++) {
                                    const long row = x.rows == nullptr ? x.first_of_its_rows + i : x.rows[i];
                                    if (row < 0 || row >= of.R) continue;
                                    twice += of.rows_run_for_values[row];
                                    of.rows_run_for_values[row] = 1;
                              }
                              s.reported_rows_run_twice += twice;
                              if (twice > 0) more_reported().rows_run_twice_by_name[x.name] += twice;
                        }
                        if (x.reads_its_kept_values) {
                              ++kept;
                        } else {
                              ++runs;
                              rows += count;
                              if (seed == 0.0 && x.ran_before_this_closing) {
                                    ++s.reported_runs_again;
                                    s.reported_rows_again += count;
                                    rows_run_again& of_the_name = s.reported_rows_again_by_name[x.name];
                                    if (x.rows_kept_before_this_closing > 0) {
                                          of_the_name.kept_in_part += count;
                                    } else if (x.kept_for_later_closings) {
                                          of_the_name.marked_none_kept += count;
                                    } else {
                                          of_the_name.not_marked += count;
                                    }
                              }
                        }

                  };
                  if (requests.followed) {
                        for (long a = requests.first_active; a < requests.end_active; a++) {
                              counted(*s.active[a].x);
                        }
                  } else {
                        for (operation* x : s.order) counted(*x);
                  }
                  if (requests.followed) requests.count_the_slices(b);
                  (seed == 0.0 ? s.reported_runs_of_values : s.reported_runs_with_adjoints) += runs;
                  (seed == 0.0 ? s.reported_rows_of_values : s.reported_rows_with_adjoints) += rows;
                  s.reported_kept_reads += kept;
            }
            //// (cut MF1 (iv): a chunk whose checks failed skips the closing's reverse; nothing reads its value or its
            ////  scratch before the kept failure is thrown after the pass)
            bool the_chunk_passed_its_checks = true;
            if (!closing_skips_value_in_reverse_pass(c, seed != 0.0)) {
                  c.first_row_of_the_chunk = b; c.check_ordinal_of_the_chunk = 0;
                  double value_of_the_chunk = 0.0;
                  the_chunk_passed_its_checks = forward_of_the_closing_in_stocks_order(c, b, n, value_of_the_chunk);
                  total += value_of_the_chunk;
            }
            //// (a value only: nothing to give back)
            if (seed == 0.0) return;
            bool slice_zero_ok = straight_slice_closing && (order.empty() || requests.followed);
            if (slice_zero_ok && requests.followed && requests.straight_replay_ready == false) {
                  const state_of_the_thread& s_z = state_of_this_thread();
                  const operation_with_rows* const listed_z = s_z.active.data();
                  for (long a = requests.first_active; a < requests.end_active; a++) {
                        const operation_with_rows& wr = listed_z[a];
                        if (wr.first != b || wr.count != n || wr.x->rows != nullptr) {
                              slice_zero_ok = false;
                              break;
                        }
                  }
            }
            ::nico::auto_chunking::zero_the_bound_reads_of_a_chunk_slice(c.R, b, n, slice_zero_ok);
            if (the_chunk_passed_its_checks) c.reverse_of_the_closing(c, b, n, seed);
            if (requests.followed) {
                  //// (the operations with rows in this chunk, readers first; one whose adjoints nothing wrote has
                  ////  none to give unless it carries a scan adjoint from later chunks; its mark taken back)
                  state_of_the_thread& s = state_of_this_thread();
                  const operation_with_rows* listed = s.active.data();
                  for (long a = requests.first_active; a < requests.end_active; a++) {
                        const operation_with_rows with_rows = listed[a];
                        operation& x = *with_rows.x;
                        if (a + records_asked_ahead < requests.end_active) {
                              const operation* const on = listed[a + records_asked_ahead].x;
                              __builtin_prefetch(&on->reverse);
                              __builtin_prefetch(&on->forward);
                              __builtin_prefetch(&on->rows);
                              __builtin_prefetch(listed[a + values_asked_ahead].x->values.data());
                        }
                        if (x.scans) {
                              const double prefix = x.running;
                              x.running = x.scan_adjoint;
                              if (x.written || x.running != 0.0) x.reverse(x, with_rows.first, with_rows.count);
                              if (x.connected_closing != nullptr) listed = s.active.data();
                              x.scan_adjoint = x.running;
                              x.running = prefix;
                              x.written = false;
                              continue;
                        }
                        if (!x.written) continue;
                        if (x.reverse == &rows_of_a_matrix_times_a_vector::reverse && x.rows == nullptr
                            && with_rows.count > 0) {
                              //// (the batch: the chain's vector of this place, at most 48 places, a multiple of 4
                              ////  under chunk_size, made once and the same at every chunk)
                              static_assert(sizeof(operation*) == sizeof(double), "a pointer fits in one number");
                              const long most_in_a_batch = std::max(1L, std::min(48L, 4L * ((::nico::auto_chunking::chunk_size_of_the_model() - 1L) / 4L)));
                              operation** const batch = reinterpret_cast<operation**>(
                                  ::nico::made_once_per_chain::vector_of_the_chain<
                                      double, std::integral_constant<long, 2611240005L>>(most_in_a_batch).data());
                              batch[0] = &x;
                              int nb = 1;
                              while (nb < most_in_a_batch && a + nb < requests.end_active) {
                                    const operation_with_rows nxt = listed[a + nb];
                                    operation& y = *nxt.x;
                                    if (!y.written || y.scans
                                        || nxt.first != with_rows.first || nxt.count != with_rows.count
                                        || y.reverse != &rows_of_a_matrix_times_a_vector::reverse
                                        || !rows_of_a_matrix_times_a_vector::same_dense_matrix(x, y)) {
                                          break;
                                    }
                                    batch[nb++] = &y;
                              }
                              if (nb >= 2) {
                                    rows_of_a_matrix_times_a_vector::reverse_batch(
                                        batch, nb, with_rows.first, with_rows.count);
                                    for (int t = 0; t < nb; t++) batch[t]->written = false;
                                    a += (nb - 1);
                                    continue;
                              }
                        }
                        x.reverse(x, with_rows.first, with_rows.count);
                        if (x.connected_closing != nullptr) listed = s.active.data();
                        x.written = false;
                  }
            } else {
                  for (std::size_t p = order.size(); p-- > 0;) reverse_of(*order[p], b, n);
            }
            if (the_chunk_passed_its_checks && slice_zero_ok && c.multiplies_chunks == false
                && state_of_this_thread().inside == 1 && off_tls_aux().clm1_allow_piece03_step) {
                  if constexpr (true) {
                        enqueue_clm1_chunk(b, n);
                  } else {
                        ::nico::auto_chunking::step_the_bound_nuisance_chunk(c.R, b, n);
                  }
            }
            if constexpr (true) {
                  if (fast_straight_chunk == false && requests.followed && requests.straight_replay_ready
                      && straight_slice_closing && seed != 0.0 && c.multiplies_chunks == false
                      && c.rows == nullptr
                      && closing_skips_value_in_reverse_pass(c, true) == false) {
                        const state_of_the_thread& s_f = state_of_this_thread();
                        if (s_f.keepers.empty() && s_f.reports_on == false
                            && s_f.closings_entered == requests.closings_at_the_plan
                            && requests.chunks_in_full_at_the_walk == requests.chunks_in_full
                            && s_f.reverse_ran == requests.dead_fwd_rev_ran) {
                              bool ok_fast = true;
                              const operation_with_rows* const listed_f = s_f.active.data();
                              for (long a = requests.first_active; a < requests.end_active; a++) {
                                    const operation_with_rows& wr = listed_f[a];
                                    const operation& x = *wr.x;
                                    if (wr.first != b || wr.count != n || wr.count < 0
                                        || x.rows != nullptr
                                        || x.skips_its_dead_forward
                                        || x.forward_reads_its_kept_values
                                        || x.has_partial_restore
                                        || x.connected_closing != nullptr
                                        || x.forward == &rows_of_a_matrix_times_a_vector::forward
                                        || x.reverse == &rows_of_a_matrix_times_a_vector::reverse) {
                                          ok_fast = false;
                                          break;
                                    }
                              }
                              if (ok_fast) {
                                    fast_straight_first_active = requests.first_active;
                                    fast_straight_end_active = requests.end_active;
                                    fast_straight_chunk = true;
                              }
                        }
                  }
            }

      };
      //// (cut SD1: one seed over every chunk of each pass below, so the closing's one-number operands keep their partials
      ////  seed-free and take the seed once after the last chunk; not a closing that multiplies chunks, whose chunks
      ////  each take their own weight)
      operation* const the_closing_waiting = &c;
      const one_numbers_wait_for_the_seed_in_this_pass one_numbers_of_the_closing(&the_closing_waiting,
                                                                                  seed != 0.0 && !c.multiplies_chunks
                                                                                      ? 1 : 0);
      bool scans = false;
      for (const operation* x : order) scans = scans || x->scans;
      if (!scans) {
            //// (the operations run once: all their rows before the chunks, their adjoints from zero; with a
            ////  read of a few rows of a cut operation among them, in a chunk of their own, the cut operations
            ////  under those reads at the rows read)
            if (reads_of_cut_ones_once) {
                  requests.chunk_of_those_run_once = true;
                  prepare_the_connected_rows(c, 0, 0, false);
                  forward_of_the_connected_chunk(0, 0, false, true);
                  requests.chunk_of_those_run_once = false;
                  for (const long j : connected) {
                        operation& x = pool[j];
                        if (seed != 0.0 && x.once) x.adjoints.col(0).head(x.R).setZero();
                  }
            } else {
                  for (operation* x : order) {
                        if (!x->once) continue;
                        x->rows = nullptr;
                        x->requested_rows = x->R;
                        x->count_of_the_rows = &x->requested_rows;
                        if (x->gathers) x->source_rows_of(*x, 0, x->R);
                        if (!kept_values_read_by_one_run_once(*x)) {
                              x->forward(*x, 0, x->R);
                              if (!state_of_this_thread().keepers.empty()) keep_the_values(*x, 0, x->R);
                        }
                        if (seed != 0.0) x->adjoints.col(0).head(x->R).setZero();
                  }
            }
            //// (a closing of one chunk makes its plan when its set-up is kept, so that its next run takes it)
            requests.plans = kept != nullptr;
            if (c.multiplies_chunks) {
                  const long pieces = (only_row >= 0 || c.one_piece)
                      ? 1L
                      : count_of_the_chunks_of(c.R, rows_cut_by_its_chunks);
                  if (c.small_values.rows() < pieces) size_the_workspace(c, pieces, 0);
                  long p_idx = 0;
                  //// (cut LE2: a closing joined by log_sum_exp keeps its whole column W, R numbers of the evaluation's
                  ////  workspace, filled chunk by chunk in the first pass, so its value is stock's one formula on all of
                  ////  it: prim log_sum_exp's max, then max + log((W - max).exp().sum()))
                  const bool joined_by_log_sum_exp
                      = only_row < 0
                        && (c.forward_of_the_closing == &kernel_of_a_closing<closing_log_sum_exp, 1>::forward
                            || c.forward_of_the_closing == &kernel_of_a_closing<closing_log_mix, 2>::forward);
                  const bool of_log_mix = c.forward_of_the_closing == &kernel_of_a_closing<closing_log_mix, 2>::forward;
                  //// (cut VR1: variance and sd keep W too, their value and diff made on it after the first pass)
                  const bool of_variance_or_sd
                      = only_row < 0
                        && (c.name == static_cast<int>(::nico::chunked_var::call::of_variance)
                            || c.name == static_cast<int>(::nico::chunked_var::call::of_sd));
                  double* const whole_column
                      = (joined_by_log_sum_exp || of_variance_or_sd) ? numbers_of_the_evaluation(std::max(1L, c.R)) : nullptr;
                  const auto prod_fwd_chunk = [&](const long b, const long n) {
                        if (ws.current_chunk_size != static_cast<int>(n)) {
                              ws.resize_for_chunk(static_cast<int>(n));
                        }
                        prepare_the_connected_rows(c, b, n, false);
                        if (requests.followed) {
                              for (long a = requests.end_active; a-- > requests.first_active;) {
                                    const operation_with_rows with_rows = state_of_this_thread().active[a];
                                    operation& x = *with_rows.x;
                                    if (with_rows.count < 0) {
                                          values_from_the_kept(x, with_rows.first, -with_rows.count - 1);
                                    } else {
                                          x.forward(x, with_rows.first, with_rows.count);
                                    }
                              }
                        } else {
                              forward_of_the_connected_chunk(b, n, false);
                        }
                        c.first_row_of_the_chunk = b; c.check_ordinal_of_the_chunk = 0;
                        //// (cut MF1 (iv): a chunk whose checks failed gives 0 here; its slot and its W rows are not
                        ////  read before the kept failure is thrown right after this pass)
                        double value_of_the_chunk = 0.0;
                        (void)forward_of_the_closing_in_stocks_order(c, b, n, value_of_the_chunk);
                        c.small_values.coeffRef(p_idx++) = value_of_the_chunk;
                        if (whole_column != nullptr) {
                              //// (cut LE2: the chunk's closing column into W: log_mix's log(theta) + lambda, kept by its
                              ////  value in the scratch's column 3, or log_sum_exp's own operand)
                              const double* const column_of_the_chunk
                                  = of_log_mix ? c.scratch.col(3).data() : column_of(c, 0, b, n, true);
                              std::copy(column_of_the_chunk, column_of_the_chunk + n, whole_column + b);
                        }
                  };
                  if (only_row >= 0) {
                        prod_fwd_chunk(only_row, 1);
                  } else if (c.one_piece) {
                        prod_fwd_chunk(0, c.R);
                  } else {
                        requests.plans = true;
                        requests.rows_of_its_chunks = rows_cut_by_its_chunks;
                        for_each_chunk_of(c.R, requests.rows_of_its_chunks, prod_fwd_chunk);
                  }
                  //// (cut MF1 (ii): the first pass has run every chunk's checks; the first in stock's order is thrown here)
                  throw_the_kept_failure_of_a_check(c);
                  if (only_row < 0 && c.name == static_cast<int>(::nico::chunked_var::call::of_norm2)) {
                        //// (cut NM1: prim norm2's lpNorm<2>, sqrt of the one sequential sum of squares: the chunks' sums
                        ////  joined in their fixed order, then std::sqrt; every chunk's seed is the seed itself, each row
                        ////  adding seed (v_i / res), closing_norm2's own line)
                        double sum_of_squares = 0.0;
                        for (long p = 0; p < p_idx; p++) sum_of_squares += c.small_values.coeff(p);
                        total = std::sqrt(sum_of_squares);
                        c.whole_value_of_the_closing = total;
                        for (long p = 0; p < p_idx; p++) c.small_adjoints.coeffRef(p) = 1.0;
                  } else if (of_variance_or_sd) {
                        //// (cut VR1: stock's rev variance (calc_variance) and rev sd on the whole column W: size 0 is
                        ////  check_nonzero_size's error; size 1 is the constant 0 with no partial; else mean, diff in
                        ////  place, size_m1, squaredNorm, then variance = squaredNorm / size_m1 or sd = sqrt of it)
                        const bool of_sd = c.name == static_cast<int>(::nico::chunked_var::call::of_sd);
                        if (c.R == 0) {
                              stan::math::invalid_argument(of_sd ? "sd" : "variance", of_sd ? "x" : "m", 0, "has size ",
                                                           ", but must have a non-zero size");
                        }
                        Eigen::Map<Eigen::Matrix<double, -1, 1>> W(whole_column, c.R);
                        const double mean = W.mean();
                        W.array() -= mean;
                        const double size_m1 = static_cast<double>(c.R - 1);
                        const double sum_of_squares = W.squaredNorm();
                        total = c.R == 1 ? 0.0 : (of_sd ? std::sqrt(sum_of_squares / size_m1) : sum_of_squares / size_m1);
                        c.whole_value_of_the_closing = total;
                        c.sum_of_squares_of_the_closing = sum_of_squares;
                        c.whole_column_of_the_closing = whole_column;
                        for (long p = 0; p < p_idx; p++) c.small_adjoints.coeffRef(p) = 1.0;
                  } else if (c.forward_of_the_closing == &kernel_of_a_closing<closing_log_sum_exp, 1>::forward
                      || c.forward_of_the_closing == &kernel_of_a_closing<closing_log_mix, 2>::forward) {
                        if (whole_column != nullptr) {
                              //// (cut LE2: stock's prim log_sum_exp on the whole column: its max, then max if it is not
                              ////  finite, else max + log((W - max).exp().sum()), Eigen's own reduction on a Map; no rows,
                              ////  NEGATIVE_INFTY. Every chunk's seed is the seed itself; each row's adjoint is seed
                              ////  exp(x - the whole value), closing_log_sum_exp's / closing_log_mix's own lines)
                              if (c.R == 0) {
                                    total = stan::math::NEGATIVE_INFTY;
                              } else {
                                    const Eigen::Map<const Eigen::Matrix<double, -1, 1>> W(whole_column, c.R);
                                    const double max = W.maxCoeff();
                                    total = !std::isfinite(max) ? max : max + std::log((W.array() - max).exp().sum());
                              }
                              c.whole_value_of_the_closing = total;
                              for (long p = 0; p < p_idx; p++) c.small_adjoints.coeffRef(p) = 1.0;
                        } else {
                        const Eigen::Map<const Eigen::Matrix<double, -1, 1>> values_of_the_chunks(c.small_values.data(), p_idx);
                        total = stan::math::log_sum_exp(values_of_the_chunks);
                        c.whole_value_of_the_closing = total;
                        for (long p = 0; p < p_idx; p++) {
                              //// (log_mix's adjoints are exp(lambda - the whole value) themselves, so its chunks take the seed as it is;
                              ////  a chunk of theta all 0 has the value -Inf, and its own factor would be 0 times +Inf)
                              c.small_adjoints.coeffRef(p) = c.forward_of_the_closing == &kernel_of_a_closing<closing_log_mix, 2>::forward
                                  ? 1.0
                                  : std::exp(c.small_values.coeff(p) - total);
                        }
                        }
                  } else {
                        double pref = 1.0;
                        for (long p = 0; p < p_idx; p++) {
                              c.small_adjoints.coeffRef(p) = pref;
                              pref *= c.small_values.coeff(p);
                        }
                        total = pref;
                        double suff = 1.0;
                        for (long p = p_idx - 1; p >= 0; p--) {
                              c.small_adjoints.coeffRef(p) *= suff;
                              suff *= c.small_values.coeff(p);
                        }
                  }
                  if (seed != 0.0) {
                        long rp_idx = 0;
                        const auto prod_rev_chunk = [&](const long b, const long n) {
                              const double w = seed * c.small_adjoints.coeff(rp_idx++);
                              //// (cut ZS1: a chunk of weight 0 is no longer skipped; its reverse adds 0 times each
                              ////  partial, as stock's tape does)
                              if (ws.current_chunk_size != static_cast<int>(n)) {
                                    ws.resize_for_chunk(static_cast<int>(n));
                              }
                              prepare_the_connected_rows(c, b, n, false);
                              if (requests.followed) {
                                    for (long a = requests.end_active; a-- > requests.first_active;) {
                                          const operation_with_rows with_rows = state_of_this_thread().active[a];
                                          operation& x = *with_rows.x;
                                          if (with_rows.count < 0) {
                                                values_from_the_kept(x, with_rows.first, -with_rows.count - 1);
                                          } else {
                                                x.forward(x, with_rows.first, with_rows.count);
                                          }
                                    }
                              } else {
                                    forward_of_the_connected_chunk(b, n, false);
                              }
                              c.first_row_of_the_chunk = b; c.check_ordinal_of_the_chunk = 0;
                              (void)c.forward_of_the_closing(c, b, n);
                              ::nico::auto_chunking::zero_the_bound_reads_of_a_chunk(c.R, b, n);
                              c.reverse_of_the_closing(c, b, n, w);
                              if (requests.followed) {
                                    state_of_the_thread& s_th = state_of_this_thread();
                                    const operation_with_rows* listed = s_th.active.data();
                                    for (long a = requests.first_active; a < requests.end_active; a++) {
                                          const operation_with_rows with_rows = listed[a];
                                          operation& x = *with_rows.x;
                                          if (!x.written) continue;
                                          x.reverse(x, with_rows.first, with_rows.count);
                                          if (x.connected_closing != nullptr) listed = s_th.active.data();
                                          x.written = false;
                                    }
                              } else {
                                    for (std::size_t p = order.size(); p-- > 0;) reverse_of(*order[p], b, n);
                              }
                        };
                        if (only_row >= 0) {
                              prod_rev_chunk(only_row, 1);
                        } else if (c.one_piece) {
                              prod_rev_chunk(0, c.R);
                        } else {
                              requests.plans = true;
                              requests.rows_of_its_chunks = rows_cut_by_its_chunks;
                              for_each_chunk_of(c.R, requests.rows_of_its_chunks, prod_rev_chunk);
                        }
                  }
            } else if (only_row >= 0) {
                  chunk(only_row, 1);
            } else if (c.one_piece) {
                  chunk(0, c.R);
            } else {
                  requests.plans = true;
                  //// (its own chunks: more rows than the model's when its operations are few)
                  requests.rows_of_its_chunks = rows_cut_by_its_chunks;
                  for_each_chunk_of(c.R, requests.rows_of_its_chunks, chunk);
            }
            flush_clm1_pending();
            //// (their reverse once, after the chunks, the last first; with a read of a few rows of a cut
            ////  operation among them: their chunk again, the values of the cut operations under those reads at
            ////  the rows read, then the reverse of every operation of it, the adjoints the chunks gave those run
            ////  once going down)
            if (seed != 0.0 && reads_of_cut_ones_once) {
                  requests.forget_the_plan();
                  requests.plans = false;
                  requests.chunk_of_those_run_once = true;
                  prepare_the_connected_rows(c, 0, 0, false);
                  forward_of_the_connected_chunk(0, 0, false, true);
                  requests.chunk_of_those_run_once = false;
                  const std::vector<operation*>& with_the_copies = state_of_this_thread().order;
                  for (std::size_t p = with_the_copies.size(); p-- > 0;) {
                        operation& x = *with_the_copies[p];
                        if (x.once) {
                              x.written = true;
                              x.reverse(x, 0, x.R);
                        } else {
                              reverse_of(x, 0, 0);
                        }
                  }
            } else if (seed != 0.0) {
                  for (std::size_t p = connected.size(); p-- > 0;) {
                        operation& x = pool[connected[p]];
                        if (!x.once) continue;
                        x.rows = nullptr;
                        x.requested_rows = x.R;
                        x.count_of_the_rows = &x.requested_rows;
                        x.written = true;
                        x.reverse(x, 0, x.R);
                  }
            }
            //// (cut ME1: a mean's closing gives its whole sequential sum, divided by R once here, stock's a.mean())
            throw_the_kept_failure_of_a_check(c);
            //// (cut SD1: the seed times each one-number operand's sum, once, after the last chunk)
            give_the_one_numbers_their_seed(c, seed);
            if (c.name == static_cast<int>(::nico::chunked_var::call::of_mean)) total /= static_cast<double>(c.R);
            //// (cut GLM1: stock's terms made once over all N, given the chunks' sum, in stock's order)
            if (c.value_made_once_of_the_closing != nullptr) total = c.value_made_once_of_the_closing(c, total);
            return c.folds ? c.running : total;
      }
      //// (pure small once-before operations run once before the scan pass(es), and reverse once after)
      for (operation* x : order) {
            if (!x->once) continue;
            x->rows = nullptr;
            x->requested_rows = x->R;
            x->count_of_the_rows = &x->requested_rows;
            if (x->gathers) x->source_rows_of(*x, 0, x->R);
            if (!kept_values_read_by_one_run_once(*x)) {
                  x->forward(*x, 0, x->R);
                  if (!state_of_this_thread().keepers.empty()) keep_the_values(*x, 0, x->R);
            }
            if (seed != 0.0) x->adjoints.col(0).head(x->R).setZero();
      }
      const auto reverse_once_after_scans = [&]() {
            if (seed == 0.0) return;
            for (std::size_t p_idx = connected.size(); p_idx-- > 0;) {
                  operation& x = pool[connected[p_idx]];
                  if (!x.once) continue;
                  x.rows = nullptr;
                  x.requested_rows = x.R;
                  x.count_of_the_rows = &x.requested_rows;
                  x.written = true;
                  x.reverse(x, 0, x.R);
            }
      };
      //// (a scan in the computation and a value only, nothing to give back: one pass of the chunks in order, every
      //// operation's forward, each scan carrying its sum on; only as far as the chunk of the one row read, if one is)
      if (seed == 0.0) {
            for (operation* x : order) {
                  if (!x->scans) continue;
                  x->running = 0.0;
                  x->small_values.setZero();
                  x->read_in_the_first_pass = true;
            }
            const auto value_pass = [&](const long b, const long rows_of_the_chunk) {

                  if (only_row >= 0 && b > only_row) return;
                  //// (the chunk of the one row read: its rows up to that row, which the scans need, and none after it)
                  const long n = only_row >= 0 && only_row < b + rows_of_the_chunk ? only_row - b + 1
                                                                                 : rows_of_the_chunk;
                  prepare_the_connected_rows(c, b, n, false);
                  if (requests.followed) {
                        const bool keeping = !state_of_this_thread().keepers.empty();
                        for (long a = requests.end_active; a-- > requests.first_active;) {
                              const operation_with_rows with_rows = state_of_this_thread().active[a];
                              operation& x = *with_rows.x;
                              if (with_rows.count < 0) {
                                    values_from_the_kept(x, with_rows.first, -with_rows.count - 1);
                              } else {
                                    x.forward(x, with_rows.first, with_rows.count);
                                    if (keeping) keep_the_values(x, with_rows.first, with_rows.count);
                              }
                        }
                  } else {
                        forward_of_the_connected_chunk(b, n, false);
                  }
                  c.first_row_of_the_chunk = b; c.check_ordinal_of_the_chunk = 0;
                  //// (cut MF1 (iv): a chunk whose checks failed adds 0; total is not read before the throw at this pass's end)
                  double value_of_the_chunk = 0.0;
                  (void)forward_of_the_closing_in_stocks_order(c, b, n, value_of_the_chunk);
                  total += value_of_the_chunk;

            };
            state_of_this_thread().pass_of_the_scans = 1;
            if (c.one_piece) {
                  value_pass(0, c.R);
            } else {
                  requests.plans = only_row < 0;
                  //// (cut EQ1: the values-only pass names its chunks' rows too, so its remainder is set up at its own
                  ////  rows as the gradient's is; the scan passes below keep the model's chunk, as MW1 keeps it for them)
                  requests.rows_of_its_chunks = rows_cut_by_its_chunks;
                  for_each_chunk_of(c.R, requests.rows_of_its_chunks, value_pass);
            }
            state_of_this_thread().pass_of_the_scans = 0;
            //// (cut ME1: a mean's closing gives its whole sequential sum, divided by R once here, stock's a.mean())
            throw_the_kept_failure_of_a_check(c);
            //// (cut SD1: the seed times each one-number operand's sum, once, after the last chunk)
            give_the_one_numbers_their_seed(c, seed);
            if (c.name == static_cast<int>(::nico::chunked_var::call::of_mean)) total /= static_cast<double>(c.R);
            //// (cut GLM1: stock's terms made once over all N, given the chunks' sum, in stock's order)
            if (c.value_made_once_of_the_closing != nullptr) total = c.value_made_once_of_the_closing(c, total);
            return c.folds ? c.running : total;
      }
      //// (ordered prefix checkpoints at partition depth; replay the right piece before the left for adjoints; the
      //// checkpoint pass gives every operation its rows but runs only the scans and what they read)
      for (operation* x : order) {
            x->upstream = x->scans;
            x->carry_only_in_scan_pass = x->scans;
            x->lse_packet_ready = false;
      }
      for (std::size_t p = order.size(); p-- > 0;) {
            const operation& x = *order[p];
            if (!x.upstream) continue;
            for (int i = 0; i < x.n_operands; i++) {
                  const operand& o = x.operands[i];
                  if ((o.kind == held_operation || o.kind == held_clone) && !held_by(o).once) {
                        held_by(o).upstream = true;
                        held_by(o).carry_only_in_scan_pass = false;
                  }
            }
      }
      for (operation* x : order) {
            if (!x->scans) continue;
            x->running = 0.0;
            x->small_values.setZero();
            x->scan_adjoint = 0.0;
            x->read_in_the_first_pass = true;
      }
      const auto save = [&](const int depth) {

            for (operation* x : order) {
                  if (x->scans) save_the_scan_state(*x, depth);
            }

      };
      const auto load = [&](const int depth) {

            for (operation* x : order) {
                  if (x->scans) restore_the_scan_state(*x, depth);
            }

      };
      const long pieces = c.one_piece ? 1 : count_of_the_chunks_of(c.R, rows_cut_by_its_chunks);
      bool one_column_per_chunk = !c.one_piece && only_row < 0;
      for (const operation* x : order) {
            if (x->scans && x->scan_checkpoints.cols() < pieces) one_column_per_chunk = false;
      }
      struct prepass_scope {
            bool prev;
            prepass_scope() : prev(state_of_this_thread().in_scan_checkpoint_prepass) {
                  state_of_this_thread().in_scan_checkpoint_prepass = true;
            }
            ~prepass_scope() { state_of_this_thread().in_scan_checkpoint_prepass = prev; }
      };
      if (one_column_per_chunk) {
            state_of_this_thread().pass_of_the_scans = 1;
            requests.plans = true;
            long p = 0;
            {
                  prepass_scope guard;
                  const long max_listed = static_cast<long>(order.size());
                  //// (cut PB1: read only in this pass, so it is a number of the evaluation, which a
                  ////  loop chunk's flush gives back with its window (C2a part A), not the engine holder's, which grows
                  ////  with every iteration until the evaluation ends)
                  unsigned char* const run_in_this_pass = max_listed > 0
                      ? reinterpret_cast<unsigned char*>(numbers_of_the_evaluation((max_listed + 7) / 8))
                      : nullptr;
                  //// (cut EQ2: the scan's prepass names its chunks' rows, so its remainder is set up at its own rows as
                  ////  the other passes' are; its checkpoints, one column a chunk in its own storage, are unchanged)
                  requests.rows_of_its_chunks = rows_cut_by_its_chunks;
                  bool can_direct_scan_prepass = false;
                  bool direct_scan_prepass_ready = false;
                  if constexpr (true) {
                        can_direct_scan_prepass = state_of_this_thread().keepers.empty()
                            && c.gathers == false && c.concatenates == false && c.selects_one_row == false
                            && c.connected_closing == nullptr && c.multi_sources == 0;
                        bool any_upstream_scan = false;
                        for (std::size_t oi = 0; oi < order.size() && can_direct_scan_prepass; oi++) {
                              const operation* const x = order[oi];
                              if (x->gathers || x->concatenates || x->selects_one_row
                                  || x->connected_closing != nullptr || x->multi_sources != 0
                                  || x->once || x->original >= 0 || x->R != c.R) {
                                    can_direct_scan_prepass = false;
                                    break;
                              }
                              if (x->upstream) {
                                    if (x->scans == false || x->carry_only_in_scan_pass == false
                                        || x->recurrence < 0 || x->folds || x->has_partial_restore
                                        || x->keeps_its_values) {
                                          can_direct_scan_prepass = false;
                                          break;
                                    }
                                    any_upstream_scan = true;
                                    for (int j = 0; j < x->n_operands; j++) {
                                          const operand& oj = x->operands[j];
                                          if (oj.kind == held_operation || oj.kind == held_clone
                                              || oj.positions != nullptr || oj.column_in_the_plan != nullptr) {
                                                can_direct_scan_prepass = false;
                                                break;
                                          }
                                          if (j < operands_in_the_first_lines && x->columns_in_the_plan[j] != nullptr) {
                                                can_direct_scan_prepass = false;
                                                break;
                                          }
                                    }
                              }
                        }
                        if (any_upstream_scan == false) can_direct_scan_prepass = false;
                  }
                  for_each_chunk_of(c.R, requests.rows_of_its_chunks, [&](const long b, const long n) {

                  save(static_cast<int>(p++));
                  if (p == pieces) return;
                  if (ws.current_chunk_size != static_cast<int>(n)) {
                        ws.resize_for_chunk(static_cast<int>(n));
                  }
                  if constexpr (true) {
                        if (direct_scan_prepass_ready) {
                              for (std::size_t oi = 0; oi < order.size(); oi++) {
                                    operation* const x = order[oi];
                                    if (x->upstream == false) continue;
                                    x->rows = nullptr;
                                    x->first_of_its_rows = b;
                                    x->requested_rows = n;
                                    x->forward(*x, b, n);
                              }
                              return;
                        }
                  }
                  prepare_the_connected_rows(c, b, n, false);
                  if constexpr (true) {
                        if (can_direct_scan_prepass && direct_scan_prepass_ready == false && requests.followed) {
                              const long prepared_now = state_of_this_thread().chunks_prepared;
                              bool verified_direct = true;
                              for (std::size_t oi = 0; oi < order.size() && verified_direct; oi++) {
                                    const operation* const x = order[oi];
                                    if (x->upstream == false) continue;
                                    if (x->chunk_of_its_rows != prepared_now || x->rows != nullptr
                                        || x->first_of_its_rows != b || x->requested_rows != n
                                        || x->reads_its_kept_values || x->forward_reads_its_kept_values
                                        || x->has_partial_restore) {
                                          verified_direct = false;
                                          break;
                                    }
                                    for (int j = 0; j < x->n_operands; j++) {
                                          const operand& oj = x->operands[j];
                                          if (oj.positions != nullptr || oj.column_in_the_plan != nullptr) {
                                                verified_direct = false;
                                                break;
                                          }
                                          if (j < operands_in_the_first_lines && x->columns_in_the_plan[j] != nullptr) {
                                                verified_direct = false;
                                                break;
                                          }
                                    }
                              }
                              if (verified_direct) direct_scan_prepass_ready = true;
                        }
                  }
                  if (requests.followed) {
                        //// (this pass gives nothing back: an operation the scans read whose asked rows are all
                        ////  kept in this evaluation reads them, and one that no operation run in this pass reads
                        ////  is not run; readers come before their operands in the list, else, or with an
                        ////  operation listed twice, every one runs as before. 1 run, 2 read its kept values, 0 not run)
                        state_of_the_thread& st = state_of_this_thread();
                        const long first_listed = requests.first_active;
                        const long listed_now = requests.end_active - first_listed;
                        bool by_what_is_read = listed_now > 0 && listed_now <= max_listed;
                        if (by_what_is_read) {
                              for (long i = 0; i < listed_now; i++) {
                                    operation* const y = st.active[first_listed + i].x;
                                    const long was = y->step_of_the_plan;
                                    if (was >= 0 && was < i && st.active[first_listed + was].x == y) {
                                          by_what_is_read = false;
                                    }
                                    y->step_of_the_plan = i;
                                    run_in_this_pass[i] = 0;
                              }
                              for (long i = 0; i < listed_now && by_what_is_read; i++) {
                                    const operation_with_rows& w = st.active[first_listed + i];
                                    operation& y = *w.x;
                                    if (!y.upstream) continue;
                                    const bool always = y.scans || y.folds || y.selects_one_row || y.recurrence >= 0
                                        || y.connected_closing != nullptr || y.has_partial_restore;
                                    if (always) run_in_this_pass[i] = 1;
                                    if (run_in_this_pass[i] == 0) continue;
                                    if (!always && w.count >= 0 && !y.forward_reads_its_kept_values
                                        && asked_rows_are_kept(y, w.first, w.count)) {
                                          run_in_this_pass[i] = 2;
                                          continue;
                                    }
                                    if (!always && (w.count < 0 || y.forward_reads_its_kept_values)) continue;
                                    for (int j = 0; j < y.n_operands; j++) {
                                          const operand& o = y.operands[j];
                                          if ((o.kind != held_operation && o.kind != held_clone) || o.operation < 0) {
                                                continue;
                                          }
                                          const operation& h = held_by(o);
                                          const long at = h.step_of_the_plan;
                                          if (at < 0 || at >= listed_now || st.active[first_listed + at].x != &h) continue;
                                          if (at <= i) {
                                                by_what_is_read = false;
                                                break;
                                          }
                                          run_in_this_pass[at] = 1;
                                    }
                              }
                              for (long i = 0; i < listed_now; i++) st.active[first_listed + i].x->step_of_the_plan = -1;
                        }
                        for (long a = requests.end_active; a-- > requests.first_active;) {
                              const operation_with_rows with_rows = state_of_this_thread().active[a];
                              operation& x = *with_rows.x;
                              if (!x.upstream) continue;
                              if (by_what_is_read && run_in_this_pass[a - first_listed] == 0) continue;
                              if (by_what_is_read && run_in_this_pass[a - first_listed] == 2) {
                                    values_from_the_kept(x, with_rows.first, with_rows.count);
                                    continue;
                              }
                              if (with_rows.count < 0) {
                                    values_from_the_kept(x, with_rows.first, -with_rows.count - 1);
                              } else if (x.forward_reads_its_kept_values) {
                                    //// (this pass reads values only: those kept in the evaluation copied;
                                    ////  the chunk's reverse from the last reads them again)
                                    values_from_the_kept(x, with_rows.first, with_rows.count);
                              } else {
                                    x.forward(x, with_rows.first, with_rows.count);
                                    //// (a function of each row, exp or log say, alone or at the end of a chain of
                                    ////  arithmetic, of none of the kinds that run in every pass, run here from its
                                    ////  operands at the chunk's own rows: its values kept for this evaluation,
                                    ////  chunk after chunk, so that the pass from the last reads them and does not
                                    ////  work out the function again)
                                    if (by_what_is_read && run_in_this_pass[a - first_listed] == 1
                                        && (x.forward_is_pointwise_of_one
                                            || (x.chain != nullptr && x.chain->values_of_the_function != nullptr))
                                        && x.original < 0 && x.rows == nullptr && with_rows.first == b
                                        && with_rows.count > 0 && !x.scans && !x.folds && !x.selects_one_row
                                        && x.recurrence < 0 && x.connected_closing == nullptr
                                        && !x.has_partial_restore && !x.gathers && !x.concatenates
                                        && x.multi_sources == 0 && !x.keeps_every_row && !x.once
                                        && !is_open_recurrence(x)) {
                                          const long evaluation_now = st.evaluations;
                                          if (x.evaluation_of_the_kept_rows != evaluation_now && b == 0) {
                                                long number = -1;
                                                for (const long j : connected) {
                                                      if (&pool[j] == &x) {
                                                            number = j;
                                                            break;
                                                      }
                                                }
                                                if (number >= 0) {
                                                      x.evaluation_of_the_kept_rows = evaluation_now;
                                                      x.rows_kept = 0;
                                                      x.kept_values = numbers_kept_for_values(x.R);
                                                      forget_the_kept_steps_at(x.kept_values);
                                                      x.row_is_kept = nullptr;
                                                      the_vector_of_the_engine_may_grow(st.shared_temps->kept_op_ids, st.shared_temps->kept_op_ids.size() + 1, "the kept operation ids of the thread");
                                                      st.shared_temps->kept_op_ids.push_back(number);
                                                }
                                          }
                                          if (x.evaluation_of_the_kept_rows == evaluation_now
                                              && x.row_is_kept == nullptr && x.kept_values != nullptr
                                              && x.rows_kept == b && b + with_rows.count <= x.R) {
                                                std::memcpy(x.kept_values + b, x.values.data(),
                                                            with_rows.count * sizeof(double));
                                                x.rows_kept = b + with_rows.count;
                                          }
                                    }
                              }
                        }
                  } else {
                        forward_of_the_connected_chunk(b, n, true);
                  }

                  });
            }
            state_of_this_thread().pass_of_the_scans = 2;
            //// (cut EQ2: the same pieces as the prepass, from the last, the remainder first, at its own rows)
            requests.rows_of_its_chunks = rows_cut_by_its_chunks;
            for_each_chunk_from_the_last_of(c.R, requests.rows_of_its_chunks, [&](const long b, const long n) {

                  load(static_cast<int>(--p));
                  chunk(b, n);

            });
            flush_clm1_pending();
            reverse_once_after_scans();
            //// (cut ME1: a mean's closing gives its whole sequential sum, divided by R once here, stock's a.mean())
            throw_the_kept_failure_of_a_check(c);
            //// (cut SD1: the seed times each one-number operand's sum, once, after the last chunk)
            give_the_one_numbers_their_seed(c, seed);
            if (c.name == static_cast<int>(::nico::chunked_var::call::of_mean)) total /= static_cast<double>(c.R);
            //// (cut GLM1: stock's terms made once over all N, given the chunks' sum, in stock's order)
            if (c.value_made_once_of_the_closing != nullptr) total = c.value_made_once_of_the_closing(c, total);
            return c.folds ? c.running : total;
      }
      const long limit = c.one_piece ? c.R : rows_cut_by_its_chunks;
      const auto advance = [&](const auto& self, const long b, const long e) -> void {

            if (only_row >= 0 && b > only_row) return;
            if (e - b <= limit) {
                  prepare_the_connected_rows(c, b, e - b, false);
                  forward_of_the_connected_chunk(b, e - b, true);
                  return;
            }
            //// (this route's own split, the half taken down to a multiple of 4 when it is 4 or more: its checkpoints
            ////  are one a depth, so it cuts by halves. Cut EQ1 left it so, named: the walkers of piece_00 cut equal
            ////  pieces and one remainder, and this route, taken only when a scan has fewer checkpoint columns than
            ////  pieces or one row is asked, cuts its own halves, the same in advance and in replay)
            const long half = (e - b) / 2;
            const long middle = b + (half >= 4 ? half - half % 4 : half);
            self(self, b, middle);
            self(self, middle, e);

      };
      state_of_this_thread().pass_of_the_scans = 1;
      save(0);
      const auto replay = [&](const auto& self, const long b, const long e, const int depth) -> void {

            if (only_row >= 0 && b > only_row) return;
            load(depth);
            if (e - b <= limit) {
                  chunk(b, e - b);
                  return;
            }
            //// (the same split as advance above, this route's own halves)
            const long half = (e - b) / 2;
            const long middle = b + (half >= 4 ? half - half % 4 : half);
            {
                  prepass_scope guard;
                  advance(advance, b, middle);
            }
            save(depth + 1);
            self(self, middle, e, depth + 1);
            load(depth);
            save(depth + 1);
            self(self, b, middle, depth + 1);

      };
      replay(replay, 0, c.R, 0);
      flush_clm1_pending();
      reverse_once_after_scans();
      throw_the_kept_failure_of_a_check(c);
      //// (cut SD1: the seed times each one-number operand's sum, once, after the last chunk)
      give_the_one_numbers_their_seed(c, seed);
      //// (cut GLM1: stock's terms made once over all N, given the chunks' sum, in stock's order)
      if (c.value_made_once_of_the_closing != nullptr) total = c.value_made_once_of_the_closing(c, total);
      return c.folds ? c.running : total;

}

//// (the first reverse pass of the first evaluation: room for a quarter more operations, copies and recurrences
////  than it took and for twice the lists of its closings, so a later evaluation at a point where the model's own
////  loops take more makes none; the small heap blocks given spares)
inline void room_after_the_first_evaluation() {

      state_of_the_thread& s = state_of_this_thread();
      const auto more = [](const std::size_t n) {

            return std::max<std::size_t>(
                32,
                ((n + n / 2 + 8 + 31) / 32) * 32);

      };
      const std::size_t operations = more(static_cast<std::size_t>(s.taken));
      the_vector_of_the_engine_may_grow(s.pool, operations, "the pool of operations");
      the_vector_of_the_engine_may_grow(s.marked, 2 * operations, "the marks of the operations");
      the_vector_of_the_engine_may_grow(s.connected, 2 * operations, "the connected operations");
      the_vector_of_the_engine_may_grow(off_tls_aux().reclaim_live, 2 * operations, "the live-reclaim marks of the thread");
      the_vector_of_the_engine_may_grow(off_tls_aux().reclaim_work, 2 * operations, "the live-reclaim work queue of the thread");
      s.pool.resize(operations);
      if (s.marked.size() < 2 * operations) s.marked.resize(2 * operations, 0);
      s.connected.reserve(2 * operations);
      off_tls_aux().reclaim_live.reserve(2 * operations);
      off_tls_aux().reclaim_work.reserve(2 * operations);
      if (marks_of_this_thread != nullptr) {
            the_vector_of_the_engine_may_grow(marks_of_this_thread->before, operations, "the previous evaluation operations");
            the_vector_of_the_engine_may_grow(marks_of_this_thread->now, operations, "the placed operations of the evaluation");
            the_vector_of_the_engine_may_grow(marks_of_this_thread->marked, operations, "the marked operations of the thread");
            the_vector_of_the_engine_may_grow(marks_of_this_thread->skipped, operations, "the skipped operations of the thread");
            marks_of_this_thread->before.reserve(operations);
            marks_of_this_thread->now.reserve(operations);
            marks_of_this_thread->marked.reserve(operations);
            marks_of_this_thread->skipped.reserve(operations);
      }
      if (s.shared_temps != nullptr) {
            const std::size_t cap = std::max<std::size_t>(
                128,
                operations);
            the_vector_of_the_engine_may_grow(s.shared_temps->kept_op_ids, cap, "the kept operation ids of the thread");
            the_vector_of_the_engine_may_grow(s.shared_temps->compact_patches, cap, "the compaction patches of the thread");
            s.shared_temps->kept_op_ids.reserve(cap);
            s.shared_temps->compact_patches.reserve(cap);
      }
      if (static_cast<std::size_t>(s.clones_taken) * 4 > s.clones.size() * 3) {
            the_vector_of_the_engine_may_grow(s.clones, more(s.clones.size()), "the operation clones of the thread");
            s.clones.resize(more(s.clones.size()));
      }
      if (static_cast<std::size_t>(s.recurrences_taken) * 4 > s.recurrences.size() * 3) {
            the_vector_of_the_engine_may_grow(s.recurrences, more(s.recurrences.size()), "the recurrences of the thread");
            s.recurrences.resize(more(s.recurrences.size()));
      }
      if (kept_heap_blocks() != nullptr) kept_heap_blocks()->give_spares_to_the_small_classes();

}
//// (untouched headroom blocks for a blocks_of_the_thread pool from grad 1's own peak use)
inline void give_blocks_headroom(
    blocks_of_the_thread& b,
    const long cap_doubles,
    const long min_free_blocks) {

      if (b.n <= 0) {
            return;
      }
      const int kc = std::max(
          b.current,
          b.peak_current);
      const long ku = b.peak_current > b.current
                      ? b.peak_used
                      : (b.peak_current == b.current
                             ? std::max(
                                   b.used,
                                   b.peak_used)
                             : b.used);
      long total_peak = 0;
      for (int i = 0; i < kc && i < b.n; i++) {
            total_peak += b.capacity[i];
      }
      total_peak += ku;
      if (total_peak <= 0L || total_peak * 2L <= b.reserved) {
            return;
      }
      const long want_free = min_free_blocks * b.block_doubles;
      while (b.reserved - total_peak < want_free
             && b.n < max_blocks
             && (cap_doubles <= 0L || b.reserved + b.block_doubles <= cap_doubles)) {
            add_a_block(
                b,
                b.block_doubles);
      }

}
inline void reserve_workspace_headroom(
    state_of_the_thread& s,
    shared_closing_temps_of_the_thread& ws,
    const bool with_param_copies) {

      reserve_the_workspaces_again();
      if (connected_blocks_of_the_thread != nullptr) {
            give_blocks_headroom(
                *connected_blocks_of_the_thread,
                0L,
                1L);
      }
      {
            const std::size_t rcap = std::max<std::size_t>(
                128,
                2 * static_cast<std::size_t>(s.taken));
            the_vector_of_the_engine_may_grow(off_tls_aux().reclaim_live, rcap, "the live-reclaim marks of the thread");
            the_vector_of_the_engine_may_grow(off_tls_aux().reclaim_work, rcap, "the live-reclaim work queue of the thread");
            off_tls_aux().reclaim_live.reserve(rcap);
            off_tls_aux().reclaim_work.reserve(rcap);
      }
      if (ws.kept_value_arena != nullptr) {
            give_blocks_headroom(
                *static_cast<blocks_of_the_thread*>(ws.kept_value_arena),
                0L,
                1L);
      }
      if (kept_set_up_blocks_of_the_thread != nullptr) {
            give_blocks_headroom(
                *kept_set_up_blocks_of_the_thread,
                512L << 10,
                1L);
      }
      if (blocks_of_the_numbers_of_the_evaluation != nullptr) {
            add_as_many_blocks_again(*blocks_of_the_numbers_of_the_evaluation);
      }
      //// (cut C2a part B: the engine storages' own blocks the same, as they were part of those before C2a)
      if (off_tls_aux().blocks_engine_num != nullptr) {
            add_as_many_blocks_again(*off_tls_aux().blocks_engine_num);
      }
      if (kept_blocks_of_the_thread != nullptr) {
            blocks_of_the_thread& kb = *kept_blocks_of_the_thread;
            const int kc = std::max(kb.current, kb.peak_current);
            const long ku = kb.peak_current > kb.current ? kb.peak_used
                : (kb.peak_current == kb.current ? std::max(kb.used, kb.peak_used) : kb.used);
            if (kb.n > 0 && kb.n < max_blocks && kc == kb.n - 1
                && ku * 4L > kb.capacity[kb.n - 1]) {
                  add_a_block(kb, kb.block_doubles);
            }
      }
      if (with_param_copies
          && parameters_of_this_thread != nullptr
          && parameters_of_this_thread->materialized
          && blocks().n < max_blocks) {
            const block_of_the_parameters& kp = *parameters_of_this_thread;
            const long need_next = kp.size + kp.numbers_wanted;
            if (kp.size > 0 && need_next > kp.capacity) {
                  const long slack = std::max(
                      1024L,
                      std::min(
                          need_next / 8L,
                          32768L));
                  const long w = (need_next + slack + 7L) / 8L * 8L;
                  blocks_of_the_thread& bs = blocks();
                  int cur = bs.current;
                  long free_in_cur = cur < bs.n ? bs.capacity[cur] - bs.used : 0L;
                  for (int copy = 0; copy < 3 && bs.n < max_blocks; copy++) {
                        while (cur < bs.n && free_in_cur < w) {
                              cur++;
                              free_in_cur = cur < bs.n ? bs.capacity[cur] : 0L;
                        }
                        if (cur >= bs.n) {
                              add_a_block(
                                  bs,
                                  std::max(
                                      bs.block_doubles,
                                      w));
                              cur = bs.n - 1;
                              free_in_cur = bs.capacity[cur];
                        }
                        free_in_cur -= w;
                  }
            }
      }
      //// (cut WB1: the one figure, with the holders of the numbers of the evaluation and their big stores)
      s.workspace_bytes = bytes_of_the_workspace_made_once();

}
//// (the first node reversed in the first evaluation that runs a reverse)
inline void before_the_first_reverse() {

      fast_kept_reads_of_this_chain() = nullptr;
      state_of_the_thread& s = state_of_this_thread();
      if (s.reverse_ran) return;
      shared_closing_temps_of_the_thread& ws = shared_closing_temps();
      const std::uint64_t ep = glm_model_instance_epoch().load(std::memory_order_acquire);
      bool do_reserve = false;
      if (ws.ws_reserved_epoch != ep || ws.ws_reserved_bytes != chunks.bytes_of_one_chunk
          || ws.ws_reserved_N_chunks != count_and_list_of_the_chunks()) {
            ws.ws_reserved_epoch = ep;
            ws.ws_reserved_bytes = chunks.bytes_of_one_chunk;
            ws.ws_reserved_N_chunks = count_and_list_of_the_chunks();
            do_reserve = true;
            reserve_workspace_headroom(s, ws, true);
      }
      if (do_reserve && static_cast<std::size_t>(s.taken) > s.pool.size() * 3 / 4) {
            room_after_the_first_evaluation();
      }

}
//// (end of grad 1's reverse pass: re-size pools after adj closings and reverse plans ran)
class after_first_reverse_node final : public stan::math::vari {
      const std::size_t depth_;
      const long evaluation_;
 public:
      explicit after_first_reverse_node(const std::size_t depth)
          : stan::math::vari(0.0),
            depth_(depth),
            evaluation_(state_of_this_thread().evaluations) {}
      void chain() final {
            if (stan::math::ChainableStack::instance_ == nullptr) {
                  return;
            }
            if (stan::math::ChainableStack::instance_->nested_var_stack_sizes_.size() != depth_) {
                  return;
            }
            state_of_the_thread& s = state_of_this_thread();
            if (evaluation_ != s.evaluations || !s.reverse_ran || !chunking_is_on()) {
                  return;
            }
            shared_closing_temps_of_the_thread& ws = shared_closing_temps();
            const std::uint64_t ep = glm_model_instance_epoch().load(std::memory_order_acquire);
            if (ws.ws_after_epoch == ep && ws.ws_after_bytes == chunks.bytes_of_one_chunk
                && ws.ws_after_N_chunks == count_and_list_of_the_chunks()) {
                  return;
            }
            ws.ws_after_epoch = ep;
            ws.ws_after_bytes = chunks.bytes_of_one_chunk;
            ws.ws_after_N_chunks = count_and_list_of_the_chunks();
            reserve_workspace_headroom(s, ws, false);
            if (static_cast<std::size_t>(s.taken) > s.pool.size() * 3 / 4) {
                  room_after_the_first_evaluation();
            }
      }
};
inline void maybe_push_after_first_reverse_node(const std::size_t depth) {

      shared_closing_temps_of_the_thread& ws = shared_closing_temps();
      const std::uint64_t ep = glm_model_instance_epoch().load(std::memory_order_acquire);
      if (ws.ws_after_epoch == ep && ws.ws_after_bytes == chunks.bytes_of_one_chunk
          && ws.ws_after_N_chunks == count_and_list_of_the_chunks()) {
            return;
      }
      (void)new after_first_reverse_node(depth);

}
//// (the seed a closing starts from at the forward: the adjoint the same closing had at the last gradient,
////  when its place of the pool held it then; else 1)
inline double seed_of_the_last_gradient(const operation& op) {

      //// (cut ZS2: a kept seed of 0 gives the default 1, so a gradient's forward seed is never 0 and seed 0 means only
      ////  the engine's own values-only runs; a true adjoint of 0 then goes in as 1 x p and -1 x p by the closing node's
      ////  rest, 0 for a finite p and NaN for an Inf or NaN one, as stock's 0 x p)
      return op.name_of_the_seed == op.name && op.rows_of_the_seed == op.R && op.seed_of_the_closing != 0.0
          ? op.seed_of_the_closing : 1.0;

}
//// (its adjoint is the closing's seed: the seed already added into the operands at the forward, the adjoint of the
//// last gradient; any other, the rest; this adjoint the seed of the next gradient)

