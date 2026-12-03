#pragma once
//// ---- The rows of a matrix of numbers at an index times a small vector: one operation ----------------------------
//// (Stan's own: each row the dot product of the matrix's row at the index and the vector)
inline const stan::math::var* replay_of_rows_at_an_index_times_a_vector_at_rows(operation& op,
                                                                               const long* rows,
                                                                               const long n) {

      inside_the_engine inside;
      const operand& m = op.operands[0];
      const operand& v = op.operands[1];
      if (v.kind != small_vars && v.kind != cut_vars && v.kind != small_numbers && v.kind != cut_numbers) {
            return nullptr;
      }
      const int* index = op.operands[2].integers;
      const int* columns = op.operands[3].integers;
      const long K = v.rows;
      stan::math::var* out = vars_kept_for_a_read(n);
      double* row = numbers_kept_for_a_read(K);
      for (long p = 0; p < n; p++) {
            const long i = rows == nullptr ? p : rows[p];
            const long r = index[i] - 1;
            for (long k = 0; k < K; k++) row[k] = m.numbers[r + static_cast<long>(columns[k]) * m.leading];
            if (v.kind == small_vars || v.kind == cut_vars) {
                  //// (Stan's dot_product of the row and the vector: on pieces of a fixed 48 when a chunk holds more
                  ////  than 48, each piece's arena copy of that fixed size, and Stan's product of each element left over,
                  ////  one at a go, the parts added; no map of the dynamic size K)
                  stan::math::var dot_of_the_row = 0.0;
                  long k = 0;
                  if (chunk_size_of_the_model() - 1 >= 48) {
                        for (; k + 48 <= K; k += 48) {
                              dot_of_the_row += stan::math::dot_product(Eigen::Map<const Eigen::Matrix<double, 48, 1>>(row + k),
                                                                        Eigen::Map<const Eigen::Matrix<stan::math::var, 48, 1>>(v.vars + k));
                        }
                  }
                  for (; k < K; k++) dot_of_the_row += row[k] * v.vars[k];
                  out[p] = dot_of_the_row;
            } else {
                  double sum = 0.0;
                  for (long k = 0; k < K; k++) sum += row[k] * v.numbers[k];
                  out[p] = stan::math::var(sum);
            }
      }
      return out;

}
inline const stan::math::var* replay_of_rows_at_an_index_times_a_vector(operation& op) {

      return replay_of_rows_at_an_index_times_a_vector_at_rows(op, nullptr, op.R);

}
inline long connect_rows_at_an_index_times_a_vector(const operand& matrix,
                                                    const operand& vector,
                                                    const operand& index,
                                                    const operand& columns,
                                                    const long rows,
                                                    const ::nico::chunked_var::call op_name = ::nico::chunked_var::call::of_multiply) {

      const long k = next_operation();
      operation& op = state_of_this_thread().pool[k];
      op.name = static_cast<int>(op_name);
      op.propto = false;
      op.reads_the_nuisance_block = false;
      op.gathers = true;
      op.source = 0;
      op.source_rows_of = &rows_at_an_index_of_a_matrix_times_a_vector::source_rows;
      op.folds = false;
      op.selects_one_row = false;
      op.scans = false;
      op.rows = nullptr;
      op.n_operands = 4;
      op.operands[0] = matrix;
      op.operands[1] = vector;
      op.operands[2] = index;
      op.operands[3] = columns;
      op.R = rows;
      op.one_piece = !rows_are_cut(rows);
      op.whole = nullptr;
      op.part = nullptr;
      op.forward = &rows_at_an_index_of_a_matrix_times_a_vector::forward;
      op.reverse = &rows_at_an_index_of_a_matrix_times_a_vector::reverse;
      op.replay = &replay_of_rows_at_an_index_times_a_vector;
      size_the_workspace(op, 0, 0);
      return k;

}

//// ---- The rows of a matrix of numbers times a vector: one operation ------------------------------------------
//// (Stan's own: each row the dot product of the matrix's row and the vector)
inline const stan::math::var* replay_of_rows_of_a_matrix_times_a_vector_at_rows(operation& op,
                                                                           const long* rows,
                                                                           const long n) {

      inside_the_engine inside;
      const operand& m = op.operands[0];
      const operand& v = op.operands[1];
      if (v.kind != small_vars && v.kind != cut_vars && v.kind != small_numbers && v.kind != cut_numbers) {
            return nullptr;
      }
      const long K = v.rows;
      stan::math::var* out = vars_kept_for_a_read(n);
      double* row = numbers_kept_for_a_read(K);
      for (long p = 0; p < n; p++) {
            const long i = rows == nullptr ? p : rows[p];
            for (long k = 0; k < K; k++) row[k] = m.numbers[i + k * m.leading];
            if (v.kind == small_vars || v.kind == cut_vars) {
                  //// (Stan's dot_product of the row and the vector: on pieces of a fixed 48 when a chunk holds more
                  ////  than 48, each piece's arena copy of that fixed size, and Stan's product of each element left over,
                  ////  one at a go, the parts added; no map of the dynamic size K)
                  stan::math::var dot_of_the_row = 0.0;
                  long k = 0;
                  if (chunk_size_of_the_model() - 1 >= 48) {
                        for (; k + 48 <= K; k += 48) {
                              dot_of_the_row += stan::math::dot_product(Eigen::Map<const Eigen::Matrix<double, 48, 1>>(row + k),
                                                                        Eigen::Map<const Eigen::Matrix<stan::math::var, 48, 1>>(v.vars + k));
                        }
                  }
                  for (; k < K; k++) dot_of_the_row += row[k] * v.vars[k];
                  out[p] = dot_of_the_row;
            } else {
                  double sum = 0.0;
                  for (long k = 0; k < K; k++) sum += row[k] * v.numbers[k];
                  out[p] = stan::math::var(sum);
            }
      }
      return out;

}
inline const stan::math::var* replay_of_rows_of_a_matrix_times_a_vector(operation& op) {

      return replay_of_rows_of_a_matrix_times_a_vector_at_rows(op, nullptr, op.R);

}
//// (the matrix: numbers side by side in columns, where they are or copied onto the arena; the vector: vars or
////  numbers, as many as the matrix has columns, read whole at each chunk whatever their number)
inline long connect_rows_of_a_matrix_times_a_vector(const operand& matrix,
                                                    const operand& vector,
                                                    const long rows,
                                                    const ::nico::chunked_var::call op_name = ::nico::chunked_var::call::of_multiply) {

      const long k = next_operation();
      operation& op = state_of_this_thread().pool[k];
      op.name = static_cast<int>(op_name);
      op.propto = false;
      op.reads_the_nuisance_block = false;
      op.gathers = false;
      op.source = 0;
      op.source_rows_of = nullptr;
      op.folds = false;
      op.selects_one_row = false;
      op.scans = false;
      op.rows = nullptr;
      op.n_operands = 2;
      op.operands[0] = matrix;
      op.operands[1] = vector;
      op.R = rows;
      op.one_piece = !rows_are_cut(rows);
      op.whole = nullptr;
      op.part = nullptr;
      op.forward = &rows_of_a_matrix_times_a_vector::forward;
      op.reverse = &rows_of_a_matrix_times_a_vector::reverse;
      op.replay = &replay_of_rows_of_a_matrix_times_a_vector;
      size_the_workspace(op, vector.rows, 0);
      return k;

}
//// (multiply of a matrix of numbers of cut rows, in columns, and a vector of as many rows as it has columns: the
////  vector is read whole at each chunk whatever its length, never by rows. One that is held or waits has its
////  vars made (when made is true: the operation is being made; else only what it will be is set), one of a
////  chunk's rows or more is read as it is)
inline void read_the_vector_of_a_product_whole(operand* o,
                                               const bool made) {

      if (o[0].kind != cut_numbers || o[0].cols <= 1) return;
      operand& v = o[1];
      const long K = o[0].cols;
      if (v.cols != 1 || v.stride != 1) return;
      if (v.kind == held_operation && v.operation >= 0 && state_of_this_thread().pool[v.operation].R == K) {
            if (rows_are_cut(K)) return;
            const stan::math::var* whole = made ? whole_vars_of_the_operation(static_cast<std::uintptr_t>(v.operation + 1))
                                    : nullptr;
            v = operand();
            v.kind = small_vars;
            v.vars = whole;
            v.rows = K;
            v.leading = K;
      } else if (v.kind == cut_vars && v.rows == K) {
            v.kind = small_vars;
      } else if (v.kind == cut_numbers && v.rows == K) {
            v.kind = small_numbers;
      }

}
inline bool ph_held_can_be_made_whole(const operand& v) {

      if (v.kind != held_operation || v.operation < 0 || v.positions != nullptr || v.stride != 1
          || v.cols != 1) {
            return false;
      }
      const operation& sub = state_of_this_thread().pool[v.operation];
      return sub.R == v.rows && !rows_are_cut(sub.R)
             && (a_closing_makes_it_whole(sub) || sub.replay != nullptr);

}
#ifdef NICOSTAN_A4_FUSED
inline void read_the_vectors_of_proportional_hazards_whole(operand* o,
                                                           const bool made) {

      for (const int j : {2, 5, 6}) {
            operand& v = o[j];
            if (v.cols != 1 || v.stride != 1) continue;
            if (v.kind == held_operation && ph_held_can_be_made_whole(v)) {
                  if (made) {
                        const long len = v.rows;
                        const stan::math::var* const whole
                            = whole_vars_of_the_operation(static_cast<std::uintptr_t>(v.operation + 1));
                        v = operand();
                        v.kind = small_vars;
                        v.vars = whole;
                        v.rows = len;
                        v.cols = 1;
                        v.leading = len;
                  }
            } else if (v.kind == cut_vars) {
                  v.kind = small_vars;
            } else if (v.kind == cut_numbers) {
                  v.kind = small_numbers;
            }
      }

}
#endif
inline void small_vector_unwrap(operand& v,
                                const bool made) {

      if (v.cols != 1 || v.stride != 1) return;
      if (v.kind == held_operation && ph_held_can_be_made_whole(v)) {
            if (made) {
                  const long len = v.rows;
                  const stan::math::var* const whole
                      = whole_vars_of_the_operation(static_cast<std::uintptr_t>(v.operation + 1));
                  v = operand();
                  v.kind = small_vars;
                  v.vars = whole;
                  v.rows = len;
                  v.cols = 1;
                  v.leading = len;
            }
      } else if (v.kind == cut_vars) {
            v.kind = small_vars;
      } else if (v.kind == cut_numbers) {
            v.kind = small_numbers;
      }

}
inline bool small_matrix_weights_can_be_made_whole(const operand& v) {

      if (v.kind != held_columns || v.object == nullptr || v.rows <= 0 || v.cols <= 0) return false;
      const auto& storage = *reinterpret_cast<const var_matrix_storage*>(v.object);
      for (long c = 0; c < v.cols; c++) {
            const std::uintptr_t num = storage.nico_operation_of_the_column(c);
            if (num == 0 || (num & gp_matrix_tag_bit) != 0) return false;
            const operation& sub = state_of_this_thread().pool[static_cast<long>(num - 1)];
            if (sub.R != v.rows || rows_are_cut(sub.R)
                || (!a_closing_makes_it_whole(sub) && sub.replay == nullptr)) return false;
      }
      return true;

}
#ifdef NICOSTAN_A4_FUSED
inline void read_the_small_tensor_product_operands_whole(operand* o,
                                                         const bool made) {

      small_vector_unwrap(o[3], made);
      operand& w = o[6];
      if (w.kind == held_columns && small_matrix_weights_can_be_made_whole(w)) {
            if (made) {
                  const long P = w.rows;
                  const long Q = w.cols;
                  const auto& storage = *reinterpret_cast<const var_matrix_storage*>(w.object);
                  stan::math::var* const buf = vars_kept_for_a_read(P * Q);
                  for (long c = 0; c < Q; c++) {
                        const stan::math::var* const col_vars
                            = whole_vars_of_the_operation(storage.nico_operation_of_the_column(c));
                        for (long r = 0; r < P; r++) new (&buf[c * P + r]) stan::math::var(col_vars[r]);
                  }
                  w = operand();
                  w.kind = small_vars;
                  w.vars = buf;
                  w.rows = P;
                  w.cols = Q;
                  w.leading = P;
            }
      } else if (w.kind == cut_vars) {
            w.kind = small_vars;
      } else if (w.kind == cut_numbers) {
            w.kind = small_numbers;
      }

}
template <bool at_quad_nodes>
inline void read_the_small_dot_exp_operands_whole(operand* o,
                                                  const bool made) {

      if constexpr (!at_quad_nodes) {
            small_vector_unwrap(o[5], made);
      } else {
            small_vector_unwrap(o[0], made);
            small_vector_unwrap(o[1], made);
            small_vector_unwrap(o[7], made);
      }

}
#endif
inline void read_the_small_ordered_logistic_cuts_whole(operand* o,
                                                       const bool made) {

      small_vector_unwrap(o[2], made);

}

//// ---- GLM predictor connections: existing product, sum and one-row operations --------------------------------
inline long connect_two_operands(const operand& x,
                                 const operand& y,
                                 const long rows,
                                 const bool product,
                                 const ::nico::chunked_var::call mul_name) {

      const long k = next_operation();
      operation& op = state_of_this_thread().pool[k];
      op.name = static_cast<int>(product ? mul_name : ::nico::chunked_var::call::of_add);
      op.propto = false;
      op.reads_the_nuisance_block = false;
      op.gathers = false;
      op.source = 0;
      op.source_rows_of = nullptr;
      op.folds = false;
      op.selects_one_row = false;
      op.scans = false;
      op.rows = nullptr;
      op.n_operands = 2;
      op.operands[0] = x;
      op.operands[1] = y;
      op.R = rows;
      op.one_piece = !rows_are_cut(rows);
      op.whole = nullptr;
      op.part = nullptr;
      if (product) {
            op.replay = &replay_of_two_operands<::nico::chunked_var::call::of_multiply>;
            kernel_of_two_operands<values_of_product_of_two>::choose(op);
      } else {
            op.replay = &replay_of_two_operands<::nico::chunked_var::call::of_add>;
            kernel_of_two_operands<values_of_sum_of_two>::choose(op);
      }
      size_the_workspace(op, 0, 0);
      return k;

}
//// ---- A sum of columns, each times one value: its operands are column, value, column, value, ... --------------
struct kernel_of_columns_each_times_a_value {

      static void forward(operation& op,
                          const long b,
                          const long n) {

            Eigen::Map<Eigen::Array<double, -1, 1>> y(op.values.data(), n);
            const int terms = op.n_operands / 2;
            for (int k = 0; k < terms; k++) {
                  const column_t x(column_of(op, 2 * k, b, n, true), n);
                  const double c = number_of(op.operands[2 * k + 1]);
                  if (k == 0) y = c * x;
                  else y += c * x;
            }

      }
      static void reverse(operation& op,
                          const long b,
                          const long n) {

            const column_t a(op.adjoints.data(), n);
            const int terms = op.n_operands / 2;
            for (int k = 0; k < terms; k++) {
                  const double c = number_of(op.operands[2 * k + 1]);
                  if (adjoints_go_to(op, 2 * k)) add_into_the_operand(op, 2 * k, b, n, a * c);
                  if (adjoints_go_to(op, 2 * k + 1)) {
                        const column_t x(column_of(op, 2 * k, b, n, false), n);
                        add_into_the_operand(op, 2 * k + 1, b, n, a * x);
                  }
            }

      }

};
//// (row by row: Stan's own products and sums of the vars of each row, on the evaluation's tape)
inline const stan::math::var* replay_of_columns_each_times_a_value(operation& op) {

      inside_the_engine inside;
      stan::math::var* x = vars_kept_for_a_read(op.R);
      const int terms = op.n_operands / 2;
      for (int k = 0; k < terms; k++) {
            const stan::math::var* const v = vars_at_rows(op.operands[2 * k], nullptr, op.R);
            const stan::math::var c = var_of_the_replay(op.operands[2 * k + 1], nullptr, 0);
            for (long i = 0; i < op.R; i++) {
                  if (k == 0) x[i] = v[i] * c;
                  else x[i] = x[i] + v[i] * c;
            }
      }
      return x;

}
//// (terms columns of rows rows, each times its value, added: the operation of their sum; more terms than an
////  operation holds: one for every 8 of them, added)
inline long connect_columns_each_times_a_value(const operand* columns,
                                               const operand* values,
                                               const int terms,
                                               const long rows) {

      constexpr int most = max_operands / 2;
      long sum = -1;
      for (int first = 0; first < terms; first += most) {
            const int count = std::min(most, terms - first);
            const long k = next_operation();
            operation& op = state_of_this_thread().pool[k];
            op.name = static_cast<int>(::nico::chunked_var::call::of_multiply);
            op.propto = false;
            op.reads_the_nuisance_block = false;
            op.gathers = false;
            op.source = 0;
            op.source_rows_of = nullptr;
            op.folds = false;
            op.selects_one_row = false;
            op.scans = false;
            op.rows = nullptr;
            op.n_operands = 2 * count;
            for (int j = 0; j < count; j++) {
                  op.operands[2 * j] = columns[first + j];
                  op.operands[2 * j + 1] = values[first + j];
            }
            op.R = rows;
            op.one_piece = !rows_are_cut(rows);
            op.whole = nullptr;
            op.part = nullptr;
            op.replay = &replay_of_columns_each_times_a_value;
            op.forward = &kernel_of_columns_each_times_a_value::forward;
            op.reverse = &kernel_of_columns_each_times_a_value::reverse;
            size_the_workspace(op, 0, 0);
            if (sum < 0) {
                  sum = k;
            } else {
                  operand left;
                  left.kind = held_operation;
                  left.operation = sum;
                  left.rows = rows;
                  operand right;
                  right.kind = held_operation;
                  right.operation = k;
                  right.rows = rows;
                  sum = connect_two_operands(left, right, rows, false);
            }
      }
      return sum;

}
#ifdef NICOSTAN_A4_FUSED
//// (a column of nico_rows_mean_plus_effects_times_loadings_t row by row: Stan's own products,
////  sums, mean and exp of each row, on the evaluation's tape)
inline const stan::math::var* replay_of_a_row_map_of_mean_plus_random_effects(operation& op) {

      inside_the_engine inside;
      stan::math::var* x = vars_kept_for_a_read(op.R);
      const int terms = (op.n_operands - 2) / 2;
      for (int j = 0; j < terms; j++) {
            const stan::math::var* const v = vars_at_rows(op.operands[2 * j], nullptr, op.R);
            const stan::math::var c = var_of_the_replay(op.operands[2 * j + 1], nullptr, 0);
            for (long i = 0; i < op.R; i++) {
                  if (j == 0) x[i] = v[i] * c;
                  else x[i] = x[i] + v[i] * c;
            }
      }
      const stan::math::var mean = var_of_the_replay(op.operands[2 * terms], nullptr, 0);
      const bool exponentiate = number_of(op.operands[2 * terms + 1]) != 0.0;
      for (long i = 0; i < op.R; i++) {
            const stan::math::var argument = terms == 0 ? mean : x[i] + mean;
            x[i] = exponentiate ? stan::math::exp(argument) : argument;
      }
      return x;

}
#endif
#ifdef NICOSTAN_A4_FUSED
//// (one column c of nico_two_cmpt_first_order_exps_and_coeffs, of rows rows: operands
////  the 5 columns of the rates, the minimum rate separation and c; its values and its reverse by NicoSIMD's rows
////  of the call on the chunk's rows, the column's adjoints to the 5 rates; its replay, Stan's vars of the call)
inline void two_compartment_replay_of_a_column(const stan::math::var* const* rates,
                                               const long n,
                                               const double minimum_rate_separation,
                                               const int column,
                                               stan::math::var* column_of_vars);
inline const stan::math::var* replay_of_a_column_of_the_two_compartment_call(operation& op) {

      inside_the_engine inside;
      const stan::math::var* rates[5];
      for (int j = 0; j < 5; j++) rates[j] = vars_at_rows(op.operands[j], nullptr, op.R);
      stan::math::var* x = vars_kept_for_a_read(op.R);
      two_compartment_replay_of_a_column(rates, op.R, number_of(op.operands[5]),
                                         static_cast<int>(number_of(op.operands[6])), x);
      return x;

}
struct kernel_of_a_column_of_the_two_compartment_call {

      using numeric = ::nico::chunked_var::kernel_nico_two_compartment_exponents_and_coefficients;
      static void forward(operation& op,
                          const long b,
                          const long n) {

            const double* rates[5];
            for (int j = 0; j < 5; j++) rates[j] = column_of(op, j, b, n, true);
            numeric::values(rates, n, number_of(op.operands[5]), static_cast<int>(number_of(op.operands[6])),
                            op.values.data());

      }
      static void reverse(operation& op,
                          const long b,
                          const long n) {

            const double* rates[5];
            double* adjoints_of_the_rates[5];
            for (int j = 0; j < 5; j++) {
                  rates[j] = column_of(op, j, b, n, false);
                  adjoints_of_the_rates[j] = op.scratch.col(j).data();
                  std::fill(adjoints_of_the_rates[j], adjoints_of_the_rates[j] + n, 0.0);
            }
            numeric::adjoints(rates, n, number_of(op.operands[5]), static_cast<int>(number_of(op.operands[6])),
                              op.adjoints.data(), adjoints_of_the_rates);
            for (int j = 0; j < 5; j++) {
                  if (!adjoints_go_to(op, j)) continue;
                  add_into_the_operand(op, j, b, n, column_t(adjoints_of_the_rates[j], n));
            }

      }

};
inline long connect_a_column_of_the_two_compartment_call(const operand* rates,
                                                        const double minimum_rate_separation,
                                                        const int column,
                                                        const long rows) {

      const long k = next_operation();
      operation& op = state_of_this_thread().pool[k];
      op.name = static_cast<int>(::nico::chunked_var::call::of_nico_two_compartment_first_order_input_exponents_and_coefficients);
      op.propto = false;
      op.reads_the_nuisance_block = false;
      op.gathers = false;
      op.source = 0;
      op.source_rows_of = nullptr;
      op.folds = false;
      op.selects_one_row = false;
      op.scans = false;
      op.rows = nullptr;
      op.n_operands = 7;
      for (int j = 0; j < 5; j++) op.operands[j] = rates[j];
      op.operands[5] = operand();
      op.operands[5].number = minimum_rate_separation;
      op.operands[6] = operand();
      op.operands[6].number = static_cast<double>(column);
      op.R = rows;
      op.one_piece = !rows_are_cut(rows);
      op.whole = nullptr;
      op.part = nullptr;
      op.replay = &replay_of_a_column_of_the_two_compartment_call;
      op.forward = &kernel_of_a_column_of_the_two_compartment_call::forward;
      op.reverse = &kernel_of_a_column_of_the_two_compartment_call::reverse;
      op.scratch_columns = 5;
      size_the_workspace(op, 0, 0);
      return k;

}
//// (one block of up to 7 terms of nico_sum_of_exp_by_grp(t, group, A, B): operand 0 is t,
////  operands 1..m are gathered A[:, k], operands 1+m..2*m are gathered B[:, k])
inline const stan::math::var* replay_of_sum_of_exponentials_by_group_at_rows(operation& op,
                                                                              const long* rows,
                                                                              const long count) {

      inside_the_engine inside;
      const int m = (op.n_operands - 1) / 2;
      const operand& t_op = op.operands[0];
      const stan::math::var* A[7];
      const stan::math::var* B[7];
      for (int k = 0; k < m; k++) {
            A[k] = vars_at_rows(op.operands[1 + k], rows, count);
            B[k] = vars_at_rows(op.operands[1 + m + k], rows, count);
      }
      stan::math::var* const out = vars_kept_for_a_read(count);
      for (long i = 0; i < count; i++) {
            const long r = rows == nullptr ? i : rows[i];
            const double t_i = t_op.numbers[r * t_op.stride];
            stan::math::var acc = A[0][i] * stan::math::exp(B[0][i] * t_i);
            for (int k = 1; k < m; k++) {
                  acc = acc + A[k][i] * stan::math::exp(B[k][i] * t_i);
            }
            out[i] = acc;
      }
      return out;

}
inline const stan::math::var* replay_of_sum_of_exponentials_by_group(operation& op) {

      return replay_of_sum_of_exponentials_by_group_at_rows(op, nullptr, op.R);

}
struct kernel_of_sum_of_exponentials_by_group {

      using numeric = ::nico::chunked_var::kernel_nico_sum_of_exponentials_by_group;
      static void forward(operation& op,
                          const long b,
                          const long n) {

            const int m = (op.n_operands - 1) / 2;
            const double* const t = column_of(op, 0, b, n, true);
            const double* A[7];
            const double* B[7];
            for (int k = 0; k < m; k++) {
                  A[k] = column_of(op, 1 + k, b, n, true);
                  B[k] = column_of(op, 1 + m + k, b, n, true);
            }
            numeric::values(t, A, B, m, n, op.values.data(), op.scratch.col(0).data());

      }
      static void reverse(operation& op,
                          const long b,
                          const long n) {

            const int m = (op.n_operands - 1) / 2;
            bool any = false;
            for (int k = 0; k < m; k++) {
                  if (adjoints_go_to(op, 1 + k) || adjoints_go_to(op, 1 + m + k)) {
                        any = true;
                        break;
                  }
            }
            if (!any) return;
            const double* const t = column_of(op, 0, b, n, true);
            const double* const dy = op.adjoints.data();
            double* const e_work = op.scratch.col(0).data();
            double* const dA_work = op.scratch.col(1).data();
            double* const dB_work = op.scratch.col(2).data();
            for (int k = 0; k < m; k++) {
                  const bool need_A = adjoints_go_to(op, 1 + k);
                  const bool need_B = adjoints_go_to(op, 1 + m + k);
                  if (!need_A && !need_B) continue;
                  const double* const A_k = need_B ? column_of(op, 1 + k, b, n, true) : nullptr;
                  const double* const B_k = column_of(op, 1 + m + k, b, n, true);
                  numeric::adjoints_of_term(t, A_k, B_k, dy, n, e_work,
                                            need_A ? dA_work : nullptr,
                                            need_B ? dB_work : nullptr);
                  if (need_A) add_into_the_operand(op, 1 + k, b, n, column_t(dA_work, n));
                  if (need_B) add_into_the_operand(op, 1 + m + k, b, n, column_t(dB_work, n));
            }

      }

};
inline long connect_a_block_of_sum_of_exponentials_by_group(const operand& t,
                                                            const operand* A,
                                                            const operand* B,
                                                            const int m,
                                                            const long rows) {

      const long k = next_operation();
      operation& op = state_of_this_thread().pool[k];
      op.name = static_cast<int>(::nico::chunked_var::call::of_nico_sum_of_exponentials_by_group);
      op.propto = false;
      op.reads_the_nuisance_block = false;
      op.gathers = false;
      op.source = 0;
      op.source_rows_of = nullptr;
      op.folds = false;
      op.selects_one_row = false;
      op.scans = false;
      op.rows = nullptr;
      op.n_operands = 1 + 2 * m;
      op.operands[0] = t;
      for (int j = 0; j < m; j++) {
            op.operands[1 + j] = A[j];
            op.operands[1 + m + j] = B[j];
      }
      op.R = rows;
      op.one_piece = !rows_are_cut(rows);
      op.whole = nullptr;
      op.part = nullptr;
      op.replay = &replay_of_sum_of_exponentials_by_group;
      op.replay_at_rows = &replay_of_sum_of_exponentials_by_group_at_rows;
      op.replay_at_rows_of = op.replay;
      op.forward = &kernel_of_sum_of_exponentials_by_group::forward;
      op.reverse = &kernel_of_sum_of_exponentials_by_group::reverse;
      op.scratch_columns = 3;
      size_the_workspace(op, 0, 0);
      return k;

}
//// (one column of nico_rows_mean_plus_effects_times_loadings_t, of rows rows: one operation of
////  NicoSIMD's row map of kernel K, its operands column, value, ..., column, value, the mean and f's switch; more
////  terms than it holds: their sum first, by the columns-times-values operations, its one column times 1)
template <typename K>
inline long connect_a_row_map_of_NicoSIMD(const operand* columns,
                                          const operand* values,
                                          const int terms,
                                          const operand& mean,
                                          const operand& exponentiate,
                                          const long rows) {

      constexpr int most = (max_operands - 2) / 2;
      operand sum;
      operand one;
      one.number = 1.0;
      const operand* row_columns = columns;
      const operand* row_values = values;
      int row_terms = terms;
      if (terms > most) {
            sum.kind = held_operation;
            sum.operation = connect_columns_each_times_a_value(columns, values, terms, rows);
            sum.rows = rows;
            row_columns = &sum;
            row_values = &one;
            row_terms = 1;
      }
      const long k = next_operation();
      operation& op = state_of_this_thread().pool[k];
      op.name = static_cast<int>(::nico::chunked_var::call::of_nico_rows_of_mean_plus_random_effects_times_transposed_loadings);
      op.propto = false;
      op.reads_the_nuisance_block = false;
      op.gathers = false;
      op.source = 0;
      op.source_rows_of = nullptr;
      op.folds = false;
      op.selects_one_row = false;
      op.scans = false;
      op.rows = nullptr;
      op.n_operands = 2 * row_terms + 2;
      for (int j = 0; j < row_terms; j++) {
            op.operands[2 * j] = row_columns[j];
            op.operands[2 * j + 1] = row_values[j];
      }
      op.operands[2 * row_terms] = mean;
      op.operands[2 * row_terms + 1] = exponentiate;
      op.R = rows;
      op.one_piece = !rows_are_cut(rows);
      op.whole = nullptr;
      op.part = nullptr;
      op.replay = &replay_of_a_row_map_of_mean_plus_random_effects;
      op.forward = &kernel_of_a_row_map_of_NicoSIMD<K>::forward;
      op.reverse = &kernel_of_a_row_map_of_NicoSIMD<K>::reverse;
      size_the_workspace(op, 0, 0);
      return k;

}
#endif
template <typename S, int R, int C>
inline bool hold_a_constant_vector(Eigen::Matrix<stan::math::var_value<double>, R, C>& x,
                                    const S& value,
                                    const Eigen::Index rows) {

      //// (a vector smaller than a chunk that holds numbers alone is Stan's own: nothing of it has rows of N)
      if (!bigger_than_min_of_50_and_chunk_size(static_cast<long>(rows)) || !buffer_can_wait(rows)) return false;
      if constexpr (std::is_arithmetic<S>::value) {
            if (!rows_are_cut(rows)) return false;
      }
      operand scalar;
      (void)bind(scalar, value);
      scalar.object = nullptr;
      operand one;
      one.number = 1.0;
      const long k = connect_two_operands(scalar, one, rows, true);
      const auto number = static_cast<std::uintptr_t>(k + 1);
      if constexpr (C == 1) {
            storage_of(x).nico_hold(number, rows);
      } else {
            using row_storage = Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>;
            reinterpret_cast<row_storage&>(x).nico_hold(number, rows);
      }
      return true;

}
template <typename S>
inline bool hold_a_constant_matrix(Eigen::Matrix<stan::math::var_value<double>, -1, -1>& x,
                                    const S& value,
                                    const Eigen::Index rows,
                                    const Eigen::Index cols) {

      if (rows <= 0 || cols <= 0) return false;
      if (!bigger_than_min_of_50_and_chunk_size(static_cast<long>(rows) * static_cast<long>(cols))) return false;
      const bool in_rows = cols > rows && buffer_can_wait(cols);
      if (!in_rows && !columns_can_wait(rows)) return false;
      if constexpr (std::is_arithmetic<S>::value) {
            const Eigen::Index span = in_rows ? cols : rows;
            if (!rows_are_cut(span)) return false;
      }
      operand scalar;
      (void)bind(scalar, value);
      scalar.object = nullptr;
      operand one;
      one.number = 1.0;
      const long k = connect_two_operands(scalar, one, in_rows ? cols : rows, true);
      auto& storage = reinterpret_cast<var_matrix_storage&>(x);
      if (in_rows) storage.nico_wait_in_rows(rows, cols);
      else storage.nico_wait(rows, cols);
      const auto number = static_cast<std::uintptr_t>(k + 1);
      const long copies = in_rows ? rows : cols;
      if (copies > 1) operation_is_shared(number);
      for (long j = 0; j < copies; j++) {
            if (in_rows) storage.nico_hold_the_row(j, number);
            else storage.nico_hold_the_column(j, number);
      }
      return true;

}
template <typename T>
struct eigen_assignment_is_a_constant : std::false_type {};
template <typename S, typename M>
struct eigen_assignment_is_a_constant<Eigen::CwiseNullaryOp<Eigen::internal::scalar_constant_op<S>, M>>
    : std::integral_constant<bool, std::is_arithmetic<S>::value || std::is_same<S, stan::math::var>::value> {};

template <typename T>
struct assignment_is_a_block : std::false_type {};
template <typename X, int R, int C, bool I>
struct assignment_is_a_block<Eigen::Block<X, R, C, I>> : std::true_type {};
template <typename T>
struct assignment_is_a_map : std::false_type {};
template <typename P, int O, typename S>
struct assignment_is_a_map<Eigen::Map<P, O, S>> : std::true_type {};
template <typename X>
inline const void* owner_of_the_assigned_numbers(const X& x) {

      using T = std::decay_t<X>;
      if constexpr (assignment_is_a_block<T>::value) {
            return owner_of_the_assigned_numbers(x.nestedExpression());
      } else if constexpr (assignment_is_a_map<T>::value) {
            return map_owner_outlives_evaluation(
                       static_cast<const void*>(&x),
                       static_cast<const void*>(x.data()))
                       ? static_cast<const void*>(x.data())
                       : nullptr;
      } else if constexpr (std::is_same<T, typename T::PlainObject>::value) {
            return static_cast<const void*>(&x);
      } else {
            return nullptr;
      }

}

template <typename X, typename Y>
inline bool full_eigen_assignment_is_taken(X& x,
                                            const Y& y) {

      using T = std::decay_t<X>;
      using U = std::decay_t<Y>;
      if constexpr (!std::is_same<T, var_vector>::value && !std::is_same<T, var_matrix>::value) {
            return false;
      } else {
            if constexpr (std::is_same<T, var_matrix>::value) {
                  if (state_of_this_thread().inside != 0 || !evaluation_runs()
            || !chunking_is_on()) return false;
            }
            if constexpr (std::is_same<T, var_vector>::value) {
                  if (y.cols() != 1) return false;
            }
            if constexpr (std::is_same<T, U>::value) {
                  if (&x == &y) return true;
                  if constexpr (std::is_same<T, var_vector>::value) {
                        const auto& source = storage_of(y);
                        if (source.nico_holds_an_operation()) {
                              operation_is_shared(source.nico_operation());
                              storage_of(x).nico_hold(source.nico_operation(), y.rows());
                              return true;
                        }
                        if (source.nico_is_a_nuisance()) {
                              storage_of(x).nico_hold_nuisance(source.nico_nuisance_position(), y.rows());
                              return true;
                        }
                  } else {
                        const auto& source = reinterpret_cast<const var_matrix_storage&>(y);
                        if (source.nico_in_columns() || source.nico_in_rows()) {
                              reinterpret_cast<var_matrix_storage&>(x).nico_copy_the_columns(source);
                              return true;
                        }
                  }
            }
            if constexpr (eigen_assignment_is_a_constant<U>::value) {
                  if (state_of_this_thread().inside == 0 && evaluation_runs() && chunking_is_on()) {
                        const auto& value = y.functor()();
                        if constexpr (std::is_same<T, var_vector>::value) {
                              if (hold_a_constant_vector(x, value, y.size())) return true;
                        } else {
                              if (hold_a_constant_matrix(x, value, y.rows(), y.cols())) return true;
                        }
                  }
            }
            constexpr bool owns_elements = std::is_same<U, typename U::PlainObject>::value
                && (std::is_arithmetic<typename U::Scalar>::value || std::is_same<T, U>::value);
            constexpr bool numeric_view = std::is_arithmetic<typename U::Scalar>::value
                && has_direct_access<U>::value;
            if constexpr (numeric_view && std::is_same<typename U::Scalar, double>::value && !U::IsRowMajor) {
                  const void* owner = owner_of_the_assigned_numbers(y);
                  //// (a column vector of numbers on the stack lends its buffer: read where it is, kept until the next
                  ////  evaluation starts, and copied first if the vector is written again)
                  constexpr bool lends = std::is_same<U, Eigen::Matrix<double, -1, 1>>::value;
                  if (owner != nullptr && state_of_this_thread().inside == 0
                      && state_of_this_thread().stan_bodies == 0 && evaluation_runs()
                      && chunking_is_on() && rows_are_cut(y.rows())
                      && y.cols() > 0
                      && (!is_on_the_stack(owner) || (lends && a_buffer_can_be_lent()))) {
                        if constexpr (lends) {
                              if (is_on_the_stack(owner)) {
                                    using numbers_storage = Eigen::DenseStorage<double, -1, -1, 1, U::Options>;
                                    reinterpret_cast<const numbers_storage&>(y).nico_lend();
                              }
                        }
                        operand one;
                        one.number = 1.0;
                        if constexpr (std::is_same<T, var_vector>::value) {
                              operand col;
                              col.kind = rows_are_cut(y.rows()) ? cut_numbers : small_numbers;
                              col.numbers = y.data();
                              col.rows = y.rows();
                              col.cols = 1;
                              col.leading = y.rows();
                              const long k = connect_two_operands(col, one, y.rows(), true);
                              storage_of(x).nico_hold(static_cast<std::uintptr_t>(k + 1), y.rows());
                        } else {
                              auto& storage = reinterpret_cast<var_matrix_storage&>(x);
                              storage.nico_wait(y.rows(), y.cols());
                              for (long j = 0; j < y.cols(); j++) {
                                    operand col;
                                    col.kind = rows_are_cut(y.rows()) ? cut_numbers : small_numbers;
                                    col.numbers = y.data() + j * y.outerStride();
                                    col.rows = y.rows();
                                    col.cols = 1;
                                    col.leading = y.rows();
                                    const long k = connect_two_operands(col, one, y.rows(), true);
                                    storage.nico_hold_the_column(j, static_cast<std::uintptr_t>(k + 1));
                              }
                        }
                        return true;
                  }
            }
            if constexpr (std::is_arithmetic<typename U::Scalar>::value
                          && !eigen_assignment_is_a_constant<U>::value) {
                  constexpr bool no_arith_assign_capture = false;
                  if (!no_arith_assign_capture && state_of_this_thread().inside == 0
                      && state_of_this_thread().stan_bodies == 0 && evaluation_runs()
                      && chunking_is_on() && rows_are_cut(y.rows())
                      && y.cols() > 0) {
                        const long rows = static_cast<long>(y.rows());
                        const long cols = static_cast<long>(y.cols());
                        constexpr bool col_major_direct_double = std::is_same<typename U::Scalar, double>::value
                            && ((U::Flags & Eigen::DirectAccessBit) != 0) && !U::IsRowMajor;
                        const double* borrowed_base = nullptr;
                        long borrowed_stride = rows;
                        if constexpr (col_major_direct_double) {
                              if (y.innerStride() == 1) {
                                    const void* owner = owner_of_the_assigned_numbers(y);
                                    if (owner != nullptr && !is_on_the_stack(owner)) {
                                          borrowed_base = y.data();
                                          borrowed_stride = static_cast<long>(y.outerStride());
                                    }
                              }
                        }
                        operand one;
                        one.number = 1.0;
                        if constexpr (std::is_same<T, var_vector>::value) {
                              const double* col_ptr = borrowed_base;
                              if (col_ptr == nullptr) {
                                    double* slab = numbers_kept_in_the_evaluation(rows);
                                    Eigen::Map<Eigen::Matrix<double, -1, 1>>(slab, rows)
                                        = y.template cast<double>();
                                    col_ptr = slab;
                              }
                              operand col;
                              col.kind = rows_are_cut(rows) ? cut_numbers : small_numbers;
                              col.numbers = col_ptr;
                              col.rows = rows;
                              col.cols = 1;
                              col.leading = rows;
                              const long k = connect_two_operands(col, one, rows, true);
                              storage_of(x).nico_hold(static_cast<std::uintptr_t>(k + 1), rows);
                        } else {
                              const double* base_ptr = borrowed_base;
                              long col_stride = borrowed_stride;
                              if (base_ptr == nullptr) {
                                    double* slab = numbers_kept_in_the_evaluation(rows * cols);
                                    Eigen::Map<Eigen::Matrix<double, -1, -1>>(slab, rows, cols)
                                        = y.template cast<double>();
                                    base_ptr = slab;
                                    col_stride = rows;
                              }
                              auto& storage = reinterpret_cast<var_matrix_storage&>(x);
                              storage.nico_wait(rows, cols);
                              for (long j = 0; j < cols; j++) {
                                    operand col;
                                    col.kind = rows_are_cut(rows) ? cut_numbers : small_numbers;
                                    col.numbers = base_ptr + j * col_stride;
                                    col.rows = rows;
                                    col.cols = 1;
                                    col.leading = rows;
                                    const long k = connect_two_operands(col, one, rows, true);
                                    storage.nico_hold_the_column(j, static_cast<std::uintptr_t>(k + 1));
                              }
                        }
                        return true;
                  }
            }
            if constexpr (owns_elements || numeric_view || eigen_assignment_is_a_constant<U>::value) {
                  if constexpr (std::is_same<T, var_vector>::value) {
                        if (storage_of(x).nico_holds_an_operation() || storage_of(x).nico_waits()) x.resize(0);
                  } else {
                        const auto& destination = reinterpret_cast<const var_matrix_storage&>(x);
                        if (destination.nico_in_columns() || destination.nico_in_rows()) x.resize(0, 0);
                  }
            }
            return false;
      }

}
inline operand select_a_feature(const operand& beta,
                                 const long index) {

      operand out;
      if (is_one(beta)) return beta;
      if (beta.kind != held_operation) {
            if (beta.vars != nullptr) {
                  out.kind = one_var;
                  out.node = beta.vars[index * beta.stride].vi_;
            } else if (beta.adjoints != nullptr) {
                  operation& op = state_of_this_thread().pool[beta.operation];
                  out.kind = one_var;
                  if (op.replay != nullptr && op.replay != &replay_of_a_read_of_the_nuisance_block
                      && op.replay_at_rows != nullptr) {
                        const long r = index * beta.stride;
                        out.node = op.replay_at_rows(op, &r, 1)[0].vi_;
                  } else {
                        out.node = nuisance_value(op.position + index * beta.stride).vi_;
                  }
            } else {
                  out.number = beta.numbers[index * beta.stride];
            }
            return out;
      }
      if (beta.operation >= 0 && beta.operation < state_of_this_thread().taken && index >= 0) {
            const operation& src_op = state_of_this_thread().pool[beta.operation];
            const long r = beta.positions != nullptr ? beta.positions[index] : index * beta.stride;
            if (r >= 0 && r < src_op.R && src_op.rows == nullptr) {
                  if (src_op.forward == &forward_of_a_parameter_column
                      && src_op.operands[0].vars != nullptr) {
                        out.kind = one_var;
                        out.node = src_op.operands[0].vars[r * src_op.operands[0].stride].vi_;
                        return out;
                  }
                  if (src_op.reads_the_nuisance_block && !src_op.gathers) {
                        out.kind = one_var;
                        if (src_op.replay == &replay_of_arena_column_with_adjoints
                            && src_op.nuisance_values != nullptr && src_op.nuisance_gradient != nullptr) {
                              out.node = replay_of_arena_column_with_adjoints_at_rows(
                                  const_cast<operation&>(src_op), &r, 1)[0].vi_;
                              return out;
                        }
                        out.node = nuisance_value(
                            src_op.position
                            + static_cast<std::size_t>(r) * static_cast<std::size_t>(src_op.nuisance_stride)).vi_;
                        return out;
                  }
                  if ((src_op.name == static_cast<int>(::nico::chunked_var::call::of_rep_vector)
                       || src_op.name == static_cast<int>(::nico::chunked_var::call::of_rep_row_vector)
                       || src_op.name == static_cast<int>(::nico::chunked_var::call::of_rep_array))
                      && src_op.n_operands == 1
                      && is_one(src_op.operands[0])) {
                        return src_op.operands[0];
                  }
                  if (src_op.name == static_cast<int>(::nico::chunked_var::call::of_an_element_written)
                      && src_op.forward == &forward_of_written_elements_overlay
                      && src_op.operands[1].kind == small_integers
                      && src_op.operands[1].object != nullptr) {
                        const auto& ov = *static_cast<const written_elements_overlay*>(src_op.operands[1].object);
                        if (ov.nodes != nullptr && r < ov.R) {
                              stan::math::vari* const vi = ov.nodes[r];
                              if (vi != nullptr) {
                                    const auto* const const_sentinel
                                        = reinterpret_cast<stan::math::vari*>(std::uintptr_t{1});
                                    if (vi == const_sentinel) {
                                          out.kind = one_number;
                                          out.number = ov.consts != nullptr ? ov.consts[r] : 0.0;
                                    } else {
                                          out.kind = one_var;
                                          out.node = vi;
                                    }
                                    return out;
                              }
                        }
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
      op.folds = false;
      op.selects_one_row = false;
      op.scans = false;
      op.rows = nullptr;
      op.n_operands = 1;
      op.operands[0] = beta;
      op.R = beta.rows;
      op.one_piece = !rows_are_cut(op.R);
      op.whole = nullptr;
      op.part = nullptr;
      op.replay = nullptr;
      kernel_of_a_selection<true>::choose(op);
      size_the_workspace(op, 0, 0);
      op.winning_row = index;
      op.count = 1;
      register_an_element_read(op, k);
      const double value = run_the_closing(k, 0.0, index);
      out.kind = one_var;
      out.node = new node_of_one_row(value, k);
      return out;

}
template <::nico::chunked_var::call name>
inline void connect_the_glm_predictor(operand* operands) {

      constexpr bool ordered = name == ::nico::chunked_var::call::of_ordered_logistic_glm_lpmf
          || name == ::nico::chunked_var::call::of_nico_ordered_logistic_glm_lpmf;
      constexpr int beta_index = ordered ? 2 : 3;
      const operand x = operands[1];
      const operand beta = operands[beta_index];
      const bool connected_design = x.kind == held_columns
          || (ordered && (x.kind == held_operation || x.kind == cut_numbers_with_adjoints));
      if (!connected_design && (x.kind == cut_numbers || x.kind == small_numbers)
          && x.leading != 0 && x.numbers != nullptr && x.cols > 1
          && beta.cols == 1 && beta.stride == 1) {
            if (beta.kind == held_operation && beta.operation >= 0
                && state_of_this_thread().pool[beta.operation].R == x.cols
                && !rows_are_cut(x.cols)) {
                  const stan::math::var* const whole = whole_vars_of_the_operation(
                      static_cast<std::uintptr_t>(beta.operation + 1));
                  operand w;
                  w.kind = small_vars;
                  w.vars = whole;
                  w.rows = x.cols;
                  w.leading = x.cols;
                  operands[beta_index] = w;
                  return;
            }
            if (beta.kind == cut_vars && beta.rows == x.cols) {
                  operands[beta_index].kind = small_vars;
                  return;
            }
            if (beta.kind == cut_numbers && beta.rows == x.cols) {
                  operands[beta_index].kind = small_numbers;
                  return;
            }
      }
      if (beta.kind == cut_numbers_with_adjoints && beta.object != nullptr) return;
      if (!connected_design && beta.kind != held_operation
          && !(ordered && beta.kind == cut_numbers_with_adjoints)) return;
      const long rows = x.leading == 0 ? operands[0].rows : x.rows;
      static constexpr const char* function = ordered ? "ordered_logistic_glm_lpmf"
          : (name == ::nico::chunked_var::call::of_poisson_log_glm_lpmf || name == ::nico::chunked_var::call::of_nico_poisson_log_glm_lpmf
             ? "poisson_log_glm_lpmf"
             : (name == ::nico::chunked_var::call::of_normal_id_glm_lpdf ? "normal_id_glm_lpdf" : "bernoulli_logit_glm_lpmf"));
      if (!is_one(operands[0])) {
            stan::math::check_size_match(function, "Vector of dependent variables", operands[0].rows,
                                         "Rows of x", rows);
      }
      if constexpr (!ordered) {
            if (!is_one(operands[2])) {
                  stan::math::check_size_match(function, "Vector of intercepts", operands[2].rows,
                                               "Rows of x", rows);
            }
      }
      if (!is_one(beta)) {
            stan::math::check_size_match(function, "Weight vector", beta.rows, "Columns of x", x.cols);
      }
      operand predictor;
      for (long j = 0; j < x.cols; j++) {
            operand column = x;
            column.cols = 1;
            if (x.kind == held_columns) {
                  const auto& storage = *static_cast<const var_matrix_storage*>(x.object);
                  column.kind = held_operation;
                  column.operation = static_cast<long>(storage.nico_operation_of_the_column(j)) - 1;
                  column.object = nullptr;
                  bind_a_read_of_the_nuisance_block(column);
            } else if (x.leading == 0) {
                  column = operand();
                  if (x.vars != nullptr) {
                        column.kind = one_var;
                        column.node = x.vars[j].vi_;
                  } else {
                        column.number = x.numbers[j];
                  }
            } else if (x.kind != held_operation) {
                  if (column.vars != nullptr) column.vars += j * x.leading;
                  if (column.numbers != nullptr) column.numbers += j * x.leading;
                  if (column.adjoints != nullptr) column.adjoints += j * x.leading;
            }
            const operand feature = select_a_feature(beta, j);
            const long product = connect_two_operands(column, feature, rows, true);
            operand term;
            term.kind = held_operation;
            term.operation = product;
            term.rows = rows;
            if (j == 0) {
                  predictor = term;
            } else {
                  predictor.operation = connect_two_operands(predictor, term, rows, false);
            }
      }
      if (x.cols == 0) {
            operand zero;
            predictor.kind = held_operation;
            predictor.operation = connect_two_operands(zero, zero, rows, true);
            predictor.rows = rows;
      }
      operands[1] = predictor;
      operands[beta_index] = operand();
      operands[beta_index].number = 1.0;

}

template <typename V>
inline bool bind_a_connected_vector(operand& out,
                                    const V& x);

//// (Stan's v[i] = y of a held vector: an operation of v and y, y at row i, held by v from then on)
inline const stan::math::var* replay_of_a_written_element(operation& op);
inline constexpr bool one_walk_of_written_elements_on = true;
struct walk_written_workspace_of_the_chain {

      template <typename T>
      struct buf {
            T* data = nullptr;
            std::size_t cap = 0;
            void ensure(const std::size_t need, const char* const name) {
                  if (need <= cap) return;
                  const std::size_t next_cap = cap == 0U ? need : (need > cap * 2U ? need : cap * 2U);
                  T* const next = static_cast<T*>(::nico::made_once_per_chain::take(
                      64, next_cap * sizeof(T), name));
                  if (data != nullptr) {
                        if (cap > 0U) std::memcpy(next, data, cap * sizeof(T));
                        ::nico::made_once_per_chain::release(data);
                  }
                  data = next;
                  cap = next_cap;
            }
            void release_now() noexcept {
                  ::nico::made_once_per_chain::release(data);
                  data = nullptr;
                  cap = 0;
            }
      };

      long eval_id = -1;
      long n_chains = 0;
      long chunk_heads_used = 0;
      buf<long> op_chain_id;
      buf<long> op_prev_in_chunk;
      buf<long> chain_head_off;
      buf<long> chain_n_chunks;
      buf<long> chain_chunk_w;
      buf<long> chain_base_op;
      buf<long> chain_tail_op;
      buf<long> chunk_heads;
      buf<long> chunk_newest;
      long chunk_newest_cap = 0;

      void reset_if_new_eval(const long cur_eval) noexcept {
            if (eval_id == cur_eval) return;
            eval_id = cur_eval;
            n_chains = 0;
            chunk_heads_used = 0;
      }

      void ensure_chunk_newest(const long w) {
            if (chunk_newest_cap >= w) return;
            long* const next = static_cast<long*>(::nico::made_once_per_chain::take(
                64, static_cast<std::size_t>(w) * sizeof(long), "walk_written chunk_newest"));
            for (long k = 0; k < w; k++) next[k] = -1;
            ::nico::made_once_per_chain::release(chunk_newest.data);
            chunk_newest.data = next;
            chunk_newest.cap = static_cast<std::size_t>(w);
            chunk_newest_cap = w;
      }

      void record_write(const long op_k, const long prev_op, const long R, const long row) {
            state_of_the_thread& s = state_of_this_thread();
            reset_if_new_eval(s.evaluations);
            const std::size_t uk = static_cast<std::size_t>(op_k);
            op_chain_id.ensure(uk + 1U, "walk_written op_chain_id");
            op_prev_in_chunk.ensure(uk + 1U, "walk_written op_prev_in_chunk");
            long cid = -1;
            if (prev_op >= 0 && static_cast<std::size_t>(prev_op) < op_chain_id.cap) {
                  const operation& prev = s.pool[prev_op];
                  if (prev.replay == &replay_of_a_written_element && prev.R == R && prev_op != op_k) {
                        const long pcid = op_chain_id.data[prev_op];
                        if (pcid >= 0 && pcid < n_chains) {
                              if (chain_tail_op.data[pcid] != prev_op) {
                                    throw std::logic_error("auto-chunking: branched written-element chain cannot share chunk buckets");
                              }
                              cid = pcid;
                        }
                  }
            }
            if (cid < 0) {
                  cid = n_chains++;
                  const long w = std::max(1L, chunk_size_of(R));
                  const long nc = (R + w - 1L) / w;
                  const std::size_t ucid = static_cast<std::size_t>(cid);
                  chain_head_off.ensure(ucid + 1U, "walk_written chain_head_off");
                  chain_n_chunks.ensure(ucid + 1U, "walk_written chain_n_chunks");
                  chain_chunk_w.ensure(ucid + 1U, "walk_written chain_chunk_w");
                  chain_base_op.ensure(ucid + 1U, "walk_written chain_base_op");
                  chain_tail_op.ensure(ucid + 1U, "walk_written chain_tail_op");
                  const long off = chunk_heads_used;
                  chunk_heads.ensure(static_cast<std::size_t>(off + nc), "walk_written chunk_heads");
                  for (long c = 0; c < nc; c++) chunk_heads.data[off + c] = -1;
                  chunk_heads_used = off + nc;
                  chain_head_off.data[ucid] = off;
                  chain_n_chunks.data[ucid] = nc;
                  chain_chunk_w.data[ucid] = w;
                  chain_base_op.data[ucid] = op_k;
            }
            chain_tail_op.data[cid] = op_k;
            op_chain_id.data[uk] = cid;
            const long w = chain_chunk_w.data[cid];
            const long nc = chain_n_chunks.data[cid];
            if (row >= 0 && row < R) {
                  const long bkt = row / w;
                  if (bkt >= 0 && bkt < nc) {
                        const long hidx = chain_head_off.data[cid] + bkt;
                        op_prev_in_chunk.data[uk] = chunk_heads.data[hidx];
                        chunk_heads.data[hidx] = op_k;
                        return;
                  }
            }
            op_prev_in_chunk.data[uk] = -1;
      }

      ~walk_written_workspace_of_the_chain() noexcept {
            op_chain_id.release_now();
            op_prev_in_chunk.release_now();
            chain_head_off.release_now();
            chain_n_chunks.release_now();
            chain_chunk_w.release_now();
            chain_base_op.release_now();
            chain_tail_op.release_now();
            chunk_heads.release_now();
            chunk_newest.release_now();
            chunk_newest_cap = 0;
      }

};
inline walk_written_workspace_of_the_chain& walk_written_workspace() {

      struct the_walk_written_workspace_of_the_chain {};
      return ::nico::made_once_per_chain::object_made_once<
          walk_written_workspace_of_the_chain,
          the_walk_written_workspace_of_the_chain>();

}
struct walk_of_written_elements {};
inline constexpr off_tls_ptr_proxy<
    walk_of_written_elements, &off_tls_aux_tables::walk_written>
    walk_of_written_elements_of_this_thread{};
inline const stan::math::var* replay_of_a_chain_of_written_elements_at_rows(operation& op,
                                                                const long* rows,
                                                                const long n) {

      inside_the_engine inside;
      walk_written_workspace_of_the_chain& ws = walk_written_workspace();
      state_of_the_thread& s = state_of_this_thread();
      const long op_k = static_cast<long>(op.position);
      if (ws.eval_id != s.evaluations || op_k < 0
          || static_cast<std::size_t>(op_k) >= ws.op_chain_id.cap) {
            throw std::logic_error("auto-chunking: written-element chain missing chunk-bucket index");
      }
      const long cid = ws.op_chain_id.data[op_k];
      const long base_k = ws.chain_base_op.data[cid];
      const operation& first = s.pool[base_k];
      const operand& o = first.operands[0];
      const bool held = o.kind == held_operation || o.kind == cut_numbers_with_adjoints;
      const stan::math::var* v = held ? vars_at_rows(o, rows, n) : nullptr;
      stan::math::var* out = vars_kept_for_a_read(n);
      const long w = ws.chain_chunk_w.data[cid];
      const long nc = ws.chain_n_chunks.data[cid];
      const long head_off = ws.chain_head_off.data[cid];
      ws.ensure_chunk_newest(w);
      long* const newest = ws.chunk_newest.data;
      if (rows == nullptr) {
            for (long i = 0; i < n; i++) {
                  out[i] = held ? v[i] : o.vars[i];
            }
            for (long bkt = 0; bkt < nc; bkt++) {
                  const long base_row = bkt * w;
                  if (base_row >= n) break;
                  for (long cur = ws.chunk_heads.data[head_off + bkt]; cur >= 0; cur = ws.op_prev_in_chunk.data[cur]) {
                        if (cur > op_k) continue;
                        const operation& lnk = s.pool[cur];
                        const long local = lnk.winning_row - base_row;
                        if (local >= 0 && local < w && newest[local] < 0) {
                              newest[local] = cur;
                              const long row = base_row + local;
                              if (row < n) {
                                    const operand& t = lnk.operands[1];
                                    out[row] = t.kind == one_var ? stan::math::var(t.node) : stan::math::var(t.number);
                              }
                        }
                  }
                  for (long cur = ws.chunk_heads.data[head_off + bkt]; cur >= 0; cur = ws.op_prev_in_chunk.data[cur]) {
                        if (cur > op_k) continue;
                        const long local = s.pool[cur].winning_row - base_row;
                        if (local >= 0 && local < w) newest[local] = -1;
                  }
            }
            return out;
      }
      long active_bkt = -1;
      const auto load_bucket = [&](const long bkt) {
            if (active_bkt == bkt) return;
            if (active_bkt >= 0 && active_bkt < nc) {
                  const long prev_base = active_bkt * w;
                  for (long cur = ws.chunk_heads.data[head_off + active_bkt]; cur >= 0; cur = ws.op_prev_in_chunk.data[cur]) {
                        if (cur > op_k) continue;
                        const long local = s.pool[cur].winning_row - prev_base;
                        if (local >= 0 && local < w) newest[local] = -1;
                  }
            }
            active_bkt = bkt;
            if (bkt >= 0 && bkt < nc) {
                  const long base_row = bkt * w;
                  for (long cur = ws.chunk_heads.data[head_off + bkt]; cur >= 0; cur = ws.op_prev_in_chunk.data[cur]) {
                        if (cur > op_k) continue;
                        const long local = s.pool[cur].winning_row - base_row;
                        if (local >= 0 && local < w && newest[local] < 0) {
                              newest[local] = cur;
                        }
                  }
            }
      };
      for (long i = 0; i < n; i++) {
            const long row = rows[i];
            if (row >= 0 && row < op.R) {
                  const long bkt = row / w;
                  load_bucket(bkt);
                  const long local = row - bkt * w;
                  const long cur = (local >= 0 && local < w) ? newest[local] : -1;
                  if (cur >= 0) {
                        const operand& t = s.pool[cur].operands[1];
                        out[i] = t.kind == one_var ? stan::math::var(t.node) : stan::math::var(t.number);
                        continue;
                  }
            }
            out[i] = held ? v[i] : o.vars[row];
      }
      load_bucket(-1);
      return out;

}
inline const stan::math::var* replay_of_a_written_element_at_rows(operation& op,
                                                      const long* rows,
                                                      const long n) {

      if (one_walk_of_written_elements_on) return replay_of_a_chain_of_written_elements_at_rows(op, rows, n);
      inside_the_engine inside;
      const operand& o = op.operands[0];
      const bool held = o.kind == held_operation || o.kind == cut_numbers_with_adjoints;
      const stan::math::var* v = held ? vars_at_rows(o, rows, n) : nullptr;
      const operand& t = op.operands[1];
      stan::math::var* x = vars_kept_for_a_read(n);
      for (long i = 0; i < n; i++) {
            const long row = rows == nullptr ? i : rows[i];
            if (row == op.winning_row) x[i] = t.kind == one_var ? stan::math::var(t.node) : stan::math::var(t.number);
            else x[i] = held ? v[i] : o.vars[row];
      }
      return x;

}
inline const stan::math::var* replay_of_a_written_element(operation& op) {

      return replay_of_a_written_element_at_rows(op, nullptr, op.R);

}
////
//// ---- The scalar backbone: handles made vars, scalar calls recorded, rows written folded into recurrences -------
////
//// (row w of an operand as a var of its own)
inline stan::math::var var_of_a_row(const operand& o,
                        const long w) {

      switch (o.kind) {
      case cut_vars:
      case small_vars:
            return o.vars[w * o.stride];
      case cut_soa_vars:
      case small_soa_vars:
            return stan::math::var_value<double>(
                new soa_element_vari(
                    o.numbers[w * o.stride],
                    o.adjoints + w * o.stride));
      case one_var:
            return stan::math::var(o.node);
      case one_number:
      case one_integer:
            return stan::math::var(o.number);
      default:
            return one_row_of_an_operand(o, w);
      }

}
//// Stan's own scalar call of two operands, each a var or a number
template <typename A, typename B>
inline stan::math::var stans_own_scalar_call(const int name,
                                 const A& a,
                                 const B& b) {

      switch (static_cast<::nico::chunked_var::call>(name)) {
      case ::nico::chunked_var::call::of_nico_scalar_log_sum_exp: {
            double first = 0.0;
            double second = 0.0;
            void* first_node = nullptr;
            void* second_node = nullptr;
            if constexpr (std::is_arithmetic<A>::value) first = static_cast<double>(a);
            else first_node = a.vi_.get();
            if constexpr (std::is_arithmetic<B>::value) second = static_cast<double>(b);
            else second_node = b.vi_.get();
            return stan::math::var(static_cast<stan::math::vari*>(
                ::nico::chunked_var::nico_scalar_log_sum_exp.replay(first, first_node, second, second_node)));
      }
      case ::nico::chunked_var::call::of_nico_std_normal_log_qf: {
            double input = 0.0;
            void* node = nullptr;
            if constexpr (std::is_arithmetic<A>::value) input = static_cast<double>(a);
            else node = a.vi_.get();
            return stan::math::var(static_cast<stan::math::vari*>(
                ::nico::chunked_var::nico_scalar_std_normal_log_qf.replay(input, node, 0.0, nullptr)));
      }
      case ::nico::chunked_var::call::of_inv_logit:
            return stan::math::inv_logit(a);
      case ::nico::chunked_var::call::of_log_inv_logit:
            return stan::math::log_inv_logit(a);
      case ::nico::chunked_var::call::of_log1m_inv_logit:
            return stan::math::log1m_inv_logit(a);
      case ::nico::chunked_var::call::of_log1m_exp:
            return stan::math::log1m_exp(a);
      case ::nico::chunked_var::call::of_exp:
            return stan::math::exp(a);
      case ::nico::chunked_var::call::of_log:
            return stan::math::log(a);
      case ::nico::chunked_var::call::of_tanh:
            return stan::math::tanh(a);
      case ::nico::chunked_var::call::of_inv_Phi:
            return stan::math::inv_Phi(a);
      case ::nico::chunked_var::call::of_std_normal_log_qf:
            return stan::math::std_normal_log_qf(a);
      case ::nico::chunked_var::call::of_ceil:
            return stan::math::ceil(a);
      case ::nico::chunked_var::call::of_floor:
            return stan::math::floor(a);
      case ::nico::chunked_var::call::of_abs:
            return stan::math::fabs(a);
      case ::nico::chunked_var::call::of_sqrt:
            return stan::math::sqrt(a);
      case ::nico::chunked_var::call::of_square:
            return stan::math::square(a);
      case ::nico::chunked_var::call::of_inv_square:
            return stan::math::inv_square(a);
      case ::nico::chunked_var::call::of_log1p:
            return stan::math::log1p(a);
      case ::nico::chunked_var::call::of_log1m:
            return stan::math::log1m(a);
      case ::nico::chunked_var::call::of_log1p_exp:
            return stan::math::log1p_exp(a);
      case ::nico::chunked_var::call::of_logit:
            return stan::math::logit(a);
      case ::nico::chunked_var::call::of_Phi:
            return stan::math::Phi(a);
      case ::nico::chunked_var::call::of_hypot:
            return stan::math::hypot(a, b);
      case ::nico::chunked_var::call::of_log_diff_exp:
            return stan::math::log_diff_exp(a, b);
      case ::nico::chunked_var::call::of_log_inv_logit_diff:
            return stan::math::log_inv_logit_diff(a, b);
      case ::nico::chunked_var::call::of_pow:
            return stan::math::pow(a, b);
      case ::nico::chunked_var::call::of_atan2:
            return stan::math::atan2(a, b);
      case ::nico::chunked_var::call::of_sin:
            return stan::math::sin(a);
      case ::nico::chunked_var::call::of_cos:
            return stan::math::cos(a);
      case ::nico::chunked_var::call::of_tan:
            return stan::math::tan(a);
      case ::nico::chunked_var::call::of_asin:
            return stan::math::asin(a);
      case ::nico::chunked_var::call::of_acos:
            return stan::math::acos(a);
      case ::nico::chunked_var::call::of_atan:
            return stan::math::atan(a);
      case ::nico::chunked_var::call::of_sinh:
            return stan::math::sinh(a);
      case ::nico::chunked_var::call::of_cosh:
            return stan::math::cosh(a);
      case ::nico::chunked_var::call::of_asinh:
            return stan::math::asinh(a);
      case ::nico::chunked_var::call::of_acosh:
            return stan::math::acosh(a);
      case ::nico::chunked_var::call::of_atanh:
            return stan::math::atanh(a);
      case ::nico::chunked_var::call::of_cbrt:
            return stan::math::cbrt(a);
      case ::nico::chunked_var::call::of_exp2:
            return stan::math::exp2(a);
      case ::nico::chunked_var::call::of_expm1:
            return stan::math::expm1(a);
      case ::nico::chunked_var::call::of_log2:
            return stan::math::log2(a);
      case ::nico::chunked_var::call::of_log10:
            return stan::math::log10(a);
      case ::nico::chunked_var::call::of_inv:
            return stan::math::inv(a);
      case ::nico::chunked_var::call::of_inv_sqrt:
            return stan::math::inv_sqrt(a);
      case ::nico::chunked_var::call::of_inv_cloglog:
            return stan::math::inv_cloglog(a);
      case ::nico::chunked_var::call::of_erf:
            return stan::math::erf(a);
      case ::nico::chunked_var::call::of_erfc:
            return stan::math::erfc(a);
      case ::nico::chunked_var::call::of_inv_erfc:
            return stan::math::inv_erfc(a);
      case ::nico::chunked_var::call::of_Phi_approx:
            //// (cut SB1: the value stock's rev Phi_approx makes itself, rev/fun/Phi_approx.hpp)
            return stan::math::inv_logit(0.07056 * a * (a * a) + 1.5976 * a);
      case ::nico::chunked_var::call::of_lgamma:
            return stan::math::lgamma(a);
      case ::nico::chunked_var::call::of_digamma:
            return stan::math::digamma(a);
      case ::nico::chunked_var::call::of_tgamma:
            return stan::math::tgamma(a);
      case ::nico::chunked_var::call::of_trigamma:
            return stan::math::trigamma(a);
      case ::nico::chunked_var::call::of_fmax:
            return stan::math::fmax(a, b);
      case ::nico::chunked_var::call::of_fmin:
            return stan::math::fmin(a, b);
      case ::nico::chunked_var::call::of_lmultiply:
            return stan::math::lmultiply(a, b);
      case ::nico::chunked_var::call::of_multiply_log:
            return stan::math::multiply_log(a, b);
      case ::nico::chunked_var::call::of_lbeta:
            return stan::math::lbeta(a, b);
      case ::nico::chunked_var::call::of_log_sum_exp:
      case ::nico::chunked_var::call::of_nico_log_sum_exp:
            return stan::math::log_sum_exp(a, b);
      case ::nico::chunked_var::call::of_add:
            return a + b;
      case ::nico::chunked_var::call::of_subtract:
            return a - b;
      case ::nico::chunked_var::call::of_multiply:
      case ::nico::chunked_var::call::of_nico_multiply:
            return a * b;
      case ::nico::chunked_var::call::of_divide:
            return a / b;
      default:
            throw std::logic_error("auto-chunking: unsupported scalar call in stans_own_scalar_call");
      }

}
//// (the vari of the bits of a var: a handle made a var first)
inline stan::math::vari* vari_of_the_bits(const std::uintptr_t bits) {

      stan::math::vari* const v = (bits & bit_of_a_handle) != 0 ? var_of_a_handle(bits) : reinterpret_cast<stan::math::vari*>(bits);
      //// (cut BR1b: the chain's test first, then the chunk's with no hint, as var.hpp's read test: inside a loop chunk
      ////  it is true at every read; the same two reads as before)
      if (::nico::made_once_per_chain::this_thread_has_a_chain()
          && (c09_chunk_active_of_this_chain() & 3) != 0) {
            //// (cut W1: var.hpp's read test, in the same order: a node of the current row, or an outer node this chunk
            ////  appended while no slot is written, takes no note; the cold note itself drops both; cut W1h: as var.hpp,
            ////  a read the mirror skips writes the row it is skipped in at 32 + q)
            const ::nico::made_once_per_chain::state_of_a_chain& state = ::nico::made_once_per_chain::state_of_this_chain();
            const std::uintptr_t p = reinterpret_cast<std::uintptr_t>(v);
            if (p - state.c09_row_window_lo >= state.c09_row_window_len) {
                  const std::uintptr_t q = static_cast<std::uintptr_t>((static_cast<std::uint64_t>(p >> 3) * 0x9E3779B97F4A7C15ULL) >> 53);
                  if (state.c09_outer_mirror[2 * q] == p) {
                        state.c09_outer_mirror[2 * q + 1] = state.c09_row_window_lo;
                  } else {
                        vec_collapse_note_read(static_cast<const void*>(v), nullptr, true);
                  }
            }
      }
      return v;

}
//// (a node of the ring made by Stan's own call, its operands made vars first, the first before the second)
inline stan::math::vari* node_made_by_stan(const node_of_the_ring& node) {

      const std::uint8_t saved_armed = scalar_vec_loop_armed_of_this_chain();
      scalar_vec_loop_armed_of_this_chain() = 0;
      //// (a held closing: every pending one run)
      if (node.name == name_of_a_held_closing) {
            stan::math::vari* const closing_vi
                = vari_of_a_held_closing(static_cast<long>(node.operands[0].number));
            scalar_vec_loop_armed_of_this_chain() = saved_armed;
            return closing_vi;
      }
      const operand_of_a_node& a = node.operands[0];
      const operand_of_a_node& b = node.operands[1];
      stan::math::var_value<double> x;
      if (a.is_a_number) {
            x = stans_own_scalar_call(
                node.name,
                a.number,
                stan::math::var_value<double>(vari_of_the_bits(b.bits)));
      } else if (b.is_a_number) {
            x = stans_own_scalar_call(
                node.name,
                stan::math::var_value<double>(vari_of_the_bits(a.bits)),
                b.number);
      } else {
            const stan::math::var_value<double> first(vari_of_the_bits(a.bits));
            x = stans_own_scalar_call(
                node.name,
                first,
                stan::math::var_value<double>(vari_of_the_bits(b.bits)));
      }
      scalar_vec_loop_armed_of_this_chain() = saved_armed;
      return x.vi_.get();

}
//// (node j of row w of recurrence r as a var of its own: Stan's own calls on its operands' rows)
inline stan::math::vari* node_of_a_recurrence_row(const long r,
                                                  const long w,
                                                  const int j) {

      const recurrence_of_an_operation& rec = state_of_this_thread().recurrences[r];
      const operation& op = state_of_this_thread().pool[rec.operation];
      int s = 0;
      if (rec.pattern_of_row != nullptr) {
            s = static_cast<int>(rec.pattern_of_row[w]);
      } else {
            while (rec.segments[s].last_row < w) ++s;
      }
      const segment_of_a_recurrence& seg = rec.segments[s];
      stan::math::var nodes[most_nodes_of_a_row];
      for (int k = 0; k <= j; k++) {
            const node_of_a_row& node = seg.nodes[k];
            stan::math::var a[2];
            for (int m = 0; m < 2; m++) {
                  const argument_of_a_row& t = node.arguments[m];
                  if (t.kind == the_row_before) {
                        a[m] = one_row_of_an_operand(operand_of_an_operation(rec.operation), w - 1);
                  } else if (t.kind == an_operand) {
                        a[m] = var_of_a_row(op.operands[t.index], is_one(op.operands[t.index]) ? 0 : w);
                  } else if (t.kind == a_node_before) {
                        a[m] = nodes[t.index];
                  }
            }
            const auto arg_is_num_val = [&](
                const argument_of_a_row& t,
                double& num_out) noexcept -> bool {

                  if (t.kind == a_number) {
                        num_out = t.number;
                        return true;
                  }
                  if (t.kind == an_operand
                      && t.index >= 0
                      && t.index < op.n_operands
                      && !has_adjoints(op.operands[t.index])) {
                        const operand& src = op.operands[t.index];
                        if (src.kind == cut_numbers || src.kind == small_numbers) {
                              num_out = src.numbers[w * src.stride];
                        } else {
                              num_out = number_of(src);
                        }
                        return true;
                  }
                  return false;

            };
            double num0 = 0.0;
            double num1 = 0.0;
            const bool is_num0 = arg_is_num_val(
                node.arguments[0],
                num0);
            const bool is_num1 = arg_is_num_val(
                node.arguments[1],
                num1);
            if (is_num0) {
                  nodes[k] = stans_own_scalar_call(
                      node.name,
                      num0,
                      a[1]);
            } else if (is_num1) {
                  nodes[k] = stans_own_scalar_call(
                      node.name,
                      a[0],
                      num1);
            } else {
                  nodes[k] = stans_own_scalar_call(
                      node.name,
                      a[0],
                      a[1]);
            }
      }
      return nodes[j].vi_.get();

}
//// (a node in the ring is there for the folding of a row only while the ring has not come round to its
//// place: the last nodes_of_the_ring sequences given; an older one left in its place, its place taken by a
//// node held by the prediction or folded with no ring write, is as gone)
inline bool node_is_in_the_ring(const ring_of_the_thread& recorded,
                                const node_of_the_ring& node,
                                const long q) {

      return node.sequence == q && q >= recorded.next - nodes_of_the_ring;

}
__attribute__((noinline, cold)) inline void sync_lean_payloads(prediction_of_a_recurrence& prediction) {

      if constexpr (true) {
            if (prediction.fast && prediction.segment != nullptr
                && prediction.row > prediction.segment->last_row + 1) {
                  prediction.segment->last_row = prediction.row - 1;
            }
      }
      if (prediction.lean_base_handle != 0) {
            const long cur_seq = sequence_of_a_handle(prediction.lean_base_handle);
            prediction.sequence = cur_seq;
            prediction.expected_next_sequence = cur_seq + prediction.n_nodes;
      }

}
inline void write_the_held_nodes_into_the_ring(prediction_of_a_recurrence& prediction,
                                               const bool evict) {

      sync_lean_payloads(prediction);
      prediction.c09_noop_fast_slot = 0;
      prediction.cols_written_in_row = 0;
      const int raw_m = nodes_held_by_the_prediction(prediction);
      const int m = raw_m < prediction.n_nodes ? raw_m : prediction.n_nodes;
      if constexpr (true) {
            if (prediction.lean_nodes > 0 && prediction.next_of_the_ring != nullptr) {
                  const long next_seq = prediction.sequence + (m > 0 ? m : 0);
                  if (*prediction.next_of_the_ring < next_seq) {
                        *prediction.next_of_the_ring = next_seq;
                  }
            }
      } else {
      if (prediction.lean_nodes > 0 && m > 0) {
            const long next_seq = prediction.sequence + m;
            if (*prediction.next_of_the_ring < next_seq) {
                  *prediction.next_of_the_ring = next_seq;
            }
      }
      }
      prediction.matched = 0;
      //// (the lean path takes no more calls of this row: ALWAYS clear lean_nodes even when m == 0,
      ////  so a miss on the first call of a predicted row [e.g. an if-branch inside a for-loop]
      ////  cannot leave lean_nodes > 0 and clobber that ring node on the next call)
      prediction.lean_nodes = 0;
      if (m <= 0) return;
      ring_of_the_thread& recorded = *prediction.ring;
      for (int k = 0; k < m; k++) {
            const long q = prediction.sequence + k;
            node_of_the_ring& node = recorded.nodes[place_in_the_ring(q)];
            if (evict && node.sequence >= recorded.first_of_the_evaluation
                && (node.made != nullptr || node.recurrence < 0)) {
                  stan::math::vari* const made_v = node.made != nullptr ? node.made : node_made_by_stan(node);
                  {
                        //// (by its place after the first of the evaluation, in a page of the storage made once)
                        stan::math::vari** const slot = place_of_a_node_made_off_the_ring(recorded, node.sequence, true);
                        if (slot != nullptr) *slot = made_v;
                  }
            }
            const pattern_of_a_recorded_node& expected = prediction.nodes[k];
            node.name = expected.name;
            node.sequence = q;
            for (int j = 0; j < 2; j++) {
                  operand_of_a_node& o = node.operands[j];
                  o.is_a_number = expected.numbers[j];
                  o.bits = 0;
                  o.number = 0.0;
                  if (expected.numbers[j]) {
                        const double* const num_col = number_column_of_an_argument_of(
                            prediction,
                            expected,
                            j);
                        if (num_col != nullptr) {
                              o.number = num_col[prediction.row];
                        } else {
                              std::memcpy(
                                  &o.number,
                                  &prediction.payloads[j][k],
                                  sizeof(double));
                        }
                  } else if (column_of_an_argument_of(
                                 prediction,
                                 expected,
                                 j) != nullptr) {
                        //// (s7j: the var of the row the ::nico::chunked_var::call took, written into the column)
                        o.bits = column_of_an_argument_of(
                            prediction,
                            expected,
                            j)[prediction.row].vi_.raw();
                  } else {
                        o.bits = prediction.payloads[j][k];
                  }
            }
            node.made = nullptr;
            node.recurrence = -1;
            node.row = -1;
            node.node = -1;
      }

}
//// (the row confirmed no more: its held nodes into the ring, every later call and write on the general path)
inline void stop_the_confirmed_row(prediction_of_a_recurrence& prediction) {

      write_the_held_nodes_into_the_ring(prediction, true);
      prediction.fast = false;
      prediction.lean_fast_outside = 0;
      prediction.lean_nodes = 0;

}
//// (the node of sequence q made a var: from the ring, from those made when the ring came round, or from the row
//// of the recurrence it was written into)
inline stan::math::vari* made_node(const long q) {

      write_the_held_nodes_into_the_ring(state_of_this_thread().recording, true);
      node_of_the_ring& node = ring_of_this_thread().nodes[place_in_the_ring(q)];
      if (node.sequence == q) {
            if (node.made == nullptr) {
                  if (node.recurrence < 0 && scalar_vec_loop_armed_of_this_chain() != 0) {
                        disarm_scalar_vec_loop();
                  }
                  node.made = node.recurrence >= 0
                                  ? node_of_a_recurrence_row(node.recurrence, node.row, node.node)
                                  : node_made_by_stan(node);
            }
            return node.made;
      }
      {
            //// (a node made when the ring came round: one read of its page)
            stan::math::vari** const slot = place_of_a_node_made_off_the_ring(ring_of_this_thread(), q, false);
            if (slot != nullptr && *slot != nullptr) return *slot;
      }
      for (long r = 0; r < state_of_this_thread().recurrences_taken; r++) {
            const recurrence_of_an_operation& rec = state_of_this_thread().recurrences[r];
            if (rec.pattern_of_row != nullptr) {
                  if (rec.n_rows_with_nodes > 0) {
                        //// (the rows that hold nodes rise with their sequences: the last one at or before q)
                        const long* const beg = rec.first_seq_of_rows_with_nodes;
                        const long* const end = beg + rec.n_rows_with_nodes;
                        const long* const it = std::upper_bound(beg, end, q);
                        if (it != beg) {
                              const long k = static_cast<long>((it - beg) - 1);
                              const long w = rec.rows_with_nodes[k];
                              const int p_idx = static_cast<int>(rec.pattern_of_row[w]);
                              if (p_idx >= 0) {
                                    const long d = q - beg[k];
                                    if (d >= 0 && d < rec.segments[p_idx].n_nodes) {
                                          return node_of_a_recurrence_row(r, w, static_cast<int>(d));
                                    }
                              }
                        }
                  }
                  continue;
            }
            for (int s = 0; s < rec.n_segments; s++) {
                  const segment_of_a_recurrence& seg = rec.segments[s];
                  const long d = q - seg.first_sequence;
                  if (seg.n_nodes == 0 || d < 0) continue;
                  const long rows = seg.stride > 0 ? d / seg.stride : 0;
                  const long j = seg.stride > 0 ? d % seg.stride : d;
                  if (rows <= seg.last_row - seg.first_row && j < seg.n_nodes) {
                        return node_of_a_recurrence_row(r, seg.first_row + rows, static_cast<int>(j));
                  }
            }
      }
      throw std::logic_error("auto-chunking: a value of a scalar call no longer held");

}
//// (the vari of a var that holds a handle, made the first time anything reads it)
inline stan::math::vari_value<double>* var_of_a_handle(const std::uintptr_t handle) {

      if ((handle & bit_of_a_node) != 0) return made_node(sequence_of_a_handle(handle));
      const long k = operation_of_a_handle(handle);
      const long i = row_of_a_handle(handle);
      state_of_the_thread& s = state_of_this_thread();
      //// (cut SR1c, r4: a row handle of an operation a flush gave back (in the pool range still held, or at or above the
      ////  pool's top before it is taken again) is a temporary of an expression made before an add inside it; its
      ////  operation was dropped, so it stops by name before it resolves, never to another operation's row)
      //// (cut XR1-P: in the probe, a row of an operation a probe flush would have given back, kept taken there, is the
      ////  read sampling would make of a given-back row: seen, and the probe runs on)
      if (__builtin_expect(c09_the_probe_of_the_process.load(std::memory_order_relaxed), 0) && k >= 0 && k < s.taken
          && s.pool[k].given_back_in_the_probe) {
            off_tls_aux().c09_xr1_seen = true;
      }
      if (k >= 0 && s.inside == 0 && !s.reverse_ran && chunking_is_on() && evaluation_runs()) {
            const off_tls_aux_tables& aux_of_the_handle = off_tls_aux();
            const bool in_the_held_pool = aux_of_the_handle.c09_held && k >= aux_of_the_handle.c09_held_pool_lo
                                          && k < aux_of_the_handle.c09_held_pool_hi;
            if (__builtin_expect(k >= s.taken || in_the_held_pool, 0)
                && c09_the_probe_of_the_process.load(std::memory_order_relaxed)) {
                  //// (cut XR1-P: in the probe every window is held and its ops kept taken, so this read is seen and
                  ////  resolves as it is; the probe reports instead of stopping)
                  off_tls_aux().c09_xr1_seen = true;
            } else if (__builtin_expect(k >= s.taken || in_the_held_pool, 0)) {
                  never_run_unchunked("a value made before a target += inside a function was read after the chunk that add closed "
                                      "(an _lp function called inside an expression)",
                                      0);
            }
      }
      if (k >= 0 && k < s.taken && s.inside == 0 && !s.reverse_ran && chunking_is_on() && evaluation_runs()) {
            operation& h = s.pool[k];
            if (i >= 0 && i < h.R && h.reads_the_nuisance_block) {
                  if (h.replay == &replay_of_arena_column_with_adjoints
                      && h.nuisance_values != nullptr && h.nuisance_gradient != nullptr) {
                        //// (cut N1': one row, not bigger than min(50, chunk_size): the one node the replay at rows
                        ////  makes for it (its gradient place zeroed first, then the node on Stan's arena), with no
                        ////  stan::math::var taken from the storage of the evaluation only to give back its vari)
                        if (!bigger_than_min_of_50_and_chunk_size(1)) {
                              const long idx = i * h.nuisance_stride;
                              zero_the_nuisance_gradient_first_written(h.nuisance_gradient + idx, 1);
                              return new nuisance_row_vari(h.nuisance_values[idx], h.nuisance_gradient + idx);
                        }
                        return replay_of_arena_column_with_adjoints_at_rows(h, &i, 1)[0].vi_.get();
                  }
                  stan::math::internal::nicostan_nuisance_block_t* const blk
                      = stan::math::internal::nicostan_nuisance_block_of_this_chain();
                  if (blk != nullptr && blk->values != nullptr) {
                        const std::size_t pos
                            = h.position
                              + static_cast<std::size_t>(i) * static_cast<std::size_t>(h.nuisance_stride);
                        if (pos < static_cast<std::size_t>(blk->size)) {
                              //// (cut TH1d: with a loop chunk open, a fresh node of the value, as the replay branch
                              ////  above makes, so no leaf of an earlier cycle is taken from the block's node table)
                              if (::nico::made_once_per_chain::this_thread_has_a_chain()
                                  && (c09_chunk_active_of_this_chain() & 1) != 0 && blk->gradient != nullptr) {
                                    zero_the_nuisance_gradient_first_written(blk->gradient + pos, 1);
                                    return new nuisance_row_vari(blk->values[pos], blk->gradient + pos);
                              }
                              return nuisance_value(pos).vi_.get();
                        }
                  }
            }
            if (i >= 0 && i < h.R && h.recurrence < 0 && !h.scans && !h.folds && !h.selects_one_row
                && h.connected_closing == nullptr && h.original < 0
                && (!h.reads_the_nuisance_block || h.replay != nullptr)) {
                  //// (whole already: the var of its row)
                  if (h.whole != nullptr) return h.whole[i].vi_.get();
                  if (h.forward == &forward_of_a_parameter_column && h.operands[0].vars != nullptr) {
                        return h.operands[0].vars[i * h.operands[0].stride].vi_.get();
                  }
                  {
                        const bool fused_active = ::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (c09_chunk_active_of_this_chain() & 2) != 0;
                        const std::uint8_t saved_flag = fused_active ? c09_chunk_active_of_this_chain() : 0;
                        if (fused_active) c09_chunk_active_of_this_chain() = 0;
                        stan::math::var zero_v;
                        operand op_o;
                        op_o.kind = held_operation;
                        op_o.operation = k;
                        op_o.rows = h.R;
                        const bool got_zero = try_zero_op_single_row_var(op_o, i, 0, zero_v);
                        if (fused_active) c09_chunk_active_of_this_chain() = saved_flag;
                        if (got_zero) {
                              return zero_v.vi_.get();
                        }
                  }
                  if (::nico::made_once_per_chain::this_thread_has_a_chain()
                      && (c09_chunk_active_of_this_chain() & 2) != 0) {
                        return vec_collapse_eval_held_row(k, i).vi_.get();
                  }
                  //// (cut TH1d: a row of an operation made before an open loop chunk is made now, in this row, by the
                  ////  tail below: a window entry or h.whole made in an earlier cycle of the chunk is no node a later
                  ////  cycle may take (XR1), and h.whole filled inside the chunk would be gone after its flush)
                  if (::nico::made_once_per_chain::this_thread_has_a_chain()
                      && (c09_chunk_active_of_this_chain() & 1) != 0
                      && k < off_tls_aux().c09_pool_at_open) {
                        const stan::math::var x = one_row_of_an_operand(operand_of_an_operation(k), i);
                        return x.vi_.get();
                  }
                  if (rows_are_cut(h.R)) {
                        const long chunk_len = std::max(1L, chunk_size_of(h.R));
                        const long b = (i / chunk_len) * chunk_len;
                        if (stan::math::var* const cached = lookup_chunk_window_entry(s.evaluations, k, b)) {
                              return cached[i - b].vi_.get();
                        }
                  }
                  //// (the third row of rows read one after the other: a loop over its rows; cut operations
                  ////  materialize strictly one chunk window [b, b + n) at a time; operations of fewer rows than
                  ////  a chunk are made whole once)
                  //// (a row read again at once keeps the count: rows i, i, i + 1, i + 1 are a run)
                  h.rows_read_as_vars_one_after_the_other
                      = i == h.last_row_read_as_a_var + 1 ? h.rows_read_as_vars_one_after_the_other + 1
                        : i == h.last_row_read_as_a_var ? h.rows_read_as_vars_one_after_the_other : 0;
                  h.last_row_read_as_a_var = i;
                  if (rows_are_cut(h.R)) {
                        if (h.rows_read_as_vars_one_after_the_other >= 2
                            && (a_closing_makes_it_whole(h) || h.forward != nullptr || h.replay != nullptr)) {
                              stan::math::vari_value<double>* const win_vi
                                  = chunk_window_var_of_operation(k, i);
                              if (win_vi != nullptr) return win_vi;
                        }
                  } else if (a_closing_makes_it_whole(h) || h.replay != nullptr) {
                        const stan::math::var* const whole
                            = whole_vars_of_the_operation(static_cast<std::uintptr_t>(k + 1));
                        return whole[i].vi_.get();
                  }
            }
      }
      const stan::math::var x = one_row_of_an_operand(operand_of_an_operation(k), i);
      return x.vi_.get();

}
//// (a scalar call on a handle: one node of the ring, its handle in the var it gives; the node in its place, of
//// this evaluation, neither read nor written, made a var first; the nodes held by the prediction written first)
__attribute__((noinline)) inline stan::math::var node_recorded_in_the_ring(const int name,
                                                               const operand_of_a_node& a,
                                                               const operand_of_a_node& b) {

      write_the_held_nodes_into_the_ring(state_of_this_thread().recording, true);
      ring_of_the_thread& recorded = ring_of_this_thread();
      if (recorded.nodes.empty()) {
            the_vector_of_the_engine_may_grow(recorded.nodes, static_cast<std::size_t>(nodes_of_the_ring), "the nodes of the ring");
      }
      if (recorded.nodes.empty()) recorded.nodes.resize(nodes_of_the_ring);
      const long q = recorded.next++;
      node_of_the_ring& node = recorded.nodes[place_in_the_ring(q)];
      if (node.sequence >= recorded.first_of_the_evaluation && (node.made != nullptr || node.recurrence < 0)) {
            stan::math::vari* const made_v = node.made != nullptr ? node.made : node_made_by_stan(node);
            {
                  //// (by its place after the first of the evaluation, in a page of the storage made once)
                  stan::math::vari** const slot = place_of_a_node_made_off_the_ring(recorded, node.sequence, true);
                  if (slot != nullptr) *slot = made_v;
            }
      }
      node.name = name;
      node.sequence = q;
      node.operands[0] = a;
      node.operands[1] = b;
      node.made = nullptr;
      node.recurrence = -1;
      node.row = -1;
      node.node = -1;
      if (__builtin_expect(scalar_vec_loop_armed_of_this_chain() != 0, 0)) {
            off_tls_aux_tables& aux = off_tls_aux();
            aux.scalar_vec_loop_nodes_since_write++;
            if (aux.scalar_vec_loop_nodes_since_write > most_nodes_of_a_row) {
                  disarm_scalar_vec_loop();
            }
      }
      return stan::math::var_value<double>(
          reinterpret_cast<stan::math::vari*>(handle_of_a_node(q)));

}
inline std::uintptr_t payload_of_a_recorded_operand(const operand_of_a_node& operand);
//// (the payload of an operand: a number's bits, else its var's)
__attribute__((always_inline)) inline std::uintptr_t payload_of_an_operand_of_a_call(const operand_of_a_node& o) {

      std::uintptr_t value = o.bits;
      if (o.is_a_number) std::memcpy(&value, &o.number, sizeof(double));
      return value;

}
//// (the row confirmed, its calls on the general path: the next node of the predicted row held, else the ring;
//// the operands taken by value, made only where this is called)
__attribute__((noinline, cold)) inline stan::math::var node_recorded_on_the_general_path(const int name,
                                                                                const operand_of_a_node a,
                                                                                const operand_of_a_node b);
//// (the row confirmed: a call that is the next node of the predicted row, at its sequence, on the operands its
//// pattern gives, takes its sequence and is held by the prediction, no ring write; any other call is recorded in
//// the ring)
//// (s7e: inlined where Stan's scalar call asks it; the ring path is a call)
//// (the lean path, inlined: the row confirmed and taken by it, the call at the place of the row the ring's next
//// sequence gives is that node when its key and its two payloads are the node's; it takes that sequence, the
//// ring's next one on, and nothing else is written. Every other call takes the general path, as before)
__attribute__((always_inline)) inline stan::math::var node_recorded(const int name,
                         const operand_of_a_node& a,
                         const operand_of_a_node& b) {

      state_of_the_thread* const state = pointer_to_the_state_of_this_chain();
      if (__builtin_expect(state != nullptr, 1)) {
            prediction_of_a_recurrence& prediction = state->recording;
            const int lean = prediction.lean_nodes;
            //// (the node the call is: the first place k of the row whose key and two payloads are the call's
            ////  and that is the ring's next sequence, the row's first on. The same node the ring's next sequence
            ////  alone gives, as before (the call is that node when that node's key and payloads are the call's),
            ////  but its sequence is the row's first plus k, not the ring's next read back: the ring's next is
            ////  only compared, so a call does not wait for the one before it to write the ring's next. Before:
            ////  q = the ring's next, m = q less the row's first, the call that node when its key and payloads
            ////  matched)
            if (lean > 0) {
                  if constexpr (true) {
                        const std::uint32_t k = static_cast<std::uint32_t>(prediction.matched);
                        if (__builtin_expect(k < static_cast<std::uint32_t>(lean), 1)) {
                              const int key = key_of_a_call(name, a.is_a_number, b.is_a_number);
                              const std::uintptr_t first_payload = payload_of_an_operand_of_a_call(a);
                              const std::uintptr_t second_payload = payload_of_an_operand_of_a_call(b);
                              if (__builtin_expect((static_cast<std::uintptr_t>(static_cast<unsigned>(prediction.keys[k] ^ key))
                                                    | (first_payload ^ prediction.payloads[0][k])
                                                    | (second_payload ^ prediction.payloads[1][k])) == 0,
                                                   1)) {
                                    const std::uintptr_t h
                                        = prediction.lean_base_handle + (static_cast<std::uintptr_t>(k) << 2);
                                    prediction.matched = static_cast<int>(k + 1u);
                                    return stan::math::var(reinterpret_cast<stan::math::vari*>(h));
                              }
                        }
                  } else {
                  long* const next = prediction.next_of_the_ring;
                  const long first = prediction.sequence;
                  const int key = key_of_a_call(name, a.is_a_number, b.is_a_number);
                  const std::uintptr_t first_payload = payload_of_an_operand_of_a_call(a);
                  const std::uintptr_t second_payload = payload_of_an_operand_of_a_call(b);
                  //// (817sh: the place this call took the last time it was made at this place of the model's
                  ////  code, tried first: each copy of this function inlined in the model has its own address of
                  ////  the label below, so its own entry of the thread's table; the scan from the row's first
                  ////  place, as before, only when that place is not this call's node, and the place it finds is
                  ////  kept. The node taken is the same: the node at the ring's next sequence)
                  const std::uintptr_t place_in_the_code
                      = reinterpret_cast<std::uintptr_t>(&&the_place_of_this_call_in_the_code);
                  unsigned char& place_tried_first = static_cast<heap_state_of_the_thread*>(state)
                        ->place_taken_at_each_place_of_the_code[
                        ((place_in_the_code >> 2) ^ (place_in_the_code >> 12)) & 1023];
            the_place_of_this_call_in_the_code:
                  {
                        const int k = place_tried_first;
                        if (k < lean && prediction.keys[k] == key
                            && ((first_payload ^ prediction.payloads[0][k])
                                | (second_payload ^ prediction.payloads[1][k])) == 0) {
                              const long q = first + k;
                              const long ring_next = *static_cast<volatile long*>(next);
                              written_on_its_own(*next, q + 1);
                              if (__builtin_expect(ring_next == q, 1)) {
                                    return stan::math::var(reinterpret_cast<stan::math::vari*>(handle_of_a_node(q)));
                              }
                              written_on_its_own(*next, ring_next);
                        }
                  }
                  for (int k = 0; k < lean; k++) {
                        if (prediction.keys[k] != key) continue;
                        if (((first_payload ^ prediction.payloads[0][k])
                             | (second_payload ^ prediction.payloads[1][k])) != 0) continue;
                        //// (the ring's next one on written first, from the row's first and k, and only then
                        ////  compared with what it was: written after the compare, the compiler takes it from the
                        ////  number read, and each call waits for the one before again; put back when it was not
                        ////  this node)
                        const long q = first + k;
                        const long ring_next = *static_cast<volatile long*>(next);
                        written_on_its_own(*next, q + 1);
                        if (__builtin_expect(ring_next == q, 1)) {
                              place_tried_first = static_cast<unsigned char>(k);
                              return stan::math::var(reinterpret_cast<stan::math::vari*>(handle_of_a_node(q)));
                        }
                        written_on_its_own(*next, ring_next);
                  }
                  }
            }
      }
      return node_recorded_on_the_general_path(name, a, b);

}
__attribute__((noinline, cold)) inline stan::math::var node_recorded_of_two_vars_general(const int name,
                                                                                         const std::uintptr_t a_bits,
                                                                                         const std::uintptr_t b_bits) {

      operand_of_a_node oa;
      oa.bits = a_bits;
      operand_of_a_node ob;
      ob.bits = b_bits;
      return node_recorded_on_the_general_path(name, oa, ob);

}
template <int Name, typename A, typename B>
__attribute__((always_inline)) inline stan::math::var node_recorded_of_scalars(const A& a,
                                                                               const B& b) {

      constexpr bool a_is_num = std::is_arithmetic<A>::value;
      constexpr bool b_is_num = std::is_arithmetic<B>::value;
      constexpr int key = static_cast<int>(static_cast<unsigned>(Name) << 2)
                          | (a_is_num ? 1 : 0) | (b_is_num ? 2 : 0);
      state_of_the_thread* const state = pointer_to_the_state_of_this_chain();
      if (__builtin_expect(state != nullptr, 1)) {
            prediction_of_a_recurrence& prediction = state->recording;
            const std::uint32_t k = static_cast<std::uint32_t>(prediction.matched);
            if (__builtin_expect(k < static_cast<std::uint32_t>(prediction.lean_nodes), 1)) {
                  std::uintptr_t first_payload = 0;
                  if constexpr (a_is_num) {
                        const double v = static_cast<double>(a);
                        std::memcpy(&first_payload, &v, sizeof(double));
                  } else {
                        first_payload = a.vi_.raw();
                  }
                  std::uintptr_t second_payload = 0;
                  if constexpr (b_is_num) {
                        const double v = static_cast<double>(b);
                        std::memcpy(&second_payload, &v, sizeof(double));
                  } else {
                        second_payload = b.vi_.raw();
                  }
                  if (__builtin_expect((static_cast<std::uintptr_t>(static_cast<unsigned>(prediction.keys[k] ^ key))
                                        | (first_payload ^ prediction.payloads[0][k])
                                        | (second_payload ^ prediction.payloads[1][k])) == 0,
                                       1)) {
                        const std::uintptr_t h
                            = prediction.lean_base_handle + (static_cast<std::uintptr_t>(k) << 2);
                        prediction.matched = static_cast<int>(k + 1u);
                        return stan::math::var(reinterpret_cast<stan::math::vari*>(h));
                  }
            }
      }
      if constexpr (a_is_num == false && b_is_num == false) {
            return node_recorded_of_two_vars_general(Name, a.vi_.raw(), b.vi_.raw());
      } else {
            operand_of_a_node oa;
            if constexpr (a_is_num) {
                  oa.is_a_number = true;
                  oa.number = static_cast<double>(a);
            } else {
                  oa.bits = a.vi_.raw();
            }
            operand_of_a_node ob;
            if constexpr (b_is_num) {
                  ob.is_a_number = true;
                  ob.number = static_cast<double>(b);
            } else {
                  ob.bits = b.vi_.raw();
            }
            return node_recorded_on_the_general_path(Name, oa, ob);
      }

}
__attribute__((noinline, cold)) inline stan::math::var node_recorded_on_the_general_path(const int name,
                                                                                const operand_of_a_node a,
                                                                                const operand_of_a_node b) {

      if (__builtin_expect(reports(), 0) && pointer_to_the_state_of_this_chain() != nullptr) {
            off_tls_aux().reported_general_scalar_calls += 1;
      }
      prediction_of_a_recurrence& prediction = state_of_this_thread().recording;
      //// (a row the lean path takes is matched there alone; here only once it no longer takes it, and then its
      ////  count is 0 and the ring is past the row's first call, so nothing of the row is held here)
      if (prediction.fast && prediction.lean_nodes == 0 && prediction.matched < prediction.n_nodes) {
            sync_lean_payloads(prediction);
            ring_of_the_thread& recorded = *prediction.ring;
            const pattern_of_a_recorded_node& expected = prediction.nodes[prediction.matched];
            if (prediction.n_nodes == 1 && !expected.numbers[0] && !expected.numbers[1]
                && expected.indices[0] >= -1 && expected.indices[1] >= -1) {
                  const long q = recorded.next;
                  const std::uintptr_t d = static_cast<std::uintptr_t>(name ^ expected.name)
                      | static_cast<std::uintptr_t>(q ^ prediction.sequence)
                      | (a.is_a_number ? 1ULL : (a.bits ^ prediction.payloads[0][0]))
                      | (b.is_a_number ? 1ULL : (b.bits ^ prediction.payloads[1][0]));
                  if (d == 0) {
                        recorded.next = q + 1;
                        prediction.matched = 1;
                        return stan::math::var(reinterpret_cast<stan::math::vari*>(handle_of_a_node(q)));
                  }
            }
            const long q = recorded.next;
            std::uintptr_t difference = static_cast<std::uintptr_t>(name ^ expected.name)
                | static_cast<std::uintptr_t>(a.is_a_number != expected.numbers[0])
                | static_cast<std::uintptr_t>(b.is_a_number != expected.numbers[1])
                | static_cast<std::uintptr_t>(q ^ (prediction.sequence + prediction.matched));
            //// (s7j: an argument that reads a column of vars made in the rows takes any var of no handle)
            const bool columns = __builtin_expect((expected.indices[0] < -1 && expected.kinds[0] == an_operand)
                                                      || (expected.indices[1] < -1
                                                          && expected.kinds[1] == an_operand), 0);
            if (!columns) {
                  difference |= (payload_of_a_recorded_operand(a) ^ prediction.payloads[0][prediction.matched])
                      | (payload_of_a_recorded_operand(b) ^ prediction.payloads[1][prediction.matched]);
            } else {
                  const auto a_var_of_the_row = [](const operand_of_a_node& o) {

                        return !o.is_a_number && o.bits != 0 && (o.bits & bit_of_a_handle) == 0;

                  };
                  stan::math::var_value<double>* const first_col = column_of_an_argument_of(
                      prediction,
                      expected,
                      0);
                  stan::math::var_value<double>* const second_col = column_of_an_argument_of(
                      prediction,
                      expected,
                      1);
                  double* const first_num_col = number_column_of_an_argument_of(
                      prediction,
                      expected,
                      0);
                  double* const second_num_col = number_column_of_an_argument_of(
                      prediction,
                      expected,
                      1);
                  const int m0 = (first_col != nullptr || first_num_col != nullptr)
                      ? static_cast<int>(-2 - expected.indices[0]) : -1;
                  const int m1 = (second_col != nullptr || second_num_col != nullptr)
                      ? static_cast<int>(-2 - expected.indices[1]) : -1;
                  if (first_col != nullptr) {
                        difference |= static_cast<std::uintptr_t>(!a_var_of_the_row(a)
                            || ((prediction.cols_written_in_row & (1U << m0)) != 0
                                && first_col[prediction.row].vi_.raw() != a.bits));
                  } else if (first_num_col != nullptr) {
                        difference |= static_cast<std::uintptr_t>(!a.is_a_number
                            || ((prediction.cols_written_in_row & (1U << m0)) != 0
                                && std::memcmp(
                                       &first_num_col[prediction.row],
                                       &a.number,
                                       sizeof(double)) != 0));
                  } else {
                        difference |= payload_of_a_recorded_operand(a)
                            ^ prediction.payloads[0][prediction.matched];
                  }
                  if (second_col != nullptr) {
                        difference |= static_cast<std::uintptr_t>(!a_var_of_the_row(b)
                            || ((prediction.cols_written_in_row & (1U << m1)) != 0
                                && second_col[prediction.row].vi_.raw() != b.bits)
                            || (first_col == second_col && a.bits != b.bits));
                  } else if (second_num_col != nullptr) {
                        difference |= static_cast<std::uintptr_t>(!b.is_a_number
                            || ((prediction.cols_written_in_row & (1U << m1)) != 0
                                && std::memcmp(
                                       &second_num_col[prediction.row],
                                       &b.number,
                                       sizeof(double)) != 0)
                            || (first_num_col == second_num_col
                                && std::memcmp(
                                       &a.number,
                                       &b.number,
                                       sizeof(double)) != 0));
                  } else {
                        difference |= payload_of_a_recorded_operand(b)
                            ^ prediction.payloads[1][prediction.matched];
                  }
                  difference |= static_cast<std::uintptr_t>(prediction.op == nullptr
                      || prediction.row >= prediction.op->R);
            }
            if (difference == 0) {
                  if (columns) {
                        stan::math::var_value<double>* const first = column_of_an_argument_of(
                            prediction,
                            expected,
                            0);
                        stan::math::var_value<double>* const second = column_of_an_argument_of(
                            prediction,
                            expected,
                            1);
                        double* const first_num = number_column_of_an_argument_of(
                            prediction,
                            expected,
                            0);
                        double* const second_num = number_column_of_an_argument_of(
                            prediction,
                            expected,
                            1);
                        if (first != nullptr) {
                              first[prediction.row]
                                  = stan::math::var_value<double>(
                                      reinterpret_cast<stan::math::vari*>(a.bits));
                              prediction.cols_written_in_row |= static_cast<std::uint16_t>(
                                  1U << (-2 - expected.indices[0]));
                        } else if (first_num != nullptr) {
                              first_num[prediction.row] = a.number;
                              prediction.cols_written_in_row |= static_cast<std::uint16_t>(
                                  1U << (-2 - expected.indices[0]));
                        }
                        if (second != nullptr) {
                              second[prediction.row]
                                  = stan::math::var_value<double>(
                                      reinterpret_cast<stan::math::vari*>(b.bits));
                              prediction.cols_written_in_row |= static_cast<std::uint16_t>(
                                  1U << (-2 - expected.indices[1]));
                        } else if (second_num != nullptr) {
                              second_num[prediction.row] = b.number;
                              prediction.cols_written_in_row |= static_cast<std::uint16_t>(
                                  1U << (-2 - expected.indices[1]));
                        }
                  }
                  recorded.next = q + 1;
                  ++prediction.matched;
                  return stan::math::var(reinterpret_cast<stan::math::vari*>(handle_of_a_node(q)));
            }
      }
      return node_recorded_in_the_ring(name, a, b);

}
//// (Stan's own value of a scalar call on numbers: of log_sum_exp, the var operand first where one is a number)
inline double value_of_a_call(const int name,
                              const double a,
                              const double b,
                              const bool a_is_a_number) {

      switch (static_cast<::nico::chunked_var::call>(name)) {
      case ::nico::chunked_var::call::of_nico_scalar_log_sum_exp:
            return ::nico::chunked_var::nico_scalar_log_sum_exp.value(a, b);
      case ::nico::chunked_var::call::of_nico_std_normal_log_qf:
            return ::nico::chunked_var::nico_scalar_std_normal_log_qf.value(a, b);
      case ::nico::chunked_var::call::of_inv_logit:
            return stan::math::inv_logit(a);
      case ::nico::chunked_var::call::of_log_inv_logit:
            return stan::math::log_inv_logit(a);
      case ::nico::chunked_var::call::of_log1m_inv_logit:
            return stan::math::log1m_inv_logit(a);
      case ::nico::chunked_var::call::of_log1m_exp:
            return stan::math::log1m_exp(a);
      case ::nico::chunked_var::call::of_exp:
            return stan::math::exp(a);
      case ::nico::chunked_var::call::of_log:
            return stan::math::log(a);
      case ::nico::chunked_var::call::of_tanh:
            return stan::math::tanh(a);
      case ::nico::chunked_var::call::of_inv_Phi:
            return stan::math::inv_Phi(a);
      case ::nico::chunked_var::call::of_std_normal_log_qf:
            return stan::math::std_normal_log_qf(a);
      case ::nico::chunked_var::call::of_ceil:
            return stan::math::ceil(a);
      case ::nico::chunked_var::call::of_floor:
            return stan::math::floor(a);
      case ::nico::chunked_var::call::of_abs:
            return stan::math::fabs(a);
      case ::nico::chunked_var::call::of_sqrt:
            return stan::math::sqrt(a);
      case ::nico::chunked_var::call::of_square:
            return stan::math::square(a);
      case ::nico::chunked_var::call::of_inv_square:
            return stan::math::inv_square(a);
      case ::nico::chunked_var::call::of_log1p:
            return stan::math::log1p(a);
      case ::nico::chunked_var::call::of_log1m:
            return stan::math::log1m(a);
      case ::nico::chunked_var::call::of_log1p_exp:
            return stan::math::log1p_exp(a);
      case ::nico::chunked_var::call::of_logit:
            return stan::math::logit(a);
      case ::nico::chunked_var::call::of_Phi:
            return stan::math::Phi(a);
      case ::nico::chunked_var::call::of_hypot:
            return stan::math::hypot(a, b);
      case ::nico::chunked_var::call::of_log_diff_exp:
            return stan::math::log_diff_exp(a, b);
      case ::nico::chunked_var::call::of_log_inv_logit_diff:
            return stan::math::log_inv_logit_diff(a, b);
      case ::nico::chunked_var::call::of_pow:
            return std::pow(a, b);
      case ::nico::chunked_var::call::of_atan2:
            return std::atan2(a, b);
      case ::nico::chunked_var::call::of_sin:
            return std::sin(a);
      case ::nico::chunked_var::call::of_cos:
            return std::cos(a);
      case ::nico::chunked_var::call::of_tan:
            return std::tan(a);
      case ::nico::chunked_var::call::of_asin:
            return std::asin(a);
      case ::nico::chunked_var::call::of_acos:
            return std::acos(a);
      case ::nico::chunked_var::call::of_atan:
            return std::atan(a);
      case ::nico::chunked_var::call::of_sinh:
            return std::sinh(a);
      case ::nico::chunked_var::call::of_cosh:
            return std::cosh(a);
      case ::nico::chunked_var::call::of_asinh:
            return std::asinh(a);
      case ::nico::chunked_var::call::of_acosh:
            return stan::math::acosh(a);
      case ::nico::chunked_var::call::of_atanh:
            return stan::math::atanh(a);
      case ::nico::chunked_var::call::of_cbrt:
            return std::cbrt(a);
      case ::nico::chunked_var::call::of_exp2:
            return std::exp2(a);
      case ::nico::chunked_var::call::of_expm1:
            return std::expm1(a);
      case ::nico::chunked_var::call::of_log2:
            return stan::math::log2(a);
      case ::nico::chunked_var::call::of_log10:
            return stan::math::log10(a);
      case ::nico::chunked_var::call::of_inv:
            return stan::math::inv(a);
      case ::nico::chunked_var::call::of_inv_sqrt:
            return stan::math::inv_sqrt(a);
      case ::nico::chunked_var::call::of_inv_cloglog:
            return stan::math::inv_cloglog(a);
      case ::nico::chunked_var::call::of_erf:
            return stan::math::erf(a);
      case ::nico::chunked_var::call::of_erfc:
            return stan::math::erfc(a);
      case ::nico::chunked_var::call::of_inv_erfc:
            return stan::math::inv_erfc(a);
      case ::nico::chunked_var::call::of_Phi_approx:
            //// (cut SB1: the value stock's rev Phi_approx makes itself, rev/fun/Phi_approx.hpp)
            return stan::math::inv_logit(0.07056 * a * (a * a) + 1.5976 * a);
      case ::nico::chunked_var::call::of_lgamma:
            return stan::math::lgamma(a);
      case ::nico::chunked_var::call::of_digamma:
            return stan::math::digamma(a);
      case ::nico::chunked_var::call::of_tgamma:
            return stan::math::tgamma(a);
      case ::nico::chunked_var::call::of_trigamma:
            return stan::math::trigamma(a);
      case ::nico::chunked_var::call::of_fmax:
            return stan::math::fmax(a, b);
      case ::nico::chunked_var::call::of_fmin:
            return stan::math::fmin(a, b);
      case ::nico::chunked_var::call::of_lmultiply:
            return stan::math::lmultiply(a, b);
      case ::nico::chunked_var::call::of_multiply_log:
            return stan::math::multiply_log(a, b);
      case ::nico::chunked_var::call::of_lbeta:
            return stan::math::lbeta(a, b);
      case ::nico::chunked_var::call::of_log_sum_exp:
            return a_is_a_number ? stan::math::log_sum_exp(b, a) : stan::math::log_sum_exp(a, b);
      case ::nico::chunked_var::call::of_add:
            return a + b;
      case ::nico::chunked_var::call::of_subtract:
            return a - b;
      case ::nico::chunked_var::call::of_multiply:
      case ::nico::chunked_var::call::of_nico_multiply:
            return a * b;
      case ::nico::chunked_var::call::of_divide:
            return a / b;
      default:
            throw std::logic_error("auto-chunking: unsupported scalar call in value_of_a_call");
      }

}
//// (Stan's own adjoints of the two operands of a scalar call, given its adjoint)
inline void adjoints_of_a_call(const int name,
                               const double a,
                               const double b,
                               const double value,
                               const bool a_is_a_number,
                               const bool b_is_a_number,
                               const double adjoint,
                               double& to_a,
                               double& to_b) {

      switch (static_cast<::nico::chunked_var::call>(name)) {
      case ::nico::chunked_var::call::of_nico_scalar_log_sum_exp:
            ::nico::chunked_var::nico_scalar_log_sum_exp.adjoints(
                a, b, value, a_is_a_number, b_is_a_number, adjoint, to_a, to_b);
            return;
      case ::nico::chunked_var::call::of_nico_std_normal_log_qf:
            ::nico::chunked_var::nico_scalar_std_normal_log_qf.adjoints(
                a, b, value, a_is_a_number, b_is_a_number, adjoint, to_a, to_b);
            return;
      case ::nico::chunked_var::call::of_inv_logit:
            to_a = values_of_inv_logit::scalar_adjoint(a, value, adjoint);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_log_inv_logit:
            to_a = values_of_log_inv_logit::scalar_adjoint(a, value, adjoint);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_log1m_inv_logit:
            to_a = values_of_log1m_inv_logit::scalar_adjoint(a, value, adjoint);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_log1m_exp:
            to_a = values_of_log1m_exp::scalar_adjoint(a, value, adjoint);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_exp:
            to_a = values_of_exp::scalar_adjoint(a, value, adjoint);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_log:
            to_a = values_of_log::scalar_adjoint(a, value, adjoint);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_tanh:
            to_a = values_of_tanh::scalar_adjoint(a, value, adjoint);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_inv_Phi:
            to_a = values_of_inv_Phi::scalar_adjoint(a, value, adjoint);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_std_normal_log_qf:
#ifdef NICOSTAN_A4_FUSED
            to_a = values_of_std_normal_log_qf::scalar_adjoint(a, value, adjoint);
            to_b = 0.0;
            return;
#else
            //// (cut ZS6: stock's std_normal_log_qf of a parameter is prim's body on its own nodes, no rev file; a
            ////  closed-form partial is that derivative by another chain: a stop by name until its literal route lands)
            //// (cut ZS6 c: ZS6's premise was wrong, stock 2.6.2 has rev/prob/std_normal_log_qf.hpp, one callback. Its own
            ////  line for one number, :24-30: vi_sign = sign(res.adj); deriv = log_p + log(res.adj vi_sign) -
            ////  NEG_LOG_SQRT_TWO_PI + 0.5 square(res.val); log_p.adj += vi_sign exp(deriv))
            {
                  const int vi_sign = stan::math::sign(adjoint);
                  const double deriv = a + std::log(adjoint * vi_sign) - stan::math::NEG_LOG_SQRT_TWO_PI
                                       + 0.5 * stan::math::square(value);
                  to_a = vi_sign * std::exp(deriv);
            }
            to_b = 0.0;
            return;
#endif
      case ::nico::chunked_var::call::of_ceil:
      case ::nico::chunked_var::call::of_floor:
            to_a = 0.0;
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_abs:
            to_a = (a > 0.0) ? adjoint : ((a < 0.0) ? -adjoint : ((a == 0.0) ? 0.0 : stan::math::NOT_A_NUMBER));
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_sqrt:
            //// (cut SQ1 b: rev/fun/sqrt.hpp :46-49, adj / (2 v) only where v != 0.0)
            to_a = value != 0.0 ? adjoint / (2.0 * value) : 0.0;
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_square:
            to_a = adjoint * 2.0 * a;
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_inv_square:
            to_a = -2.0 * adjoint / (a * a * a);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_log1p:
            to_a = adjoint / (1.0 + a);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_log1m:
            to_a = -adjoint / (1.0 - a);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_log1p_exp:
            to_a = adjoint * stan::math::inv_logit(a);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_logit:
            //// (cut SB1: rev/fun/logit.hpp's denom = 1.0 / (u - square(u)), adj * denom)
            to_a = adjoint * (1.0 / (a - a * a));
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_Phi:
            to_a = adjoint * stan::math::INV_SQRT_TWO_PI * std::exp(-0.5 * a * a);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_hypot:
            //// (cut SB1: rev/fun/hypot.hpp's adj * a / v and adj * b / v, no guard at v == 0)
            to_a = a_is_a_number ? 0.0 : adjoint * a / value;
            to_b = b_is_a_number ? 0.0 : adjoint * b / value;
            return;
      case ::nico::chunked_var::call::of_log_diff_exp:
            if (value == stan::math::NEGATIVE_INFTY && (a_is_a_number || b_is_a_number)) {
                  to_a = a_is_a_number ? 0.0
                                       : (b == stan::math::NEGATIVE_INFTY ? adjoint : adjoint * stan::math::INFTY);
                  to_b = b_is_a_number ? 0.0 : -adjoint * stan::math::INFTY;
            } else {
                  to_a = a_is_a_number ? 0.0 : -adjoint / std::expm1(b - a);
                  to_b = b_is_a_number ? 0.0 : -adjoint / std::expm1(a - b);
            }
            return;
      case ::nico::chunked_var::call::of_log_inv_logit_diff:
            to_a = a_is_a_number ? 0.0 : -adjoint * (1.0 / std::expm1(b - a) + stan::math::inv_logit(a));
            to_b = b_is_a_number ? 0.0 : -adjoint * (1.0 / std::expm1(a - b) + stan::math::inv_logit(b));
            return;
      case ::nico::chunked_var::call::of_pow:
            if (a == 0.0) {
                  to_a = 0.0;
                  to_b = 0.0;
            } else {
                  const double vi_mul = adjoint * value;
                  to_a = a_is_a_number ? 0.0 : vi_mul * b / a;
                  to_b = b_is_a_number ? 0.0 : vi_mul * std::log(a);
            }
            return;
      case ::nico::chunked_var::call::of_atan2: {
            const double denom = a * a + b * b;
            to_a = a_is_a_number ? 0.0 : adjoint * b / denom;
            to_b = b_is_a_number ? 0.0 : -adjoint * a / denom;
            return;
      }
      case ::nico::chunked_var::call::of_sin:
            to_a = adjoint * std::cos(a);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_cos:
            to_a = -adjoint * std::sin(a);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_tan:
            to_a = adjoint * (1.0 + value * value);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_asin:
            to_a = adjoint / std::sqrt(1.0 - a * a);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_acos:
            to_a = -adjoint / std::sqrt(1.0 - a * a);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_atan:
            to_a = adjoint / (1.0 + a * a);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_sinh:
            to_a = adjoint * std::cosh(a);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_cosh:
            to_a = adjoint * std::sinh(a);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_asinh:
            to_a = adjoint / std::sqrt(a * a + 1.0);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_acosh:
            to_a = adjoint / std::sqrt(a * a - 1.0);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_atanh:
            to_a = adjoint / (1.0 - a * a);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_cbrt:
            to_a = adjoint / (3.0 * value * value);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_exp2:
            to_a = adjoint * value * stan::math::LOG_TWO;
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_expm1:
            to_a = adjoint * (value + 1.0);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_log2:
            to_a = adjoint / (stan::math::LOG_TWO * a);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_log10:
            to_a = adjoint / (stan::math::LOG_TEN * a);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_inv:
            to_a = -adjoint / (a * a);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_inv_sqrt:
            to_a = -0.5 * adjoint / (a * std::sqrt(a));
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_inv_cloglog:
            to_a = adjoint * std::exp(a - std::exp(a));
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_erf:
            //// (cut SB1: rev/fun/erf.hpp, a += adj * precomp_erf, precomp_erf = TWO_OVER_SQRT_PI * std::exp(-a a))
            to_a = adjoint * (stan::math::TWO_OVER_SQRT_PI * std::exp(-a * a));
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_erfc:
            //// (cut SB1: rev/fun/erfc.hpp, a -= adj * precomp_erfc, the same precomp)
            to_a = -(adjoint * (stan::math::TWO_OVER_SQRT_PI * std::exp(-a * a)));
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_inv_erfc:
            to_a = -adjoint * std::exp(stan::math::LOG_SQRT_PI - stan::math::LOG_TWO + value * value);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_Phi_approx:
            //// (cut SB1: rev/fun/Phi_approx.hpp, adj * da, da = f (1 - f) (3.0 * 0.07056 * av_squared + 1.5976))
            to_a = adjoint * (value * (1.0 - value) * (3.0 * 0.07056 * (a * a) + 1.5976));
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_lgamma:
            to_a = adjoint * stan::math::digamma(a);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_digamma:
            to_a = adjoint * stan::math::trigamma(a);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_tgamma:
            to_a = adjoint * value * stan::math::digamma(a);
            to_b = 0.0;
            return;
      case ::nico::chunked_var::call::of_lmultiply:
      case ::nico::chunked_var::call::of_multiply_log:
            to_a = a_is_a_number ? 0.0 : adjoint * std::log(b);
            to_b = b_is_a_number ? 0.0 : adjoint * a / b;
            return;
      case ::nico::chunked_var::call::of_lbeta: {
            const double dg_ab = stan::math::digamma(a + b);
            to_a = a_is_a_number ? 0.0 : adjoint * (stan::math::digamma(a) - dg_ab);
            to_b = b_is_a_number ? 0.0 : adjoint * (stan::math::digamma(b) - dg_ab);
            return;
      }
      case ::nico::chunked_var::call::of_log_sum_exp:
            if (a_is_a_number || b_is_a_number) {
                  const double d = value == stan::math::NEGATIVE_INFTY
                                       ? adjoint
                                       : adjoint * (a_is_a_number ? stan::math::inv_logit(b - a)
                                                                  : stan::math::inv_logit(a - b));
                  to_a = a_is_a_number ? 0.0 : d;
                  to_b = b_is_a_number ? 0.0 : d;
            } else {
                  to_a = adjoint * stan::math::inv_logit(a - b);
                  to_b = adjoint * stan::math::inv_logit(b - a);
            }
            return;
      case ::nico::chunked_var::call::of_add:
            to_a = adjoint;
            to_b = adjoint;
            return;
      case ::nico::chunked_var::call::of_subtract:
            to_a = adjoint;
            to_b = -adjoint;
            return;
      case ::nico::chunked_var::call::of_multiply:
      case ::nico::chunked_var::call::of_nico_multiply:
            to_a = adjoint * b;
            to_b = adjoint * a;
            return;
      case ::nico::chunked_var::call::of_divide:
            to_a = adjoint / b;
            to_b = -(adjoint * a / (b * b));
            return;
      //// (cut FX1: stock's fmax / fmin, rev/fun/fmax.hpp :64-140, fmin.hpp :55-124, return one operand, so the adjoint
      ////  goes whole to it: both NaN, NaN to each not a number; a NaN gives b, b NaN gives a; else the form with a
      ////  number second keeps a on a tie, the other two forms keep b)
      case ::nico::chunked_var::call::of_fmax:
      case ::nico::chunked_var::call::of_fmin: {
            const bool larger = static_cast<::nico::chunked_var::call>(name) == ::nico::chunked_var::call::of_fmax;
            if (std::isnan(a) && std::isnan(b)) {
                  to_a = a_is_a_number ? 0.0 : stan::math::NOT_A_NUMBER;
                  to_b = b_is_a_number ? 0.0 : stan::math::NOT_A_NUMBER;
                  return;
            }
            bool first = false;
            if (std::isnan(a)) {
                  first = false;
            } else if (std::isnan(b)) {
                  first = true;
            } else if (b_is_a_number) {
                  first = larger ? a >= b : a <= b;
            } else {
                  first = larger ? a > b : a < b;
            }
            to_a = a_is_a_number ? 0.0 : (first ? adjoint : 0.0);
            to_b = b_is_a_number ? 0.0 : (first ? 0.0 : adjoint);
            return;
      }
      //// (cut FX1: stock's trigamma of an autodiff number is trigamma_impl on it, prim/fun/trigamma.hpp :37-60, prim's
      ////  body on its own nodes; its partial is that chain, on one new autodiff number in a nest opened and closed here,
      ////  the result's adjoint set to the incoming one and grad() over the nest only, so stock's products keep their order)
      case ::nico::chunked_var::call::of_trigamma: {
            (void)value;
            {
                  const stan::math::nested_rev_autodiff nested;
                  const inside_stans_own_body scope;
                  stan::math::var x(a);
                  stan::math::var y = stan::math::trigamma_impl(x);
                  y.vi_->adj_ = adjoint;
                  stan::math::grad();
                  to_a = x.adj();
            }
            to_b = 0.0;
            return;
      }
      default:
            throw std::logic_error("auto-chunking: unsupported scalar call in adjoints_of_a_call");
      }

}

//// A recurrence chunk by chunk: each row of a segment its calls on the row before (carried between the chunks,
//// the value before the chunk kept for its reverse), its operands' rows at the same row, ones and numbers; every
//// other row its first operand's. Its reverse in the opposite order, the adjoint of the row before carried
//// (a segment of written rows whose row reads the row before it: v[i] = f(v[i - 1], ...); one that reads none
////  (v[1] = v[1] / s) is no scan: each of its rows from its own row of the operands only)
inline bool a_row_reads_the_row_before(const segment_of_a_recurrence& seg) {

      if (seg.value.kind == the_row_before) return true;
      for (int k = 0; k < seg.n_nodes; k++) {
            if (seg.nodes[k].arguments[0].kind == the_row_before
                || seg.nodes[k].arguments[1].kind == the_row_before) return true;
      }
      return false;

}
inline bool rows_read_the_row_before(const recurrence_of_an_operation& rec) {

      for (int s = 0; s < rec.n_segments; s++) {
            if (a_row_reads_the_row_before(rec.segments[s])) return true;
      }
      return false;

}
struct kernel_of_a_recurrence {

      static bool argument_is_a_number(
          const argument_of_a_row& t,
          const operation& op) noexcept {

            if (t.kind == a_number) {
                  return true;
            }
            if (t.kind == an_operand && t.index >= 0 && t.index < op.n_operands) {
                  return !has_adjoints(op.operands[t.index]);
            }
            return false;

      }
      static double argument(const argument_of_a_row& t,
                             const operation& op,
                             const double* const* columns,
                             const long i,
                             const double before,
                             const double* nodes) {

            switch (t.kind) {
            case the_row_before:
                  return before;
            case an_operand:
                  return columns[t.index] != nullptr ? columns[t.index][i] : number_of(op.operands[t.index]);
            case a_node_before:
                  return nodes[t.index];
            default:
                  return t.number;
            }

      }
      //// (the values of a row's first n nodes)
      static void nodes_of_a_row(const segment_of_a_recurrence& seg,
                                 const operation& op,
                                 const double* const* columns,
                                 const long i,
                                 const double before,
                                 double* nodes,
                                 const int n) {

            for (int k = 0; k < n; k++) {
                  const node_of_a_row& node = seg.nodes[k];
                  const double a = argument(node.arguments[0], op, columns, i, before, nodes);
                  const double b = argument(node.arguments[1], op, columns, i, before, nodes);
                  nodes[k] = value_of_a_call(node.name, a, b, argument_is_a_number(node.arguments[0], op));
            }

      }
      //// (the values of a row's nodes; its value)
      static double row(const segment_of_a_recurrence& seg,
                        const operation& op,
                        const double* const* columns,
                        const long i,
                        const double before,
                        double* nodes) {

            nodes_of_a_row(seg, op, columns, i, before, nodes, seg.n_nodes);
            return argument(seg.value, op, columns, i, before, nodes);

      }
      static double direct_base_val(const operand& o,
                                    const long r) {

            return o.vars[r * o.stride].vi_.get()->val_;

      }
      static void add_direct_base_adj(const operand& o,
                                      const long r,
                                      const double adjoint) {

            o.vars[r * o.stride].vi_.get()->adj_ += adjoint;

      }
      static bool direct_uncovered_base(const operation& op,
                                        const recurrence_of_an_operation& rec,
                                        const long b,
                                        const long n) {

            if (op.operands[0].kind != cut_vars && op.operands[0].kind != small_vars) return false;
            if (op.rows != nullptr || !segments_in_order(rec)) return false;
            long pos = b;
            long uncovered = 0;
            for (int s = 0; s < rec.n_segments; s++) {
                  const segment_of_a_recurrence& seg = rec.segments[s];
                  if (seg.last_row < pos) continue;
                  if (seg.first_row > pos) {
                        uncovered += std::min(seg.first_row, b + n) - pos;
                        if (uncovered > 4) return false;
                  }
                  pos = std::max(pos, seg.last_row + 1);
                  if (pos >= b + n) break;
            }
            if (pos < b + n) uncovered += (b + n) - pos;
            return uncovered > 0 && uncovered <= 4;

      }
      static unsigned needed_operands_of_chunk(const operation& op,
                                               const recurrence_of_an_operation& rec,
                                               const long b,
                                               const long n,
                                               const bool direct_base) {

            unsigned needed = 0;
            const bool ordered = segments_in_order(rec);
            bool need_base = !direct_base;
            if (!direct_base && op.rows == nullptr && ordered) {
                  need_base = false;
                  long pos = b;
                  for (int s = 0; s < rec.n_segments; s++) {
                        const segment_of_a_recurrence& seg = rec.segments[s];
                        if (seg.last_row < pos) continue;
                        if (seg.first_row > pos) { need_base = true; break; }
                        pos = std::max(pos, seg.last_row + 1);
                        if (pos >= b + n) break;
                  }
                  if (pos < b + n) need_base = true;
            } else if (!direct_base && ordered) {
                  long pos = 0;
                  for (int s = 0; s < rec.n_segments; s++) {
                        const segment_of_a_recurrence& seg = rec.segments[s];
                        if (seg.first_row > pos) break;
                        pos = std::max(pos, seg.last_row + 1);
                        if (pos >= op.R) { need_base = false; break; }
                  }
            }
            if (need_base) needed |= 1U;
            for (int s = 0; s < rec.n_segments; s++) {
                  const segment_of_a_recurrence& seg = rec.segments[s];
                  if (op.rows == nullptr && rec.pattern_of_row == nullptr
                      && (seg.last_row < b || seg.first_row >= b + n)) continue;
                  const auto mark = [&](const argument_of_a_row& t) {
                        if (t.kind == an_operand && t.index >= 0) needed |= (1U << t.index);
                  };
                  mark(seg.value);
                  for (int k = 0; k < seg.n_nodes; k++) {
                        mark(seg.nodes[k].arguments[0]);
                        mark(seg.nodes[k].arguments[1]);
                  }
            }
            return needed;

      }
      static void columns_of_the_chunk(operation& op,
                                       const long b,
                                       const long n,
                                       const double** columns,
                                       const unsigned needed = ~0U) {

            for (int j = 0; j < op.n_operands; j++) {
                  columns[j] = ((needed & (1U << j)) == 0 || is_one(op.operands[j]))
                      ? nullptr : column_of(op, j, b, n, true);
            }

      }
      static void argument_of_the_chunk(const argument_of_a_row& t,
                                         const operation& op,
                                         const double* const* columns,
                                         const long begin,
                                         const long end,
                                         double* out) {

            if (t.kind == the_row_before) return;
            if (t.kind == an_operand && columns[t.index] != nullptr) {
                  values_t(out + begin, end - begin) = column_t(columns[t.index] + begin, end - begin);
            } else {
                  const double value = t.kind == a_number ? t.number : number_of(op.operands[t.index]);
                  values_t(out + begin, end - begin).setConstant(value);
            }

      }
      //// (written rows that read no row before: each row of the chunk, at any rows, a list or a slice, from its
      ////  own row of the operands; an unwritten row its first operand's)
      static int segment_of_the_row(const recurrence_of_an_operation& rec,
                                    const long r) {

            if (rec.pattern_of_row != nullptr) {
                  return (r >= 0 && r < rec.patterned_rows) ? static_cast<int>(rec.pattern_of_row[r]) : -1;
            }
            for (int s = 0; s < rec.n_segments; s++) {
                  if (rec.segments[s].first_row <= r && r <= rec.segments[s].last_row) return s;
            }
            return -1;

      }
      //// (s7: a run of rows of one segment column by column; the thread's workspace of a run, made once, grown
      ////  to the largest run)
      static double* workspace_of_a_run(const long numbers) {

            struct the_rec_workspace_of_the_chain {};
            return ::nico::made_once_per_chain::vector_of_the_chain<
                double,
                the_rec_workspace_of_the_chain>(numbers).data();

      }
      //// (which nodes of a row read the row before, themselves or through a node before them)
      static void nodes_that_read_the_row_before(const segment_of_a_recurrence& seg,
                                                 bool* depends) {

            for (int k = 0; k < seg.n_nodes; k++) {
                  depends[k] = false;
                  for (int j = 0; j < 2; j++) {
                        const argument_of_a_row& t = seg.nodes[k].arguments[j];
                        if (t.kind == the_row_before
                            || (t.kind == a_node_before && t.index < k && depends[t.index])) depends[k] = true;
                  }
            }

      }
      //// (the column of an argument over rows begin to begin + m - 1 of the chunk: an operand's own column, a
      ////  node's, the rows before, or a number or a one filled into the column given)
      static const double* column_of_an_argument(const argument_of_a_row& t,
                                                 const operation& op,
                                                 const double* const* columns,
                                                 const long begin,
                                                 const long m,
                                                 const double* before,
                                                 const double* values,
                                                 double* fill) {

            if (t.kind == the_row_before) return before;
            if (t.kind == a_node_before) return values + t.index * m;
            if (t.kind == an_operand && columns[t.index] != nullptr) return columns[t.index] + begin;
            const double number = t.kind == an_operand ? number_of(op.operands[t.index]) : t.number;
            std::fill(fill, fill + m, number);
            return fill;

      }
      static double value_of_a_call_quickly(const int name,
                                            const double a,
                                            const double c,
                                            const bool a_is_a_number) {

            switch (static_cast<::nico::chunked_var::call>(name)) {
            case ::nico::chunked_var::call::of_add:
                  return a + c;
            case ::nico::chunked_var::call::of_subtract:
                  return a - c;
            case ::nico::chunked_var::call::of_multiply:
            case ::nico::chunked_var::call::of_nico_multiply:
                  return a * c;
            default:
                  return value_of_a_call(name, a, c, a_is_a_number);
            }

      }
      //// (an argument that column_of_an_argument gives as a column filled with one number: that number, true;
      ////  false for any other, a column of its own, a node's or the rows before)
      static bool number_of_an_argument(const argument_of_a_row& t,
                                        const operation& op,
                                        const double* const* columns,
                                        double& number) {

            if (t.kind == the_row_before || t.kind == a_node_before) return false;
            if (t.kind == an_operand && columns[t.index] != nullptr) return false;
            number = t.kind == an_operand ? number_of(op.operands[t.index]) : t.number;
            return true;

      }
      //// (value_of_a_call_quickly of one number and each row of a column, the call chosen once for the column)
      static void values_of_a_call_of_a_number_and_a_column(const int name,
                                                            const double a,
                                                            const double* __restrict__ c,
                                                            const bool a_is_a_number,
                                                            double* __restrict__ out,
                                                            const long m) {

            switch (static_cast<::nico::chunked_var::call>(name)) {
            case ::nico::chunked_var::call::of_add:
                  for (long j = 0; j < m; j++) out[j] = a + c[j];
                  return;
            case ::nico::chunked_var::call::of_subtract:
                  for (long j = 0; j < m; j++) out[j] = a - c[j];
                  return;
            case ::nico::chunked_var::call::of_multiply:
            case ::nico::chunked_var::call::of_nico_multiply:
                  for (long j = 0; j < m; j++) out[j] = a * c[j];
                  return;
            default:
                  for (long j = 0; j < m; j++) out[j] = value_of_a_call(name, a, c[j], a_is_a_number);
                  return;
            }

      }
      static void values_of_a_call_on_columns(const int name,
                                              const double* a,
                                              const double* c,
                                              const bool a_is_a_number,
                                              double* out,
                                              const long m) {

            switch (static_cast<::nico::chunked_var::call>(name)) {
            case ::nico::chunked_var::call::of_add:
                  for (long j = 0; j < m; j++) out[j] = a[j] + c[j];
                  return;
            case ::nico::chunked_var::call::of_subtract:
                  for (long j = 0; j < m; j++) out[j] = a[j] - c[j];
                  return;
            case ::nico::chunked_var::call::of_multiply:
            case ::nico::chunked_var::call::of_nico_multiply:
                  for (long j = 0; j < m; j++) out[j] = a[j] * c[j];
                  return;
            case ::nico::chunked_var::call::of_log_sum_exp: {
                  if (stan_calls_chunking_only()) {
                        for (long j = 0; j < m; j++) out[j] = value_of_a_call(name, a[j], c[j], a_is_a_number);
                        return;
                  }
                  const column_t ax(a, m);
                  const column_t cx(c, m);
                  values_t y(out, m);
                  y = a_is_a_number ? cx.binaryExpr(ax, each::log_sum_exp_of_two())
                                    : ax.binaryExpr(cx, each::log_sum_exp_of_two());
                  return;
            }
            case ::nico::chunked_var::call::of_nico_log_sum_exp: {
                  const column_t ax(a, m);
                  const column_t cx(c, m);
                  values_t y(out, m);
                  y = a_is_a_number ? cx.binaryExpr(ax, each::log_sum_exp_of_two())
                                    : ax.binaryExpr(cx, each::log_sum_exp_of_two());
                  return;
            }
            default:
                  for (long j = 0; j < m; j++) out[j] = value_of_a_call(name, a[j], c[j], a_is_a_number);
                  return;
            }

      }
      static void adjoints_of_a_call_on_columns(const int name,
                                                const double* a,
                                                const double* c,
                                                const double* value,
                                                const bool a_is_a_number,
                                                const bool c_is_a_number,
                                                const double* adjoint,
                                                double* to_a,
                                                double* to_c,
                                                const long m) {

            switch (static_cast<::nico::chunked_var::call>(name)) {
            case ::nico::chunked_var::call::of_add:
                  for (long j = 0; j < m; j++) {
                        to_a[j] = adjoint[j];
                        to_c[j] = adjoint[j];
                  }
                  return;
            case ::nico::chunked_var::call::of_subtract:
                  for (long j = 0; j < m; j++) {
                        to_a[j] = adjoint[j];
                        to_c[j] = -adjoint[j];
                  }
                  return;
            case ::nico::chunked_var::call::of_multiply:
            case ::nico::chunked_var::call::of_nico_multiply:
                  for (long j = 0; j < m; j++) {
                        to_a[j] = adjoint[j] * c[j];
                        to_c[j] = adjoint[j] * a[j];
                  }
                  return;
            case ::nico::chunked_var::call::of_log_sum_exp:
            case ::nico::chunked_var::call::of_nico_log_sum_exp: {
                  const column_t ax(a, m);
                  const column_t cx(c, m);
                  const column_t adj(adjoint, m);
                  values_t va(to_a, m);
                  values_t vc(to_c, m);
                  if (a_is_a_number) {
                        vc = adj * cx.binaryExpr(ax, each::inv_logit_of_difference<true>());
                        va.setZero();
                  } else if (c_is_a_number) {
                        va = adj * ax.binaryExpr(cx, each::inv_logit_of_difference<true>());
                        vc.setZero();
                  } else {
                        va = adj * ax.binaryExpr(cx, each::inv_logit_of_difference<false>());
                        //// (cut LS2: stock's own line, bvi_->adj_ += adj_ * inv_logit(b - a), rev/fun/log_sum_exp.hpp)
                        vc = adj * cx.binaryExpr(ax, each::inv_logit_of_difference<false>());
                  }
                  return;
            }
            default:
                  for (long j = 0; j < m; j++) {
                        adjoints_of_a_call(name, a[j], c[j], value[j], a_is_a_number, c_is_a_number, adjoint[j],
                                           to_a[j],
                                           to_c[j]);
                  }
                  return;
            }

      }
      //// (rows begin to end - 1 of the chunk, all of one segment, the row before the first given: the nodes that
      ////  read no row before column by column, then per row the chain from the row before; the last row's value
      ////  returned)
      static double forward_of_a_run(const segment_of_a_recurrence& seg,
                                     const operation& op,
                                     const double* const* columns,
                                     const long begin,
                                     const long end,
                                     double before,
                                     double* y,
                                     const bool carry_only) {

            const long m = end - begin;
            const int n_nodes = seg.n_nodes;
            if constexpr (true) {
                  if (n_nodes > 0 && m > 0) {
                        struct flat_affine_term {
                              double a_s = 0.0;
                              double b_s = 0.0;
                              double b_scale = 0.0;
                              const double* b_c = nullptr;
                        };
                        struct flat_affine_table {
                              flat_affine_term n0;
                              flat_affine_term n1;
                              flat_affine_term n2;
                              flat_affine_term n3;
                              flat_affine_term n4;
                              flat_affine_term n5;
                              flat_affine_term n6;
                              flat_affine_term n7;
                              flat_affine_term& at(const int idx) {
                                    switch (idx) {
                                    case 0: return n0;
                                    case 1: return n1;
                                    case 2: return n2;
                                    case 3: return n3;
                                    case 4: return n4;
                                    case 5: return n5;
                                    case 6: return n6;
                                    default: return n7;
                                    }
                              }
                        };
                        static_assert(most_nodes_of_a_row == 8, "flat_affine_table holds 8 nodes");
                        flat_affine_table flat;
                        bool pure_flat = true;
                        const auto flat_of_arg = [&](const argument_of_a_row& t) -> flat_affine_term {
                              flat_affine_term r;
                              if (t.kind == the_row_before) {
                                    r.a_s = 1.0;
                                    return r;
                              }
                              if (t.kind == a_node_before) {
                                    return flat.at(t.index);
                              }
                              if (t.kind == an_operand && columns[t.index] != nullptr) {
                                    r.b_scale = 1.0;
                                    r.b_c = columns[t.index] + begin;
                                    return r;
                              }
                              r.b_s = t.kind == an_operand ? number_of(op.operands[t.index]) : t.number;
                              return r;
                        };
                        for (int k = 0; k < n_nodes; k++) {
                              const node_of_a_row& nd = seg.nodes[k];
                              const ::nico::chunked_var::call nm = static_cast<::nico::chunked_var::call>(nd.name);
                              const flat_affine_term x = flat_of_arg(nd.arguments[0]);
                              const flat_affine_term z = flat_of_arg(nd.arguments[1]);
                              flat_affine_term out;
                              if (nm == ::nico::chunked_var::call::of_add || nm == ::nico::chunked_var::call::of_subtract) {
                                    const double sign = (nm == ::nico::chunked_var::call::of_subtract) ? -1.0 : 1.0;
                                    out.a_s = x.a_s + sign * z.a_s;
                                    out.b_s = x.b_s + sign * z.b_s;
                                    if (x.b_c == nullptr) {
                                          out.b_c = z.b_c;
                                          out.b_scale = sign * z.b_scale;
                                    } else if (z.b_c == nullptr) {
                                          out.b_c = x.b_c;
                                          out.b_scale = x.b_scale;
                                    } else if (x.b_c == z.b_c) {
                                          out.b_c = x.b_c;
                                          out.b_scale = x.b_scale + sign * z.b_scale;
                                          if (out.b_scale == 0.0) {
                                                pure_flat = false;
                                                break;
                                          }
                                    } else {
                                          pure_flat = false;
                                          break;
                                    }
                              } else if (nm == ::nico::chunked_var::call::of_multiply
                                         || nm == ::nico::chunked_var::call::of_nico_multiply) {
                                    const bool x_const = (x.a_s == 0.0 && x.b_c == nullptr);
                                    const bool z_const = (z.a_s == 0.0 && z.b_c == nullptr);
                                    if (x_const) {
                                          if (x.b_s == 0.0 && (z.b_c != nullptr || z.a_s != 0.0)) {
                                                pure_flat = false;
                                                break;
                                          }
                                          out.a_s = x.b_s * z.a_s;
                                          out.b_s = x.b_s * z.b_s;
                                          out.b_scale = x.b_s * z.b_scale;
                                          out.b_c = z.b_c;
                                    } else if (z_const) {
                                          if (z.b_s == 0.0 && (x.b_c != nullptr || x.a_s != 0.0)) {
                                                pure_flat = false;
                                                break;
                                          }
                                          out.a_s = x.a_s * z.b_s;
                                          out.b_s = x.b_s * z.b_s;
                                          out.b_scale = x.b_scale * z.b_s;
                                          out.b_c = x.b_c;
                                    } else {
                                          pure_flat = false;
                                          break;
                                    }
                              } else if (nm == ::nico::chunked_var::call::of_divide) {
                                    if (z.a_s == 0.0 && z.b_c == nullptr && z.b_s != 0.0 && std::isfinite(z.b_s)) {
                                          out.a_s = x.a_s / z.b_s;
                                          out.b_s = x.b_s / z.b_s;
                                          out.b_scale = x.b_scale / z.b_s;
                                          out.b_c = x.b_c;
                                    } else {
                                          pure_flat = false;
                                          break;
                                    }
                              } else {
                                    pure_flat = false;
                                    break;
                              }
                              if (std::isfinite(out.a_s) == false || std::isfinite(out.b_s) == false
                                  || std::isfinite(out.b_scale) == false) {
                                    pure_flat = false;
                                    break;
                              }
                              flat.at(k) = out;
                        }
                        if (pure_flat) {
                              const flat_affine_term res = flat_of_arg(seg.value);
                              if (res.a_s != 0.0 && std::isfinite(res.a_s) && std::isfinite(res.b_s)
                                  && std::isfinite(res.b_scale)) {
                                    double* __restrict__ out_y = y + begin;
                                    const double a_val = res.a_s;
                                    const double b_off = res.b_s;
                                    if (res.b_c != nullptr) {
                                          const double b_sc = res.b_scale;
                                          const double* __restrict__ b_ptr = res.b_c;
                                          if (a_val == 1.0) {
                                                if (carry_only) {
                                                      for (long j = 0; j < m; j++) {
                                                            before = before + (b_sc * b_ptr[j] + b_off);
                                                      }
                                                } else {
                                                      for (long j = 0; j < m; j++) {
                                                            before = before + (b_sc * b_ptr[j] + b_off);
                                                            out_y[j] = before;
                                                      }
                                                }
                                          } else {
                                                const double a2 = a_val * a_val;
                                                const double a3 = a2 * a_val;
                                                const double a4 = a2 * a2;
                                                const double off03 = b_off * (1.0 + a_val + a2 + a3);
                                                if (std::isfinite(a4) && std::abs(a_val) <= 1e50 && std::isfinite(off03)) {
                                                      if (carry_only) {
                                                            long j = 0;
                                                            for (; j + 4 <= m; j = j + 4) {
                                                                  const double v0 = b_ptr[j];
                                                                  const double v1 = b_ptr[j + 1];
                                                                  const double v2 = b_ptr[j + 2];
                                                                  const double v3 = b_ptr[j + 3];
                                                                  const double c01 = a_val * v0 + v1;
                                                                  const double c23 = a_val * v2 + v3;
                                                                  const double c03 = a2 * c01 + c23;
                                                                  before = a4 * before + (b_sc * c03 + off03);
                                                            }
                                                            for (; j < m; j++) {
                                                                  before = a_val * before + (b_sc * b_ptr[j] + b_off);
                                                            }
                                                      } else {
                                                            long j = 0;
                                                            for (; j + 4 <= m; j = j + 4) {
                                                                  const double b0 = b_sc * b_ptr[j] + b_off;
                                                                  const double b1 = b_sc * b_ptr[j + 1] + b_off;
                                                                  const double b2 = b_sc * b_ptr[j + 2] + b_off;
                                                                  const double b3 = b_sc * b_ptr[j + 3] + b_off;
                                                                  const double p1 = a_val * b0 + b1;
                                                                  const double p2 = a_val * p1 + b2;
                                                                  const double p3 = a_val * p2 + b3;
                                                                  const double y0 = a_val * before + b0;
                                                                  const double y1 = a2 * before + p1;
                                                                  const double y2 = a3 * before + p2;
                                                                  const double y3 = a4 * before + p3;
                                                                  out_y[j] = y0;
                                                                  out_y[j + 1] = y1;
                                                                  out_y[j + 2] = y2;
                                                                  out_y[j + 3] = y3;
                                                                  before = y3;
                                                            }
                                                            for (; j < m; j++) {
                                                                  before = a_val * before + (b_sc * b_ptr[j] + b_off);
                                                                  out_y[j] = before;
                                                            }
                                                      }
                                                } else if (carry_only) {
                                                      for (long j = 0; j < m; j++) {
                                                            before = a_val * before + (b_sc * b_ptr[j] + b_off);
                                                      }
                                                } else {
                                                      for (long j = 0; j < m; j++) {
                                                            before = a_val * before + (b_sc * b_ptr[j] + b_off);
                                                            out_y[j] = before;
                                                      }
                                                }
                                          }
                                    } else if (carry_only) {
                                          for (long j = 0; j < m; j++) {
                                                before = a_val * before + b_off;
                                          }
                                    } else {
                                          for (long j = 0; j < m; j++) {
                                                before = a_val * before + b_off;
                                                out_y[j] = before;
                                          }
                                    }
                                    return before;
                              }
                        }
                  }
            }
            bool depends[most_nodes_of_a_row];
            nodes_that_read_the_row_before(seg, depends);
            int dep_k[most_nodes_of_a_row];
            int n_dep = 0;
            for (int k = 0; k < n_nodes; k++) {
                  if (depends[k]) dep_k[n_dep++] = k;
            }
            //// (cut WD1: the run of one recurrence shape (a 4-node affine pattern, hand-written loops) withdrawn, CHEATING 2
            ////  and not A1; every recurrence takes this general path)
            double* values = workspace_of_a_run(static_cast<long>(2 * n_nodes + 1) * m);
            double* fill = values + static_cast<long>(n_nodes) * m;
            double* slope_cols = fill + m;
            for (int k = 0; k < n_nodes; k++) {
                  if (depends[k]) continue;
                  const node_of_a_row& node = seg.nodes[k];
                  //// (the first argument's filled column read before the second's is filled: a node of two
                  ////  numbers is made a number by the recording, never a node)
                  //// (a first argument of one number: that number taken as it is, no column filled with it, and
                  ////  the call chosen once for the whole column of the second, not at each row; the same call on
                  ////  the same numbers as before. Before: its column filled, its first number read back, and the
                  ////  call chosen at each row)
                  double first_number = 0.0;
                  if (number_of_an_argument(node.arguments[0], op, columns, first_number)) {
                        const double first = first_number;
                        double* out = values + static_cast<long>(k) * m;
                        double second_number = 0.0;
                        if (number_of_an_argument(node.arguments[1], op, columns, second_number)) {
                              std::fill(out, out + m, value_of_a_call(node.name, first, second_number,
                                                                      argument_is_a_number(node.arguments[0], op)));
                        } else {
                              const double* c = column_of_an_argument(node.arguments[1], op, columns, begin, m,
                                                                      nullptr, values, fill);
                              values_of_a_call_of_a_number_and_a_column(node.name, first, c,
                                                                        argument_is_a_number(node.arguments[0], op), out,
                                                                        m);
                        }
                        continue;
                  }
                  const double* a = column_of_an_argument(node.arguments[0], op, columns, begin, m, nullptr,
                                                          values,
                                                          fill);
                  if (a == fill) {
                        const double first = fill[0];
                        const double* c = column_of_an_argument(node.arguments[1], op, columns, begin, m, nullptr,
                                                                values, fill);
                        double* out = values + static_cast<long>(k) * m;
                        if (c == fill) {
                              std::fill(out, out + m, value_of_a_call(node.name, first, fill[0],
                                                                      argument_is_a_number(node.arguments[0], op)));
                        } else {
                              for (long j = 0; j < m; j++) {
                                    out[j] = value_of_a_call_quickly(node.name, first, c[j],
                                                                     argument_is_a_number(node.arguments[0], op));
                              }
                        }
                        continue;
                  }
                  const double* c = column_of_an_argument(node.arguments[1], op, columns, begin, m, nullptr,
                                                          values,
                                                          fill);
                  values_of_a_call_on_columns(node.name, a, c, argument_is_a_number(node.arguments[0], op),
                                              values + static_cast<long>(k) * m, m);
            }
            if (n_dep > 0 && seg.value.kind == a_node_before && depends[seg.value.index]) {
                  const auto arg_depends_on_before = [&](const argument_of_a_row& t) -> bool {
                        return t.kind == the_row_before || (t.kind == a_node_before && depends[t.index]);
                  };
                  bool is_affine = true;
                  for (int k = 0; k < n_nodes; k++) {
                        if (depends[k] == false) continue;
                        const node_of_a_row& nd = seg.nodes[k];
                        const ::nico::chunked_var::call nm = static_cast<::nico::chunked_var::call>(nd.name);
                        if (nm == ::nico::chunked_var::call::of_add || nm == ::nico::chunked_var::call::of_subtract) {
                              continue;
                        }
                        if (nm == ::nico::chunked_var::call::of_multiply
                            || nm == ::nico::chunked_var::call::of_nico_multiply) {
                              if (arg_depends_on_before(nd.arguments[0]) && arg_depends_on_before(nd.arguments[1])) {
                                    is_affine = false;
                                    break;
                              }
                              continue;
                        }
                        if (nm == ::nico::chunked_var::call::of_divide) {
                              if (arg_depends_on_before(nd.arguments[1])) {
                                    is_affine = false;
                                    break;
                              }
                              continue;
                        }
                        is_affine = false;
                        break;
                  }
                  if (is_affine) {
                        struct affine_term {
                              double a_s = 0.0;
                              double b_s = 0.0;
                              const double* a_c = nullptr;
                              const double* b_c = nullptr;
                              bool a_is_c = false;
                              bool b_is_c = false;
                              bool a_nonzero = false;
                              bool b_absent = true;
                        };
                        struct affine_table {
                              affine_term n0;
                              affine_term n1;
                              affine_term n2;
                              affine_term n3;
                              affine_term n4;
                              affine_term n5;
                              affine_term n6;
                              affine_term n7;
                              affine_term& at(const int idx) {
                                    switch (idx) {
                                    case 0: return n0;
                                    case 1: return n1;
                                    case 2: return n2;
                                    case 3: return n3;
                                    case 4: return n4;
                                    case 5: return n5;
                                    case 6: return n6;
                                    default: return n7;
                                    }
                              }
                        };
                        static_assert(most_nodes_of_a_row == 8, "affine_table holds 8 nodes");
                        affine_table aff;
                        const auto combine_add_sub = [&](bool& out_is_c,
                                                         double& out_s,
                                                         const double*& out_c,
                                                         double* const out_buf,
                                                         const bool x_is_c,
                                                         const double x_s,
                                                         const double* const x_c,
                                                         const bool z_is_c,
                                                         const double z_s,
                                                         const double* const z_c,
                                                         const bool is_sub) {
                              if (x_is_c == false && z_is_c == false) {
                                    out_is_c = false;
                                    out_s = is_sub ? (x_s - z_s) : (x_s + z_s);
                                    out_c = nullptr;
                                    return;
                              }
                              out_is_c = true;
                              out_c = out_buf;
                              double* __restrict__ dst = out_buf;
                              if (x_is_c == false) {
                                    const double* __restrict__ sz = z_c;
                                    if (is_sub) {
                                          for (long j = 0; j < m; j++) dst[j] = x_s - sz[j];
                                    } else {
                                          for (long j = 0; j < m; j++) dst[j] = x_s + sz[j];
                                    }
                              } else if (z_is_c == false) {
                                    const double* __restrict__ sx = x_c;
                                    if (is_sub) {
                                          for (long j = 0; j < m; j++) dst[j] = sx[j] - z_s;
                                    } else {
                                          for (long j = 0; j < m; j++) dst[j] = sx[j] + z_s;
                                    }
                              } else {
                                    const double* __restrict__ sx = x_c;
                                    const double* __restrict__ sz = z_c;
                                    if (is_sub) {
                                          for (long j = 0; j < m; j++) dst[j] = sx[j] - sz[j];
                                    } else {
                                          for (long j = 0; j < m; j++) dst[j] = sx[j] + sz[j];
                                    }
                              }
                        };
                        const auto combine_mul_div = [&](bool& out_is_c,
                                                         double& out_s,
                                                         const double*& out_c,
                                                         double* const out_buf,
                                                         const bool x_is_c,
                                                         const double x_s,
                                                         const double* const x_c,
                                                         const bool z_is_c,
                                                         const double z_s,
                                                         const double* const z_c,
                                                         const bool is_div) {
                              if (x_is_c == false && z_is_c == false) {
                                    out_is_c = false;
                                    out_s = is_div ? (x_s / z_s) : (x_s * z_s);
                                    out_c = nullptr;
                                    return;
                              }
                              out_is_c = true;
                              out_c = out_buf;
                              double* __restrict__ dst = out_buf;
                              if (x_is_c == false) {
                                    const double* __restrict__ sz = z_c;
                                    if (is_div) {
                                          for (long j = 0; j < m; j++) dst[j] = x_s / sz[j];
                                    } else {
                                          for (long j = 0; j < m; j++) dst[j] = x_s * sz[j];
                                    }
                              } else if (z_is_c == false) {
                                    const double* __restrict__ sx = x_c;
                                    if (is_div) {
                                          for (long j = 0; j < m; j++) dst[j] = sx[j] / z_s;
                                    } else {
                                          for (long j = 0; j < m; j++) dst[j] = sx[j] * z_s;
                                    }
                              } else {
                                    const double* __restrict__ sx = x_c;
                                    const double* __restrict__ sz = z_c;
                                    if (is_div) {
                                          for (long j = 0; j < m; j++) dst[j] = sx[j] / sz[j];
                                    } else {
                                          for (long j = 0; j < m; j++) dst[j] = sx[j] * sz[j];
                                    }
                              }
                        };
                        const auto term_of_arg = [&](const argument_of_a_row& t) -> affine_term {
                              affine_term r;
                              if (t.kind == the_row_before) {
                                    r.a_s = 1.0;
                                    r.a_nonzero = true;
                                    r.b_absent = true;
                                    return r;
                              }
                              if (t.kind == a_node_before && depends[t.index]) {
                                    return aff.at(t.index);
                              }
                              r.a_nonzero = false;
                              r.b_absent = false;
                              if (t.kind == a_node_before) {
                                    r.b_is_c = true;
                                    r.b_c = values + static_cast<long>(t.index) * m;
                                    return r;
                              }
                              if (t.kind == an_operand && columns[t.index] != nullptr) {
                                    r.b_is_c = true;
                                    r.b_c = columns[t.index] + begin;
                                    return r;
                              }
                              r.b_is_c = false;
                              r.b_s = t.kind == an_operand ? number_of(op.operands[t.index]) : t.number;
                              return r;
                        };
                        for (int k = 0; k < n_nodes; k++) {
                              if (depends[k] == false) continue;
                              const node_of_a_row& nd = seg.nodes[k];
                              const ::nico::chunked_var::call nm = static_cast<::nico::chunked_var::call>(nd.name);
                              const affine_term x = term_of_arg(nd.arguments[0]);
                              const affine_term z = term_of_arg(nd.arguments[1]);
                              double* const a_buf = slope_cols + static_cast<long>(k) * m;
                              double* const b_buf = values + static_cast<long>(k) * m;
                              affine_term out;
                              if (nm == ::nico::chunked_var::call::of_add
                                  || nm == ::nico::chunked_var::call::of_subtract) {
                                    const bool is_sub = (nm == ::nico::chunked_var::call::of_subtract);
                                    out.a_nonzero = true;
                                    if (x.a_nonzero == false) {
                                          if (is_sub == false) {
                                                out.a_is_c = z.a_is_c;
                                                out.a_s = z.a_s;
                                                out.a_c = z.a_c;
                                          } else if (z.a_is_c == false) {
                                                out.a_is_c = false;
                                                out.a_s = -z.a_s;
                                          } else {
                                                out.a_is_c = true;
                                                out.a_c = a_buf;
                                                double* __restrict__ dst = a_buf;
                                                const double* __restrict__ sz = z.a_c;
                                                for (long j = 0; j < m; j++) dst[j] = -sz[j];
                                          }
                                    } else if (z.a_nonzero == false) {
                                          out.a_is_c = x.a_is_c;
                                          out.a_s = x.a_s;
                                          out.a_c = x.a_c;
                                    } else {
                                          combine_add_sub(out.a_is_c, out.a_s, out.a_c, a_buf,
                                                          x.a_is_c, x.a_s, x.a_c,
                                                          z.a_is_c, z.a_s, z.a_c, is_sub);
                                    }
                                    if (x.b_absent && z.b_absent) {
                                          out.b_absent = true;
                                    } else if (x.b_absent) {
                                          out.b_absent = false;
                                          if (is_sub == false) {
                                                out.b_is_c = z.b_is_c;
                                                out.b_s = z.b_s;
                                                out.b_c = z.b_c;
                                          } else if (z.b_is_c == false) {
                                                out.b_is_c = false;
                                                out.b_s = -z.b_s;
                                          } else {
                                                out.b_is_c = true;
                                                out.b_c = b_buf;
                                                double* __restrict__ dst = b_buf;
                                                const double* __restrict__ sz = z.b_c;
                                                for (long j = 0; j < m; j++) dst[j] = -sz[j];
                                          }
                                    } else if (z.b_absent) {
                                          out.b_absent = false;
                                          out.b_is_c = x.b_is_c;
                                          out.b_s = x.b_s;
                                          out.b_c = x.b_c;
                                    } else {
                                          out.b_absent = false;
                                          combine_add_sub(out.b_is_c, out.b_s, out.b_c, b_buf,
                                                          x.b_is_c, x.b_s, x.b_c,
                                                          z.b_is_c, z.b_s, z.b_c, is_sub);
                                    }
                              } else if (nm == ::nico::chunked_var::call::of_multiply
                                         || nm == ::nico::chunked_var::call::of_nico_multiply) {
                                    out.a_nonzero = true;
                                    if (x.a_nonzero) {
                                          combine_mul_div(out.a_is_c, out.a_s, out.a_c, a_buf,
                                                          x.a_is_c, x.a_s, x.a_c,
                                                          z.b_is_c, z.b_s, z.b_c, false);
                                          if (x.b_absent) {
                                                out.b_absent = true;
                                          } else {
                                                out.b_absent = false;
                                                combine_mul_div(out.b_is_c, out.b_s, out.b_c, b_buf,
                                                                x.b_is_c, x.b_s, x.b_c,
                                                                z.b_is_c, z.b_s, z.b_c, false);
                                          }
                                    } else {
                                          combine_mul_div(out.a_is_c, out.a_s, out.a_c, a_buf,
                                                          x.b_is_c, x.b_s, x.b_c,
                                                          z.a_is_c, z.a_s, z.a_c, false);
                                          if (z.b_absent) {
                                                out.b_absent = true;
                                          } else {
                                                out.b_absent = false;
                                                combine_mul_div(out.b_is_c, out.b_s, out.b_c, b_buf,
                                                                x.b_is_c, x.b_s, x.b_c,
                                                                z.b_is_c, z.b_s, z.b_c, false);
                                          }
                                    }
                              } else {
                                    if (z.b_is_c == false && (z.b_s == 0.0 || std::isfinite(z.b_s) == false)) {
                                          is_affine = false;
                                          break;
                                    }
                                    out.a_nonzero = true;
                                    combine_mul_div(out.a_is_c, out.a_s, out.a_c, a_buf,
                                                    x.a_is_c, x.a_s, x.a_c,
                                                    z.b_is_c, z.b_s, z.b_c, true);
                                    if (x.b_absent) {
                                          out.b_absent = true;
                                    } else {
                                          out.b_absent = false;
                                          combine_mul_div(out.b_is_c, out.b_s, out.b_c, b_buf,
                                                          x.b_is_c, x.b_s, x.b_c,
                                                          z.b_is_c, z.b_s, z.b_c, true);
                                    }
                              }
                              if ((out.a_is_c == false && std::isfinite(out.a_s) == false)
                                  || (out.b_absent == false && out.b_is_c == false && std::isfinite(out.b_s) == false)) {
                                    is_affine = false;
                                    break;
                              }
                              aff.at(k) = out;
                        }
                        if (is_affine) {
                              const affine_term& res = aff.at(seg.value.index);
                              double* __restrict__ out_y = y + begin;
                              if (res.a_is_c == false && res.b_absent == false && res.b_is_c) {
                                    const double a_val = res.a_s;
                                    const double* __restrict__ b_ptr = res.b_c;
                                    if (a_val == 1.0) {
                                          if (carry_only) {
                                                for (long j = 0; j < m; j++) {
                                                      before = before + b_ptr[j];
                                                }
                                          } else {
                                                for (long j = 0; j < m; j++) {
                                                      before = before + b_ptr[j];
                                                      out_y[j] = before;
                                                }
                                          }
                                    } else if constexpr (true) {
                                          const double a2 = a_val * a_val;
                                          const double a3 = a2 * a_val;
                                          const double a4 = a2 * a2;
                                          if (std::isfinite(a4) && std::abs(a_val) <= 1e50) {
                                                if (carry_only) {
                                                      long j = 0;
                                                      for (; j + 4 <= m; j = j + 4) {
                                                            const double b0 = b_ptr[j];
                                                            const double b1 = b_ptr[j + 1];
                                                            const double b2 = b_ptr[j + 2];
                                                            const double b3 = b_ptr[j + 3];
                                                            const double c01 = a_val * b0 + b1;
                                                            const double c23 = a_val * b2 + b3;
                                                            const double c03 = a2 * c01 + c23;
                                                            before = a4 * before + c03;
                                                      }
                                                      for (; j < m; j++) {
                                                            before = a_val * before + b_ptr[j];
                                                      }
                                                } else {
                                                      long j = 0;
                                                      for (; j + 4 <= m; j = j + 4) {
                                                            const double b0 = b_ptr[j];
                                                            const double b1 = b_ptr[j + 1];
                                                            const double b2 = b_ptr[j + 2];
                                                            const double b3 = b_ptr[j + 3];
                                                            const double p1 = a_val * b0 + b1;
                                                            const double p2 = a_val * p1 + b2;
                                                            const double p3 = a_val * p2 + b3;
                                                            const double y0 = a_val * before + b0;
                                                            const double y1 = a2 * before + p1;
                                                            const double y2 = a3 * before + p2;
                                                            const double y3 = a4 * before + p3;
                                                            out_y[j] = y0;
                                                            out_y[j + 1] = y1;
                                                            out_y[j + 2] = y2;
                                                            out_y[j + 3] = y3;
                                                            before = y3;
                                                      }
                                                      for (; j < m; j++) {
                                                            before = a_val * before + b_ptr[j];
                                                            out_y[j] = before;
                                                      }
                                                }
                                          } else if (carry_only) {
                                                for (long j = 0; j < m; j++) {
                                                      before = a_val * before + b_ptr[j];
                                                }
                                          } else {
                                                for (long j = 0; j < m; j++) {
                                                      before = a_val * before + b_ptr[j];
                                                      out_y[j] = before;
                                                }
                                          }
                                    } else {
                                          for (long j = 0; j < m; j++) {
                                                before = a_val * before + b_ptr[j];
                                                out_y[j] = before;
                                          }
                                    }
                              } else if (res.a_is_c && res.b_absent == false && res.b_is_c) {
                                    const double* __restrict__ a_ptr = res.a_c;
                                    const double* __restrict__ b_ptr = res.b_c;
                                    for (long j = 0; j < m; j++) {
                                          before = a_ptr[j] * before + b_ptr[j];
                                          out_y[j] = before;
                                    }
                              } else if (res.a_is_c == false) {
                                    const double a_val = res.a_s;
                                    const double b_val = res.b_absent ? 0.0 : res.b_s;
                                    for (long j = 0; j < m; j++) {
                                          before = a_val * before + b_val;
                                          out_y[j] = before;
                                    }
                              } else {
                                    const double* __restrict__ a_ptr = res.a_c;
                                    const double b_val = res.b_absent ? 0.0 : res.b_s;
                                    for (long j = 0; j < m; j++) {
                                          before = a_ptr[j] * before + b_val;
                                          out_y[j] = before;
                                    }
                              }
                              return before;
                        }
                  }
            }
            //// (s7b: each step of the chain one case of one switch: its call (add, subtract, multiply, any
            ////  other) times where each of its arguments is: 0 the step just before, 1 the row before, 2 a
            ////  column, 3 a number or an earlier step of the chain, through a pointer)
            struct step {

                  int code = 0;
                  int name = 0;
                  int k = 0;
                  bool a_is_a_number = false;
                  const double* a = nullptr;
                  const double* c = nullptr;

            };
            double chain[most_nodes_of_a_row] = {};
            double numbers[2 * most_nodes_of_a_row + 1] = {};
            int n_numbers = 0;
            int last = -1;
            const auto where = [&](const argument_of_a_row& t,
                                   const double*& place) -> int {

                  if (t.kind == the_row_before) return 1;
                  if (t.kind == a_node_before && depends[t.index]) {
                        if (t.index == last) return 0;
                        place = chain + t.index;
                        return 3;
                  }
                  if (t.kind == a_node_before) {
                        place = values + static_cast<long>(t.index) * m;
                        return 2;
                  }
                  if (t.kind == an_operand && columns[t.index] != nullptr) {
                        place = columns[t.index] + begin;
                        return 2;
                  }
                  numbers[n_numbers] = t.kind == an_operand ? number_of(op.operands[t.index]) : t.number;
                  place = numbers + n_numbers++;
                  return 3;

            };
            step steps[most_nodes_of_a_row];
            int n_steps = 0;
            for (int k = 0; k < n_nodes; k++) {
                  if (!depends[k]) continue;
                  step& s = steps[n_steps++];
                  const node_of_a_row& node = seg.nodes[k];
                  const ::nico::chunked_var::call name = static_cast<::nico::chunked_var::call>(node.name);
                  const int kind_of_call = name == ::nico::chunked_var::call::of_add        ? 0
                                           : name == ::nico::chunked_var::call::of_subtract ? 1
                                           : name == ::nico::chunked_var::call::of_multiply ? 2
                                                                       : 3;
                  const int ka = where(node.arguments[0], s.a);
                  const int kc = where(node.arguments[1], s.c);
                  s.code = kind_of_call * 16 + ka * 4 + kc;
                  s.name = node.name;
                  s.k = k;
                  s.a_is_a_number = argument_is_a_number(node.arguments[0], op);
                  last = k;
            }
            const double* value_place = nullptr;
            const int value_kind = where(seg.value, value_place);
            if (n_steps == 1 && value_kind == 0 && (steps[0].code == 54 || steps[0].code == 57)
                && steps[0].name == static_cast<int>(::nico::chunked_var::call::of_log_sum_exp)) {
                  const double* const x = steps[0].code == 54 ? steps[0].c : steps[0].a;
                  double* const out_y = y + begin;
#ifdef NICO_HAND_WRITTEN_SIMD
                  double* const buf_e = op.scratch.col(op.scratch.cols() - 2).data();
                  double* const buf_p = op.scratch.col(op.scratch.cols() - 1).data();
                  const long len = m;
                  double big = before;
                  double low = before;
                  for (long t = 0; t < len; t++) {
                        const double v = x[t];
                        if (v > big) big = v;
                        if (v < low) low = v;
                  }
                  if (std::isfinite(big) && std::isfinite(low) && (big - low) < 500.0) {
                        const column_t xv(x, len);
                        values_t ev(buf_e, len);
                        ev = (xv - big).exp();
                        double acc = std::exp(before - big);
                        for (long t = 0; t < len; t++) {
                              acc += buf_e[t];
                              buf_p[t] = acc;
                        }
                        const column_t pv(buf_p, len);
                        values_t yv(out_y, len);
                        yv = big + pv.log();
                        before = out_y[len - 1];
                  } else {
                        for (long t = 0; t < len; t++) {
                              before = stan::math::log_sum_exp(before, x[t]);
                              out_y[t] = before;
                        }
                  }
#else
                  //// (an A1 / A2 build: Stan's own log_sum_exp(double, double) a row, prim/fun/log_sum_exp.hpp)
                  for (long t = 0; t < m; t++) {
                        before = stan::math::log_sum_exp(before, x[t]);
                        out_y[t] = before;
                  }
#endif
                  return before;
            }
            //// (cut WD2: the twin of the 4-step shape kernel deleted (CHEATING 2); every chain runs this general loop)
            for (long j = 0; j < m; j++) {
                  double acc = 0.0;
                  for (int q = 0; q < n_steps; q++) {
                        const step& s = steps[q];
                        switch (s.code) {
                        case 0:
                              acc = acc + acc;
                              break;
                        case 1:
                              acc = acc + before;
                              break;
                        case 2:
                              acc = acc + s.c[j];
                              break;
                        case 3:
                              acc = acc + *s.c;
                              break;
                        case 4:
                              acc = before + acc;
                              break;
                        case 5:
                              acc = before + before;
                              break;
                        case 6:
                              acc = before + s.c[j];
                              break;
                        case 7:
                              acc = before + *s.c;
                              break;
                        case 8:
                              acc = s.a[j] + acc;
                              break;
                        case 9:
                              acc = s.a[j] + before;
                              break;
                        case 10:
                              acc = s.a[j] + s.c[j];
                              break;
                        case 11:
                              acc = s.a[j] + *s.c;
                              break;
                        case 12:
                              acc = *s.a + acc;
                              break;
                        case 13:
                              acc = *s.a + before;
                              break;
                        case 14:
                              acc = *s.a + s.c[j];
                              break;
                        case 15:
                              acc = *s.a + *s.c;
                              break;
                        case 16:
                              acc = acc - acc;
                              break;
                        case 17:
                              acc = acc - before;
                              break;
                        case 18:
                              acc = acc - s.c[j];
                              break;
                        case 19:
                              acc = acc - *s.c;
                              break;
                        case 20:
                              acc = before - acc;
                              break;
                        case 21:
                              acc = before - before;
                              break;
                        case 22:
                              acc = before - s.c[j];
                              break;
                        case 23:
                              acc = before - *s.c;
                              break;
                        case 24:
                              acc = s.a[j] - acc;
                              break;
                        case 25:
                              acc = s.a[j] - before;
                              break;
                        case 26:
                              acc = s.a[j] - s.c[j];
                              break;
                        case 27:
                              acc = s.a[j] - *s.c;
                              break;
                        case 28:
                              acc = *s.a - acc;
                              break;
                        case 29:
                              acc = *s.a - before;
                              break;
                        case 30:
                              acc = *s.a - s.c[j];
                              break;
                        case 31:
                              acc = *s.a - *s.c;
                              break;
                        case 32:
                              acc = acc * acc;
                              break;
                        case 33:
                              acc = acc * before;
                              break;
                        case 34:
                              acc = acc * s.c[j];
                              break;
                        case 35:
                              acc = acc * *s.c;
                              break;
                        case 36:
                              acc = before * acc;
                              break;
                        case 37:
                              acc = before * before;
                              break;
                        case 38:
                              acc = before * s.c[j];
                              break;
                        case 39:
                              acc = before * *s.c;
                              break;
                        case 40:
                              acc = s.a[j] * acc;
                              break;
                        case 41:
                              acc = s.a[j] * before;
                              break;
                        case 42:
                              acc = s.a[j] * s.c[j];
                              break;
                        case 43:
                              acc = s.a[j] * *s.c;
                              break;
                        case 44:
                              acc = *s.a * acc;
                              break;
                        case 45:
                              acc = *s.a * before;
                              break;
                        case 46:
                              acc = *s.a * s.c[j];
                              break;
                        case 47:
                              acc = *s.a * *s.c;
                              break;
                        case 48:
                              acc = value_of_a_call(s.name, acc, acc, s.a_is_a_number);
                              break;
                        case 49:
                              acc = value_of_a_call(s.name, acc, before, s.a_is_a_number);
                              break;
                        case 50:
                              acc = value_of_a_call(s.name, acc, s.c[j], s.a_is_a_number);
                              break;
                        case 51:
                              acc = value_of_a_call(s.name, acc, *s.c, s.a_is_a_number);
                              break;
                        case 52:
                              acc = value_of_a_call(s.name, before, acc, s.a_is_a_number);
                              break;
                        case 53:
                              acc = value_of_a_call(s.name, before, before, s.a_is_a_number);
                              break;
                        case 54:
                              acc = value_of_a_call(s.name, before, s.c[j], s.a_is_a_number);
                              break;
                        case 55:
                              acc = value_of_a_call(s.name, before, *s.c, s.a_is_a_number);
                              break;
                        case 56:
                              acc = value_of_a_call(s.name, s.a[j], acc, s.a_is_a_number);
                              break;
                        case 57:
                              acc = value_of_a_call(s.name, s.a[j], before, s.a_is_a_number);
                              break;
                        case 58:
                              acc = value_of_a_call(s.name, s.a[j], s.c[j], s.a_is_a_number);
                              break;
                        case 59:
                              acc = value_of_a_call(s.name, s.a[j], *s.c, s.a_is_a_number);
                              break;
                        case 60:
                              acc = value_of_a_call(s.name, *s.a, acc, s.a_is_a_number);
                              break;
                        case 61:
                              acc = value_of_a_call(s.name, *s.a, before, s.a_is_a_number);
                              break;
                        case 62:
                              acc = value_of_a_call(s.name, *s.a, s.c[j], s.a_is_a_number);
                              break;
                        case 63:
                              acc = value_of_a_call(s.name, *s.a, *s.c, s.a_is_a_number);
                              break;
                        default:
                              break;
                        }
                        chain[s.k] = acc;
                  }
                  if (value_kind == 0) {
                        before = acc;
                  } else if (value_kind == 2) {
                        before = value_place[j];
                  } else if (value_kind == 3) {
                        before = *value_place;
                  }
                  y[begin + j] = before;
            }
            return before;

      }
      struct rev_run_meta {
            bool reads_before = false;
            unsigned depends_mask = 0u;
            bool const_slope = false;
            double d_before_scalar = 0.0;
            double d2 = 0.0;
            double d3 = 0.0;
            double d4 = 0.0;
            bool horner_ok = false;
            unsigned need_val_mask = 0u;
            unsigned deferred_shift_mask = 0u;
      };
      struct rev_run_scale_table {
            double s0 = 0.0;
            double s1 = 0.0;
            double s2 = 0.0;
            double s3 = 0.0;
            double s4 = 0.0;
            double s5 = 0.0;
            double s6 = 0.0;
            double s7 = 0.0;
            double& at(const int idx) {
                  switch (idx) {
                  case 0: return s0;
                  case 1: return s1;
                  case 2: return s2;
                  case 3: return s3;
                  case 4: return s4;
                  case 5: return s5;
                  case 6: return s6;
                  default: return s7;
                  }
            }
      };
      __attribute__((noinline, cold)) static void compute_rev_run_metadata(const segment_of_a_recurrence& seg,
                                                                           const operation& op,
                                                                           const double* const* columns,
                                                                           double* const* g,
                                                                           const unsigned g_nz_mask,
                                                                           const unsigned g_scalar_mask,
                                                                           const unsigned col_mask,
                                                                           const recurrence_of_an_operation* const rev_cache_rec,
                                                                           const long rev_cache_eval_id,
                                                                           rev_run_meta& meta) {

            const int n_nodes = seg.n_nodes;
            const auto arg_needs_val = [&](const argument_of_a_row& other) {
                  return (other.kind == an_operand && g[other.index] != nullptr)
                      || other.kind == a_node_before;
            };
            meta.reads_before = a_row_reads_the_row_before(seg);
            meta.depends_mask = 0u;
            if (meta.reads_before) {
                  for (int k = 0; k < n_nodes; k++) {
                        const node_of_a_row& nd_dep = seg.nodes[k];
                        if (nd_dep.arguments[0].kind == the_row_before
                            || nd_dep.arguments[1].kind == the_row_before
                            || (nd_dep.arguments[0].kind == a_node_before && nd_dep.arguments[0].index < k
                                && ((meta.depends_mask >> nd_dep.arguments[0].index) & 1u) != 0u)
                            || (nd_dep.arguments[1].kind == a_node_before && nd_dep.arguments[1].index < k
                                && ((meta.depends_mask >> nd_dep.arguments[1].index) & 1u) != 0u)) {
                              meta.depends_mask |= (1u << k);
                        }
                  }
            }
            meta.const_slope = meta.reads_before;
            meta.d_before_scalar = 0.0;
            meta.d2 = 0.0;
            meta.d3 = 0.0;
            meta.d4 = 0.0;
            meta.horner_ok = false;
            meta.need_val_mask = 0u;
            meta.deferred_shift_mask = 0u;
            if (meta.const_slope) {
                  static_assert(most_nodes_of_a_row == 8, "rev_run_scale_table holds 8 nodes");
                  rev_run_scale_table slope;
                  const auto arg_is_dep = [&](const argument_of_a_row& t) {
                        return t.kind == the_row_before
                               || (t.kind == a_node_before && ((meta.depends_mask >> t.index) & 1u) != 0u);
                  };
                  const auto arg_slope = [&](const argument_of_a_row& t) {
                        return t.kind == the_row_before
                            ? 1.0
                            : (t.kind == a_node_before && ((meta.depends_mask >> t.index) & 1u) != 0u
                                   ? slope.at(t.index) : 0.0);
                  };
                  const auto arg_scalar = [&](const argument_of_a_row& t, double& out_val) {
                        if (t.kind == a_number) { out_val = t.number; return true; }
                        if (t.kind == an_operand && is_one(op.operands[t.index])) {
                              out_val = number_of(op.operands[t.index]);
                              return true;
                        }
                        return false;
                  };
                  int dependent_multiplies = 0;
                  for (int k = 0; k < n_nodes; k++) {
                        if (((meta.depends_mask >> k) & 1u) == 0u) { slope.at(k) = 0.0; continue; }
                        const node_of_a_row& nd = seg.nodes[k];
                        const ::nico::chunked_var::call nm = static_cast<::nico::chunked_var::call>(nd.name);
                        const bool both_dependent = arg_is_dep(nd.arguments[0]) && arg_is_dep(nd.arguments[1]);
                        if ((nm == ::nico::chunked_var::call::of_add || nm == ::nico::chunked_var::call::of_subtract)
                            && both_dependent) {
                              meta.const_slope = false;
                              break;
                        }
                        if (nm == ::nico::chunked_var::call::of_multiply) {
                              dependent_multiplies = dependent_multiplies + 1;
                              if (dependent_multiplies > 1) {
                                    meta.const_slope = false;
                                    break;
                              }
                        }
                        if (nm == ::nico::chunked_var::call::of_add) {
                              slope.at(k) = arg_slope(nd.arguments[0]) + arg_slope(nd.arguments[1]);
                        } else if (nm == ::nico::chunked_var::call::of_subtract) {
                              slope.at(k) = arg_slope(nd.arguments[0]) - arg_slope(nd.arguments[1]);
                        } else if (nm == ::nico::chunked_var::call::of_multiply) {
                              const bool d0 = arg_is_dep(nd.arguments[0]);
                              const bool d1 = arg_is_dep(nd.arguments[1]);
                              double sv = 0.0;
                              if (d0 && d1) {
                                    meta.const_slope = false;
                                    break;
                              } else if (d0 && arg_scalar(nd.arguments[1], sv)) {
                                    slope.at(k) = arg_slope(nd.arguments[0]) * sv;
                              } else if (d1 && arg_scalar(nd.arguments[0], sv)) {
                                    slope.at(k) = sv * arg_slope(nd.arguments[1]);
                              } else {
                                    meta.const_slope = false;
                                    break;
                              }
                        } else {
                              meta.const_slope = false;
                              break;
                        }
                  }
                  if (meta.const_slope) {
                        meta.d_before_scalar = seg.value.kind == the_row_before
                            ? 1.0
                            : (seg.value.kind == a_node_before && ((meta.depends_mask >> seg.value.index) & 1u) != 0u
                                   ? slope.at(seg.value.index)
                                   : 0.0);
                        if (std::isfinite(meta.d_before_scalar) == false) meta.const_slope = false;
                  }
            }
            if (meta.const_slope) {
                  for (int k = n_nodes - 1; k >= 0; k--) {
                        const node_of_a_row& nd = seg.nodes[k];
                        const ::nico::chunked_var::call nm = static_cast<::nico::chunked_var::call>(nd.name);
                        if (nm == ::nico::chunked_var::call::of_add || nm == ::nico::chunked_var::call::of_subtract) continue;
                        if (nm == ::nico::chunked_var::call::of_multiply) {
                              if (nd.arguments[0].kind == a_node_before
                                  && arg_needs_val(nd.arguments[1])) {
                                    meta.need_val_mask |= (1u << nd.arguments[0].index);
                              }
                              if (nd.arguments[1].kind == a_node_before
                                  && arg_needs_val(nd.arguments[0])) {
                                    meta.need_val_mask |= (1u << nd.arguments[1].index);
                              }
                              continue;
                        }
                        meta.need_val_mask |= (1u << k);
                        if (nd.arguments[0].kind == a_node_before) meta.need_val_mask |= (1u << nd.arguments[0].index);
                        if (nd.arguments[1].kind == a_node_before) meta.need_val_mask |= (1u << nd.arguments[1].index);
                  }
                  for (int k = n_nodes - 1; k >= 0; k--) {
                        if (((meta.need_val_mask >> k) & 1u) == 0u) continue;
                        const node_of_a_row& nd = seg.nodes[k];
                        if (nd.arguments[0].kind == a_node_before) meta.need_val_mask |= (1u << nd.arguments[0].index);
                        if (nd.arguments[1].kind == a_node_before) meta.need_val_mask |= (1u << nd.arguments[1].index);
                  }
                  for (int k = 0; k < n_nodes; k++) {
                        if (((meta.need_val_mask >> k) & 1u) == 0u) continue;
                        const node_of_a_row& nd = seg.nodes[k];
                        const ::nico::chunked_var::call nm = static_cast<::nico::chunked_var::call>(nd.name);
                        if (nm != ::nico::chunked_var::call::of_add && nm != ::nico::chunked_var::call::of_subtract) {
                              continue;
                        }
                        const auto is_direct_col = [&](const argument_of_a_row& t) -> bool {
                              return t.kind == the_row_before
                                     || (t.kind == an_operand && columns[t.index] != nullptr);
                        };
                        double dummy_c = 0.0;
                        const bool c0_s1 = is_direct_col(nd.arguments[0])
                                           && number_of_an_argument(nd.arguments[1], op, columns, dummy_c);
                        const bool s0_c1 = number_of_an_argument(nd.arguments[0], op, columns, dummy_c)
                                           && is_direct_col(nd.arguments[1]);
                        if (c0_s1 == false && s0_c1 == false) continue;
                        bool can_defer = true;
                        for (int j = k + 1; j < n_nodes && can_defer; j++) {
                              const node_of_a_row& u = seg.nodes[j];
                              const bool u0_k = (u.arguments[0].kind == a_node_before && u.arguments[0].index == k);
                              const bool u1_k = (u.arguments[1].kind == a_node_before && u.arguments[1].index == k);
                              if (u0_k == false && u1_k == false) continue;
                              const ::nico::chunked_var::call unm = static_cast<::nico::chunked_var::call>(u.name);
                              if (unm == ::nico::chunked_var::call::of_add || unm == ::nico::chunked_var::call::of_subtract) {
                                    if (((meta.need_val_mask >> j) & 1u) != 0u) can_defer = false;
                              } else if (unm == ::nico::chunked_var::call::of_multiply) {
                                    if (u0_k && u1_k) {
                                          can_defer = false;
                                    } else if (u0_k && arg_needs_val(u.arguments[1])) {
                                          if (u.arguments[1].kind != an_operand
                                              || (g_scalar_mask & (1u << u.arguments[1].index)) == 0u) {
                                                can_defer = false;
                                          }
                                    } else if (u1_k && arg_needs_val(u.arguments[0])) {
                                          if (u.arguments[0].kind != an_operand
                                              || (g_scalar_mask & (1u << u.arguments[0].index)) == 0u) {
                                                can_defer = false;
                                          }
                                    }
                                    if (((meta.need_val_mask >> j) & 1u) != 0u) can_defer = false;
                              } else {
                                    can_defer = false;
                              }
                        }
                        if (can_defer) {
                              meta.deferred_shift_mask |= (1u << k);
                              meta.need_val_mask &= ~(1u << k);
                        }
                  }
                  meta.d2 = meta.d_before_scalar * meta.d_before_scalar;
                  meta.d3 = meta.d2 * meta.d_before_scalar;
                  meta.d4 = meta.d2 * meta.d2;
                  meta.horner_ok = std::isfinite(meta.d4) && std::abs(meta.d_before_scalar) <= 1e50;
            } else {
                  meta.need_val_mask = (1u << n_nodes) - 1u;
            }
            if (rev_cache_rec != nullptr) {
                  rev_cache_rec->rev_run_cache_eval = rev_cache_eval_id;
                  rev_cache_rec->rev_run_cache_op = static_cast<const void*>(&op);
                  rev_cache_rec->rev_run_cache_seg = static_cast<const void*>(&seg);
                  rev_cache_rec->rev_run_cache_g_nz_mask = g_nz_mask;
                  rev_cache_rec->rev_run_cache_g_scalar_mask = g_scalar_mask;
                  rev_cache_rec->rev_run_cache_col_mask = col_mask;
                  rev_cache_rec->rev_run_cache_reads_before = meta.reads_before;
                  rev_cache_rec->rev_run_cache_depends_mask = meta.depends_mask;
                  rev_cache_rec->rev_run_cache_const_slope = meta.const_slope;
                  rev_cache_rec->rev_run_cache_horner_ok = meta.horner_ok;
                  rev_cache_rec->rev_run_cache_d_before = meta.d_before_scalar;
                  rev_cache_rec->rev_run_cache_d2 = meta.d2;
                  rev_cache_rec->rev_run_cache_d3 = meta.d3;
                  rev_cache_rec->rev_run_cache_d4 = meta.d4;
                  rev_cache_rec->rev_run_cache_need_val_mask = meta.need_val_mask;
                  rev_cache_rec->rev_run_cache_deferred_shift_mask = meta.deferred_shift_mask;
                  rev_cache_rec->rev_run_cache_valid = true;
            }

      }
      template <int NA, int ND>
      __attribute__((noinline)) static double run_const_slope_single_pass(const double* __restrict__ own,
                                                                          const double* __restrict__ y_cur,
                                                                          const double before0,
                                                                          const long m,
                                                                          double carry,
                                                                          const double d,
                                                                          const double d2,
                                                                          const double d3,
                                                                          const double d4,
                                                                          double* __restrict__ ax0,
                                                                          const double asc0,
                                                                          double* __restrict__ ax1,
                                                                          const double asc1,
                                                                          const double* __restrict__ dc0,
                                                                          const bool db0,
                                                                          const double* __restrict__ dc1,
                                                                          const bool db1,
                                                                          double& out_sum_a,
                                                                          double& out_dot0,
                                                                          double& out_dot1) {

            (void)y_cur;
            (void)before0;
            (void)ax0;
            (void)asc0;
            (void)ax1;
            (void)asc1;
            (void)dc0;
            (void)db0;
            (void)dc1;
            (void)db1;
            double sum_a = 0.0;
            double dot0 = 0.0;
            double dot1 = 0.0;
            const double* __restrict__ p0 = (ND >= 1) ? (db0 ? y_cur : dc0) : nullptr;
            const double* __restrict__ p1 = (ND >= 2) ? (db1 ? y_cur : dc1) : nullptr;
            long i = m - 1;
            long j0 = (ND >= 1) ? (i - (db0 ? 1L : 0L)) : 0L;
            long j1 = (ND >= 2) ? (i - (db1 ? 1L : 0L)) : 0L;
            for (; i >= 4; i = i - 4) {
                  const double o0 = own[i];
                  const double o1 = own[i - 1];
                  const double o2 = own[i - 2];
                  const double o3 = own[i - 3];
                  const double q1 = d * o0 + o1;
                  const double q2 = d * q1 + o2;
                  const double q3 = d * q2 + o3;
                  const double a0 = o0 + carry;
                  const double a1 = q1 + d * carry;
                  const double a2 = q2 + d2 * carry;
                  const double a3 = q3 + d3 * carry;
                  sum_a = sum_a + ((a0 + a1) + (a2 + a3));
                  if constexpr (NA >= 1) {
                        ax0[i] = ax0[i] + asc0 * a0;
                        ax0[i - 1] = ax0[i - 1] + asc0 * a1;
                        ax0[i - 2] = ax0[i - 2] + asc0 * a2;
                        ax0[i - 3] = ax0[i - 3] + asc0 * a3;
                  }
                  if constexpr (NA >= 2) {
                        ax1[i] = ax1[i] + asc1 * a0;
                        ax1[i - 1] = ax1[i - 1] + asc1 * a1;
                        ax1[i - 2] = ax1[i - 2] + asc1 * a2;
                        ax1[i - 3] = ax1[i - 3] + asc1 * a3;
                  }
                  if constexpr (ND >= 1) {
                        dot0 = dot0 + ((a0 * p0[j0] + a1 * p0[j0 - 1]) + (a2 * p0[j0 - 2] + a3 * p0[j0 - 3]));
                        j0 = j0 - 4;
                  }
                  if constexpr (ND >= 2) {
                        dot1 = dot1 + ((a0 * p1[j1] + a1 * p1[j1 - 1]) + (a2 * p1[j1 - 2] + a3 * p1[j1 - 3]));
                        j1 = j1 - 4;
                  }
                  carry = d * q3 + d4 * carry;
            }
            for (; i >= 0; i--) {
                  const double adjoint = own[i] + carry;
                  sum_a = sum_a + adjoint;
                  if constexpr (NA >= 1) ax0[i] = ax0[i] + asc0 * adjoint;
                  if constexpr (NA >= 2) ax1[i] = ax1[i] + asc1 * adjoint;
                  if constexpr (ND >= 1) {
                        const double v0 = db0 ? (i > 0 ? y_cur[i - 1] : before0) : dc0[i];
                        dot0 = dot0 + adjoint * v0;
                  }
                  if constexpr (ND >= 2) {
                        const double v1 = db1 ? (i > 0 ? y_cur[i - 1] : before0) : dc1[i];
                        dot1 = dot1 + adjoint * v1;
                  }
                  carry = adjoint * d;
            }
            out_sum_a = sum_a;
            out_dot0 = dot0;
            out_dot1 = dot1;
            return carry;

      }
      __attribute__((noinline, cold)) static double reverse_of_a_run_general(const segment_of_a_recurrence& seg,
                                                                             const operation& op,
                                                                             const double* const* columns,
                                                                             double* const* g,
                                                                             const double* y,
                                                                             const double before_the_chunk,
                                                                             const long first,
                                                                             const long last,
                                                                             double carry,
                                                                             const unsigned g_scalar_mask,
                                                                             const rev_run_meta& meta) {

            const long m = last - first + 1;
            const int n_nodes = seg.n_nodes;
            //// (the columns: the rows before, two filled, the nodes' values, the nodes' derivatives then
            ////  adjoints, the rows' derivatives, the rows' adjoints, two of adjoints to the arguments, ones,
            ////  zeros)
            double* const ws_run = workspace_of_a_run(static_cast<long>(2 * n_nodes + 9) * m);
            double* before = nullptr;
            double* fill_a = nullptr;
            double* fill_c = nullptr;
            double* values = nullptr;
            double* second = nullptr;
            double* derivative = nullptr;
            double* a = nullptr;
            double* to_a = nullptr;
            double* to_c = nullptr;
            double* ones = nullptr;
            double* zeros = nullptr;
            if constexpr (true) {
                  a = ws_run;
                  before = a + m;
                  values = before + m;
                  second = values + static_cast<long>(n_nodes) * m;
                  fill_a = second + static_cast<long>(n_nodes) * m;
                  fill_c = fill_a + m;
                  derivative = fill_c + m;
                  to_a = derivative + m;
                  to_c = to_a + m;
                  ones = to_c + m;
                  zeros = ones + m;
            } else {
            before = ws_run;
            fill_a = before + m;
            fill_c = fill_a + m;
            values = fill_c + m;
            second = values + static_cast<long>(n_nodes) * m;
            derivative = second + static_cast<long>(n_nodes) * m;
            a = derivative + m;
            to_a = a + m;
            to_c = to_a + m;
            ones = to_c + m;
            zeros = ones + m;
            }
            bool before_filled = false;
            const auto ensure_before = [&]() __attribute__((always_inline)) {
                  if (before_filled) return;
                  before[0] = first > 0 ? y[first - 1] : before_the_chunk;
                  if (m > 1) std::copy(y + first, y + last, before + 1);
                  before_filled = true;
            };
            if constexpr (false) {
            before[0] = first > 0 ? y[first - 1] : before_the_chunk;
            if (m > 1) std::copy(y + first, y + last, before + 1);
            }
            const double* own = op.written ? op.adjoints.data() + first : nullptr;
            if (n_nodes == 1 && seg.value.kind == a_node_before && seg.value.index == 0) {
                  const node_of_a_row& node = seg.nodes[0];
                  const bool dep0 = node.arguments[0].kind == the_row_before;
                  const bool dep1 = node.arguments[1].kind == the_row_before;
                  if (dep0 != dep1) {
                        ensure_before();
                        const double* xv = column_of_an_argument(node.arguments[0], op, columns, first, m,
                                                                 before, y + first, fill_a);
                        const double* cv = column_of_an_argument(node.arguments[1], op, columns, first, m,
                                                                 before, y + first, fill_c);
                        std::fill(ones, ones + m, 1.0);
                        adjoints_of_a_call_on_columns(node.name, xv, cv, y + first,
                                                      argument_is_a_number(node.arguments[0], op),
                                                      argument_is_a_number(node.arguments[1], op), ones, to_a, to_c, m);
                        const double* const d_before = dep0 ? to_a : to_c;
                        for (long i = m - 1; i >= 0; i--) {
                              const double adjoint = (own != nullptr ? own[i] : 0.0) + carry;
                              a[i] = adjoint;
                              carry = adjoint * d_before[i];
                        }
                        if (node.arguments[0].kind == an_operand && g[node.arguments[0].index] != nullptr) {
                              const int idx0 = node.arguments[0].index;
                              if ((g_scalar_mask & (1u << idx0)) != 0u) {
                                    double s = 0.0;
                                    for (long i = 0; i < m; i++) s += a[i] * to_a[i];
                                    g[idx0][0] += s;
                              } else {
                                    values_t out(g[idx0] + first, m);
                                    out += column_t(a, m) * column_t(to_a, m);
                              }
                        }
                        if (node.arguments[1].kind == an_operand && g[node.arguments[1].index] != nullptr) {
                              const int idx1 = node.arguments[1].index;
                              if ((g_scalar_mask & (1u << idx1)) != 0u) {
                                    double s = 0.0;
                                    for (long i = 0; i < m; i++) s += a[i] * to_c[i];
                                    g[idx1][0] += s;
                              } else {
                                    values_t out(g[idx1] + first, m);
                                    out += column_t(a, m) * column_t(to_c, m);
                              }
                        }
                        return carry;
                  }
            }
            const bool reads_before = meta.reads_before;
            const unsigned depends_mask = meta.depends_mask;
            const bool const_slope = meta.const_slope;
            const double d_before_scalar = meta.d_before_scalar;
            const double d2_cached = meta.d2;
            const double d3_cached = meta.d3;
            const double d4_cached = meta.d4;
            const bool horner_ok_cached = meta.horner_ok;
            const unsigned need_val_mask = meta.need_val_mask;
            const unsigned deferred_shift_mask = meta.deferred_shift_mask;
            const auto arg_needs_val = [&](const argument_of_a_row& other) {
                  return (other.kind == an_operand && g[other.index] != nullptr)
                      || other.kind == a_node_before;
            };
            if (need_val_mask != 0u) for (int k = 0; k < n_nodes; k++) {
                  if (((need_val_mask >> k) & 1u) == 0u) continue;
                  const node_of_a_row& node = seg.nodes[k];
                  if (node.arguments[0].kind == the_row_before || node.arguments[1].kind == the_row_before) {
                        ensure_before();
                  }
                  double* const out_k = values + static_cast<long>(k) * m;
                  double num0 = 0.0;
                  double num1 = 0.0;
                  if (number_of_an_argument(node.arguments[0], op, columns, num0)) {
                        if (number_of_an_argument(node.arguments[1], op, columns, num1)) {
                              std::fill(out_k, out_k + m,
                                        value_of_a_call(node.name, num0, num1, argument_is_a_number(node.arguments[0], op)));
                        } else {
                              const double* c = column_of_an_argument(node.arguments[1], op, columns, first, m, before,
                                                                      values, fill_c);
                              values_of_a_call_of_a_number_and_a_column(node.name, num0, c,
                                                                        argument_is_a_number(node.arguments[0], op), out_k, m);
                        }
                        continue;
                  }
                  const double* x = column_of_an_argument(node.arguments[0], op, columns, first, m, before,
                                                          values, fill_a);
                  if (number_of_an_argument(node.arguments[1], op, columns, num1)) {
                        const ::nico::chunked_var::call nm = static_cast<::nico::chunked_var::call>(node.name);
                        if (nm == ::nico::chunked_var::call::of_add) {
                              double* __restrict__ dst = out_k;
                              const double* __restrict__ sx = x;
                              for (long j = 0; j < m; j++) dst[j] = sx[j] + num1;
                              continue;
                        }
                        if (nm == ::nico::chunked_var::call::of_subtract) {
                              double* __restrict__ dst = out_k;
                              const double* __restrict__ sx = x;
                              for (long j = 0; j < m; j++) dst[j] = sx[j] - num1;
                              continue;
                        }
                        if (nm == ::nico::chunked_var::call::of_multiply || nm == ::nico::chunked_var::call::of_nico_multiply) {
                              double* __restrict__ dst = out_k;
                              const double* __restrict__ sx = x;
                              for (long j = 0; j < m; j++) dst[j] = sx[j] * num1;
                              continue;
                        }
                  }
                  const double* c = column_of_an_argument(node.arguments[1], op, columns, first, m, before,
                                                          values, fill_c);
                  values_of_a_call_on_columns(node.name, x, c, argument_is_a_number(node.arguments[0], op), out_k, m);
            }
            double sum_a = 0.0;
            bool has_sum_a = false;
            if (const_slope) {
                  if constexpr (true) {
                        if (own != nullptr) {
                              const double d = d_before_scalar;
                              const double d2 = d2_cached;
                              const double d3 = d3_cached;
                              const double d4 = d4_cached;
                              if (horner_ok_cached) {
                                    long i = m - 1;
                                    for (; i >= 3; i = i - 4) {
                                          const double o0 = own[i];
                                          const double o1 = own[i - 1];
                                          const double o2 = own[i - 2];
                                          const double o3 = own[i - 3];
                                          const double q1 = d * o0 + o1;
                                          const double q2 = d * q1 + o2;
                                          const double q3 = d * q2 + o3;
                                          const double a0 = o0 + carry;
                                          const double a1 = q1 + d * carry;
                                          const double a2 = q2 + d2 * carry;
                                          const double a3 = q3 + d3 * carry;
                                          a[i] = a0;
                                          a[i - 1] = a1;
                                          a[i - 2] = a2;
                                          a[i - 3] = a3;
                                          sum_a = sum_a + ((a0 + a1) + (a2 + a3));
                                          carry = d * q3 + d4 * carry;
                                    }
                                    for (; i >= 0; i--) {
                                          const double adjoint = own[i] + carry;
                                          a[i] = adjoint;
                                          sum_a = sum_a + adjoint;
                                          carry = adjoint * d;
                                    }
                                    has_sum_a = true;
                              } else {
                                    for (long i = m - 1; i >= 0; i--) {
                                          const double adjoint = own[i] + carry;
                                          a[i] = adjoint;
                                          sum_a = sum_a + adjoint;
                                          carry = adjoint * d;
                                    }
                                    has_sum_a = true;
                              }
                        } else {
                              for (long i = m - 1; i >= 0; i--) {
                                    const double adjoint = carry;
                                    a[i] = adjoint;
                                    sum_a = sum_a + adjoint;
                                    carry = adjoint * d_before_scalar;
                              }
                              has_sum_a = true;
                        }
                  } else {
                  for (long i = m - 1; i >= 0; i--) {
                        const double adjoint = (own != nullptr ? own[i] : 0.0) + carry;
                        a[i] = adjoint;
                        carry = adjoint * d_before_scalar;
                  }
                  }
            } else if (reads_before) {
                  ensure_before();
                  std::fill(ones, ones + m, 1.0);
                  std::fill(zeros, zeros + m, 0.0);
                  for (int k = 0; k < n_nodes; k++) {
                        if (((depends_mask >> k) & 1u) == 0u) continue;
                        const node_of_a_row& node = seg.nodes[k];
                        const double* x = column_of_an_argument(node.arguments[0], op, columns, first, m, before,
                                                                values, fill_a);
                        const double* c = column_of_an_argument(node.arguments[1], op, columns, first, m, before,
                                                                values, fill_c);
                        adjoints_of_a_call_on_columns(node.name, x, c, values + static_cast<long>(k) * m,
                                                      argument_is_a_number(node.arguments[0], op),
                                                      argument_is_a_number(node.arguments[1], op), ones, to_a, to_c, m);
                        double* d = second + static_cast<long>(k) * m;
                        std::fill(d, d + m, 0.0);
                        for (int j = 0; j < 2; j++) {
                              const argument_of_a_row& t = node.arguments[j];
                              const double* partial = j == 0 ? to_a : to_c;
                              if (t.kind == the_row_before) {
                                    for (long i = 0; i < m; i++) d[i] += partial[i];
                              } else if (t.kind == a_node_before && ((depends_mask >> t.index) & 1u) != 0u) {
                                    const double* e = second + static_cast<long>(t.index) * m;
                                    for (long i = 0; i < m; i++) d[i] += partial[i] * e[i];
                              }
                        }
                  }
                  const double* d_src = zeros;
                  if (seg.value.kind == the_row_before) {
                        d_src = ones;
                  } else if (seg.value.kind == a_node_before && ((depends_mask >> seg.value.index) & 1u) != 0u) {
                        d_src = second + static_cast<long>(seg.value.index) * m;
                  }
                  std::copy(d_src, d_src + m, derivative);
                  for (long i = m - 1; i >= 0; i--) {
                        const double adjoint = (own != nullptr ? own[i] : 0.0) + carry;
                        a[i] = adjoint;
                        carry = adjoint * derivative[i];
                  }
            } else {
                  for (long i = m - 1; i >= 0; i--) {
                        a[i] = (own != nullptr ? own[i] : 0.0) + carry;
                        carry = 0.0;
                  }
            }
            //// (the nodes' adjoints, then the operands': the row before's are in the carry;
            ////  each node's adjoint aliases an immutable source column until a second writer materialises it into
            ////  second, avoiding both zero-filling second and copying unchanged adjoints through add/subtract nodes)
            const double* node_adj[most_nodes_of_a_row] = {};
            bool node_adj_in_second[most_nodes_of_a_row] = {};
            if constexpr (true) {
                  struct scale_table {
                        double s0 = 1.0;
                        double s1 = 1.0;
                        double s2 = 1.0;
                        double s3 = 1.0;
                        double s4 = 1.0;
                        double s5 = 1.0;
                        double s6 = 1.0;
                        double s7 = 1.0;
                        double& at(const int idx) {
                              switch (idx) {
                              case 0: return s0;
                              case 1: return s1;
                              case 2: return s2;
                              case 3: return s3;
                              case 4: return s4;
                              case 5: return s5;
                              case 6: return s6;
                              default: return s7;
                              }
                        }
                  };
                  static_assert(most_nodes_of_a_row == 8, "scale_table holds 8 nodes");
                  scale_table node_adj_scale;
                  const auto add_into_sc = [&](double* __restrict__ out, const double* __restrict__ src)
                      __attribute__((always_inline)) {
                        for (long i = 0; i < m; i++) out[i] = out[i] + src[i];
                  };
                  const auto give_scaled_stable = [&](const argument_of_a_row& t, const double* d, const double sc)
                      __attribute__((always_inline)) {
                        if (t.kind == an_operand) {
                              if (g[t.index] == nullptr) return;
                              if ((g_scalar_mask & (1u << t.index)) != 0u) {
                                    if (has_sum_a && d == a) {
                                          g[t.index][0] = g[t.index][0] + sc * sum_a;
                                          return;
                                    }
                                    double s = 0.0;
                                    for (long i = 0; i < m; i++) s = s + d[i];
                                    g[t.index][0] = g[t.index][0] + sc * s;
                                    return;
                              }
                              double* __restrict__ out = g[t.index] + first;
                              const double* __restrict__ src = d;
                              if (sc == 1.0) {
                                    for (long i = 0; i < m; i++) out[i] = out[i] + src[i];
                              } else if (sc == -1.0) {
                                    for (long i = 0; i < m; i++) out[i] = out[i] - src[i];
                              } else {
                                    for (long i = 0; i < m; i++) out[i] = out[i] + sc * src[i];
                              }
                        } else if (t.kind == a_node_before) {
                              const int idx = t.index;
                              if (node_adj[idx] == nullptr) {
                                    node_adj[idx] = d;
                                    node_adj_scale.at(idx) = sc;
                              } else if (node_adj_in_second[idx] == false) {
                                    double* __restrict__ out = second + static_cast<long>(idx) * m;
                                    const double* __restrict__ prev = node_adj[idx];
                                    const double* __restrict__ src = d;
                                    const double prev_sc = node_adj_scale.at(idx);
                                    for (long i = 0; i < m; i++) out[i] = prev_sc * prev[i] + sc * src[i];
                                    node_adj[idx] = out;
                                    node_adj_in_second[idx] = true;
                                    node_adj_scale.at(idx) = 1.0;
                              } else {
                                    double* __restrict__ out = second + static_cast<long>(idx) * m;
                                    const double* __restrict__ src = d;
                                    if (sc == 1.0) {
                                          for (long i = 0; i < m; i++) out[i] = out[i] + src[i];
                                    } else if (sc == -1.0) {
                                          for (long i = 0; i < m; i++) out[i] = out[i] - src[i];
                                    } else {
                                          for (long i = 0; i < m; i++) out[i] = out[i] + sc * src[i];
                                    }
                              }
                        }
                  };
                  const auto give_transient_sc = [&](const argument_of_a_row& t, const double* d)
                      __attribute__((always_inline)) {
                        if (t.kind == an_operand) {
                              if (g[t.index] == nullptr) return;
                              if ((g_scalar_mask & (1u << t.index)) != 0u) {
                                    double s = 0.0;
                                    for (long i = 0; i < m; i++) s = s + d[i];
                                    g[t.index][0] = g[t.index][0] + s;
                                    return;
                              }
                              add_into_sc(g[t.index] + first, d);
                        } else if (t.kind == a_node_before) {
                              const int idx = t.index;
                              double* __restrict__ out = second + static_cast<long>(idx) * m;
                              if (node_adj[idx] == nullptr) {
                                    std::memcpy(out, d, static_cast<std::size_t>(m) * sizeof(double));
                                    node_adj[idx] = out;
                                    node_adj_in_second[idx] = true;
                                    node_adj_scale.at(idx) = 1.0;
                              } else if (node_adj_in_second[idx] == false) {
                                    const double* __restrict__ prev = node_adj[idx];
                                    const double* __restrict__ src = d;
                                    const double prev_sc = node_adj_scale.at(idx);
                                    for (long i = 0; i < m; i++) out[i] = prev_sc * prev[i] + src[i];
                                    node_adj[idx] = out;
                                    node_adj_in_second[idx] = true;
                                    node_adj_scale.at(idx) = 1.0;
                              } else {
                                    add_into_sc(out, d);
                              }
                        }
                  };
                  const auto give_mul_sc = [&](const argument_of_a_row& target,
                                               const argument_of_a_row& other,
                                               const double* __restrict__ adj_k,
                                               const double sc_k,
                                               double* fill_buf) __attribute__((always_inline)) {
                        double sv = 0.0;
                        const bool is_num = number_of_an_argument(other, op, columns, sv);
                        if (is_num) {
                              give_scaled_stable(target, adj_k, sc_k * sv);
                              return;
                        }
                        if constexpr (true) {
                              if (other.kind == a_node_before && (deferred_shift_mask & (1u << other.index)) != 0u) {
                                    if (g[target.index] == nullptr) return;
                                    const node_of_a_row& sn = seg.nodes[other.index];
                                    const bool is_sub = (static_cast<::nico::chunked_var::call>(sn.name)
                                                         == ::nico::chunked_var::call::of_subtract);
                                    double scalar_c = 0.0;
                                    const bool a0_is_num = number_of_an_argument(sn.arguments[0], op, columns, scalar_c);
                                    const argument_of_a_row& col_arg = a0_is_num ? sn.arguments[1] : sn.arguments[0];
                                    if (a0_is_num == false) {
                                          (void)number_of_an_argument(sn.arguments[1], op, columns, scalar_c);
                                    }
                                    const double sign_col = (a0_is_num && is_sub) ? -1.0 : 1.0;
                                    const double sign_c = (a0_is_num == false && is_sub) ? -1.0 : 1.0;
                                    double dot_col = 0.0;
                                    if (col_arg.kind == the_row_before) {
                                          if (m > 0) {
                                                const double b0 = first > 0 ? y[first - 1] : before_the_chunk;
                                                dot_col = adj_k[0] * b0;
                                                const double* __restrict__ yp = y + first;
                                                for (long j = 1; j < m; j++) dot_col = dot_col + adj_k[j] * yp[j - 1];
                                          }
                                    } else {
                                          const double* __restrict__ cp = columns[col_arg.index] + first;
                                          for (long j = 0; j < m; j++) dot_col = dot_col + adj_k[j] * cp[j];
                                    }
                                    double sum_adj = 0.0;
                                    if (has_sum_a && adj_k == a) {
                                          sum_adj = sum_a;
                                    } else {
                                          for (long j = 0; j < m; j++) sum_adj = sum_adj + adj_k[j];
                                    }
                                    g[target.index][0] = g[target.index][0]
                                        + sc_k * (sign_col * dot_col + (sign_c * scalar_c) * sum_adj);
                                    return;
                              }
                              if (other.kind == the_row_before && target.kind == an_operand
                                  && (g_scalar_mask & (1u << target.index)) != 0u) {
                                    if (g[target.index] == nullptr) return;
                                    double dot_b = 0.0;
                                    if (m > 0) {
                                          const double b0 = first > 0 ? y[first - 1] : before_the_chunk;
                                          dot_b = adj_k[0] * b0;
                                          const double* __restrict__ yp = y + first;
                                          for (long j = 1; j < m; j++) dot_b = dot_b + adj_k[j] * yp[j - 1];
                                    }
                                    g[target.index][0] = g[target.index][0] + sc_k * dot_b;
                                    return;
                              }
                              if (other.kind == the_row_before) ensure_before();
                        }
                        const double* ocol = column_of_an_argument(other, op, columns, first, m, before, values, fill_buf);
                        if (target.kind == an_operand) {
                              if (g[target.index] == nullptr) return;
                              if ((g_scalar_mask & (1u << target.index)) != 0u) {
                                    double s = 0.0;
                                    const double* __restrict__ oc = ocol;
                                    for (long j = 0; j < m; j++) s = s + adj_k[j] * oc[j];
                                    g[target.index][0] = g[target.index][0] + sc_k * s;
                                    return;
                              }
                              double* out = g[target.index] + first;
                              if (out != ocol) {
                                    double* __restrict__ dst = out;
                                    const double* __restrict__ oc = ocol;
                                    if (sc_k == 1.0) {
                                          for (long j = 0; j < m; j++) dst[j] = dst[j] + adj_k[j] * oc[j];
                                    } else {
                                          for (long j = 0; j < m; j++) dst[j] = dst[j] + (sc_k * adj_k[j]) * oc[j];
                                    }
                              } else if (sc_k == 1.0) {
                                    for (long j = 0; j < m; j++) out[j] = out[j] + adj_k[j] * ocol[j];
                              } else {
                                    for (long j = 0; j < m; j++) out[j] = out[j] + (sc_k * adj_k[j]) * ocol[j];
                              }
                        } else if (target.kind == a_node_before) {
                              const int idx = target.index;
                              double* __restrict__ out = second + static_cast<long>(idx) * m;
                              const double* __restrict__ oc = ocol;
                              if (node_adj[idx] == nullptr) {
                                    if (sc_k == 1.0) {
                                          for (long j = 0; j < m; j++) out[j] = adj_k[j] * oc[j];
                                    } else {
                                          for (long j = 0; j < m; j++) out[j] = (sc_k * adj_k[j]) * oc[j];
                                    }
                                    node_adj[idx] = out;
                                    node_adj_in_second[idx] = true;
                                    node_adj_scale.at(idx) = 1.0;
                              } else if (node_adj_in_second[idx] == false) {
                                    const double* __restrict__ prev = node_adj[idx];
                                    const double prev_sc = node_adj_scale.at(idx);
                                    for (long j = 0; j < m; j++) out[j] = prev_sc * prev[j] + (sc_k * adj_k[j]) * oc[j];
                                    node_adj[idx] = out;
                                    node_adj_in_second[idx] = true;
                                    node_adj_scale.at(idx) = 1.0;
                              } else if (sc_k == 1.0) {
                                    for (long j = 0; j < m; j++) out[j] = out[j] + adj_k[j] * oc[j];
                              } else {
                                    for (long j = 0; j < m; j++) out[j] = out[j] + (sc_k * adj_k[j]) * oc[j];
                              }
                        }
                  };
                  give_scaled_stable(seg.value, a, 1.0);
                  for (int k = n_nodes - 1; k >= 0; k--) {
                        const double* const adj_k = node_adj[k];
                        if (adj_k == nullptr) continue;
                        const double sc_k = node_adj_scale.at(k);
                        const node_of_a_row& node = seg.nodes[k];
                        if (node.name == static_cast<int>(::nico::chunked_var::call::of_add)) {
                              give_scaled_stable(node.arguments[0], adj_k, sc_k);
                              give_scaled_stable(node.arguments[1], adj_k, sc_k);
                              continue;
                        }
                        if (node.name == static_cast<int>(::nico::chunked_var::call::of_subtract)) {
                              give_scaled_stable(node.arguments[0], adj_k, sc_k);
                              give_scaled_stable(node.arguments[1], adj_k, -sc_k);
                              continue;
                        }
                        if (const_slope && node.name == static_cast<int>(::nico::chunked_var::call::of_multiply)) {
                              if constexpr (true) {
                                    if (node.arguments[0].kind == an_operand && node.arguments[1].kind == an_operand) {
                                          const int i0 = node.arguments[0].index;
                                          const int i1 = node.arguments[1].index;
                                          const bool s0 = ((g_scalar_mask & (1u << i0)) != 0u) && g[i0] != nullptr;
                                          const bool s1 = ((g_scalar_mask & (1u << i1)) != 0u) && g[i1] != nullptr;
                                          if (s0 != s1) {
                                                const int s_idx = s0 ? i0 : i1;
                                                const int v_idx = s0 ? i1 : i0;
                                                if (columns[v_idx] != nullptr && g[v_idx] != nullptr
                                                    && (g_scalar_mask & (1u << v_idx)) == 0u
                                                    && (g[v_idx] + first) != (columns[v_idx] + first)) {
                                                      const double* __restrict__ vc = columns[v_idx] + first;
                                                      double* __restrict__ vg = g[v_idx] + first;
                                                      const double sc_sv = sc_k * number_of(op.operands[s_idx]);
                                                      double dot_v = 0.0;
                                                      for (long j = 0; j < m; j++) {
                                                            const double aj = adj_k[j];
                                                            dot_v = dot_v + aj * vc[j];
                                                            vg[j] = vg[j] + sc_sv * aj;
                                                      }
                                                      g[s_idx][0] = g[s_idx][0] + sc_k * dot_v;
                                                      continue;
                                                }
                                          }
                                    }
                              }
                              if (arg_needs_val(node.arguments[0])) {
                                    give_mul_sc(node.arguments[0], node.arguments[1], adj_k, sc_k, fill_c);
                              }
                              if (arg_needs_val(node.arguments[1])) {
                                    give_mul_sc(node.arguments[1], node.arguments[0], adj_k, sc_k, fill_a);
                              }
                              continue;
                        }
                        if (node.arguments[0].kind == the_row_before || node.arguments[1].kind == the_row_before) {
                              ensure_before();
                        }
                        const double* adj_in = adj_k;
                        if (sc_k != 1.0) {
                              for (long j = 0; j < m; j++) derivative[j] = sc_k * adj_k[j];
                              adj_in = derivative;
                        }
                        const double* x = column_of_an_argument(node.arguments[0], op, columns, first, m, before,
                                                                values,
                                                                fill_a);
                        const double* c = column_of_an_argument(node.arguments[1], op, columns, first, m, before,
                                                                values,
                                                                fill_c);
                        adjoints_of_a_call_on_columns(node.name, x, c, values + static_cast<long>(k) * m,
                                                      argument_is_a_number(node.arguments[0], op),
                                                      argument_is_a_number(node.arguments[1], op),
                                                      adj_in, to_a, to_c, m);
                        give_transient_sc(node.arguments[0], to_a);
                        give_transient_sc(node.arguments[1], to_c);
                  }
                  return carry;
            }

      }
      static double reverse_of_a_run(const segment_of_a_recurrence& seg,
                                     const operation& op,
                                     const double* const* columns,
                                     double* const* g,
                                     const double* y,
                                     const double before_the_chunk,
                                     const long first,
                                     const long last,
                                     double carry,
                                     const unsigned g_scalar_mask,
                                     const recurrence_of_an_operation* const rev_cache_rec,
                                     const long rev_cache_eval_id) {

            const long m = last - first + 1;
            const int n_nodes = seg.n_nodes;
            unsigned g_nz_mask = 0u;
            unsigned col_mask = 0u;
            bool rev_run_hit = false;
            if (rev_cache_rec != nullptr) {
                  for (int j = 0; j < op.n_operands; j++) {
                        if (g[j] != nullptr) g_nz_mask |= (1u << j);
                        if (columns[j] != nullptr) col_mask |= (1u << j);
                  }
                  rev_run_hit = (rev_cache_rec->rev_run_cache_valid
                                 && rev_cache_rec->rev_run_cache_eval == rev_cache_eval_id
                                 && rev_cache_rec->rev_run_cache_op == static_cast<const void*>(&op)
                                 && rev_cache_rec->rev_run_cache_seg == static_cast<const void*>(&seg)
                                 && rev_cache_rec->rev_run_cache_g_nz_mask == g_nz_mask
                                 && rev_cache_rec->rev_run_cache_g_scalar_mask == g_scalar_mask
                                 && rev_cache_rec->rev_run_cache_col_mask == col_mask);
            }
            rev_run_meta meta;
            if (__builtin_expect(rev_run_hit, 1)) {
                  meta.reads_before = rev_cache_rec->rev_run_cache_reads_before;
                  meta.depends_mask = rev_cache_rec->rev_run_cache_depends_mask;
                  meta.const_slope = rev_cache_rec->rev_run_cache_const_slope;
                  meta.d_before_scalar = rev_cache_rec->rev_run_cache_d_before;
                  meta.d2 = rev_cache_rec->rev_run_cache_d2;
                  meta.d3 = rev_cache_rec->rev_run_cache_d3;
                  meta.d4 = rev_cache_rec->rev_run_cache_d4;
                  meta.horner_ok = rev_cache_rec->rev_run_cache_horner_ok;
                  meta.need_val_mask = rev_cache_rec->rev_run_cache_need_val_mask;
                  meta.deferred_shift_mask = rev_cache_rec->rev_run_cache_deferred_shift_mask;
            } else {
                  compute_rev_run_metadata(seg, op, columns, g, g_nz_mask, g_scalar_mask, col_mask,
                                           rev_cache_rec, rev_cache_eval_id, meta);
            }
            const double* const own = op.written ? (op.adjoints.data() + first) : nullptr;
            if (__builtin_expect(meta.const_slope && meta.need_val_mask == 0u && own != nullptr
                                 && meta.horner_ok && m > 0 && seg.value.kind == a_node_before
                                 && seg.value.index >= 0 && seg.value.index < n_nodes, 1)) {
                  rev_run_scale_table node_scale;
                  unsigned node_active = (1u << seg.value.index);
                  node_scale.at(seg.value.index) = 1.0;
                  double* sum_dst0 = nullptr;
                  double* sum_dst1 = nullptr;
                  double* sum_dst2 = nullptr;
                  double* sum_dst3 = nullptr;
                  double sum_sc0 = 0.0;
                  double sum_sc1 = 0.0;
                  double sum_sc2 = 0.0;
                  double sum_sc3 = 0.0;
                  int n_sum = 0;
                  double* ax_dst0 = nullptr;
                  double* ax_dst1 = nullptr;
                  double ax_sc0 = 0.0;
                  double ax_sc1 = 0.0;
                  int n_axpy = 0;
                  double* dot_dst0 = nullptr;
                  double* dot_dst1 = nullptr;
                  const double* dot_col0 = nullptr;
                  const double* dot_col1 = nullptr;
                  double dot_sc0 = 0.0;
                  double dot_sc1 = 0.0;
                  bool dot_bef0 = false;
                  bool dot_bef1 = false;
                  int n_dot = 0;
                  const auto add_sum = [&](double* const dst, const double sc) -> bool {
                        if (n_sum >= 1 && sum_dst0 == dst) { sum_sc0 = sum_sc0 + sc; return true; }
                        if (n_sum >= 2 && sum_dst1 == dst) { sum_sc1 = sum_sc1 + sc; return true; }
                        if (n_sum >= 3 && sum_dst2 == dst) { sum_sc2 = sum_sc2 + sc; return true; }
                        if (n_sum >= 4 && sum_dst3 == dst) { sum_sc3 = sum_sc3 + sc; return true; }
                        if (n_sum == 0) { sum_dst0 = dst; sum_sc0 = sc; n_sum = 1; return true; }
                        if (n_sum == 1) { sum_dst1 = dst; sum_sc1 = sc; n_sum = 2; return true; }
                        if (n_sum == 2) { sum_dst2 = dst; sum_sc2 = sc; n_sum = 3; return true; }
                        if (n_sum == 3) { sum_dst3 = dst; sum_sc3 = sc; n_sum = 4; return true; }
                        return false;
                  };
                  const auto add_axpy = [&](double* const dst, const double sc) -> bool {
                        if (n_axpy >= 1 && ax_dst0 == dst) { ax_sc0 = ax_sc0 + sc; return true; }
                        if (n_axpy >= 2 && ax_dst1 == dst) { ax_sc1 = ax_sc1 + sc; return true; }
                        if (n_axpy == 0) { ax_dst0 = dst; ax_sc0 = sc; n_axpy = 1; return true; }
                        if (n_axpy == 1) { ax_dst1 = dst; ax_sc1 = sc; n_axpy = 2; return true; }
                        return false;
                  };
                  const auto add_dot = [&](double* const dst,
                                           const double* const col,
                                           const double sc,
                                           const bool is_bef) -> bool {
                        if (n_dot == 0) {
                              dot_dst0 = dst;
                              dot_col0 = col;
                              dot_sc0 = sc;
                              dot_bef0 = is_bef;
                              n_dot = 1;
                              return true;
                        }
                        if (n_dot == 1) {
                              dot_dst1 = dst;
                              dot_col1 = col;
                              dot_sc1 = sc;
                              dot_bef1 = is_bef;
                              n_dot = 2;
                              return true;
                        }
                        return false;
                  };
                  const auto propagate_arg = [&](const argument_of_a_row& t, const double sc) -> bool {
                        if (t.kind == a_node_before) {
                              const int idx = t.index;
                              if (idx < 0 || idx >= n_nodes) return false;
                              if (((node_active >> idx) & 1u) == 0u) {
                                    node_active |= (1u << idx);
                                    node_scale.at(idx) = sc;
                              } else {
                                    node_scale.at(idx) = node_scale.at(idx) + sc;
                              }
                              return true;
                        }
                        if (t.kind == an_operand) {
                              if (g[t.index] == nullptr) return true;
                              if (((g_scalar_mask >> t.index) & 1u) != 0u) {
                                    return add_sum(g[t.index], sc);
                              }
                              return add_axpy(g[t.index] + first, sc);
                        }
                        if (t.kind == the_row_before || t.kind == a_number) return true;
                        return false;
                  };
                  const auto arg_needs_val = [&](const argument_of_a_row& other) {
                        return (other.kind == an_operand && g[other.index] != nullptr)
                            || other.kind == a_node_before;
                  };
                  bool plan_ok = true;
                  for (int k = n_nodes - 1; k >= 0; k--) {
                        if (((node_active >> k) & 1u) == 0u) continue;
                        const double sc_k = node_scale.at(k);
                        const node_of_a_row& node = seg.nodes[k];
                        const int nm = node.name;
                        if (nm == static_cast<int>(::nico::chunked_var::call::of_add)) {
                              if (propagate_arg(node.arguments[0], sc_k) == false
                                  || propagate_arg(node.arguments[1], sc_k) == false) {
                                    plan_ok = false;
                                    break;
                              }
                              continue;
                        }
                        if (nm == static_cast<int>(::nico::chunked_var::call::of_subtract)) {
                              if (propagate_arg(node.arguments[0], sc_k) == false
                                  || propagate_arg(node.arguments[1], -sc_k) == false) {
                                    plan_ok = false;
                                    break;
                              }
                              continue;
                        }
                        if (nm == static_cast<int>(::nico::chunked_var::call::of_multiply)) {
                              const auto handle_mul_side = [&](const argument_of_a_row& target,
                                                               const argument_of_a_row& other) -> bool {
                                    if (arg_needs_val(target) == false) return true;
                                    double sv = 0.0;
                                    if (number_of_an_argument(other, op, columns, sv)) {
                                          return propagate_arg(target, sc_k * sv);
                                    }
                                    if (other.kind == a_node_before
                                        && ((meta.deferred_shift_mask >> other.index) & 1u) != 0u) {
                                          if (target.kind != an_operand
                                              || ((g_scalar_mask >> target.index) & 1u) == 0u) {
                                                return false;
                                          }
                                          const node_of_a_row& sn = seg.nodes[other.index];
                                          const bool is_sub = (static_cast<::nico::chunked_var::call>(sn.name)
                                                               == ::nico::chunked_var::call::of_subtract);
                                          double scalar_c = 0.0;
                                          const bool a0_is_num = number_of_an_argument(sn.arguments[0], op, columns, scalar_c);
                                          const argument_of_a_row& col_arg = a0_is_num ? sn.arguments[1] : sn.arguments[0];
                                          if (a0_is_num == false) {
                                                if (number_of_an_argument(sn.arguments[1], op, columns, scalar_c) == false) {
                                                      return false;
                                                }
                                          }
                                          const bool col_is_bef = (col_arg.kind == the_row_before);
                                          if (col_is_bef == false
                                              && (col_arg.kind != an_operand || columns[col_arg.index] == nullptr)) {
                                                return false;
                                          }
                                          if (g[target.index] == nullptr) return true;
                                          const double sign_col = (a0_is_num && is_sub) ? -1.0 : 1.0;
                                          const double sign_c = (a0_is_num == false && is_sub) ? -1.0 : 1.0;
                                          const double* const col_ptr = col_is_bef ? nullptr : (columns[col_arg.index] + first);
                                          return add_dot(g[target.index], col_ptr, sc_k * sign_col, col_is_bef)
                                                 && add_sum(g[target.index], sc_k * (sign_c * scalar_c));
                                    }
                                    if (other.kind == the_row_before) {
                                          if (target.kind != an_operand
                                              || ((g_scalar_mask >> target.index) & 1u) == 0u) {
                                                return false;
                                          }
                                          if (g[target.index] == nullptr) return true;
                                          return add_dot(g[target.index], nullptr, sc_k, true);
                                    }
                                    if (other.kind == an_operand && columns[other.index] != nullptr) {
                                          if (target.kind != an_operand
                                              || ((g_scalar_mask >> target.index) & 1u) == 0u) {
                                                return false;
                                          }
                                          if (g[target.index] == nullptr) return true;
                                          return add_dot(g[target.index], columns[other.index] + first, sc_k, false);
                                    }
                                    return false;
                              };
                              if (handle_mul_side(node.arguments[0], node.arguments[1]) == false
                                  || handle_mul_side(node.arguments[1], node.arguments[0]) == false) {
                                    plan_ok = false;
                                    break;
                              }
                              continue;
                        }
                        plan_ok = false;
                        break;
                  }
                  if (plan_ok && n_axpy > 0) {
                        const auto ranges_overlap = [](const double* p, const double* q, const long len) noexcept {
                              if (p == nullptr || q == nullptr || len <= 0) return false;
                              const std::uintptr_t a0 = reinterpret_cast<std::uintptr_t>(p);
                              const std::uintptr_t b0 = reinterpret_cast<std::uintptr_t>(q);
                              const std::uintptr_t bytes = static_cast<std::uintptr_t>(len) * sizeof(double);
                              return (a0 < b0 + bytes) && (b0 < a0 + bytes);
                        };
                        const bool any_bef = (n_dot >= 1 && dot_bef0) || (n_dot >= 2 && dot_bef1);
                        const auto check_ax = [&](const double* const ax) -> bool {
                              if (ranges_overlap(ax, own, m)) return false;
                              if (n_dot >= 1 && dot_bef0 == false && ranges_overlap(ax, dot_col0, m)) return false;
                              if (n_dot >= 2 && dot_bef1 == false && ranges_overlap(ax, dot_col1, m)) return false;
                              if (any_bef) {
                                    if (ranges_overlap(ax, y + first, m)) return false;
                                    if (first > 0 && ranges_overlap(ax, y + first - 1, m)) return false;
                              }
                              return true;
                        };
                        if (check_ax(ax_dst0) == false) plan_ok = false;
                        if (plan_ok && n_axpy == 2) {
                              if (check_ax(ax_dst1) == false || ranges_overlap(ax_dst0, ax_dst1, m)) {
                                    plan_ok = false;
                              }
                        }
                  }
                  if (__builtin_expect(plan_ok, 1)) {
                        const double before0 = first > 0 ? y[first - 1] : before_the_chunk;
                        const double* const y_cur = y + first;
                        double sum_a = 0.0;
                        double dot0 = 0.0;
                        double dot1 = 0.0;
                        const int mode = (n_axpy << 2) | n_dot;
                        switch (mode) {
                        case 0:
                              carry = run_const_slope_single_pass<0, 0>(own, y_cur, before0, m, carry,
                                                                        meta.d_before_scalar, meta.d2, meta.d3, meta.d4,
                                                                        ax_dst0, ax_sc0, ax_dst1, ax_sc1,
                                                                        dot_col0, dot_bef0, dot_col1, dot_bef1,
                                                                        sum_a, dot0, dot1);
                              break;
                        case 1:
                              carry = run_const_slope_single_pass<0, 1>(own, y_cur, before0, m, carry,
                                                                        meta.d_before_scalar, meta.d2, meta.d3, meta.d4,
                                                                        ax_dst0, ax_sc0, ax_dst1, ax_sc1,
                                                                        dot_col0, dot_bef0, dot_col1, dot_bef1,
                                                                        sum_a, dot0, dot1);
                              break;
                        case 2:
                              carry = run_const_slope_single_pass<0, 2>(own, y_cur, before0, m, carry,
                                                                        meta.d_before_scalar, meta.d2, meta.d3, meta.d4,
                                                                        ax_dst0, ax_sc0, ax_dst1, ax_sc1,
                                                                        dot_col0, dot_bef0, dot_col1, dot_bef1,
                                                                        sum_a, dot0, dot1);
                              break;
                        case 4:
                              carry = run_const_slope_single_pass<1, 0>(own, y_cur, before0, m, carry,
                                                                        meta.d_before_scalar, meta.d2, meta.d3, meta.d4,
                                                                        ax_dst0, ax_sc0, ax_dst1, ax_sc1,
                                                                        dot_col0, dot_bef0, dot_col1, dot_bef1,
                                                                        sum_a, dot0, dot1);
                              break;
                        case 5:
                              carry = run_const_slope_single_pass<1, 1>(own, y_cur, before0, m, carry,
                                                                        meta.d_before_scalar, meta.d2, meta.d3, meta.d4,
                                                                        ax_dst0, ax_sc0, ax_dst1, ax_sc1,
                                                                        dot_col0, dot_bef0, dot_col1, dot_bef1,
                                                                        sum_a, dot0, dot1);
                              break;
                        case 6:
                              carry = run_const_slope_single_pass<1, 2>(own, y_cur, before0, m, carry,
                                                                        meta.d_before_scalar, meta.d2, meta.d3, meta.d4,
                                                                        ax_dst0, ax_sc0, ax_dst1, ax_sc1,
                                                                        dot_col0, dot_bef0, dot_col1, dot_bef1,
                                                                        sum_a, dot0, dot1);
                              break;
                        case 8:
                              carry = run_const_slope_single_pass<2, 0>(own, y_cur, before0, m, carry,
                                                                        meta.d_before_scalar, meta.d2, meta.d3, meta.d4,
                                                                        ax_dst0, ax_sc0, ax_dst1, ax_sc1,
                                                                        dot_col0, dot_bef0, dot_col1, dot_bef1,
                                                                        sum_a, dot0, dot1);
                              break;
                        case 9:
                              carry = run_const_slope_single_pass<2, 1>(own, y_cur, before0, m, carry,
                                                                        meta.d_before_scalar, meta.d2, meta.d3, meta.d4,
                                                                        ax_dst0, ax_sc0, ax_dst1, ax_sc1,
                                                                        dot_col0, dot_bef0, dot_col1, dot_bef1,
                                                                        sum_a, dot0, dot1);
                              break;
                        default:
                              carry = run_const_slope_single_pass<2, 2>(own, y_cur, before0, m, carry,
                                                                        meta.d_before_scalar, meta.d2, meta.d3, meta.d4,
                                                                        ax_dst0, ax_sc0, ax_dst1, ax_sc1,
                                                                        dot_col0, dot_bef0, dot_col1, dot_bef1,
                                                                        sum_a, dot0, dot1);
                              break;
                        }
                        if (n_sum >= 1) sum_dst0[0] = sum_dst0[0] + sum_sc0 * sum_a;
                        if (n_sum >= 2) sum_dst1[0] = sum_dst1[0] + sum_sc1 * sum_a;
                        if (n_sum >= 3) sum_dst2[0] = sum_dst2[0] + sum_sc2 * sum_a;
                        if (n_sum >= 4) sum_dst3[0] = sum_dst3[0] + sum_sc3 * sum_a;
                        if (n_dot >= 1) dot_dst0[0] = dot_dst0[0] + dot_sc0 * dot0;
                        if (n_dot >= 2) dot_dst1[0] = dot_dst1[0] + dot_sc1 * dot1;
                        return carry;
                  }
            }
            return reverse_of_a_run_general(seg, op, columns, g, y, before_the_chunk, first, last, carry,
                                            g_scalar_mask, meta);

      }
      //// (s7f: each segment's rows after the one before's, none empty)
      static bool segments_in_order(const recurrence_of_an_operation& rec) {

            if (rec.pattern_of_row != nullptr) return false;
            for (int s = 0; s < rec.n_segments; s++) {
                  if (rec.segments[s].first_row > rec.segments[s].last_row) return false;
                  if (s > 0 && rec.segments[s].first_row <= rec.segments[s - 1].last_row) return false;
            }
            return true;

      }
      static void forward_of_rows_that_read_no_row_before(operation& op,
                                                          const recurrence_of_an_operation& rec,
                                                          const long b,
                                                          const long n) {

            double* y = op.values.data();
            long eff_b = b;
            const bool contig = rows_list_is_contiguous(op.rows, b, n, eff_b);
            if (contig && !rows_hold_a_written_row(rec, eff_b, n)) {
                  const double* x = column_of(op, 0, b, n, true);
                  std::copy(x, x + n, y);
                  return;
            }
            const double* columns[max_operands];
            const bool direct_base = direct_uncovered_base(op, rec, b, n);
            const unsigned needed = needed_operands_of_chunk(op, rec, b, n, direct_base);
            columns_of_the_chunk(op, b, n, columns, needed);
            const auto copy_base = [&](const long from,
                                       const long to) {

                  if (columns[0] != nullptr) {
                        std::copy(columns[0] + from, columns[0] + to, y + from);
                  } else {
                        for (long u = from; u < to; u++) {
                              y[u] = direct_base_val(op.operands[0], eff_b + u);
                        }
                  }

            };
            if (contig && segments_in_order(rec)) {
                  long i = 0;
                  for (int s = 0; s < rec.n_segments; s++) {
                        const segment_of_a_recurrence& seg = rec.segments[s];
                        const long first = std::max(seg.first_row - eff_b, 0L);
                        const long last = std::min(seg.last_row - eff_b, n - 1);
                        if (last < first) continue;
                        if (first > i) copy_base(i, first);
                        (void)forward_of_a_run(seg, op, columns, first, last + 1, 0.0, y, false);
                        i = last + 1;
                  }
                  if (i < n) copy_base(i, n);
                  return;
            }
            double nodes[most_nodes_of_a_row];
            for (long i = 0; i < n; i++) {
                  const long r = op.rows == nullptr ? b + i : op.rows[i];
                  const int s = segment_of_the_row(rec, r);
                  y[i] = s < 0
                      ? (columns[0] != nullptr ? columns[0][i] : direct_base_val(op.operands[0], r))
                      : row(rec.segments[s], op, columns, i, 0.0, nodes);
            }

      }
      static void reverse_of_rows_that_read_no_row_before(operation& op,
                                                          const recurrence_of_an_operation& rec,
                                                          const long b,
                                                          const long n) {

            long eff_b = b;
            const bool contig = rows_list_is_contiguous(op.rows, b, n, eff_b);
            if (contig && !rows_hold_a_written_row(rec, eff_b, n)) {
                  if (adjoints_go_to(op, 0)) {
                        double* g0 = op.scratch.col(0).data();
                        if (op.written) {
                              std::copy(op.adjoints.data(), op.adjoints.data() + n, g0);
                        } else {
                              std::fill(g0, g0 + n, 0.0);
                        }
                        add_into_the_operand(op, 0, b, n, column_t(g0, n));
                  }
                  return;
            }
            const double* columns[max_operands];
            const bool direct_base = direct_uncovered_base(op, rec, b, n);
            const unsigned needed = needed_operands_of_chunk(op, rec, b, n, direct_base);
            columns_of_the_chunk(op, b, n, columns, needed);
            double* g[max_operands];
            for (int j = 0; j < op.n_operands; j++) {
                  g[j] = ((needed & (1U << j)) != 0 && adjoints_go_to(op, j))
                      ? op.scratch.col(j).data() : nullptr;
                  if (g[j] != nullptr) std::fill(g[j], g[j] + n, 0.0);
            }
            const double* y = op.values.data();
            if (contig && segments_in_order(rec)) {
                  const double* own = op.written ? op.adjoints.data() : nullptr;
                  const bool direct_adj = g[0] == nullptr && direct_base && adjoints_go_to(op, 0);
                  const auto rows_of_no_segment = [&](const long from,
                                                      const long to) {

                        if (own == nullptr) return;
                        if (g[0] != nullptr) {
                              for (long j = from; j < to; j++) g[0][j] += own[j];
                        } else if (direct_adj) {
                              for (long j = from; j < to; j++) {
                                    add_direct_base_adj(op.operands[0], eff_b + j, own[j]);
                              }
                        }

                  };
                  long i = 0;
                  for (int s = 0; s < rec.n_segments; s++) {
                        const segment_of_a_recurrence& seg = rec.segments[s];
                        const long first = std::max(seg.first_row - eff_b, 0L);
                        const long last = std::min(seg.last_row - eff_b, n - 1);
                        if (last < first) continue;
                        rows_of_no_segment(i, first);
                        (void)reverse_of_a_run(seg, op, columns, g, y, 0.0, first, last, 0.0, 0u, nullptr, -1);
                        i = last + 1;
                  }
                  rows_of_no_segment(i, n);
                  for (int j = 0; j < op.n_operands; j++) {
                        if (g[j] != nullptr) add_into_the_operand(op, j, b, n, column_t(g[j], n));
                  }
                  return;
            }
            double nodes[most_nodes_of_a_row];
            double adjoints[most_nodes_of_a_row];
            for (long i = 0; i < n; i++) {
                  const double adjoint = op.written ? op.adjoints.data()[i] : 0.0;
                  const long r = op.rows == nullptr ? b + i : op.rows[i];
                  const int s = segment_of_the_row(rec, r);
                  if (s < 0) {
                        if (g[0] != nullptr) {
                              g[0][i] += adjoint;
                        } else if (direct_base && adjoints_go_to(op, 0)) {
                              add_direct_base_adj(op.operands[0], r, adjoint);
                        }
                        continue;
                  }
                  const segment_of_a_recurrence& seg = rec.segments[s];
                  if (seg.n_nodes > 0 && seg.value.kind == a_node_before && seg.value.index == seg.n_nodes - 1) {
                        nodes_of_a_row(seg, op, columns, i, 0.0, nodes, seg.n_nodes - 1);
                        nodes[seg.n_nodes - 1] = y[i];
                  } else {
                        (void)row(seg, op, columns, i, 0.0, nodes);
                  }
                  std::fill(adjoints, adjoints + seg.n_nodes, 0.0);
                  const auto give = [&](const argument_of_a_row& t,
                                        const double d) {

                        if (t.kind == an_operand) {
                              if (g[t.index] != nullptr) g[t.index][i] += d;
                        } else if (t.kind == a_node_before) {
                              adjoints[t.index] += d;
                        }

                  };
                  give(seg.value, adjoint);
                  for (int k = seg.n_nodes - 1; k >= 0; k--) {
                        const node_of_a_row& node = seg.nodes[k];
                        const double a = argument(node.arguments[0], op, columns, i, 0.0, nodes);
                        const double c = argument(node.arguments[1], op, columns, i, 0.0, nodes);
                        double to_a = 0.0;
                        double to_c = 0.0;
                        adjoints_of_a_call(node.name, a, c, nodes[k], argument_is_a_number(node.arguments[0], op),
                                           argument_is_a_number(node.arguments[1], op), adjoints[k], to_a, to_c);
                        give(node.arguments[0], to_a);
                        give(node.arguments[1], to_c);
                  }
            }
            for (int j = 0; j < op.n_operands; j++) {
                  if (g[j] != nullptr) add_into_the_operand(op, j, b, n, column_t(g[j], n));
            }

      }
      static void forward(operation& op,
                          const long b,
                          const long n) {

            const state_of_the_thread& st_ref = state_of_this_thread();
            const recurrence_of_an_operation& rec = st_ref.recurrences[op.recurrence];
            op.lse_packet_ready = false;
            op.lse_segment = -1;
            if constexpr (true) {
                  if (rec.open == false && rec.n_segments == 1 && rec.pattern_of_row == nullptr
                      && op.rows == nullptr && n > 0) {
                        const segment_of_a_recurrence& seg0 = rec.segments[0];
                        const bool cache_match = (rec.fwd_cache_eval == st_ref.evaluations
                                                  && rec.fwd_cache_op == static_cast<const void*>(&op)
                                                  && rec.fwd_cache_last_row == seg0.last_row
                                                  && rec.fwd_cache_n_operands == op.n_operands);
                        if (cache_match == false) {
                              rec.fwd_cache_eval = st_ref.evaluations;
                              rec.fwd_cache_op = static_cast<const void*>(&op);
                              rec.fwd_cache_last_row = seg0.last_row;
                              rec.fwd_cache_n_operands = op.n_operands;
                              rec.fwd_cache_has_flat = false;
                              rec.fwd_cache_horner_ok = false;
                              rec.fwd_cache_b_col_op = -1;
                              if (seg0.n_nodes > 0 && has_packet_weights(seg0) == false) {
                                    struct fwd_flat_term {
                                          double a_s = 0.0;
                                          double b_s = 0.0;
                                          double b_scale = 0.0;
                                          int b_col_op = -1;
                                    };
                                    struct fwd_flat_table {
                                          fwd_flat_term n0;
                                          fwd_flat_term n1;
                                          fwd_flat_term n2;
                                          fwd_flat_term n3;
                                          fwd_flat_term n4;
                                          fwd_flat_term n5;
                                          fwd_flat_term n6;
                                          fwd_flat_term n7;
                                          fwd_flat_term& at(const int idx) {
                                                switch (idx) {
                                                case 0: return n0;
                                                case 1: return n1;
                                                case 2: return n2;
                                                case 3: return n3;
                                                case 4: return n4;
                                                case 5: return n5;
                                                case 6: return n6;
                                                default: return n7;
                                                }
                                          }
                                    };
                                    static_assert(most_nodes_of_a_row == 8, "fwd_flat_table holds 8 nodes");
                                    fwd_flat_table ft;
                                    bool pure_flat = true;
                                    const auto term_of = [&](const argument_of_a_row& t) -> fwd_flat_term {
                                          fwd_flat_term r;
                                          if (t.kind == the_row_before) {
                                                r.a_s = 1.0;
                                                return r;
                                          }
                                          if (t.kind == a_node_before) {
                                                return ft.at(t.index);
                                          }
                                          if (t.kind == an_operand && is_one(op.operands[t.index]) == false) {
                                                r.b_scale = 1.0;
                                                r.b_col_op = t.index;
                                                return r;
                                          }
                                          r.b_s = t.kind == an_operand ? number_of(op.operands[t.index]) : t.number;
                                          return r;
                                    };
                                    for (int k = 0; k < seg0.n_nodes; k++) {
                                          const node_of_a_row& nd = seg0.nodes[k];
                                          const ::nico::chunked_var::call nm = static_cast<::nico::chunked_var::call>(nd.name);
                                          const fwd_flat_term x = term_of(nd.arguments[0]);
                                          const fwd_flat_term z = term_of(nd.arguments[1]);
                                          fwd_flat_term out;
                                          if (nm == ::nico::chunked_var::call::of_add
                                              || nm == ::nico::chunked_var::call::of_subtract) {
                                                const double sign = (nm == ::nico::chunked_var::call::of_subtract) ? -1.0 : 1.0;
                                                out.a_s = x.a_s + sign * z.a_s;
                                                out.b_s = x.b_s + sign * z.b_s;
                                                if (x.b_col_op < 0) {
                                                      out.b_col_op = z.b_col_op;
                                                      out.b_scale = sign * z.b_scale;
                                                } else if (z.b_col_op < 0) {
                                                      out.b_col_op = x.b_col_op;
                                                      out.b_scale = x.b_scale;
                                                } else if (x.b_col_op == z.b_col_op) {
                                                      out.b_col_op = x.b_col_op;
                                                      out.b_scale = x.b_scale + sign * z.b_scale;
                                                      if (out.b_scale == 0.0) {
                                                            pure_flat = false;
                                                            break;
                                                      }
                                                } else {
                                                      pure_flat = false;
                                                      break;
                                                }
                                          } else if (nm == ::nico::chunked_var::call::of_multiply
                                                     || nm == ::nico::chunked_var::call::of_nico_multiply) {
                                                const bool x_const = (x.a_s == 0.0 && x.b_col_op < 0);
                                                const bool z_const = (z.a_s == 0.0 && z.b_col_op < 0);
                                                if (x_const) {
                                                      if (x.b_s == 0.0 && (z.b_col_op >= 0 || z.a_s != 0.0)) {
                                                            pure_flat = false;
                                                            break;
                                                      }
                                                      out.a_s = x.b_s * z.a_s;
                                                      out.b_s = x.b_s * z.b_s;
                                                      out.b_scale = x.b_s * z.b_scale;
                                                      out.b_col_op = z.b_col_op;
                                                } else if (z_const) {
                                                      if (z.b_s == 0.0 && (x.b_col_op >= 0 || x.a_s != 0.0)) {
                                                            pure_flat = false;
                                                            break;
                                                      }
                                                      out.a_s = x.a_s * z.b_s;
                                                      out.b_s = x.b_s * z.b_s;
                                                      out.b_scale = x.b_scale * z.b_s;
                                                      out.b_col_op = x.b_col_op;
                                                } else {
                                                      pure_flat = false;
                                                      break;
                                                }
                                          } else if (nm == ::nico::chunked_var::call::of_divide) {
                                                if (z.a_s == 0.0 && z.b_col_op < 0 && z.b_s != 0.0
                                                    && std::isfinite(z.b_s)) {
                                                      out.a_s = x.a_s / z.b_s;
                                                      out.b_s = x.b_s / z.b_s;
                                                      out.b_scale = x.b_scale / z.b_s;
                                                      out.b_col_op = x.b_col_op;
                                                } else {
                                                      pure_flat = false;
                                                      break;
                                                }
                                          } else {
                                                pure_flat = false;
                                                break;
                                          }
                                          if (std::isfinite(out.a_s) == false || std::isfinite(out.b_s) == false
                                              || std::isfinite(out.b_scale) == false) {
                                                pure_flat = false;
                                                break;
                                          }
                                          ft.at(k) = out;
                                    }
                                    if (pure_flat) {
                                          const fwd_flat_term res = term_of(seg0.value);
                                          if (res.a_s != 0.0 && std::isfinite(res.a_s) && std::isfinite(res.b_s)
                                              && std::isfinite(res.b_scale)) {
                                                const double av = res.a_s;
                                                const double a2 = av * av;
                                                const double a3 = a2 * av;
                                                const double a4 = a2 * a2;
                                                const double off03 = res.b_s * (1.0 + av + a2 + a3);
                                                rec.fwd_cache_a = av;
                                                rec.fwd_cache_a2 = a2;
                                                rec.fwd_cache_a3 = a3;
                                                rec.fwd_cache_a4 = a4;
                                                rec.fwd_cache_b_sc = res.b_scale;
                                                rec.fwd_cache_b_off = res.b_s;
                                                rec.fwd_cache_off03 = off03;
                                                rec.fwd_cache_b_col_op = res.b_col_op;
                                                rec.fwd_cache_horner_ok = (av != 1.0 && std::isfinite(a4)
                                                                           && std::abs(av) <= 1e50
                                                                           && std::isfinite(off03));
                                                rec.fwd_cache_has_flat = true;
                                          }
                                    }
                              }
                        }
                        if (rec.fwd_cache_has_flat && b >= seg0.first_row && (b + n - 1) <= seg0.last_row) {
                              const bool carry_only = st_ref.in_scan_checkpoint_prepass && op.carry_only_in_scan_pass;
                              double* __restrict__ out_y = op.values.data();
                              op.small_values.coeffRef(0) = op.running;
                              double before = op.running;
                              const double a_val = rec.fwd_cache_a;
                              const double b_off = rec.fwd_cache_b_off;
                              if (rec.fwd_cache_b_col_op >= 0) {
                                    const double* __restrict__ b_ptr = column_of(op, rec.fwd_cache_b_col_op, b, n, true);
                                    const double b_sc = rec.fwd_cache_b_sc;
                                    if (rec.fwd_cache_horner_ok) {
                                          const double a2 = rec.fwd_cache_a2;
                                          const double a3 = rec.fwd_cache_a3;
                                          const double a4 = rec.fwd_cache_a4;
                                          if (carry_only) {
                                                const double off03 = rec.fwd_cache_off03;
                                                long j = 0;
                                                for (; j + 4 <= n; j = j + 4) {
                                                      const double v0 = b_ptr[j];
                                                      const double v1 = b_ptr[j + 1];
                                                      const double v2 = b_ptr[j + 2];
                                                      const double v3 = b_ptr[j + 3];
                                                      const double c01 = a_val * v0 + v1;
                                                      const double c23 = a_val * v2 + v3;
                                                      const double c03 = a2 * c01 + c23;
                                                      before = a4 * before + (b_sc * c03 + off03);
                                                }
                                                for (; j < n; j++) {
                                                      before = a_val * before + (b_sc * b_ptr[j] + b_off);
                                                }
                                          } else {
                                                long j = 0;
                                                for (; j + 4 <= n; j = j + 4) {
                                                      const double b0 = b_sc * b_ptr[j] + b_off;
                                                      const double b1 = b_sc * b_ptr[j + 1] + b_off;
                                                      const double b2 = b_sc * b_ptr[j + 2] + b_off;
                                                      const double b3 = b_sc * b_ptr[j + 3] + b_off;
                                                      const double p1 = a_val * b0 + b1;
                                                      const double p2 = a_val * p1 + b2;
                                                      const double p3 = a_val * p2 + b3;
                                                      const double y0 = a_val * before + b0;
                                                      const double y1 = a2 * before + p1;
                                                      const double y2 = a3 * before + p2;
                                                      const double y3 = a4 * before + p3;
                                                      out_y[j] = y0;
                                                      out_y[j + 1] = y1;
                                                      out_y[j + 2] = y2;
                                                      out_y[j + 3] = y3;
                                                      before = y3;
                                                }
                                                for (; j < n; j++) {
                                                      before = a_val * before + (b_sc * b_ptr[j] + b_off);
                                                      out_y[j] = before;
                                                }
                                          }
                                    } else if (a_val == 1.0) {
                                          if (carry_only) {
                                                for (long j = 0; j < n; j++) {
                                                      before = before + (b_sc * b_ptr[j] + b_off);
                                                }
                                          } else {
                                                for (long j = 0; j < n; j++) {
                                                      before = before + (b_sc * b_ptr[j] + b_off);
                                                      out_y[j] = before;
                                                }
                                          }
                                    } else if (carry_only) {
                                          for (long j = 0; j < n; j++) {
                                                before = a_val * before + (b_sc * b_ptr[j] + b_off);
                                          }
                                    } else {
                                          for (long j = 0; j < n; j++) {
                                                before = a_val * before + (b_sc * b_ptr[j] + b_off);
                                                out_y[j] = before;
                                          }
                                    }
                              } else if (carry_only) {
                                    for (long j = 0; j < n; j++) {
                                          before = a_val * before + b_off;
                                    }
                              } else {
                                    for (long j = 0; j < n; j++) {
                                          before = a_val * before + b_off;
                                          out_y[j] = before;
                                    }
                              }
                              op.running = before;
                              return;
                        }
                  }
            }
            if (!rows_read_the_row_before(rec)) {
                  forward_of_rows_that_read_no_row_before(op, rec, b, n);
                  return;
            }
            const bool carry_only = st_ref.in_scan_checkpoint_prepass && op.carry_only_in_scan_pass;
            double* y = op.values.data();
            op.small_values.coeffRef(0) = op.running;
            //// (a chunk with no row written: its rows are its first operand's)
            if (!rows_hold_a_written_row(rec, b, n)) {
                  const double* x = column_of(op, 0, b, n, true);
                  std::copy(x, x + n, y);
                  op.running = y[n - 1];
                  return;
            }
            const double* columns[max_operands];
            const bool direct_base = direct_uncovered_base(op, rec, b, n);
            const unsigned needed = needed_operands_of_chunk(op, rec, b, n, direct_base);
            columns_of_the_chunk(op, b, n, columns, needed);
            double before = op.running;
            if (rec.pattern_of_row != nullptr) {
                  const std::int8_t* const pat = rec.pattern_of_row;
                  long i = 0;
                  while (i < n) {
                        const long r = b + i;
                        const int s = (r >= 0 && r < rec.patterned_rows) ? static_cast<int>(pat[r]) : -1;
                        if (s < 0) {
                              y[i] = columns[0] != nullptr ? columns[0][i] : direct_base_val(op.operands[0], r);
                              before = y[i++];
                        } else {
                              long end = i + 1;
                              while (end < n && (b + end) < rec.patterned_rows && pat[b + end] == s) ++end;
                              before = forward_of_a_run(rec.segments[s], op, columns, i, end, before, y, carry_only);
                              i = end;
                        }
                  }
                  op.running = before;
                  return;
            }
            int s = 0;
            long i = 0;
            while (i < n) {
                  const long r = b + i;
                  while (s < rec.n_segments && rec.segments[s].last_row < r) ++s;
                  if (s == rec.n_segments || rec.segments[s].first_row > r) {
                        y[i] = columns[0] != nullptr ? columns[0][i] : direct_base_val(op.operands[0], r);
                  } else {
                        const segment_of_a_recurrence& seg = rec.segments[s];
                        if (has_packet_weights(seg)) {
                              const node_of_a_row& node = seg.nodes[0];
                              const long end = std::min(n, seg.last_row - b + 1);
                              double* first = op.scratch.col(op.n_operands).data();
                              double* second = op.scratch.col(op.n_operands + 1).data();
                              const bool first_is_previous = node.arguments[0].kind == the_row_before;
                              const bool second_is_previous = node.arguments[1].kind == the_row_before;
                              const bool first_is_a_number = argument_is_a_number(node.arguments[0], op);
#ifdef NICO_HAND_WRITTEN_SIMD
                              if (first_is_previous != second_is_previous && std::isfinite(before)) {
                                    const int in_idx = first_is_previous ? 1 : 0;
                                    const argument_of_a_row& in_arg = node.arguments[in_idx];
                                    const double* input = (in_arg.kind == an_operand
                                                           && columns[in_arg.index] != nullptr)
                                        ? columns[in_arg.index] : nullptr;
                                    if (input == nullptr) {
                                          argument_of_the_chunk(in_arg, op, columns, i, end, second);
                                          input = second;
                                    }
                                    double big = before;
                                    double low = before;
                                    bool all_fin = true;
                                    for (long j = i; j < end; j++) {
                                          const double v = input[j];
                                          if (!std::isfinite(v)) { all_fin = false; break; }
                                          if (v > big) big = v;
                                          if (v < low) low = v;
                                    }
                                    if (all_fin) {
                                          const column_t x(input + i, end - i);
                                          if (carry_only && end == n) {
                                                const double p_before = std::exp(before - big);
                                                const double exp_sum = (x - big).exp().sum();
                                                op.running = big + std::log(p_before + exp_sum);
                                                return;
                                          }
                                          if (before - big >= -700.0 && low - big >= -700.0) {
                                                const double p_before = std::exp(before - big);
                                                values_t(first + i, end - i) = (x - big).exp();
                                                double sum = p_before;
                                                for (long j = i; j < end; j++) {
                                                      sum += first[j];
                                                      second[j] = sum;
                                                }
                                                values_t(y + i, end - i)
                                                    = column_t(second + i, end - i).log() + big;
                                                if (end == n && node.arguments[0].kind != a_number
                                                    && node.arguments[1].kind != a_number
                                                    && second[i] >= 1e-100) {
                                                      op.lse_packet_ready = true;
                                                      op.lse_segment = s;
                                                      op.lse_begin = i;
                                                      op.lse_end = end;
                                                      op.lse_p_before = p_before;
                                                } else {
                                                      op.lse_packet_ready = false;
                                                }
                                                before = y[end - 1];
                                                i = end;
                                                continue;
                                          }
                                    }
                              }
#endif
                              op.lse_packet_ready = false;
                              argument_of_the_chunk(node.arguments[0], op, columns, i, end, first);
                              argument_of_the_chunk(node.arguments[1], op, columns, i, end, second);
                              for (; i < end; i++) {
                                    before = value_of_a_call(node.name,
                                        first_is_previous ? before : first[i],
                                        second_is_previous ? before : second[i], first_is_a_number);
                                    y[i] = before;
                              }
                              continue;
                        }
                        //// (s7: the run of the segment's rows in this chunk at once)
                        const long end = std::min(n, seg.last_row - b + 1);
                        before = forward_of_a_run(seg, op, columns, i, end, before, y, carry_only);
                        i = end;
                        continue;
                  }
                  before = y[i++];
            }
            op.running = before;

      }
      static bool has_packet_weights(const segment_of_a_recurrence& seg) {

            return seg.n_nodes == 1 && seg.value.kind == a_node_before && seg.value.index == 0
                   && seg.nodes[0].name == static_cast<int>(::nico::chunked_var::call::of_log_sum_exp);

      }
      static void weights_of_the_chunk(operation& op,
                                       const recurrence_of_an_operation& rec,
                                       const double* const* columns,
                                       const long b,
                                       const long n) {

            double* first = op.scratch.col(op.n_operands).data();
            double* second = op.scratch.col(op.n_operands + 1).data();
            double* third = op.scratch.col(op.n_operands + 2).data();
            const double* y = op.values.data();
            for (int s = 0; s < rec.n_segments; s++) {
                  if (op.lse_packet_ready && s == op.lse_segment) continue;
                  const segment_of_a_recurrence& seg = rec.segments[s];
                  if (!has_packet_weights(seg)) continue;
                  const long begin = std::max(0L, seg.first_row - b);
                  const long end = std::min(n, seg.last_row - b + 1);
                  if (begin >= end) continue;
                  const node_of_a_row& node = seg.nodes[0];
                  for (int j = 0; j < 2; j++) {
                        double* out = j == 0 ? first : second;
                        const argument_of_a_row& t = node.arguments[j];
                        if (t.kind == the_row_before) {
                              out[begin] = begin > 0 ? y[begin - 1] : op.small_values.coeff(0);
                              if (end - begin > 1) {
                                    values_t(out + begin + 1, end - begin - 1)
                                        = column_t(y + begin, end - begin - 1);
                              }
                        } else {
                              argument_of_the_chunk(t, op, columns, begin, end, out);
                        }
                  }
                  const long m = end - begin;
                  values_t(first + begin, m) -= column_t(second + begin, m);
#ifdef NICO_HAND_WRITTEN_SIMD
                  const bool ordinary = (column_t(first + begin, m).abs() <= 700.0).all();
                  //// (Stan's inv_logit of d and of -d from one exp: e = exp(-|d|), r = 1 / (1 + e); of d, e r
                  ////  below 0 and r from 0; of -d, r below 0 and e r from 0)
                  values_t(third + begin, m) = (-column_t(first + begin, m).abs()).exp();
                  values_t(second + begin, m) = (column_t(third + begin, m) + 1.0).inverse();
                  values_t(third + begin, m) *= column_t(second + begin, m);
                  for (long i = begin; i < end; i++) {
                        const bool below = first[i] < 0.0;
                        const double r = second[i];
                        const double e_r = third[i];
                        first[i] = below ? e_r : r;
                        second[i] = below ? r : e_r;
                  }
                  if (!ordinary) {
                        for (long i = begin; i < end; i++) {
                              const double before = i > 0 ? y[i - 1] : op.small_values.coeff(0);
                              const double a = argument(node.arguments[0], op, columns, i, before, nullptr);
                              const double c = argument(node.arguments[1], op, columns, i, before, nullptr);
                              const double difference = a - c;
                              if (!std::isfinite(difference) || std::abs(difference) > 700.0) {
                                    first[i] = stan::math::inv_logit(difference);
                                    second[i] = stan::math::inv_logit(c - a);
                              }
                        }
                  }
#else
                  //// (an A1 / A2 build: Stan's own weights of log_sum_exp(a, c), inv_logit(a - c) and inv_logit(c - a)
                  ////  an element, rev/fun/log_sum_exp.hpp)
                  for (long i = begin; i < end; i++) {
                        const double d = first[i];
                        first[i] = stan::math::inv_logit(d);
                        second[i] = stan::math::inv_logit(-d);
                  }
#endif
                  if (argument_is_a_number(node.arguments[0], op) || argument_is_a_number(node.arguments[1], op)) {
                        const auto negative_infinity = column_t(y + begin, end - begin) == stan::math::NEGATIVE_INFTY;
                        values_t(first + begin, end - begin)
                            = negative_infinity.select(1.0, column_t(first + begin, end - begin));
                        values_t(second + begin, end - begin)
                            = negative_infinity.select(1.0, column_t(second + begin, end - begin));
                        if (argument_is_a_number(node.arguments[0], op)) values_t(first + begin, end - begin).setZero();
                        if (argument_is_a_number(node.arguments[1], op)) values_t(second + begin, end - begin).setZero();
                  }
            }

      }
      //// (rows last down to first of one log_sum_exp, its weights given: each row's adjoint its own and the
      //// carry, kept in the third column; the carry its adjoint times the weight of each argument that is the
      //// row before; then each operand's adjoints, adjoint times weight, at once; the carry to the row before
      //// first returned)
      static double reverse_of_a_packet_run(operation& op,
                                            const node_of_a_row& node,
                                            double* const* g,
                                            const long first,
                                            const long last,
                                            double carry) {

            if (op.lse_packet_ready && first == op.lse_begin && last + 1 == op.lse_end) {
                  op.lse_packet_ready = false;
                  const double* const u = op.scratch.col(op.n_operands).data();
                  const double* const p = op.scratch.col(op.n_operands + 1).data();
                  double* const q = op.scratch.col(op.n_operands + 2).data();
                  const double* const own = op.written ? op.adjoints.data() : nullptr;
                  const long len = last - first + 1;
                  if (own != nullptr) {
                        values_t(q + first, len)
                            = column_t(own + first, len) / column_t(p + first, len);
                  } else {
                        values_t(q + first, len).setZero();
                  }
                  double c_acc = carry / p[last];
                  for (long j = last; j >= first; j--) {
                        c_acc += q[j];
                        q[j] = c_acc;
                  }
                  for (int k = 0; k < 2; k++) {
                        const argument_of_a_row& t = node.arguments[k];
                        if (t.kind != an_operand || g[t.index] == nullptr) continue;
                        values_t(g[t.index] + first, len)
                            += column_t(u + first, len) * column_t(q + first, len);
                  }
                  return op.lse_p_before * c_acc;
            }
            const double* weight[2] = {op.scratch.col(op.n_operands).data(),
                                       op.scratch.col(op.n_operands + 1).data()};
            double* a = op.scratch.col(op.n_operands + 2).data();
            const double* own = op.written ? op.adjoints.data() : nullptr;
            const bool first_is_previous = node.arguments[0].kind == the_row_before;
            const bool second_is_previous = node.arguments[1].kind == the_row_before;
            if (first_is_previous && second_is_previous) {
                  for (long i = last; i >= first; i--) {
                        const double adjoint = (own != nullptr ? own[i] : 0.0) + carry;
                        a[i] = adjoint;
                        carry = adjoint * weight[0][i];
                        carry += adjoint * weight[1][i];
                  }
            } else if (first_is_previous || second_is_previous) {
                  const double* w = first_is_previous ? weight[0] : weight[1];
                  for (long i = last; i >= first; i--) {
                        const double adjoint = (own != nullptr ? own[i] : 0.0) + carry;
                        a[i] = adjoint;
                        carry = adjoint * w[i];
                  }
            } else {
                  for (long i = last; i >= first; i--) {
                        a[i] = (own != nullptr ? own[i] : 0.0) + carry;
                        carry = 0.0;
                  }
            }
            const long n = last - first + 1;
            for (int j = 0; j < 2; j++) {
                  const argument_of_a_row& t = node.arguments[j];
                  if (t.kind != an_operand || g[t.index] == nullptr) continue;
                  values_t(g[t.index] + first, n) += column_t(a + first, n) * column_t(weight[j] + first, n);
            }
            return carry;

      }
      static void reverse(operation& op,
                          const long b,
                          const long n) {

            const state_of_the_thread& st_ref = state_of_this_thread();
            const recurrence_of_an_operation& rec = st_ref.recurrences[op.recurrence];
            const bool rev_single_seg = (rec.open == false
                                         && rec.n_segments == 1
                                         && rec.pattern_of_row == nullptr
                                         && op.rows == nullptr);
            const bool rev_interior = (rev_single_seg
                                       && b >= rec.segments[0].first_row
                                       && (b + n - 1) <= rec.segments[0].last_row);
            const bool rev_cache_hit = (rev_interior
                                        && rec.rev_cache_valid
                                        && rec.rev_cache_eval == st_ref.evaluations
                                        && rec.rev_cache_op == static_cast<const void*>(&op)
                                        && rec.rev_cache_last_row == rec.segments[0].last_row
                                        && rec.rev_cache_n_operands == op.n_operands);
            const bool reads_before = rev_cache_hit ? rec.rev_cache_reads_before : rows_read_the_row_before(rec);
            if (reads_before == false) {
                  reverse_of_rows_that_read_no_row_before(op, rec, b, n);
                  return;
            }
            if (rev_interior == false && rows_hold_a_written_row(rec, b, n) == false) {
                  if (adjoints_go_to(op, 0)) {
                        double* g0 = op.scratch.col(0).data();
                        if (op.written) {
                              std::copy(op.adjoints.data(), op.adjoints.data() + n, g0);
                        } else {
                              std::fill(g0, g0 + n, 0.0);
                        }
                        g0[n - 1] += op.running;
                        add_into_the_operand(op, 0, b, n, column_t(g0, n));
                  }
                  op.running = 0.0;
                  return;
            }
            const double* columns[max_operands];
            const bool direct_base = rev_cache_hit ? false : direct_uncovered_base(op, rec, b, n);
            const unsigned needed = rev_cache_hit ? rec.rev_cache_seg_needed
                                                  : needed_operands_of_chunk(op, rec, b, n, direct_base);
            const bool only_lse_pkt = op.lse_packet_ready && op.lse_begin == 0;
            if (only_lse_pkt == false) {
                  columns_of_the_chunk(op, b, n, columns, needed);
                  if (rec.pattern_of_row == nullptr && (rev_cache_hit == false || rec.rev_cache_any_packet)) {
                        weights_of_the_chunk(op, rec, columns, b, n);
                  }
            } else {
                  for (int j = 0; j < op.n_operands; j++) columns[j] = nullptr;
            }
            double* g[max_operands];
            bool g_direct[max_operands] = {};
            int op_use_count[max_operands] = {};
            (void)op_use_count;
            unsigned unique_use_mask = 0u;
            unsigned unique_nuisance_mask = 0u;
            bool any_packet_seg = false;
            if (rev_cache_hit) {
                  unique_use_mask = rec.rev_cache_unique_use_mask;
                  unique_nuisance_mask = rec.rev_cache_unique_nuisance_mask;
                  any_packet_seg = rec.rev_cache_any_packet;
            } else {
                  unsigned seen_once_mask = 0u;
                  unsigned seen_multi_mask = 0u;
                  for (int seg_i = 0; seg_i < rec.n_segments; seg_i++) {
                        const segment_of_a_recurrence& seg = rec.segments[seg_i];
                        if (seg.value.kind == an_operand && seg.value.index >= 0 && seg.value.index < op.n_operands) {
                              const unsigned bit = (1u << seg.value.index);
                              if ((seen_once_mask & bit) != 0u) seen_multi_mask |= bit;
                              seen_once_mask |= bit;
                        }
                        for (int k = 0; k < seg.n_nodes; k++) {
                              for (int a_i = 0; a_i < 2; a_i++) {
                                    const argument_of_a_row& arg = seg.nodes[k].arguments[a_i];
                                    if (arg.kind == an_operand && arg.index >= 0 && arg.index < op.n_operands) {
                                          const unsigned bit = (1u << arg.index);
                                          if ((seen_once_mask & bit) != 0u) seen_multi_mask |= bit;
                                          seen_once_mask |= bit;
                                    }
                              }
                        }
                  }
                  unique_use_mask = seen_once_mask & (~seen_multi_mask);
                  for (int j = 1; j < op.n_operands; j++) {
                        const operand& oj = op.operands[j];
                        if ((unique_use_mask & (1u << j)) != 0u && oj.kind == cut_numbers_with_adjoints
                            && oj.stride == 1) {
                              bool unique_target = true;
                              for (int j2 = 0; j2 < op.n_operands; j2++) {
                                    if (j2 != j && op.operands[j2].kind == cut_numbers_with_adjoints
                                        && op.operands[j2].adjoints == oj.adjoints) {
                                          unique_target = false;
                                          break;
                                    }
                              }
                              if (unique_target) unique_nuisance_mask |= (1u << j);
                        }
                  }
                  if (rec.pattern_of_row == nullptr) {
                        for (int seg_i = 0; seg_i < rec.n_segments; seg_i++) {
                              if (has_packet_weights(rec.segments[seg_i])) {
                                    any_packet_seg = true;
                                    break;
                              }
                        }
                  }
                  if (rev_single_seg) {
                        rec.rev_cache_eval = st_ref.evaluations;
                        rec.rev_cache_op = static_cast<const void*>(&op);
                        rec.rev_cache_last_row = rec.segments[0].last_row;
                        rec.rev_cache_n_operands = op.n_operands;
                        rec.rev_cache_reads_before = reads_before;
                        rec.rev_cache_any_packet = any_packet_seg;
                        rec.rev_cache_seg_needed = seen_once_mask;
                        rec.rev_cache_unique_use_mask = unique_use_mask;
                        rec.rev_cache_unique_nuisance_mask = unique_nuisance_mask;
                        rec.rev_cache_valid = true;
                  }
            }
            static_assert(max_operands <= 32, "g_scalar_mask fits max_operands");
            unsigned g_scalar_mask = 0u;
            const bool not_seeded_pass = (off_tls_aux().c09_seeded_pass_of_the_evaluation != st_ref.evaluations);
            for (int j = 0; j < op.n_operands; j++) {
                  if ((needed & (1U << j)) == 0 || adjoints_go_to(op, j) == false) {
                        g[j] = nullptr;
                        continue;
                  }
                  const operand& o = op.operands[j];
                  if (j > 0 && (unique_nuisance_mask & (1u << j)) != 0u && rows_for(op, j) == nullptr) {
                        g[j] = o.adjoints + first_for(op, j, b);
                        g_direct[j] = true;
                        continue;
                  }
                  if constexpr (true) {
                        if (j > 0 && (unique_use_mask & (1u << j)) != 0u && not_seeded_pass
                            && o.positions == nullptr && rows_for(op, j) == nullptr) {
                              operation* const in_plan_j = j < operands_in_the_first_lines ? op.helds_in_the_plan[j] : nullptr;
                              operation* plan_held_j = in_plan_j != nullptr ? in_plan_j : o.held_in_the_plan;
                              if (plan_held_j == nullptr && (o.kind == held_operation || o.kind == held_clone)) {
                                    operation& h_j = held_by(o);
                                    if (h_j.once == false) plan_held_j = &h_j;
                              }
                              if (plan_held_j != nullptr && plan_held_j != &op && plan_held_j->adjoints.size() >= n) {
                                    bool unique_held = true;
                                    for (int j2 = 0; j2 < op.n_operands; j2++) {
                                          if (j2 == j) continue;
                                          operation* const in_p2 = j2 < operands_in_the_first_lines ? op.helds_in_the_plan[j2] : nullptr;
                                          operation* ph2 = in_p2 != nullptr ? in_p2 : op.operands[j2].held_in_the_plan;
                                          if (ph2 == nullptr && (op.operands[j2].kind == held_operation || op.operands[j2].kind == held_clone)) {
                                                ph2 = &held_by(op.operands[j2]);
                                          }
                                          if (ph2 == plan_held_j) {
                                                unique_held = false;
                                                break;
                                          }
                                    }
                                    if (unique_held) {
                                          if (plan_held_j->written == false) {
                                                std::fill(plan_held_j->adjoints.data(), plan_held_j->adjoints.data() + n, 0.0);
                                                plan_held_j->written = true;
                                          }
                                          g[j] = plan_held_j->adjoints.data();
                                          g_direct[j] = true;
                                          continue;
                                    }
                              }
                        }
                  }
                  g[j] = op.scratch.col(j).data();
                  if (j > 0 && any_packet_seg == false && o.kind == one_var && o.node != nullptr) {
                        g_scalar_mask |= (1u << j);
                        g[j][0] = 0.0;
                  } else {
                        std::fill(g[j], g[j] + n, 0.0);
                  }
            }
            const double* y = op.values.data();
            const double before_the_chunk = op.small_values.coeff(0);
            double carry = op.running;
            if (rec.pattern_of_row != nullptr) {
                  const std::int8_t* const pat = rec.pattern_of_row;
                  for (long i = n - 1; i >= 0; i--) {
                        const long r = b + i;
                        const int s = (r >= 0 && r < rec.patterned_rows) ? static_cast<int>(pat[r]) : -1;
                        if (s >= 0) {
                              long first = i;
                              while (first > 0 && (b + first - 1) >= 0 && pat[b + first - 1] == s) --first;
                              carry = reverse_of_a_run(rec.segments[s], op, columns, g, y, before_the_chunk,
                                                       first, i, carry, g_scalar_mask, &rec, st_ref.evaluations);
                              i = first;
                              continue;
                        }
                        const double adjoint = (op.written ? op.adjoints.data()[i] : 0.0) + carry;
                        carry = 0.0;
                        if (g[0] != nullptr) {
                              g[0][i] += adjoint;
                        } else if (direct_base && adjoints_go_to(op, 0)) {
                              add_direct_base_adj(op.operands[0], r, adjoint);
                        }
                  }
                  op.running = carry;
                  for (int j = 0; j < op.n_operands; j++) {
                        if (g[j] != nullptr && g_direct[j] == false) {
                              if ((g_scalar_mask & (1u << j)) != 0u) {
                                    op.operands[j].node->adj_ += g[j][0];
                              } else {
                                    add_into_the_operand(op, j, b, n, column_t(g[j], n));
                              }
                        }
                  }
                  return;
            }
            if (rev_interior && any_packet_seg == false) {
                  carry = reverse_of_a_run(rec.segments[0], op, columns, g, y, before_the_chunk,
                                           0, n - 1, carry, g_scalar_mask, &rec, st_ref.evaluations);
            } else {
                  int s = rec.n_segments - 1;
                  for (long i = n - 1; i >= 0; i--) {
                        const long r = b + i;
                        while (s >= 0 && rec.segments[s].first_row > r) --s;
                        if (s >= 0 && rec.segments[s].last_row >= r) {
                              const long first = std::max(0L, rec.segments[s].first_row - b);
                              if (has_packet_weights(rec.segments[s])) {
                                    carry = reverse_of_a_packet_run(op, rec.segments[s].nodes[0], g, first, i, carry);
                              } else {
                                    carry = reverse_of_a_run(rec.segments[s], op, columns, g, y, before_the_chunk,
                                                             first, i,
                                                             carry, g_scalar_mask, &rec, st_ref.evaluations);
                              }
                              i = first;
                              continue;
                        }
                        const double adjoint = (op.written ? op.adjoints.data()[i] : 0.0) + carry;
                        carry = 0.0;
                        if (g[0] != nullptr) {
                              g[0][i] += adjoint;
                        } else if (direct_base && adjoints_go_to(op, 0)) {
                              add_direct_base_adj(op.operands[0], r, adjoint);
                        }
                  }
            }
            op.running = carry;
            for (int j = 0; j < op.n_operands; j++) {
                  if (g[j] != nullptr && !g_direct[j]) {
                        if ((g_scalar_mask & (1u << j)) != 0u) {
                              op.operands[j].node->adj_ += g[j][0];
                        } else {
                              add_into_the_operand(op, j, b, n, column_t(g[j], n));
                        }
                  }
            }

      }

};
//// (a recurrence made whole: Stan's own calls row by row on its operands' vars, on the evaluation's tape,
//// counted)
inline const stan::math::var* replay_of_a_recurrence(operation& op) {

      inside_the_engine inside;
      const recurrence_of_an_operation& rec = state_of_this_thread().recurrences[op.recurrence];
      const stan::math::var* whole[max_operands] = {};
      for (int j = 0; j < op.n_operands; j++) {
            const operand& o = op.operands[j];
            if (o.kind == held_operation || o.kind == cut_numbers_with_adjoints) {
                  whole[j] = whole_vars_of_the_operation(static_cast<std::uintptr_t>(o.operation + 1));
            }
      }
      stan::math::var* x = vars_kept_for_a_read(op.R);
      stan::math::var nodes[most_nodes_of_a_row];
      int s = 0;
      for (long r = 0; r < op.R; r++) {
            int seg_idx = -1;
            if (rec.pattern_of_row != nullptr) {
                  seg_idx = r < rec.patterned_rows ? static_cast<int>(rec.pattern_of_row[r]) : -1;
            } else {
                  while (s < rec.n_segments && rec.segments[s].last_row < r) ++s;
                  if (s < rec.n_segments && rec.segments[s].first_row <= r) seg_idx = s;
            }
            if (seg_idx < 0) {
                  x[r] = var_of_the_replay(op.operands[0], whole[0], r);
                  continue;
            }
            const segment_of_a_recurrence& seg = rec.segments[seg_idx];
            const auto argument = [&](const argument_of_a_row& t) -> stan::math::var {

                  if (t.kind == the_row_before) return x[r - 1];
                  if (t.kind == an_operand) {
                        return var_of_the_replay(op.operands[t.index], whole[t.index],
                                                 is_one(op.operands[t.index]) ? 0 : r);
                  }
                  if (t.kind == a_node_before) return nodes[t.index];
                  return stan::math::var(t.number);

            };
            for (int k = 0; k < seg.n_nodes; k++) {
                  const node_of_a_row& node = seg.nodes[k];
                  const auto replay_arg_is_num = [&](
                      const argument_of_a_row& t,
                      double& num_out) noexcept -> bool {

                        if (t.kind == a_number) {
                              num_out = t.number;
                              return true;
                        }
                        if (t.kind == an_operand
                            && t.index >= 0
                            && t.index < op.n_operands
                            && !has_adjoints(op.operands[t.index])) {
                              const operand& src = op.operands[t.index];
                              if (src.kind == cut_numbers || src.kind == small_numbers) {
                                    num_out = src.numbers[r * src.stride];
                              } else {
                                    num_out = number_of(src);
                              }
                              return true;
                        }
                        return false;

                  };
                  double num0 = 0.0;
                  double num1 = 0.0;
                  if (replay_arg_is_num(
                          node.arguments[0],
                          num0)) {
                        nodes[k] = stans_own_scalar_call(
                            node.name,
                            num0,
                            argument(node.arguments[1]));
                  } else if (replay_arg_is_num(
                                 node.arguments[1],
                                 num1)) {
                        nodes[k] = stans_own_scalar_call(
                            node.name,
                            argument(node.arguments[0]),
                            num1);
                  } else {
                        const stan::math::var_value<double> first = argument(node.arguments[0]);
                        nodes[k] = stans_own_scalar_call(
                            node.name,
                            first,
                            argument(node.arguments[1]));
                  }
            }
            x[r] = argument(seg.value);
      }
      return x;

}
//// (an operation held by anything but its own rows' reads and writes: a recurrence it is takes no more rows)
inline void operation_is_shared(const std::uintptr_t number) {

      if (number == 0 || number > state_of_this_thread().pool.size()) return;
      if (tail_row_fold_of_this_thread != nullptr) {
            tail_row_fold_state& aux = *tail_row_fold_of_this_thread;
            if (aux.active_row_slice_slot >= 0) {
                  auto& rs = aux.row_slices[static_cast<std::size_t>(aux.active_row_slice_slot)];
                  if (rs.view_op >= 0 && static_cast<std::uintptr_t>(rs.view_op + 1) == number) {
                        rs.view_unshared = false;
                        rs.view_reusable = false;
                  }
            }
      }
      operation& op = state_of_this_thread().pool[number - 1];
      op.shared = true;
      if (op.recurrence >= 0) {
            state_of_this_thread().recurrences[op.recurrence].open = false;
            state_of_this_thread().recording.c09_noop_fast_slot = 0;
      }
      //// (the row confirmed of that recurrence: its later rows on the general path)
      prediction_of_a_recurrence& prediction = state_of_this_thread().recording;
      if (op.recurrence >= 0 && prediction.fast && prediction.recurrence == op.recurrence) {
            stop_the_confirmed_row(prediction);
      }

}

//// The row a written handle gives a recurrence: an argument of each var, handle and number it reads (the row
//// before it, rows of operations before the recurrence at the same row, ones), its nodes the scalar calls
//// recorded for it, all of this evaluation, neither read nor written yet; false when it cannot be one
inline bool same_operand(const operand& a,
                         const operand& b) {

      if (a.kind != b.kind) return false;
      if (a.kind == one_var) return a.node == b.node;
      return a.operation == b.operation && a.vars == b.vars
             && a.stride == b.stride && a.numbers == b.numbers;

}
inline bool operand_of_the_row(const operand& o,
                               operand* operands,
                               int& n_operands,
                               argument_of_a_row& out) {

      out.kind = an_operand;
      for (int j = 0; j < n_operands; j++) {
            if (!same_operand(operands[j], o)) continue;
            out.index = j;
            return true;
      }
      if (n_operands == max_operands) return false;
      operands[n_operands] = o;
      out.index = n_operands++;
      return true;

}
struct row_being_written {

      long F = -1;
      long R = 0;
      long i = 0;
      const recurrence_of_an_operation* rec = nullptr;
      operand operands[max_operands];
      int n_operands = 1;
      long sequences[most_nodes_of_a_row] = {};
      segment_of_a_recurrence row;

};
inline bool argument_of_the_row(row_being_written& w,
                                const std::uintptr_t bits,
                                argument_of_a_row& out) {

      if ((bits & bit_of_a_handle) == 0) {
            operand one;
            one.kind = one_var;
            one.node = reinterpret_cast<stan::math::vari*>(bits);
            return operand_of_the_row(one, w.operands, w.n_operands, out);
      }
      state_of_the_thread& st = state_of_this_thread();
      if ((bits & bit_of_a_node) == 0) {
            const long k = operation_of_a_handle(bits);
            const long r = row_of_a_handle(bits);
            const bool before = r == w.i - 1
                                && (k == w.F || (k == w.operands[0].operation
                                                 && (w.rec == nullptr || !row_is_written(*w.rec, r))));
            if (before) {
                  out.kind = the_row_before;
                  return true;
            }
            const bool is_nuis_src = k >= 0 && k < st.taken
                && st.pool[k].reads_the_nuisance_block;
            if (k == w.F || r != w.i || (k > w.F && !is_nuis_src)
                || st.pool[k].R != w.R) {
                  return false;
            }
            return operand_of_the_row(operand_of_an_operation(k), w.operands, w.n_operands, out);
      }
      const long q = sequence_of_a_handle(bits);
      const ring_of_the_thread& ring = static_cast<heap_state_of_the_thread&>(st).ring;
      const node_of_the_ring& node = ring.nodes[place_in_the_ring(q)];
      if (!node_is_in_the_ring(ring, node, q)
          || q < ring.first_of_the_evaluation) return false;
      if (node.made != nullptr || node.recurrence >= 0) return false;
      //// (a held closing is never folded into a row: the row made a var, which runs it)
      if (node.name == name_of_a_held_closing) return false;
      out.kind = a_node_before;
      for (int k = 0; k < w.row.n_nodes; k++) {
            if (w.sequences[k] != q) continue;
            out.index = k;
            return true;
      }
      node_of_a_row made;
      made.name = node.name;
      for (int m = 0; m < 2; m++) {
            const operand_of_a_node& o = node.operands[m];
            if (o.is_a_number) {
                  made.arguments[m].kind = a_number;
                  made.arguments[m].number = o.number;
            } else if (!argument_of_the_row(w, o.bits, made.arguments[m])) {
                  return false;
            }
      }
      if (w.row.n_nodes == most_nodes_of_a_row) return false;
      const int k = w.row.n_nodes++;
      w.sequences[k] = q;
      w.row.nodes[k] = made;
      out.kind = a_node_before;
      out.index = k;
      return true;

}
//// (the nodes in the order they were recorded, each at its sequence less the first; they follow one another)
inline bool nodes_in_their_order(row_being_written& w) {

      const int m = w.row.n_nodes;
      if (m == 0) return true;
      long first = w.sequences[0];
      for (int k = 1; k < m; k++) first = std::min(first, w.sequences[k]);
      bool already_ordered = true;
      for (int k = 0; k < m; k++) {
            const long d = w.sequences[k] - first;
            if (d >= m) return false;
            if (d != k) already_ordered = false;
      }
      if (already_ordered) {
            w.row.first_sequence = first;
            return true;
      }
      segment_of_a_recurrence ordered = w.row;
      const auto moved = [&](argument_of_a_row t) {

            if (t.kind == a_node_before) t.index = static_cast<int>(w.sequences[t.index] - first);
            return t;

      };
      for (int k = 0; k < m; k++) {
            node_of_a_row& node = ordered.nodes[w.sequences[k] - first];
            node.name = w.row.nodes[k].name;
            node.arguments[0] = moved(w.row.nodes[k].arguments[0]);
            node.arguments[1] = moved(w.row.nodes[k].arguments[1]);
      }
      ordered.value = moved(w.row.value);
      ordered.first_sequence = first;
      w.row = ordered;
      return true;

}
inline bool same_argument(const argument_of_a_row& a,
                          const argument_of_a_row& b) {

      if (a.kind != b.kind) return false;
      if (a.kind == a_number) return std::memcmp(&a.number, &b.number, sizeof(double)) == 0;
      return a.kind == the_row_before || a.index == b.index;

}
inline bool same_row(const segment_of_a_recurrence& a,
                     const segment_of_a_recurrence& b) {

      if (a.n_nodes != b.n_nodes || !same_argument(a.value, b.value)) return false;
      for (int k = 0; k < a.n_nodes; k++) {
            if (a.nodes[k].name != b.nodes[k].name) return false;
            if (!same_argument(a.nodes[k].arguments[0], b.nodes[k].arguments[0])) return false;
            if (!same_argument(a.nodes[k].arguments[1], b.nodes[k].arguments[1])) return false;
      }
      return true;

}
//// (a row that holds nodes onto the rows with nodes, kept rising by first sequence, so made_node finds a node's row
////  by one binary search, whatever rows are missing between them)
inline void note_a_row_with_nodes(recurrence_of_an_operation& rec,
                                  const long row,
                                  const long first_sequence) {

      if (rec.rows_with_nodes == nullptr) return;
      long at = rec.n_rows_with_nodes;
      if (at > 0 && first_sequence <= rec.first_seq_of_rows_with_nodes[at - 1]) {
            //// (a row recorded before a row above it: put at its place, so the sequences still rise)
            at = static_cast<long>(std::upper_bound(rec.first_seq_of_rows_with_nodes,
                                                    rec.first_seq_of_rows_with_nodes + rec.n_rows_with_nodes,
                                                    first_sequence)
                                   - rec.first_seq_of_rows_with_nodes);
            for (long k = rec.n_rows_with_nodes; k > at; k--) {
                  rec.rows_with_nodes[k] = rec.rows_with_nodes[k - 1];
                  rec.first_seq_of_rows_with_nodes[k] = rec.first_seq_of_rows_with_nodes[k - 1];
            }
      }
      rec.rows_with_nodes[at] = row;
      rec.first_seq_of_rows_with_nodes[at] = first_sequence;
      rec.n_rows_with_nodes++;

}
//// (the row taken by the last segment, the same calls on the next row, its nodes a stride on; or by a new one)
inline bool recurrence_takes_the_row(recurrence_of_an_operation& rec,
                                     const segment_of_a_recurrence& row,
                                     const long op_R) {

      if (rec.pattern_of_row != nullptr) {
            if (row.first_row <= rec.patterned_last || row.first_row >= rec.patterned_rows) return false;
            int found = -1;
            for (int t = 0; t < rec.n_segments; t++) {
                  if (same_row(rec.segments[t], row)) { found = t; break; }
            }
            if (found < 0) {
                  if (rec.n_segments == most_segments) return false;
                  found = rec.n_segments++;
                  rec.segments[found] = row;
            }
            if (row.first_row != rec.patterned_last + 1) rec.patterned_contiguous = false;
            rec.pattern_of_row[row.first_row] = static_cast<std::int8_t>(found);
            if (rec.first_seq_of_row != nullptr) rec.first_seq_of_row[row.first_row] = row.first_sequence;
            if (row.n_nodes > 0) note_a_row_with_nodes(rec, row.first_row, row.first_sequence);
            rec.patterned_last = row.first_row;
            return true;
      }
      segment_of_a_recurrence& last = rec.segments[rec.n_segments - 1];
      if (row.first_row <= last.last_row) return false;
      if (row.first_row == last.last_row + 1 && same_row(last, row)) {
            const long rows = last.last_row - last.first_row + 1;
            const long step = row.first_sequence - last.first_sequence;
            if (row.n_nodes == 0 || (rows == 1 ? step >= row.n_nodes : step == rows * last.stride)) {
                  if (row.n_nodes > 0 && rows == 1) last.stride = step;
                  last.last_row = row.first_row;
                  return true;
            }
      }
      //// (when a new row matches an earlier segment template, e.g. alternating if/else branches or periodic
      ////  resets inside a for-loop, promote to O(1) per-row pattern selector instead of exhausting most_segments
      ////  and stacking O(N) nested recurrence operations)
      int reuse_t = -1;
      for (int t = 0; t < rec.n_segments; t++) {
            if (same_row(rec.segments[t], row)) { reuse_t = t; break; }
      }
      if (reuse_t >= 0 && op_R > 0 && row.first_row < op_R) {
            std::int8_t* const pat = bytes_kept_for_a_read<std::int8_t>(op_R);
            long* const seqs = rows_kept_for_a_read(op_R);
            //// (the rows that hold nodes, in row order, and their first sequences)
            long* const rows_of_nodes = rows_kept_for_a_read(op_R);
            long* const seqs_of_nodes = rows_kept_for_a_read(op_R);
            rec.rows_with_nodes = rows_of_nodes;
            rec.first_seq_of_rows_with_nodes = seqs_of_nodes;
            rec.n_rows_with_nodes = 0;
            std::memset(pat, -1, static_cast<std::size_t>(op_R));
            std::fill(seqs, seqs + op_R, -1L);
            bool contig = true;
            long prev_written = -1;
            long first_w = op_R;
            for (int s = 0; s < rec.n_segments; s++) {
                  const segment_of_a_recurrence& seg = rec.segments[s];
                  for (long r = seg.first_row; r <= seg.last_row && r < op_R; r++) {
                        if (prev_written >= 0 && r != prev_written + 1) contig = false;
                        if (r < first_w) first_w = r;
                        pat[r] = static_cast<std::int8_t>(s);
                        seqs[r] = seg.n_nodes > 0
                            ? (seg.first_sequence + (r - seg.first_row) * seg.stride) : -1L;
                        if (seg.n_nodes > 0) note_a_row_with_nodes(rec, r, seqs[r]);
                        prev_written = r;
                  }
            }
            if (prev_written >= 0 && row.first_row != prev_written + 1) contig = false;
            pat[row.first_row] = static_cast<std::int8_t>(reuse_t);
            seqs[row.first_row] = row.first_sequence;
            if (row.n_nodes > 0) note_a_row_with_nodes(rec, row.first_row, row.first_sequence);
            rec.pattern_of_row = pat;
            rec.first_seq_of_row = seqs;
            rec.patterned_first = first_w < row.first_row ? first_w : row.first_row;
            rec.patterned_last = row.first_row;
            rec.patterned_rows = op_R;
            rec.patterned_contiguous = contig;
            return true;
      }
      if (rec.n_segments == most_segments) return false;
      rec.segments[rec.n_segments++] = row;
      return true;

}
inline bool recurrence_argument_matches(const operation& op,
                                         const recurrence_of_an_operation& rec,
                                         const argument_of_a_row& expected,
                                         const operand_of_a_node& actual,
                                         const long first,
                                         const long row) {

      if (expected.kind == a_number) {
            return actual.is_a_number
                   && std::memcmp(&expected.number, &actual.number, sizeof(double)) == 0;
      }
      if (actual.is_a_number) return false;
      const std::uintptr_t bits = actual.bits;
      if (expected.kind == a_node_before) {
            return bits == handle_of_a_node(first + expected.index);
      }
      if (expected.kind == the_row_before) {
            if ((bits & (bit_of_a_handle | bit_of_a_node)) != bit_of_a_handle) return false;
            if (row_of_a_handle(bits) != row - 1) return false;
            const long held = operation_of_a_handle(bits);
            return held == rec.operation
                   || (held == op.operands[0].operation && !row_is_written(rec, row - 1));
      }
      const operand& source = op.operands[expected.index];
      if (source.kind == one_var) return bits == reinterpret_cast<std::uintptr_t>(source.node);
      if ((bits & (bit_of_a_handle | bit_of_a_node)) != bit_of_a_handle) return false;
      const long held = operation_of_a_handle(bits);
      if (held == rec.operation || row_of_a_handle(bits) != row) return false;
      const operation& actual_operation = state_of_this_thread().pool[held];
      const bool is_leaf_read = actual_operation.reads_the_nuisance_block
          || actual_operation.forward == &forward_of_a_parameter_column;
      if ((held > rec.operation && !is_leaf_read)
          || actual_operation.R != op.R) {
            return false;
      }
      const int kind = actual_operation.reads_the_nuisance_block ? cut_numbers_with_adjoints : held_operation;
      return source.kind == kind && source.operation == held && source.vars == nullptr;

}
//// (s7i: does an argument of segment seg read operand m)
inline bool segment_reads_the_operand(const segment_of_a_recurrence& seg,
                                      const int m) {

      if (seg.value.kind == an_operand && seg.value.index == m) return true;
      for (int k = 0; k < seg.n_nodes; k++) {
            for (int j = 0; j < 2; j++) {
                  if (seg.nodes[k].arguments[j].kind == an_operand && seg.nodes[k].arguments[j].index == m) {
                        return true;
                  }
            }
      }
      return false;

}
//// (s7i: one_var operand m of a recurrence made a column of R vars on the arena: each row of a segment that
////  reads it the var it read, every other row a var of 0)
inline void operand_made_a_column_of_vars(operation& op,
                                          recurrence_of_an_operation& rec,
                                          const int m) {

      const long R = op.R;
      stan::math::var* column = vars_kept_for_a_read(R);
      const stan::math::var zero(0.0);
      for (long r = 0; r < R; r++) column[r] = zero;
      const stan::math::var read(op.operands[m].node);
      if (rec.pattern_of_row != nullptr) {
            for (long r = std::max(0L, rec.patterned_first); r <= rec.patterned_last && r < R; r++) {
                  const int s = static_cast<int>(rec.pattern_of_row[r]);
                  if (s >= 0 && segment_reads_the_operand(rec.segments[s], m)) column[r] = read;
            }
      } else {
            for (int s = 0; s < rec.n_segments; s++) {
                  const segment_of_a_recurrence& seg = rec.segments[s];
                  if (!segment_reads_the_operand(seg, m)) continue;
                  for (long r = std::max(0L, seg.first_row); r <= seg.last_row && r < R; r++) column[r] = read;
            }
      }
      operand o;
      o.kind = rows_are_cut(R) ? cut_vars : small_vars;
      o.vars = column;
      o.rows = R;
      o.leading = R;
      o.stride = 1;
      o.cols = 1;
      op.operands[m] = o;
      rec.vars_made_in_the_rows[m] = true;

}
inline int operand_made_a_column_of_numbers(
    operation& op,
    recurrence_of_an_operation& rec,
    segment_of_a_recurrence& seg,
    const int node_idx,
    const int arg_idx) {

      if (op.n_operands >= max_operands) {
            return -1;
      }
      const long R = op.R;
      double* const column = numbers_of_the_evaluation(R);
      const double initial_val = seg.nodes[node_idx].arguments[arg_idx].number;
      std::fill(
          column,
          column + R,
          initial_val);
      const int m = op.n_operands;
      operand o;
      o.kind = rows_are_cut(R) ? cut_numbers : small_numbers;
      o.numbers = column;
      o.rows = R;
      o.leading = R;
      o.stride = 1;
      o.cols = 1;
      op.operands[m] = o;
      op.n_operands = m + 1;
      op.scratch_columns = std::max(
          op.scratch_columns,
          op.n_operands + 3);
      rec.numbers_made_in_the_rows[m] = true;
      seg.nodes[node_idx].arguments[arg_idx].kind = an_operand;
      seg.nodes[node_idx].arguments[arg_idx].index = m;
      seg.nodes[node_idx].arguments[arg_idx].number = 0.0;
      return m;

}
inline void promote_recurrence_to_patterned(recurrence_of_an_operation& rec,
                                            const long op_R) {

      if (rec.pattern_of_row != nullptr || op_R <= 0) return;
      std::int8_t* const pat = bytes_kept_for_a_read<std::int8_t>(op_R);
      long* const seqs = rows_kept_for_a_read(op_R);
      //// (the rows that hold nodes, in row order, and their first sequences)
      long* const rows_of_nodes = rows_kept_for_a_read(op_R);
      long* const seqs_of_nodes = rows_kept_for_a_read(op_R);
      rec.rows_with_nodes = rows_of_nodes;
      rec.first_seq_of_rows_with_nodes = seqs_of_nodes;
      rec.n_rows_with_nodes = 0;
      std::memset(pat, -1, static_cast<std::size_t>(op_R));
      std::fill(seqs, seqs + op_R, -1L);
      bool contig = true;
      long prev_written = -1;
      long first_w = op_R;
      for (int s = 0; s < rec.n_segments; s++) {
            const segment_of_a_recurrence& seg = rec.segments[s];
            for (long r = seg.first_row; r <= seg.last_row && r < op_R; r++) {
                  if (prev_written >= 0 && r != prev_written + 1) contig = false;
                  if (r < first_w) first_w = r;
                  pat[r] = static_cast<std::int8_t>(s);
                  seqs[r] = seg.n_nodes > 0
                      ? (seg.first_sequence + (r - seg.first_row) * seg.stride) : -1L;
                  if (seg.n_nodes > 0) note_a_row_with_nodes(rec, r, seqs[r]);
                  prev_written = r;
            }
      }
      rec.pattern_of_row = pat;
      rec.first_seq_of_row = seqs;
      rec.patterned_first = first_w;
      rec.patterned_last = prev_written;
      rec.patterned_rows = op_R;
      rec.patterned_contiguous = contig;

}
inline bool recurrence_matches_any_template(operation& op,
                                            recurrence_of_an_operation& rec,
                                            const std::uintptr_t bits,
                                            const long row) {

      if ((bits & (bit_of_a_handle | bit_of_a_node)) != (bit_of_a_handle | bit_of_a_node)) return false;
      if (row < 0 || row >= op.R || rec.n_segments <= 0) return false;
      const long last_written = rec.pattern_of_row != nullptr
          ? rec.patterned_last : rec.segments[rec.n_segments - 1].last_row;
      if (row <= last_written) return false;
      ring_of_the_thread& recorded = ring_of_this_thread();
      const long seq_bits = sequence_of_a_handle(bits);
      for (int t = 0; t < rec.n_segments; t++) {
            segment_of_a_recurrence& seg = rec.segments[t];
            if (seg.n_nodes == 0 || seg.value.kind != a_node_before) {
                  continue;
            }
            const long first = seq_bits - seg.value.index;
            if (first < recorded.first_of_the_evaluation) {
                  continue;
            }
            int var_operand[2 * most_nodes_of_a_row];
            std::uintptr_t var_read[2 * most_nodes_of_a_row];
            int vars_read = 0;
            int num_operand[2 * most_nodes_of_a_row];
            double num_read[2 * most_nodes_of_a_row];
            int nums_read = 0;
            int new_num_k[2 * most_nodes_of_a_row];
            int new_num_j[2 * most_nodes_of_a_row];
            double new_num_val[2 * most_nodes_of_a_row];
            int new_nums = 0;
            bool ok = true;
            for (int k = 0; k < seg.n_nodes && ok; k++) {
                  const long sequence = first + k;
                  const node_of_the_ring& node = recorded.nodes[place_in_the_ring(sequence)];
                  const node_of_a_row& expected = seg.nodes[k];
                  if (!node_is_in_the_ring(recorded, node, sequence) || node.made != nullptr || node.recurrence >= 0
                      || node.name != expected.name) {
                        ok = false;
                        break;
                  }
                  for (int j = 0; j < 2 && ok; j++) {
                        const argument_of_a_row& e = expected.arguments[j];
                        const operand_of_a_node& actual = node.operands[j];
                        if (e.kind == an_operand && !actual.is_a_number && (actual.bits & bit_of_a_handle) == 0
                            && actual.bits != 0
                            && (rec.vars_made_in_the_rows[e.index] || op.operands[e.index].kind == one_var)) {
                              bool seen = false;
                              for (int q = 0; q < vars_read; q++) {
                                    if (var_operand[q] != e.index) {
                                          continue;
                                    }
                                    if (var_read[q] != actual.bits) {
                                          ok = false;
                                          break;
                                    }
                                    seen = true;
                                    break;
                              }
                              if (ok && !seen) {
                                    var_operand[vars_read] = e.index;
                                    var_read[vars_read] = actual.bits;
                                    vars_read++;
                              }
                              continue;
                        }
                        if (e.kind == an_operand && actual.is_a_number && rec.numbers_made_in_the_rows[e.index]) {
                              bool seen = false;
                              for (int q = 0; q < nums_read; q++) {
                                    if (num_operand[q] != e.index) {
                                          continue;
                                    }
                                    if (std::memcmp(
                                            &num_read[q],
                                            &actual.number,
                                            sizeof(double)) != 0) {
                                          ok = false;
                                          break;
                                    }
                                    seen = true;
                                    break;
                              }
                              if (ok && !seen) {
                                    num_operand[nums_read] = e.index;
                                    num_read[nums_read] = actual.number;
                                    nums_read++;
                              }
                              continue;
                        }
                        if (e.kind == a_number && actual.is_a_number) {
                              if (std::memcmp(
                                      &e.number,
                                      &actual.number,
                                      sizeof(double)) != 0) {
                                    if (op.n_operands + new_nums >= max_operands) {
                                          ok = false;
                                          break;
                                    }
                                    new_num_k[new_nums] = k;
                                    new_num_j[new_nums] = j;
                                    new_num_val[new_nums] = actual.number;
                                    new_nums++;
                              }
                              continue;
                        }
                        if (!recurrence_argument_matches(op, rec, e, actual, first, row)) {
                              ok = false;
                        }
                  }
            }
            if (!ok) {
                  continue;
            }
            if (rec.pattern_of_row == nullptr) {
                  promote_recurrence_to_patterned(
                      rec,
                      op.R);
            }
            for (int q = 0; q < vars_read; q++) {
                  const int m = var_operand[q];
                  if (!rec.vars_made_in_the_rows[m]) {
                        if (var_read[q] == reinterpret_cast<std::uintptr_t>(op.operands[m].node)) {
                              continue;
                        }
                        operand_made_a_column_of_vars(
                            op,
                            rec,
                            m);
                  }
                  stan::math::var_value<double>* const column
                      = const_cast<stan::math::var_value<double>*>(op.operands[m].vars);
                  column[row] = stan::math::var_value<double>(
                      reinterpret_cast<stan::math::vari*>(var_read[q]));
            }
            for (int q = 0; q < nums_read; q++) {
                  const int m = num_operand[q];
                  double* const column = const_cast<double*>(op.operands[m].numbers);
                  column[row] = num_read[q];
            }
            for (int q = 0; q < new_nums; q++) {
                  const int m = operand_made_a_column_of_numbers(
                      op,
                      rec,
                      seg,
                      new_num_k[q],
                      new_num_j[q]);
                  if (m >= 0) {
                        double* const column = const_cast<double*>(op.operands[m].numbers);
                        column[row] = new_num_val[q];
                  }
            }
            if (rec.patterned_last >= 0 && row != rec.patterned_last + 1) rec.patterned_contiguous = false;
            if (row < rec.patterned_first) rec.patterned_first = row;
            rec.pattern_of_row[row] = static_cast<std::int8_t>(t);
            if (rec.first_seq_of_row != nullptr) rec.first_seq_of_row[row] = first;
            if (seg.n_nodes > 0) note_a_row_with_nodes(rec, row, first);
            rec.patterned_last = row;
            for (int k = 0; k < seg.n_nodes; k++) {
                  node_of_the_ring& node = recorded.nodes[place_in_the_ring(first + k)];
                  node.recurrence = op.recurrence;
                  node.row = row;
                  node.node = k;
            }
            return true;
      }
      return false;

}
inline bool recurrence_continues(operation& op,
                                  recurrence_of_an_operation& rec,
                                  const std::uintptr_t bits,
                                  const long row) {

      if (rec.pattern_of_row != nullptr) return false;
      segment_of_a_recurrence& last = rec.segments[rec.n_segments - 1];
      if (row != last.last_row + 1 || last.n_nodes == 0 || last.value.kind != a_node_before) return false;
      if ((bits & (bit_of_a_handle | bit_of_a_node)) != (bit_of_a_handle | bit_of_a_node)) return false;
      const long first = sequence_of_a_handle(bits) - last.value.index;
      ring_of_the_thread& recorded = ring_of_this_thread();
      if (first < recorded.first_of_the_evaluation) return false;
      const long rows = last.last_row - last.first_row + 1;
      const long step = first - last.first_sequence;
      if (rows == 1 ? step < last.n_nodes : step != rows * last.stride) return false;
      node_of_the_ring* first_node = nullptr;
      //// (s7i: the vars of no handle the row reads where the segment reads a var of the row: one an operand)
      int var_operand[2 * most_nodes_of_a_row];
      std::uintptr_t var_read[2 * most_nodes_of_a_row];
      int vars_read = 0;
      int num_operand[2 * most_nodes_of_a_row];
      double num_read[2 * most_nodes_of_a_row];
      int nums_read = 0;
      int new_num_k[2 * most_nodes_of_a_row];
      int new_num_j[2 * most_nodes_of_a_row];
      double new_num_val[2 * most_nodes_of_a_row];
      int new_nums = 0;
      for (int k = 0; k < last.n_nodes; k++) {
            const long sequence = first + k;
            node_of_the_ring& node = recorded.nodes[place_in_the_ring(sequence)];
            if (k == 0) {
                  first_node = &node;
            }
            const node_of_a_row& expected = last.nodes[k];
            if (!node_is_in_the_ring(recorded, node, sequence) || node.made != nullptr || node.recurrence >= 0) {
                  return false;
            }
            if (node.name != expected.name) {
                  return false;
            }
            for (int j = 0; j < 2; j++) {
                  const argument_of_a_row& e = expected.arguments[j];
                  const operand_of_a_node& actual = node.operands[j];
                  if (e.kind == an_operand && !actual.is_a_number && (actual.bits & bit_of_a_handle) == 0
                      && actual.bits != 0
                      && (rec.vars_made_in_the_rows[e.index] || op.operands[e.index].kind == one_var)) {
                        bool seen = false;
                        for (int q = 0; q < vars_read; q++) {
                              if (var_operand[q] != e.index) {
                                    continue;
                              }
                              if (var_read[q] != actual.bits) {
                                    return false;
                              }
                              seen = true;
                              break;
                        }
                        if (!seen) {
                              var_operand[vars_read] = e.index;
                              var_read[vars_read] = actual.bits;
                              vars_read++;
                        }
                        continue;
                  }
                  if (e.kind == an_operand && actual.is_a_number && rec.numbers_made_in_the_rows[e.index]) {
                        bool seen = false;
                        for (int q = 0; q < nums_read; q++) {
                              if (num_operand[q] != e.index) {
                                    continue;
                              }
                              if (std::memcmp(
                                      &num_read[q],
                                      &actual.number,
                                      sizeof(double)) != 0) {
                                    return false;
                              }
                              seen = true;
                              break;
                        }
                        if (!seen) {
                              num_operand[nums_read] = e.index;
                              num_read[nums_read] = actual.number;
                              nums_read++;
                        }
                        continue;
                  }
                  if (e.kind == a_number && actual.is_a_number) {
                        if (std::memcmp(
                                &e.number,
                                &actual.number,
                                sizeof(double)) != 0) {
                              if (op.n_operands + new_nums >= max_operands) {
                                    return false;
                              }
                              new_num_k[new_nums] = k;
                              new_num_j[new_nums] = j;
                              new_num_val[new_nums] = actual.number;
                              new_nums++;
                        }
                        continue;
                  }
                  if (!recurrence_argument_matches(op, rec, e, actual, first, row)) {
                        return false;
                  }
            }
      }
      if (row >= op.R) {
            return false;
      }
      for (int q = 0; q < vars_read; q++) {
            const int m = var_operand[q];
            if (!rec.vars_made_in_the_rows[m]) {
                  if (var_read[q] == reinterpret_cast<std::uintptr_t>(op.operands[m].node)) {
                        continue;
                  }
                  operand_made_a_column_of_vars(
                      op,
                      rec,
                      m);
            }
            stan::math::var_value<double>* const column
                = const_cast<stan::math::var_value<double>*>(op.operands[m].vars);
            column[row] = stan::math::var_value<double>(
                reinterpret_cast<stan::math::vari*>(var_read[q]));
      }
      for (int q = 0; q < nums_read; q++) {
            const int m = num_operand[q];
            double* const column = const_cast<double*>(op.operands[m].numbers);
            column[row] = num_read[q];
      }
      for (int q = 0; q < new_nums; q++) {
            const int m = operand_made_a_column_of_numbers(
                op,
                rec,
                last,
                new_num_k[q],
                new_num_j[q]);
            if (m >= 0) {
                  double* const column = const_cast<double*>(op.operands[m].numbers);
                  column[row] = new_num_val[q];
            }
      }
      if (rows == 1) last.stride = step;
      last.last_row = row;
      if (last.n_nodes == 1) {
            first_node->recurrence = op.recurrence;
            first_node->row = row;
            first_node->node = 0;
            return true;
      }
      for (int k = 0; k < last.n_nodes; k++) {
            node_of_the_ring& node = recorded.nodes[place_in_the_ring(first + k)];
            node.recurrence = op.recurrence;
            node.row = row;
            node.node = k;
      }
      return true;

}
inline std::uintptr_t payload_of_a_recorded_operand(const operand_of_a_node& operand) {

      static_assert(sizeof(std::uintptr_t) == sizeof(double), "operand payload size");
      std::uintptr_t value = operand.bits;
      if (operand.is_a_number) std::memcpy(&value, &operand.number, sizeof(double));
      return value;

}
inline bool advance_the_recording_prediction(prediction_of_a_recurrence& prediction) {

      long row;
      long sequence;
      if (__builtin_add_overflow(prediction.row, 1L, &row)
          || __builtin_add_overflow(prediction.sequence, prediction.stride, &sequence)
          || row >= most_rows_of_a_handle
          || sequence > (std::numeric_limits<long>::max() >> 2) - most_nodes_of_a_row) return false;
      prediction.row = row;
      prediction.sequence = sequence;
      prediction.expected_next_sequence = sequence + prediction.n_nodes;
      prediction.expected_value_handle = handle_of_a_node(sequence + prediction.value_index);
      prediction.lean_base_handle = handle_of_a_node(sequence);
      for (int k = 0; k < prediction.n_nodes; k++) {
            pattern_of_a_recorded_node& node = prediction.nodes[k];
            for (int j = 0; j < 2; j++) {
                  if (node.kinds[j] == the_row_before) {
                        prediction.payloads[j][k] = handle_of_a_row(prediction.held, row - 1);
                  } else if (node.kinds[j] == a_node_before) {
                        prediction.payloads[j][k] = handle_of_a_node(sequence + node.indices[j]);
                  } else if (node.kinds[j] == an_operand && node.indices[j] >= 0) {
                        prediction.payloads[j][k] = handle_of_a_row(node.indices[j], row);
                  }
            }
      }
      return true;

}
__attribute__((always_inline)) inline bool advance_the_confirmed_prediction(prediction_of_a_recurrence& prediction) {

      constexpr long last_sequence = (std::numeric_limits<long>::max() >> 2) - most_nodes_of_a_row;
      constexpr std::uintptr_t last_base_handle
          = (static_cast<std::uintptr_t>(last_sequence) << 2) | bit_of_a_handle | bit_of_a_node;
      if constexpr (true) {
            const std::uintptr_t seq_step = static_cast<std::uintptr_t>(prediction.stride) << 2;
            const std::uintptr_t next_base = prediction.lean_base_handle + seq_step;
            if (prediction.row + 1 >= most_rows_of_a_handle || next_base > last_base_handle) return false;
            prediction.row = prediction.row + 1;
            prediction.lean_base_handle = next_base;
            prediction.expected_value_handle = prediction.expected_value_handle + seq_step;
            const int n_row = static_cast<int>(prediction.moving_row_mask);
            const int nm = prediction.n_moving_payloads;
            constexpr std::uintptr_t row_step = static_cast<std::uintptr_t>(1) << 24;
            static_assert(most_nodes_of_a_row == 8
                              && sizeof(prediction.payloads) == 2 * most_nodes_of_a_row * sizeof(std::uintptr_t),
                          "prediction.payloads is contiguous 2x8");
            std::uintptr_t* const flat = reinterpret_cast<std::uintptr_t*>(&prediction.payloads);
            for (int i = 0; i < n_row; i = i + 1) {
                  const std::size_t idx = prediction.moving_indices[i];
                  flat[idx] = flat[idx] + row_step;
            }
            for (int i = n_row; i < nm; i = i + 1) {
                  const std::size_t idx = prediction.moving_indices[i];
                  flat[idx] = flat[idx] + seq_step;
            }
            return true;
      } else {
      written_on_its_own(prediction.row, prediction.row + 1);
      const long next_sequence = prediction.sequence + prediction.stride;
      written_on_its_own(prediction.sequence, next_sequence);
      prediction.expected_next_sequence = next_sequence + prediction.n_nodes;
      prediction.expected_value_handle = handle_of_a_node(next_sequence + prediction.value_index);
      const int nm = prediction.n_moving_payloads;
      for (int i = 0; i < nm; i++) {
            const int idx = prediction.moving_indices[i];
            std::uintptr_t& slot = prediction.payloads[idx >> 3][idx & 7];
            written_on_its_own(slot, slot + prediction.moving_steps[i]);
      }
      return true;
      }

}
inline void prepare_the_recording_prediction(state_of_the_thread& state,
                                             operation& op,
                                             recurrence_of_an_operation& rec) {

      prediction_of_a_recurrence& prediction = state.recording;
      stop_the_confirmed_row(prediction);
      prediction.op = nullptr;
      prediction.lean_base_handle = 0;
      prediction.moving_row_mask = 0;
      prediction.moving_seq_mask = 0;
      prediction.c09_noop_fast_slot = 0;
      if (!rec.open || op.reads_the_nuisance_block || rec.n_segments == 0 || rec.pattern_of_row != nullptr) return;
      segment_of_a_recurrence& seg = rec.segments[rec.n_segments - 1];
      const long rows = seg.last_row - seg.first_row;
      if (rows < 1 || seg.n_nodes < 1 || seg.stride < seg.n_nodes || seg.value.kind != a_node_before
          || seg.value.index < 0 || seg.value.index >= seg.n_nodes) return;
      long offset;
      long sequence;
      if (__builtin_mul_overflow(rows, seg.stride, &offset)
          || __builtin_add_overflow(seg.first_sequence, offset, &sequence)
          || seg.stride > (1L << 50)
          || sequence < 0 || seg.last_row >= most_rows_of_a_handle - 1) return;
      prediction.rec = &rec;
      prediction.segment = &seg;
      prediction.held = rec.operation;
      prediction.held_plus_one = static_cast<std::uintptr_t>(rec.operation + 1);
      prediction.recurrence = op.recurrence;
      prediction.row = seg.last_row;
      prediction.sequence = sequence;
      prediction.stride = seg.stride;
      prediction.n_nodes = seg.n_nodes;
      prediction.n_segments = rec.n_segments;
      prediction.value_index = seg.value.index;
      prediction.n_operands = op.n_operands;
      for (int j = 0; j < op.n_operands; j++) prediction.used[j] = false;
      prediction.n_moving_payloads = 0;
      for (int k = 0; k < most_nodes_of_a_row; k++) {
            prediction.payloads[0][k] = 0;
            prediction.payloads[1][k] = 0;
            prediction.keys[k] = -1;
      }
      for (int k = 0; k < seg.n_nodes; k++) {
            pattern_of_a_recorded_node& node = prediction.nodes[k];
            node.name = seg.nodes[k].name;
            for (int j = 0; j < 2; j++) {
                  const argument_of_a_row& argument = seg.nodes[k].arguments[j];
                  node.kinds[j] = static_cast<signed char>(argument.kind);
                  node.numbers[j] = argument.kind == a_number;
                  node.indices[j] = argument.index;
                  if (argument.kind == a_number) {
                        std::memcpy(&prediction.payloads[j][k], &argument.number, sizeof(double));
                  } else if (argument.kind == an_operand) {
                        const int m = argument.index;
                        const operand& source = op.operands[m];
                        prediction.used[m] = true;
                        prediction.operands[m] = source;
                        if (source.kind == one_var) {
                              prediction.sources[m] = nullptr;
                              node.indices[j] = -1;
                              prediction.payloads[j][k] = reinterpret_cast<std::uintptr_t>(source.node);
                        } else if (rec.vars_made_in_the_rows[m]) {
                              //// (s7j: a column of vars made in the rows: the row's var taken where it comes)
                              prediction.sources[m] = nullptr;
                              node.indices[j] = -2 - m;
                              prediction.payloads[j][k] = 0;
                        } else if (rec.numbers_made_in_the_rows[m]) {
                              prediction.sources[m] = nullptr;
                              node.indices[j] = -2 - m;
                              node.numbers[j] = true;
                              prediction.payloads[j][k] = 0;
                        } else {
                              if ((source.kind != held_operation && source.kind != cut_numbers_with_adjoints)
                                  || source.operation < 0
                                  || (source.operation >= rec.operation
                                      && !state.pool[source.operation].reads_the_nuisance_block)
                                  || source.vars != nullptr) return;
                              prediction.sources[m] = &state.pool[source.operation];
                              node.indices[j] = source.operation;
                        }
                  }
            }
      }
      if (!advance_the_recording_prediction(prediction)) return;
      prediction.op = &op;
      //// (the row confirmed: each payload's step from one row to the next, the operations read that are no
      ////  recurrence; the recurrence's rows its handles)
      if (rec.operation >= most_operations_of_a_handle) return;
      prediction.n_moving_payloads = 0;
      prediction.moving_row_mask = 0;
      prediction.moving_seq_mask = 0;
      for (int i = 0; i < 2 * most_nodes_of_a_row; i++) {
            prediction.moving_steps[i] = 0;
            prediction.moving_indices[i] = 0;
      }
      int n_row_moving = 0;
      for (int k = 0; k < seg.n_nodes; k++) {
            const pattern_of_a_recorded_node& node = prediction.nodes[k];
            for (int j = 0; j < 2; j++) {
                  if (node.kinds[j] == the_row_before || (node.kinds[j] == an_operand && node.indices[j] >= 0)) {
                        prediction.moving_indices[n_row_moving] = static_cast<unsigned char>((j << 3) | k);
                        n_row_moving = n_row_moving + 1;
                  }
            }
      }
      int nm = n_row_moving;
      for (int k = 0; k < seg.n_nodes; k++) {
            const pattern_of_a_recorded_node& node = prediction.nodes[k];
            for (int j = 0; j < 2; j++) {
                  if (node.kinds[j] == a_node_before) {
                        prediction.moving_indices[nm] = static_cast<unsigned char>((j << 3) | k);
                        nm = nm + 1;
                  }
            }
      }
      prediction.moving_row_mask = static_cast<std::uint16_t>(n_row_moving);
      prediction.n_moving_payloads = nm;
      op.shared = true;
      prediction.n_sources_with_no_recurrence = 0;
      for (int m = 0; m < op.n_operands; m++) {
            if (prediction.used[m] && prediction.sources[m] != nullptr && prediction.sources[m]->recurrence < 0) {
                  const int count = prediction.n_sources_with_no_recurrence++;
                  const long src = op.operands[m].operation;
                  prediction.sources_with_no_recurrence[count] = src;
                  state.pool[src].shared = true;
            }
      }
      prediction.source0_plus_one = prediction.n_sources_with_no_recurrence > 0
          ? static_cast<std::uintptr_t>(prediction.sources_with_no_recurrence[0] + 1) : 0;
      prediction.ring = &ring_of_this_thread();
      prediction.matched = 0;
      if (__builtin_expect(prediction.cols_written_in_row != 0, 0)) {
            prediction.cols_written_in_row = 0;
      }
      prediction.fast = true;
      prediction.lean_fast_outside = (state.inside == 0) ? 1 : 0;
      //// (the lean path: every node's key, and the row taken by it when no node reads a column of vars made in
      ////  the rows)
      bool every_node_takes_payloads = true;
      bool every_node_reads_a_handle = true;
      for (int k = 0; k < seg.n_nodes; k++) {
            const pattern_of_a_recorded_node& node = prediction.nodes[k];
            prediction.keys[k] = key_of_a_call(node.name, node.numbers[0], node.numbers[1]);
            //// (as the general path tells a node that reads a column of vars made in the rows)
            if ((node.indices[0] < -1 && node.kinds[0] == an_operand)
                || (node.indices[1] < -1 && node.kinds[1] == an_operand)
                || (node.kinds[0] == an_operand && node.indices[0] == -1 && (prediction.payloads[0][k] & 3) != 0)
                || (node.kinds[1] == an_operand && node.indices[1] == -1 && (prediction.payloads[1][k] & 3) != 0)) {
                  every_node_takes_payloads = false;
            }
            const bool arg0_handle = (node.numbers[0] == false)
                && (node.kinds[0] == a_node_before
                    || node.kinds[0] == the_row_before
                    || (node.kinds[0] == an_operand
                        && (node.indices[0] >= 0
                            || (prediction.payloads[0][k] & bit_of_a_handle) != 0)));
            const bool arg1_handle = (node.numbers[1] == false)
                && (node.kinds[1] == a_node_before
                    || node.kinds[1] == the_row_before
                    || (node.kinds[1] == an_operand
                        && (node.indices[1] >= 0
                            || (prediction.payloads[1][k] & bit_of_a_handle) != 0)));
            if (arg0_handle == false && arg1_handle == false) {
                  every_node_reads_a_handle = false;
            }
      }
      prediction.next_of_the_ring = &prediction.ring->next;
      prediction.lean_nodes_of_the_rows = every_node_takes_payloads ? prediction.n_nodes : 0;
      //// (and only while no call is in the ring at or past the row's first sequence: the ring's next less the
      ////  row's first is then the lean path's own count)
      if constexpr (true) {
            prediction.lean_nodes = (prediction.stride == prediction.n_nodes
                                     && *prediction.next_of_the_ring == prediction.sequence)
                                        ? prediction.lean_nodes_of_the_rows : 0;
            if (prediction.lean_nodes > 0 && every_node_reads_a_handle
                && ::nico::made_once_per_chain::state_of_this_chain().c09_chunk_active == 0) {
                  disarm_scalar_vec_loop();
            }
      } else {
      prediction.lean_nodes = *prediction.next_of_the_ring <= prediction.sequence
                                  ? prediction.lean_nodes_of_the_rows : 0;
      }

}
inline bool predicted_row_is_recorded(prediction_of_a_recurrence& prediction,
                                      ring_of_the_thread& recorded,
                                      const long held,
                                      const std::uintptr_t bits,
                                      const long row) {

      if (prediction.op == nullptr || prediction.held != held || prediction.row != row) return false;
      sync_lean_payloads(prediction);
      operation& op = *prediction.op;
      recurrence_of_an_operation& rec = *prediction.rec;
      segment_of_a_recurrence& seg = *prediction.segment;
      if (!rec.open || rec.operation != held || op.reads_the_nuisance_block
          || op.recurrence != prediction.recurrence
          || rec.n_segments != prediction.n_segments || op.n_operands != prediction.n_operands
          || &rec.segments[rec.n_segments - 1] != &seg || seg.last_row != row - 1
          || seg.stride != prediction.stride || seg.n_nodes != prediction.n_nodes
          || seg.value.kind != a_node_before || seg.value.index != prediction.value_index
          || prediction.sequence < recorded.first_of_the_evaluation
          || bits != handle_of_a_node(prediction.sequence + prediction.value_index)) return false;
      for (int j = 0; j < prediction.n_operands; j++) {
            if (!prediction.used[j]) continue;
            const operand& source = op.operands[j];
            if (!same_operand(source, prediction.operands[j])) return false;
            const operation* actual = prediction.sources[j];
            if (actual != nullptr
                && (source.vars != nullptr || actual->R != op.R
                    || source.kind != (actual->reads_the_nuisance_block
                        ? cut_numbers_with_adjoints : held_operation))) return false;
      }
      std::uint16_t seen_mask = 0;
      std::uintptr_t seen_bits[max_operands] = {};
      for (int k = 0; k < prediction.n_nodes; k++) {
            const long sequence = prediction.sequence + k;
            const node_of_the_ring& actual = recorded.nodes[place_in_the_ring(sequence)];
            const pattern_of_a_recorded_node& expected = prediction.nodes[k];
            if (!node_is_in_the_ring(recorded, actual, sequence) || actual.made != nullptr
                || actual.recurrence >= 0) return false;
            std::uintptr_t difference = static_cast<std::uintptr_t>(actual.name ^ expected.name)
                | static_cast<std::uintptr_t>(actual.operands[0].is_a_number != expected.numbers[0])
                | static_cast<std::uintptr_t>(actual.operands[1].is_a_number != expected.numbers[1]);
            for (int j = 0; j < 2; j++) {
                  const operand_of_a_node& o = actual.operands[j];
                  stan::math::var_value<double>* const vcol = column_of_an_argument_of(
                      prediction,
                      expected,
                      j);
                  double* const ncol = number_column_of_an_argument_of(
                      prediction,
                      expected,
                      j);
                  if (vcol == nullptr && ncol == nullptr) {
                        difference |= payload_of_a_recorded_operand(o) ^ prediction.payloads[j][k];
                  } else if (vcol != nullptr) {
                        const bool bad = o.is_a_number || o.bits == 0
                            || (o.bits & bit_of_a_handle) != 0 || row >= op.R;
                        difference |= static_cast<std::uintptr_t>(bad);
                        if (!bad) {
                              const int m = static_cast<int>(-2 - expected.indices[j]);
                              const std::uint16_t bit = static_cast<std::uint16_t>(1U << m);
                              if ((seen_mask & bit) != 0) {
                                    if (seen_bits[m] != o.bits) {
                                          difference |= 1;
                                    }
                              } else {
                                    seen_mask |= bit;
                                    seen_bits[m] = o.bits;
                              }
                        }
                  } else {
                        const bool bad = !o.is_a_number || row >= op.R;
                        difference |= static_cast<std::uintptr_t>(bad);
                        if (!bad) {
                              const int m = static_cast<int>(-2 - expected.indices[j]);
                              const std::uint16_t bit = static_cast<std::uint16_t>(1U << m);
                              std::uintptr_t nbits = 0;
                              std::memcpy(
                                  &nbits,
                                  &o.number,
                                  sizeof(double));
                              if ((seen_mask & bit) != 0) {
                                    if (seen_bits[m] != nbits) {
                                          difference |= 1;
                                    }
                              } else {
                                    seen_mask |= bit;
                                    seen_bits[m] = nbits;
                              }
                        }
                  }
            }
            if (difference != 0) {
                  return false;
            }
      }
      for (int k = 0; k < prediction.n_nodes; k++) {
            const node_of_the_ring& actual = recorded.nodes[place_in_the_ring(prediction.sequence + k)];
            const pattern_of_a_recorded_node& expected = prediction.nodes[k];
            for (int j = 0; j < 2; j++) {
                  stan::math::var_value<double>* const column = column_of_an_argument_of(
                      prediction,
                      expected,
                      j);
                  if (column != nullptr) {
                        column[row] = stan::math::var_value<double>(
                            reinterpret_cast<stan::math::vari*>(actual.operands[j].bits));
                        continue;
                  }
                  double* const num_col = number_column_of_an_argument_of(
                      prediction,
                      expected,
                      j);
                  if (num_col != nullptr) {
                        num_col[row] = actual.operands[j].number;
                  }
            }
      }
      seg.last_row = row;
      prediction.cols_written_in_row = 0;
      for (int k = 0; k < prediction.n_nodes; k++) {
            node_of_the_ring& node = recorded.nodes[place_in_the_ring(prediction.sequence + k)];
            node.recurrence = op.recurrence;
            node.row = row;
            node.node = k;
      }
      if (advance_the_recording_prediction(prediction) == false) {
            prediction.op = nullptr;
            prediction.fast = false;
            prediction.lean_fast_outside = 0;
      }
      //// (the row recorded in the ring and confirmed: the lean path takes the next row again, the ring's next
      ////  sequence now the row's own count again)
      prediction.matched = 0;
      if constexpr (true) {
            prediction.lean_nodes = (prediction.fast && prediction.stride == prediction.n_nodes
                                     && *prediction.next_of_the_ring == prediction.sequence)
                                        ? prediction.lean_nodes_of_the_rows : 0;
      } else {
      prediction.lean_nodes = prediction.fast && *prediction.next_of_the_ring <= prediction.sequence
                                  ? prediction.lean_nodes_of_the_rows : 0;
      }
      return true;

}
//// (a handle written at row i of a vector of R rows with this source: the recurrence it is folded into, the
//// source's own or a new one; -1 when it cannot be)
inline long folded_into_a_recurrence(const operand& source,
                                     const long R,
                                     const std::uintptr_t bits,
                                     const long i,
                                     const bool continuation_tried) {

      state_of_the_thread& state = state_of_this_thread();
      const long held = source.kind == held_operation ? source.operation : -1;
      recurrence_of_an_operation* rec = held >= 0 && state.pool[held].recurrence >= 0
          ? &state.recurrences[state.pool[held].recurrence] : nullptr;
      const bool extends = rec != nullptr && rec->open;
      if (extends && !continuation_tried && recurrence_continues(state.pool[held], *rec, bits, i)) return held;
      if (extends && recurrence_matches_any_template(state.pool[held], *rec, bits, i)) return held;
      row_being_written w;
      w.F = extends ? held : state.taken;
      w.R = R;
      w.i = i;
      if (extends) {
            const operation& op = state.pool[held];
            w.rec = rec;
            w.n_operands = op.n_operands;
            for (int j = 0; j < op.n_operands; j++) w.operands[j] = op.operands[j];
      } else {
            w.operands[0] = source;
      }
      w.row.first_row = i;
      w.row.last_row = i;
      if (!argument_of_the_row(w, bits, w.row.value) || !nodes_in_their_order(w)) return -1;
      if (extends) {
            if (!recurrence_takes_the_row(state.recurrences[state.pool[held].recurrence], w.row, R)) return -1;
            operation& op = state.pool[held];
            //// (a recurrence that becomes a scan here: the checkpoints of a scan, which it was made without)
            if (!op.scans && a_row_reads_the_row_before(w.row)) {
                  op.scans = true;
                  size_the_checkpoints_of_a_scan(op, op.small_values.rows());
            }
            for (int j = op.n_operands; j < w.n_operands; j++) op.operands[j] = w.operands[j];
            op.n_operands = w.n_operands;
            op.scratch_columns = std::max(3, w.n_operands + 3);
      } else {
            const long k = next_operation();
            operation& op = state.pool[k];
            op.name = static_cast<int>(::nico::chunked_var::call::of_a_recurrence);
            op.propto = false;
            op.reads_the_nuisance_block = false;
            op.gathers = false;
            op.source = 0;
            op.source_rows_of = nullptr;
            op.folds = false;
            op.selects_one_row = false;
            //// (a scan only when a row reads the row before it)
            op.scans = a_row_reads_the_row_before(w.row);
            op.rows = nullptr;
            op.n_operands = w.n_operands;
            for (int j = 0; j < w.n_operands; j++) op.operands[j] = w.operands[j];
            op.R = R;
            op.one_piece = !rows_are_cut(R);
            op.whole = nullptr;
            op.part = nullptr;
            op.forward = &kernel_of_a_recurrence::forward;
            op.reverse = &kernel_of_a_recurrence::reverse;
            op.replay = &replay_of_a_recurrence;
            //// (its operands' adjoints, the two weights of a log_sum_exp and the adjoints of its rows)
            op.scratch_columns = std::max(3, w.n_operands + 3);
            const long r = state.recurrences_taken++;
            if (r >= static_cast<long>(state.recurrences.size())) {
                  if (state.completed > 0) state.made_after_the_first += 1;
                  the_vector_of_the_engine_may_grow(state.recurrences, state.recurrences.size() + 1, "the recurrences of the thread");
                  state.recurrences.emplace_back();
            }
            recurrence_of_an_operation& made = state.recurrences[r];
            made.operation = k;
            made.open = true;
            for (int j = 0; j < max_operands; j++) {
                  made.vars_made_in_the_rows[j] = false;
                  made.numbers_made_in_the_rows[j] = false;
            }
            made.pattern_of_row = nullptr;
            made.first_seq_of_row = nullptr;
            made.rows_with_nodes = nullptr;
            made.first_seq_of_rows_with_nodes = nullptr;
            made.n_rows_with_nodes = 0;
            made.patterned_first = 0;
            made.patterned_last = -1;
            made.patterned_rows = R;
            made.patterned_contiguous = true;
            made.n_segments = 1;
            made.segments[0] = w.row;
            op.recurrence = r;
            size_the_workspace(op, 1, 0);
      }
      const long r = state_of_this_thread().pool[w.F].recurrence;
      for (int k = 0; k < w.row.n_nodes; k++) {
            node_of_the_ring& node = ring_of_this_thread().nodes[place_in_the_ring(w.row.first_sequence + k)];
            node.recurrence = r;
            node.row = i;
            node.node = k;
      }
      return w.F;

}
//// (cut RV2 (a): the row vector's fill overloads, defined in operations_piece_07.hpp beside the column's)
inline bool vec_collapse_is_held_target(const Eigen::Matrix<stan::math::var_value<double>, 1, -1>& x) noexcept;
inline bool vec_collapse_arm_at_row(Eigen::Matrix<stan::math::var_value<double>, 1, -1>& x,
                                    const stan::math::var_value<double>& y,
                                    const long start_row);
//// (t1: v[i] = y of Stan's own vector of vars: a handle y at row 0, or at the row after the last row written into the
////  same vector, makes the vector the operation of its rows, row i folded; false: Stan's own write)
template <typename V>
inline bool a_handle_written_into_stans_own_vector(V& x,
                                                   const stan::math::var& y,
                                                   const long i) {

      const void* const self = static_cast<const void*>(&x);
      const bool in_turn = i == 0 || (self == own_vector_written_last && i == own_vector_row_written_last + 1);
      own_vector_written_last = self;
      own_vector_row_written_last = i;
      constexpr bool is_col = is_a_column_of_var<V>::value;
      constexpr bool is_row = std::is_same<std::decay_t<V>, Eigen::Matrix<stan::math::var, 1, -1>>::value;
      //// (cut RV2 e: a row vector's fill is the column's, through the row overloads)
      if constexpr (is_col || is_row) {
            if (vec_collapse_is_pending_target(self, i)) {
                  return vec_collapse_write_row(x, y, i);
            }
      }
      if ((y.vi_.raw() & bit_of_a_handle) == 0 || !in_turn) {
            if constexpr (is_col || is_row) {
                  if (in_turn && i == 0) {
                        const int anchor_probe = 0;
                        vec_collapse_set_caller_anchor(reinterpret_cast<std::uintptr_t>(&anchor_probe));
                        return vec_collapse_arm_at_row(x, y, 0);
                  }
            }
            return false;
      }
      if constexpr (!is_col && !is_row) {
            return false;
      } else {
            if (pointer_to_the_state_of_this_chain() == nullptr || !chunking_is_on() || !evaluation_runs()) return false;
            state_of_the_thread& state = *pointer_to_the_state_of_this_chain();
            const long R = static_cast<long>(x.size());
            if (state.inside != 0 || state.reverse_ran || !rows_are_cut(R) || i >= R) return false;
            if constexpr (is_col || is_row) {
                  if (in_turn && i == 0) {
                        if (vec_collapse_has_planned_next_loop(R)
                            || ::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
                              const int anchor_probe = 0;
                              vec_collapse_set_caller_anchor(reinterpret_cast<std::uintptr_t>(&anchor_probe));
                              if (vec_collapse_arm_at_row(x, y, 0)) {
                                    return true;
                              }
                        }
                        if (!::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
                              vec_collapse_note_rec_start(static_cast<const void*>(&x), R);
                        }
                  }
            }
            //// (O(1) recurrence pre-check BEFORE scanning/copying all R elements: prevents O(R^2) scan +
            ////  O(R^2) arena memcpy on non-foldable for-loops such as eta[i] = a + u[g[i]] + b * x[i])
            write_the_held_nodes_into_the_ring(state.recording, true);
            {
                  row_being_written probe;
                  probe.F = state.taken;
                  probe.R = R;
                  probe.i = i;
                  probe.row.first_row = i;
                  probe.row.last_row = i;
                  if (!argument_of_the_row(probe, y.vi_.raw(), probe.row.value)
                      || !nodes_in_their_order(probe)) {
                        disarm_scalar_vec_loop();
                        if (rows_are_cut(R)) {
                              vec_collapse_throw_if_recurrence_owner_failed(static_cast<const void*>(&x), R);
                        }
                        if constexpr (is_col || is_row) {
                              if (in_turn && i == 0 && !::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
                                    const int anchor_probe = 0;
                                    vec_collapse_set_caller_anchor(reinterpret_cast<std::uintptr_t>(&anchor_probe));
                                    return vec_collapse_arm_at_row(x, y, 0);
                              }
                        }
                        return false;
                  }
            }
            const void* const clean_buf = off_tls_aux().own_vec_clean_buf;
            off_tls_aux().own_vec_clean_buf = nullptr;
            if (static_cast<const void*>(x.data()) != clean_buf) {
                  const std::uintptr_t* const bits = reinterpret_cast<const std::uintptr_t*>(x.data());
                  std::uintptr_t marks = 0;
                  for (long r = 0; r < R; r++) marks |= bits[r];
                  if ((marks & bit_of_a_handle) != 0) return false;
            }
            const std::uintptr_t w0 = *reinterpret_cast<const std::uintptr_t*>(&x);
            const bool reuse_pool_buf
                = (w0 & 7) == 0 && vars_are_in_the_pool_of_the_evaluation(x.data());
            stan::math::var* kept = reuse_pool_buf ? x.data() : vars_kept_for_a_read(R);
            if (!reuse_pool_buf) {
                  std::memcpy(static_cast<void*>(kept), static_cast<const void*>(x.data()),
                              static_cast<std::size_t>(R) * sizeof(stan::math::var));
            }
            operand source;
            source.kind = cut_vars;
            source.vars = kept;
            source.rows = R;
            source.leading = R;
            source.stride = 1;
            source.cols = 1;
            const long F = folded_into_a_recurrence(source, R, y.vi_.raw(), i, false);
            if (F < 0) {
                  //// (cut FB1: the R numbers carved for the fold given back, so a fold that fails at row after row does
                  ////  not carve R numbers at each: R x R before the seal)
                  if (!reuse_pool_buf) {
                        give_back_the_last_numbers_of_the_evaluation(reinterpret_cast<const double*>(kept), R);
                  }
                  disarm_scalar_vec_loop();
                  if (rows_are_cut(R)) {
                        vec_collapse_throw_if_recurrence_owner_failed(static_cast<const void*>(&x), R);
                  }
                  if constexpr (is_col || is_row) {
                        if (in_turn && i == 0 && !::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
                              const int anchor_probe = 0;
                              vec_collapse_set_caller_anchor(reinterpret_cast<std::uintptr_t>(&anchor_probe));
                              return vec_collapse_arm_at_row(x, y, 0);
                        }
                  }
                  return false;
            }
            if (reuse_pool_buf) {
                  a_pointer_is_bound(kept);
            }
            operation& folded = state.pool[F];
            if constexpr (is_col) {
                  storage_of(x).nico_hold(static_cast<std::uintptr_t>(F + 1), R);
            } else {
                  reinterpret_cast<Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>&>(x).nico_hold(static_cast<std::uintptr_t>(F + 1), R);
            }
            if (!::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
                  vec_collapse_update_probe_held_op(static_cast<const void*>(&x), F);
                  vec_collapse_note_owned_by_other_path(static_cast<const void*>(&x), R, F, i == 0);
            }
            prepare_the_recording_prediction(
                state,
                folded,
                state.recurrences[folded.recurrence]);
            y.vi_.hold_a_handle(
                handle_of_a_row(
                    F,
                    i),
                true);
            advance_scalar_vec_loop(
                static_cast<const void*>(&x),
                i,
                R);
            return true;
      }

}
//// (a handle written into a vector that holds an operation: folded into a recurrence the vector then holds, the
//// handle in the var written its row there)
template <typename V>
inline bool written_handle_is_folded(V& x,
                                     const stan::math::var& y,
                                     const long i) {

      using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
      const auto holds = [&]() {

            if constexpr (is_a_column_of_var<V>::value) {
                  return storage_of(x).nico_holds_an_operation();
            } else {
                  return reinterpret_cast<const row_storage&>(x).nico_holds_an_operation();
            }

      };
      const auto number_held = [&]() {

            if constexpr (is_a_column_of_var<V>::value) {
                  return storage_of(x).nico_operation();
            } else {
                  return reinterpret_cast<const row_storage&>(x).nico_operation();
            }

      };
      const auto waits = [&]() {
            if constexpr (is_a_column_of_var<V>::value) {
                  return storage_of(x).nico_waits();
            } else {
                  return false;
            }
      };
      const long R = static_cast<long>(x.size());
      state_of_the_thread& state = state_of_this_thread();
      if constexpr (is_a_column_of_var<V>::value) {
            constexpr bool no_direct_row_write = false;
            const std::uintptr_t raw = y.vi_.raw();
            if (!no_direct_row_write && state.inside == 0 && evaluation_runs() && chunking_is_on()
                && (raw & (bit_of_a_handle | bit_of_a_node)) == bit_of_a_handle) {
                  const long src_op = operation_of_a_handle(raw);
                  const long src_row = row_of_a_handle(raw);
                  tail_row_fold_state& aux = tail_row_fold();
                  auto is_row_slice_reduction_op = [&]() {
                        for (const auto& rs : aux.row_slices) {
                              if (rs.evaluation == state.evaluations
                                  && (rs.reduced_max_op == src_op || rs.reduced_min_op == src_op
                                      || rs.reduced_sum_op == src_op || rs.reduced_mean_op == src_op
                                      || rs.reduced_lse_op == src_op)) {
                                    return true;
                              }
                        }
                        return false;
                  };
                  auto can_promote_fresh_unheld = [&]() {
                        if (holds() || waits() || R <= 1) return false;
                        const stan::math::var* raw_buf = x.data();
                        for (long r = 0; r < R; r++) {
                              if (raw_buf[r].vi_.raw() != 0) {
                                    const double v = raw_buf[r].val();
                                    if (v == v) return false;
                              }
                        }
                        storage_of(x).nico_wait(R);
                        return true;
                  };
                  if (i == 0 && src_row == 0 && R > 1 && src_op >= 0 && src_op < state.taken
                      && state.pool[src_op].R == R && state.pool[src_op].recurrence < 0
                      && is_row_slice_reduction_op() && (waits() || can_promote_fresh_unheld())) {
                        bool already_tracked = false;
                        for (const auto& dw : aux.direct_row_writes) {
                              if (dw.evaluation == state.evaluations
                                  && dw.op_plus_1 == static_cast<std::uintptr_t>(src_op + 1)) {
                                    already_tracked = true;
                                    break;
                              }
                        }
                        long hold_op = src_op;
                        if (already_tracked) {
                              operand src_o;
                              src_o.kind = held_operation;
                              src_o.operation = src_op;
                              src_o.rows = R;
                              bind_a_read_of_the_nuisance_block(src_o);
                              operand one_o;
                              one_o.number = 1.0;
                              hold_op = connect_two_operands(src_o, one_o, R, true);
                        }
                        const std::uintptr_t hold_num = static_cast<std::uintptr_t>(hold_op + 1);
                        storage_of(x).nico_hold(hold_num, R);
                        std::size_t slot = 0;
                        for (std::size_t s_i = 0; s_i < aux.direct_row_writes.size(); s_i++) {
                              if (aux.direct_row_writes[s_i].op_plus_1 == 0
                                  || aux.direct_row_writes[s_i].evaluation != state.evaluations) {
                                    slot = s_i;
                                    break;
                              }
                        }
                        aux.direct_row_writes[slot] = tail_row_fold_state::direct_row_write_entry{
                            state.evaluations, hold_num, src_op, 1L, R};
                        return true;
                  }
                  if (holds()) {
                        const std::uintptr_t cur_num = number_held();
                        for (auto& dw : aux.direct_row_writes) {
                              if (dw.evaluation == state.evaluations && dw.op_plus_1 == cur_num
                                  && dw.next_row == i && src_op == dw.src_op && src_row == i) {
                                    ++dw.next_row;
                                    if (dw.next_row >= dw.rows) {
                                          dw = tail_row_fold_state::direct_row_write_entry{};
                                    }
                                    return true;
                              }
                        }
                  }
            }
      }
      if (!holds()) return false;
      const long held = static_cast<long>(number_held()) - 1;
      prediction_of_a_recurrence& prediction = state.recording;
      //// (the row confirmed: every call of the row held, the value of its node written at the row predicted, the
      ////  recurrence still open and as it was: the row folded, nothing written into the ring)
      if (prediction.fast && held == prediction.held && i == prediction.row
          && nodes_held_by_the_prediction(prediction) == prediction.n_nodes
          && y.vi_.raw() == prediction.expected_value_handle
          && prediction.rec->open && prediction.rec->n_segments == prediction.n_segments
          && (prediction.segment->last_row == i - 1
              || (prediction.lean_nodes > 0 && prediction.segment->last_row < i))
          && prediction.op->n_operands == prediction.n_operands) {
            prediction.segment->last_row = i;
            if (prediction.lean_nodes > 0) {
                  *prediction.next_of_the_ring = sequence_of_a_handle(prediction.lean_base_handle) + prediction.n_nodes;
            }
            prediction.matched = 0;
            prediction.cols_written_in_row = 0;
            if (advance_the_confirmed_prediction(prediction) == false) {
                  sync_lean_payloads(prediction);
                  prediction.op = nullptr;
                  prediction.fast = false;
                  prediction.lean_fast_outside = 0;
                  prediction.lean_nodes = 0;
            }
            y.vi_.hold_a_handle(
                handle_of_a_row(
                    held,
                    i),
                true);
            advance_scalar_vec_loop(
                static_cast<const void*>(&x),
                i,
                R);
            return true;
      }
      //// (any other write: the held nodes into the ring first, then the general path)
      write_the_held_nodes_into_the_ring(
          prediction,
          true);
      if (predicted_row_is_recorded(
              prediction,
              ring_of_this_thread(),
              held,
              y.vi_.raw(),
              i)) {
            y.vi_.hold_a_handle(
                handle_of_a_row(
                    held,
                    i),
                true);
            advance_scalar_vec_loop(
                static_cast<const void*>(&x),
                i,
                R);
            return true;
      }
      operation& op = state.pool[held];
      recurrence_of_an_operation* rec = !op.reads_the_nuisance_block && op.recurrence >= 0
          ? &state.recurrences[op.recurrence] : nullptr;
      const bool continuation_tried = rec != nullptr && rec->open;
      if (continuation_tried && recurrence_continues(
                                    op,
                                    *rec,
                                    y.vi_.raw(),
                                    i)) {
            prepare_the_recording_prediction(
                state,
                op,
                *rec);
            y.vi_.hold_a_handle(
                handle_of_a_row(
                    held,
                    i),
                true);
            advance_scalar_vec_loop(
                static_cast<const void*>(&x),
                i,
                R);
            return true;
      }
      const operand source = operand_of_an_operation(held);
      const long F = folded_into_a_recurrence(
          source,
          R,
          y.vi_.raw(),
          i,
          continuation_tried);
      if (F < 0) {
            disarm_scalar_vec_loop();
            if (rows_are_cut(R)) {
                  if (::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
                        vec_collapse_throw_if_recurrence_owner_failed(static_cast<const void*>(&x), R);
                  } else if constexpr (is_a_column_of_var<V>::value) {
                        vec_collapse_note_recurrence_failed(static_cast<const void*>(&x), R, held);
                  }
            }
            return false;
      }
      operation& folded = state.pool[F];
      prepare_the_recording_prediction(
          state,
          folded,
          state.recurrences[folded.recurrence]);
      const std::uintptr_t number = static_cast<std::uintptr_t>(F + 1);
      if (number_held() != number) {
            if constexpr (is_a_column_of_var<V>::value) {
                  storage_of(x).nico_hold(
                      number,
                      R);
                  if (!::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
                        vec_collapse_update_probe_held_op(static_cast<const void*>(&x), F);
                        vec_collapse_note_owned_by_other_path(static_cast<const void*>(&x), R, F, false);
                  }
            } else {
                  reinterpret_cast<Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>&>(x).nico_hold(
                      number,
                      R);
            }
      }
      y.vi_.hold_a_handle(
          handle_of_a_row(
              F,
              i),
          true);
      advance_scalar_vec_loop(
          static_cast<const void*>(&x),
          i,
          R);
      return true;

}
//// (cut IA1: defined in operations_piece_07.hpp, the two notes of a cycle end the read below makes at a point of an
////  iteration)
__attribute__((always_inline)) inline void c09_note_the_row_start();
__attribute__((always_inline)) inline void c09_note_the_slots_at_a_cycle_end(const std::size_t vs, const std::size_t vn);
//// (Stan's v[i] of a column vector of vars that holds operation k, inline in the tree's Stan copy: the row the
////  confirmed prediction gives, the recurrence's last row written or a row of an operation it reads that is no
////  recurrence, is its handle, as row_of_an_operation gives it, the operation marked shared as there; 0 for any
////  other read, which takes the whole path)
__attribute__((noinline)) inline std::uintptr_t
lean_read_of_a_confirmed_row_slow(state_of_the_thread& state,
                                  const std::uintptr_t operation_plus_one,
                                  const long row) {

      const prediction_of_a_recurrence& prediction = state.recording;
      const long k = static_cast<long>(operation_plus_one) - 1;
      //// (a row of an operation that is no recurrence and not the one the prediction records: its handle, as
      ////  row_of_an_operation gives it; anything else takes the whole path)
      if (prediction.op != nullptr && prediction.held == k) return 0;
      const fast_kept_read_slot* const fslots = fast_kept_reads_of_this_chain();
      if (__builtin_expect(fslots != nullptr, 1)) {
            const fast_kept_read_slot& fslot = fslots[operation_plus_one & 3];
            if (__builtin_expect(((static_cast<std::uint32_t>(operation_plus_one) << 2) | 1u) == fslot.op_tag
                                 && static_cast<unsigned long>(row) < static_cast<unsigned long>(fslot.rows), 1)) {
                  return (static_cast<std::uintptr_t>(row) << 24) | (operation_plus_one << 2) | bit_of_a_handle;
            }
      }
      if (k < 0 || k >= state.taken || k >= most_operations_of_a_handle || row < 0
          || row >= most_rows_of_a_handle) {
            return 0;
      }
      operation& h = state.pool[k];
      if (h.recurrence >= 0) return 0;
      if (!h.shared) h.shared = true;
      if (state.inside == 0 && !state.reverse_ran && state.open && chunking_is_on()
          && h.R > 0 && h.R < (1L << 30)) {
            const off_tls_aux_tables& aux_of_the_read = static_cast<const heap_state_of_the_thread*>(&state)->aux;
            if (!(aux_of_the_read.c09_held && k >= aux_of_the_read.c09_held_pool_lo
                  && k < aux_of_the_read.c09_held_pool_hi)) {
                  const double* fast_vals = nullptr;
                  long fast_rows = 0;
                  if (h.reads_the_nuisance_block && h.replay == &replay_of_arena_column_with_adjoints
                      && h.nuisance_stride == 1 && h.nuisance_values != nullptr) {
                        fast_vals = h.nuisance_values;
                        fast_rows = h.R;
                  } else if (h.reads_the_nuisance_block && h.replay == nullptr && h.nuisance_stride == 1) {
                        stan::math::internal::nicostan_nuisance_block_t* const blk
                            = stan::math::internal::nicostan_nuisance_block_of_this_chain();
                        if (blk != nullptr && blk->values != nullptr && blk->size > 0
                            && h.position < static_cast<std::size_t>(blk->size)) {
                              const std::size_t avail = static_cast<std::size_t>(blk->size) - h.position;
                              fast_rows = avail < static_cast<std::size_t>(h.R) ? static_cast<long>(avail) : h.R;
                              fast_vals = blk->values + h.position;
                        }
                  }
                  if (fast_vals != nullptr && fast_rows > 0) {
                        fast_kept_read_slot& fslot = state.fast_kept_slots[operation_plus_one & 3];
                        fslot.op_tag = (static_cast<std::uint32_t>(operation_plus_one) << 2) | 1u;
                        fslot.rows = static_cast<std::uint32_t>(fast_rows);
                        fslot.kept_values = fast_vals;
                        fast_kept_reads_of_this_chain() = state.fast_kept_slots;
                  }
            }
      }
      return (static_cast<std::uintptr_t>(row) << 24) | (operation_plus_one << 2) | bit_of_a_handle;

}
__attribute__((noinline, cold)) inline std::uintptr_t
lean_read_of_a_confirmed_row_fallback(stan::math::ChainableStack::AutodiffStackStorage* const tape_of_the_read,
                                      const ::nico::made_once_per_chain::state_of_a_chain& chain_of_the_read,
                                      state_of_the_thread& state,
                                      const std::uintptr_t operation_plus_one,
                                      const long row);
__attribute__((always_inline)) inline std::uintptr_t
lean_read_of_a_confirmed_row(const std::uintptr_t operation_plus_one,
                             const Eigen::Index i) {

      stan::math::ChainableStack::AutodiffStackStorage* const tape_of_the_read = stan::math::ChainableStack::instance_;
      if (__builtin_expect(tape_of_the_read == nullptr, 0)) return 0;
      const ::nico::made_once_per_chain::state_of_a_chain& chain_of_the_read
          = tape_of_the_read->nico_state_of_the_chain_;
      state_of_the_thread* const state_ptr = chain_of_the_read.state_of_the_engine;
      if (__builtin_expect(state_ptr == nullptr, 0)) return 0;
      state_of_the_thread& state = *state_ptr;
      const long row = static_cast<long>(i);
      if constexpr (true) {
            const prediction_of_a_recurrence& pred_fast = state.recording;
            if (__builtin_expect(pred_fast.lean_fast_outside != 0, 1)) {
                  const std::uintptr_t held_diff
                      = (operation_plus_one ^ pred_fast.held_plus_one)
                        | (static_cast<std::uintptr_t>(row)
                           ^ static_cast<std::uintptr_t>(pred_fast.row - 1));
                  if (held_diff == 0) {
                        return (static_cast<std::uintptr_t>(row) << 24) | (operation_plus_one << 2)
                               | bit_of_a_handle;
                  }
                  if (operation_plus_one == pred_fast.source0_plus_one
                      && static_cast<unsigned long>(row) < static_cast<unsigned long>(most_rows_of_a_handle)) {
                        if (__builtin_expect((chain_of_the_read.c09_chunk_active & 3) != 1
                                                 || (chain_of_the_read.scalar_vec_loop_armed != 0
                                                     && static_cast<const heap_state_of_the_thread*>(&state)->aux.c09_ia_armed == 0),
                                             1)) {
                              return (static_cast<std::uintptr_t>(row) << 24) | (operation_plus_one << 2)
                                     | bit_of_a_handle;
                        }
                  }
            }
      }
      return lean_read_of_a_confirmed_row_fallback(tape_of_the_read, chain_of_the_read, state, operation_plus_one, row);

}
__attribute__((noinline, cold)) inline std::uintptr_t
lean_read_of_a_confirmed_row_fallback(stan::math::ChainableStack::AutodiffStackStorage* const tape_of_the_read,
                                      const ::nico::made_once_per_chain::state_of_a_chain& chain_of_the_read,
                                      state_of_the_thread& state,
                                      const std::uintptr_t operation_plus_one,
                                      const long row) {

      if (state.inside != 0) return 0;
      const std::uintptr_t handle = [&]() __attribute__((always_inline)) -> std::uintptr_t {
            const prediction_of_a_recurrence& prediction = state.recording;
            if (__builtin_expect(prediction.fast, 1)) {
                  if (operation_plus_one == prediction.held_plus_one && row == prediction.row - 1) {
                        return (static_cast<std::uintptr_t>(row) << 24) | (operation_plus_one << 2) | bit_of_a_handle;
                  }
                  if (__builtin_expect(static_cast<unsigned long>(row) < static_cast<unsigned long>(most_rows_of_a_handle), 1)) {
                        if (operation_plus_one == prediction.source0_plus_one) {
                              return (static_cast<std::uintptr_t>(row) << 24) | (operation_plus_one << 2) | bit_of_a_handle;
                        }
                        if (__builtin_expect(prediction.n_sources_with_no_recurrence > 1, 0)) {
                              const long k = static_cast<long>(operation_plus_one) - 1;
                              for (int m = 1; m < prediction.n_sources_with_no_recurrence; m++) {
                                    if (k == prediction.sources_with_no_recurrence[m]) {
                                          return (static_cast<std::uintptr_t>(row) << 24) | (operation_plus_one << 2)
                                                 | bit_of_a_handle;
                                    }
                              }
                        }
                  }
            }
            //// (cut L5: the slow read's first two tests, the operation the prediction records and the chain's kept
            ////  read of this operation, made here with no call; a row they give is the handle the slow read gives,
            ////  and any other read goes on to the slow read, which makes them again)
            if (prediction.op == nullptr || prediction.held != static_cast<long>(operation_plus_one) - 1) {
                  const fast_kept_read_slot* const fslots = fast_kept_reads_of_this_chain();
                  if (__builtin_expect(fslots != nullptr, 1)) {
                        const fast_kept_read_slot& fslot = fslots[operation_plus_one & 3];
                        if (((static_cast<std::uint32_t>(operation_plus_one) << 2) | 1u) == fslot.op_tag
                            && static_cast<unsigned long>(row) < static_cast<unsigned long>(fslot.rows)) {
                              return (static_cast<std::uintptr_t>(row) << 24) | (operation_plus_one << 2)
                                     | bit_of_a_handle;
                        }
                  }
                  const off_tls_aux_tables& l2_fast = static_cast<const heap_state_of_the_thread*>(&state)->aux;
                  const std::uintptr_t* const keys_fast = l2_fast.l2_keys;
                  const long k_fast = static_cast<long>(operation_plus_one) - 1;
                  if (__builtin_expect(keys_fast != nullptr && !state.reverse_ran && state.open
                                           && l2_fast.c09_eval_id == state.evaluations
                                           && !(l2_fast.c09_held && k_fast >= l2_fast.c09_held_pool_lo
                                                && k_fast < l2_fast.c09_held_pool_hi),
                                       1)) {
                        const int e_fast = l2_fast.l2_last;
                        if (keys_fast[e_fast] == operation_plus_one
                            && static_cast<unsigned long>(row) < static_cast<unsigned long>(keys_fast[24 + e_fast])) {
                              return (static_cast<std::uintptr_t>(row) << 24) | (operation_plus_one << 2)
                                     | bit_of_a_handle;
                        }
                  }
            }
            return lean_read_of_a_confirmed_row_slow(state, operation_plus_one, row);
      }();
      //// (cut L1: a row of an operation that reads the nuisance block with no replay, outside a fused vector loop, is
      ////  given as the vari var_of_a_handle would make at its first touch, nuisance_value's leaf of it, so no handle
      ////  is made and undone per element; the leaf is now made at the read, which in a loop is the same row; read
      ////  later in another row it is an outer read, noted and deduped as any; the accumulator's run of rows refuses a
      ////  nuisance read, so nothing that takes the handle form is passed by; every other row keeps its handle)
      if (handle != 0 && (handle & bit_of_a_node) == 0) {
            //// (cut E1: evaluation_runs()'s four tests and the chain's chunk flag, in their order, on the state held
            ////  here, which is the object state_of_this_thread() gives when it is not null, and on one read of the
            ////  thread's tape, whose chain state is the one state_of_this_chain() gives)
            //// (cut G1: when no loop chunk is open, or bit 2 is set, or a vector loop is armed with IA tracking off,
            ////  the L1 leaf block below unconditionally returns handle at :6762; return handle immediately without
            ////  touching stack sizes or l2_keys)
            constexpr bool g1_early_return_handle = true;
            if constexpr (g1_early_return_handle) {
                  if (__builtin_expect((chain_of_the_read.c09_chunk_active & 3) != 1
                                           || (chain_of_the_read.scalar_vec_loop_armed != 0
                                               && static_cast<const heap_state_of_the_thread*>(&state)->aux.c09_ia_armed == 0),
                                       1)) {
                        return handle;
                  }
            }
            if (!state.reverse_ran && state.open && state.tape == tape_of_the_read
                && tape_of_the_read->nested_var_stack_sizes_.size() == state.depth
                && tape_of_the_read->var_stack_.size() >= state.stack_at_the_start
                && (tape_of_the_read->nico_state_of_the_chain_.c09_chunk_active & 2) == 0) {
                  //// (cut L2: the operation's own tests, once per operation; its position, stride and rows kept in the
                  ////  thread's state, whose key is set to none wherever taken goes down)
                  //// (cut L4: the tests that cannot change while the key holds are made only when the key is set:
                  ////  k >= 0 (a key is never 0); k < taken (the key is set to none wherever taken goes down, piece 00
                  ////  and piece 07); chunking on (set from R only, never in an evaluation, whose start sets the key to
                  ////  none); and the block's own tests, with the rows cut to those whose value lies in the block, so a
                  ////  row in them is one unsigned test, row >= 0 included)
                  off_tls_aux_tables& l2 = off_tls_aux();
                  //// (cut K2: the key's four entries in the chain's vector of the workspace made once, taken at the
                  ////  first read and kept as l2_keys; searched in order, a miss sets the next entry in turn, by
                  ////  today's tests)
                  std::uintptr_t* keys = l2.l2_keys;
                  if (__builtin_expect(keys == nullptr, 0)) {
                        //// (cut K3: 72 numbers, nine rows of eight: [0..7] the operation plus one, [8..15] position,
                        ////  [16..23] stride, [24..31] rows, [32..39] the replay flag, [40..47] values, [48..55]
                        ////  adjoints, and (cut Z2c) [56..63] and [64..71] the span [lo, hi) of the chunk whose
                        ////  gradient places the entry's last hit zeroed; (cut IA1) [72..79] the last index read of the
                        ////  entry plus one, 0 none, its top bit set once its steps are not 0 or one up)
                        keys = ::nico::made_once_per_chain::vector_of_the_chain<std::uintptr_t, std::integral_constant<long, 2611240113L>>(80).data();
                        for (int q = 0; q < 80; q++) keys[q] = 0;
                        l2.l2_keys = keys;
                  }
                  //// (cut K3: the entry of the last hit first, then the seven after it in turn, so a loop that reads
                  ////  up to eight columns in the same order each element finds each in one or two compares)
                  int e = l2.l2_last;
                  if (keys[e] != operation_plus_one) {
                        int q = 1;
                        while (q < 8 && keys[(e + q) & 7] != operation_plus_one) q++;
                        e = q < 8 ? ((e + q) & 7) : 8;
                  }
                  if (e == 8) {
                        const long k = static_cast<long>(operation_plus_one) - 1;
                        if (k < 0 || k >= state.taken || !chunking_is_on()) return handle;
                        const operation& h = state.pool[k];
                        if (!h.reads_the_nuisance_block) {
                              if (h.replay == &replay_of_a_read_of_the_parameters && h.operands[0].vars != nullptr
                                  && h.R > 0 && h.operands[0].stride >= 0
                                  && !(l2.c09_held && k >= l2.c09_held_pool_lo && k < l2.c09_held_pool_hi)) {
                                    e = l2.l2_next;
                                    l2.l2_next = (e + 1) & 7;
                                    keys[e] = operation_plus_one;
                                    keys[32 + e] = 2;
                                    keys[24 + e] = static_cast<std::uintptr_t>(h.R);
                                    keys[40 + e] = reinterpret_cast<std::uintptr_t>(h.operands[0].vars);
                                    keys[16 + e] = static_cast<std::uintptr_t>(h.operands[0].stride);
                                    keys[72 + e] = 0;
                              } else {
                                    return handle;
                              }
                        } else if (h.replay == &replay_of_arena_column_with_adjoints && h.nuisance_values != nullptr
                            && h.nuisance_gradient != nullptr) {
                              //// (cut L1R: an arena column held with a replay: its rows, each made below the node
                              ////  var_of_a_handle makes at its first touch (piece 05, cut N1'), so only one row, not
                              ////  bigger than min(50, chunk_size); its values, adjoints and stride read from the operation
                              ////  at each row)
                              if (bigger_than_min_of_50_and_chunk_size(1)) return handle;
                              e = l2.l2_next;
                              l2.l2_next = (e + 1) & 7;
                              keys[e] = operation_plus_one;
                              keys[32 + e] = 1;
                              keys[24 + e] = static_cast<std::uintptr_t>(h.R > 0 ? h.R : 0);
                              //// (cut K1: its values, adjoints and stride kept with the key, as for a plain read)
                              keys[40 + e] = reinterpret_cast<std::uintptr_t>(h.nuisance_values);
                              keys[48 + e] = reinterpret_cast<std::uintptr_t>(h.nuisance_gradient);
                              keys[16 + e] = static_cast<std::uintptr_t>(h.nuisance_stride);
                              //// (cut Z2c: no chunk of the column zeroed yet for this entry)
                              keys[56 + e] = 0;
                              keys[64 + e] = 0;
                              //// (cut IA1: no index read yet for this entry)
                              keys[72 + e] = 0;
                        } else {
                              stan::math::internal::nicostan_nuisance_block_t* const blk
                                  = stan::math::internal::nicostan_nuisance_block_of_this_chain();
                              if (blk == nullptr || blk->values == nullptr) return handle;
                              //// (the rows whose value position + row * stride lies in the block, at most the
                              ////  operation's)
                              const std::size_t size_of_the_block
                                  = blk->size > 0 ? static_cast<std::size_t>(blk->size) : 0;
                              const std::size_t stride = static_cast<std::size_t>(h.nuisance_stride);
                              long rows_in_the_block = 0;
                              if (h.position < size_of_the_block && h.R > 0) {
                                    if (stride == 0) {
                                          rows_in_the_block = h.R;
                                    } else {
                                          const std::size_t rows_that_fit
                                              = (size_of_the_block - 1 - h.position) / stride + 1;
                                          rows_in_the_block = rows_that_fit < static_cast<std::size_t>(h.R)
                                                                  ? static_cast<long>(rows_that_fit)
                                                                  : h.R;
                                    }
                              }
                              e = l2.l2_next;
                              l2.l2_next = (e + 1) & 7;
                              keys[e] = operation_plus_one;
                              keys[32 + e] = 0;
                              keys[8 + e] = static_cast<std::uintptr_t>(h.position);
                              keys[16 + e] = static_cast<std::uintptr_t>(stride);
                              keys[24 + e] = static_cast<std::uintptr_t>(rows_in_the_block);
                              //// (cut IA1: no index read yet for this entry)
                              keys[72 + e] = 0;
                        }
                  }
                  //// (cut K3: the entry found or set is where the next read's search starts)
                  l2.l2_last = e;
                  //// (cut IA1: in an open chunk whose adds find no cycle end (armed by the add's cold path), the index of
                  ////  this entry's read against its last one: a step of 0 is nothing, any step but 0 or one up makes the
                  ////  entry irregular for good; the first entry to step by one after the open is the trigger, and at its
                  ////  step, with nothing made or noted since the last add (the two stack sizes, the arena's bytes and the
                  ////  notes as they were then), this read is the start of an iteration: the point a cycle end notes is
                  ////  noted here, before any leaf of the read is made)
                  if (__builtin_expect(l2.c09_ia_armed, 0)) {
                        const std::uintptr_t irregular_bit = static_cast<std::uintptr_t>(1) << 63;
                        const std::uintptr_t index_before = keys[72 + e] & ~irregular_bit;
                        const std::uintptr_t index_now = static_cast<std::uintptr_t>(row) + 1;
                        std::uintptr_t irregular = keys[72 + e] & irregular_bit;
                        if (irregular == 0 && index_before != 0 && index_now != index_before) {
                              if (index_now == index_before + 1) {
                                    if (l2.c09_ia_entry == 8) {
                                          l2.c09_ia_entry = e;
                                    }
                                    if (l2.c09_ia_entry == e) {
                                          //// (captureless, given its two pointers, so no closure and no canary reach
                                          ////  the read's own frame; it notes only while a loop chunk is open)
                                          [](off_tls_aux_tables& aux,
                                             stan::math::ChainableStack::AutodiffStackStorage* const tape)
                                              __attribute__((noinline, cold)) {
                                                if ((tape->nico_state_of_the_chain_.c09_chunk_active & 1) == 0) {
                                                      return;
                                                }
                                                const std::size_t vs = tape->var_stack_.size();
                                                const std::size_t vn = tape->var_nochain_stack_.size();
                                                if (aux.c09_events_since_add != 0 || vs != aux.c09_vs_at_last_add
                                                    || vn != aux.c09_vn_at_last_add
                                                    || tape->memalloc_.c09_bytes_since(aux.c09_mem_cp) != aux.c09_bytes_at_last_add) {
                                                      return;
                                                }
                                                aux.c09_prev_cycle_vs = vs;
                                                aux.c09_prev_cycle_vn = vn;
                                                aux.c09_prev_cycle_buf = aux.c09_buf_at_last_add;
                                                c09_note_the_slots_at_a_cycle_end(vs, vn);
                                                c09_note_the_row_start();
                                                aux.c09_iteration_point_noted = true;
                                          }(l2, tape_of_the_read);
                                    }
                              } else {
                                    irregular = irregular_bit;
                              }
                        }
                        keys[72 + e] = index_now | irregular;
                  }
                  if (static_cast<unsigned long>(row) < static_cast<unsigned long>(keys[24 + e])) {
                        //// (cut L1 c: the leaf of the row only inside an open loop chunk, which gives it back, as the
                        ////  replay-flag-2 branch below already tests; with no loop chunk open the row keeps its handle, as
                        ////  every other row's, so a scalar call records it and a loop with no add makes no leaf per row)
                        //// (cut L1 d: nor while a vector loop is armed, whose scalar calls all record (they take the handle))
                        if ((tape_of_the_read->nico_state_of_the_chain_.c09_chunk_active & 1) == 0
                            || tape_of_the_read->nico_state_of_the_chain_.scalar_vec_loop_armed != 0) {
                              return handle;
                        }
                        if (keys[32 + e] == 2) {
                              if ((tape_of_the_read->nico_state_of_the_chain_.c09_chunk_active & 1) != 0) {
                                    const stan::math::var_value<double>* const vars_of_the_key
                                        = reinterpret_cast<const stan::math::var_value<double>*>(keys[40 + e]);
                                    const std::uintptr_t raw
                                        = vars_of_the_key[row * static_cast<long>(keys[16 + e])].vi_.raw();
                                    if ((raw & 3) == 0) {
                                          return raw;
                                    }
                              }
                              return handle;
                        }
                        if (keys[32 + e] != 0) {
                              //// (cut L1R: the one node of the row, word for word as var_of_a_handle makes it: its
                              ////  gradient place zeroed first, then the node on Stan's arena, its vari given as a plain
                              ////  pointer, as below)
                              //// (cut K1: from the values, adjoints and stride kept with the key, tested not null as it
                              ////  was set)
                              const long idx = row * static_cast<long>(keys[16 + e]);
                              double* const gradient_of_the_key = reinterpret_cast<double*>(keys[48 + e]);
                              const double* const values_of_the_key = reinterpret_cast<const double*>(keys[40 + e]);
                              //// (cut Z2c: the gradient places of the chunk this read is in, zeroed where first written
                              ////  once, when the read leaves the span the entry's last zeroing kept: the chunk from the
                              ////  engine's own calculator, aligned, so any order of reads zeroes each place before its
                              ////  first add; inside the kept span, one compare)
                              if (static_cast<std::uintptr_t>(row) - keys[56 + e] >= keys[64 + e] - keys[56 + e]) {
                                    const long whole = static_cast<long>(keys[24 + e]);
                                    const long w = std::max(1L, chunk_size_of(whole));
                                    const long lo = (row / w) * w;
                                    const long hi = std::min(lo + w, whole);
                                    const long stride_of_the_key = static_cast<long>(keys[16 + e]);
                                    zero_the_nuisance_gradient_first_written(gradient_of_the_key + lo * stride_of_the_key,
                                                                             (hi - lo - 1) * stride_of_the_key + 1);
                                    keys[56 + e] = static_cast<std::uintptr_t>(lo);
                                    keys[64 + e] = static_cast<std::uintptr_t>(hi);
                              }
                              stan::math::vari* const node
                                  = new nuisance_row_vari(values_of_the_key[idx], gradient_of_the_key + idx);
                              return reinterpret_cast<std::uintptr_t>(node);
                        }
                        const std::size_t pos = static_cast<std::size_t>(keys[8 + e])
                                                + static_cast<std::size_t>(row) * static_cast<std::size_t>(keys[16 + e]);
                        //// (the stan::math::var nuisance_value gives holds its node, never a handle, so the read is noted
                        ////  as get() notes it, with no handle test)
                        return reinterpret_cast<std::uintptr_t>(nuisance_value(pos).vi_.plain());
                  }
            }
      }
      return handle;

}
//// (Stan's v[i] = y of a column vector of vars that holds operation k, inline in the tree's Stan copy: the row
////  the confirmed prediction gives folded as written_handle_is_folded folds it; false for any other write,
////  which takes the whole path)
__attribute__((noinline, cold)) inline bool
lean_write_direct_row_if_any(state_of_the_thread& state,
                             const std::uintptr_t operation_plus_one,
                             const Eigen::Index i,
                             const std::uintptr_t raw) {

      if (tail_row_fold_of_this_thread == nullptr || state.inside != 0) return false;
      tail_row_fold_state& aux = *tail_row_fold_of_this_thread;
      for (auto& dw : aux.direct_row_writes) {
            if (dw.op_plus_1 == operation_plus_one && dw.evaluation == state.evaluations) {
                  const long row = static_cast<long>(i);
                  if (row == dw.next_row && raw == handle_of_a_row(dw.src_op, row)) {
                        ++dw.next_row;
                        if (dw.next_row >= dw.rows) {
                              dw = tail_row_fold_state::direct_row_write_entry{};
                        }
                        return true;
                  }
                  break;
            }
      }
      return false;

}
__attribute__((noinline)) inline void
lean_write_c09_fallback(const ::nico::made_once_per_chain::state_of_a_chain& ch,
                        state_of_the_thread& state,
                        off_tls_aux_tables& aux,
                        prediction_of_a_recurrence& prediction,
                        operation* const pred_op,
                        recurrence_of_an_operation* const pred_rec,
                        const std::uintptr_t operation_plus_one,
                        const std::uintptr_t out_handle,
                        const stan::math::var& y) {

      bool is_noop = false;
      bool can_latch = false;
      const std::uintptr_t self_addr = reinterpret_cast<std::uintptr_t>(&y.vi_);
      if (aux.c09_ia_armed == 0 && state.reports_on == false) {
            const std::uintptr_t anchor = ch.c09_stack_anchor;
            const long k = static_cast<long>(operation_plus_one) - 1;
            const int n_kept = ch.c09_n_kept_row_slots;
            int found_q = -1;
            for (int q = 0; q < n_kept; q++) {
                  if (ch.c09_kept_row_slots[q] == self_addr) {
                        found_q = q;
                        break;
                  }
            }
            if (found_q >= 0) {
                  if (ch.c09_kept_row_ops[found_q] == k
                      && (ch.c09_chunk_active & 1) != 0
                      && self_addr > anchor
                      && self_addr < reinterpret_cast<std::uintptr_t>(state.evaluation_frame)
                      && k >= aux.c09_pool_at_open
                      && k >= 0
                      && k < state.taken
                      && aux.c09_window_op_holders > 0
                      && pred_op != nullptr
                      && pred_rec != nullptr
                      && pred_op->holders > 0
                      && pred_rec->open) {
                        is_noop = true;
                        if (n_kept == 1 && found_q == 0 && prediction.fast) {
                              can_latch = true;
                        }
                  }
            } else {
                  const bool is_callee_local = (self_addr <= anchor && (anchor - self_addr) < (1ULL << 20));
                  if (is_callee_local || k < aux.c09_pool_at_open) {
                        is_noop = true;
                  }
            }
      }
      prediction.c09_noop_fast_slot = can_latch ? self_addr : 0;
      y.vi_.hold_a_handle(out_handle, is_noop == false);

}
__attribute__((noinline, cold)) inline bool
lean_write_miss_cold(state_of_the_thread& state,
                     const std::uintptr_t operation_plus_one,
                     const Eigen::Index i,
                     const std::uintptr_t raw,
                     const bool fast_outside) {

      if ((raw & bit_of_a_node) == 0) {
            return lean_write_direct_row_if_any(state, operation_plus_one, i, raw);
      }
      if (fast_outside) {
            prediction_of_a_recurrence& prediction = state.recording;
            sync_lean_payloads(prediction);
            prediction.c09_noop_fast_slot = 0;
      }
      return false;

}
__attribute__((noinline, cold)) inline void
lean_write_stop_after_advance_fail(prediction_of_a_recurrence& prediction,
                                   const long row) {

      if (prediction.segment != nullptr) {
            prediction.segment->last_row = row;
      }
      sync_lean_payloads(prediction);
      prediction.c09_noop_fast_slot = 0;
      if (prediction.lean_nodes > 0 && prediction.next_of_the_ring != nullptr) {
            *prediction.next_of_the_ring = prediction.expected_next_sequence;
      }
      prediction.op = nullptr;
      prediction.fast = false;
      prediction.lean_fast_outside = 0;
      prediction.lean_nodes = 0;

}
__attribute__((always_inline)) inline bool
lean_write_of_a_confirmed_row(const std::uintptr_t operation_plus_one,
                              const Eigen::Index i,
                              const stan::math::var& y) {

      stan::math::ChainableStack::AutodiffStackStorage* const tape_w = stan::math::ChainableStack::instance_;
      if (__builtin_expect(tape_w == nullptr, 0)) return false;
      const ::nico::made_once_per_chain::state_of_a_chain& ch = tape_w->nico_state_of_the_chain_;
      state_of_the_thread* const state_ptr = ch.state_of_the_engine;
      if (__builtin_expect(state_ptr == nullptr, 0)) return false;
      state_of_the_thread& state = *state_ptr;
      const std::uintptr_t raw = y.vi_.raw();
      prediction_of_a_recurrence& prediction = state.recording;
      if (__builtin_expect(prediction.lean_fast_outside == 0, 0)) {
            return lean_write_miss_cold(state, operation_plus_one, i, raw, false);
      }
      const long row = static_cast<long>(i);
      const std::uintptr_t diff
          = (operation_plus_one ^ prediction.held_plus_one)
            | (static_cast<std::uintptr_t>(row) ^ static_cast<std::uintptr_t>(prediction.row))
            | (raw ^ prediction.expected_value_handle)
            | static_cast<std::uintptr_t>(static_cast<unsigned>(prediction.matched ^ prediction.n_nodes));
      if (__builtin_expect(diff != 0, 0)) {
            return lean_write_miss_cold(state, operation_plus_one, i, raw, true);
      }
      prediction.matched = 0;
      if (__builtin_expect(prediction.cols_written_in_row != 0, 0)) {
            prediction.cols_written_in_row = 0;
      }
      operation* pred_op = nullptr;
      recurrence_of_an_operation* pred_rec = nullptr;
      const bool advanced = advance_the_confirmed_prediction(prediction);
      if (__builtin_expect(advanced == false, 0)) {
            pred_op = prediction.op;
            pred_rec = prediction.rec;
            lean_write_stop_after_advance_fail(prediction, row);
      }
      if constexpr (true) {
            const std::uintptr_t out_handle = (static_cast<std::uintptr_t>(row) << 24)
                                              | (operation_plus_one << 2) | bit_of_a_handle;
            off_tls_aux_tables& aux = static_cast<heap_state_of_the_thread&>(state).aux;
            if (__builtin_expect(ch.c09_chunk_active == 0 || ch.c09_chunk_escaped != 0, 0)) {
                  y.vi_.hold_a_handle(out_handle, false);
            } else {
                  const std::uintptr_t self_addr = reinterpret_cast<std::uintptr_t>(&y.vi_);
                  if (__builtin_expect(((prediction.c09_noop_fast_slot ^ self_addr)
                                        | static_cast<std::uintptr_t>(static_cast<unsigned>((ch.c09_chunk_active & 1) ^ 1))
                                        | static_cast<std::uintptr_t>(static_cast<unsigned>(ch.c09_n_kept_row_slots ^ 1))
                                        | static_cast<std::uintptr_t>(aux.c09_ia_armed)) == 0,
                                       1)) {
                        y.vi_.hold_a_handle(out_handle, false);
                  } else {
                        if (advanced) {
                              pred_op = prediction.op;
                              pred_rec = prediction.rec;
                        }
                        lean_write_c09_fallback(ch, state, aux, prediction, pred_op, pred_rec,
                                                operation_plus_one, out_handle, y);
                  }
            }
            if (ch.scalar_vec_loop_armed != 0) {
                  if (__builtin_expect(row == aux.scalar_vec_loop_last_row + 1
                                       && row + 1 < aux.scalar_vec_loop_rows, 1)) {
                        aux.scalar_vec_loop_last_row = row;
                        aux.scalar_vec_loop_nodes_since_write = 0;
                  } else {
                        disarm_scalar_vec_loop();
                  }
            }
      } else {
      y.vi_.hold_a_handle(
          (static_cast<std::uintptr_t>(row) << 24) | (operation_plus_one << 2) | bit_of_a_handle, true);
      if (__builtin_expect(scalar_vec_loop_armed_of_this_chain() != 0, 0)) {
            off_tls_aux_tables& aux = off_tls_aux();
            if (row == aux.scalar_vec_loop_last_row + 1 && row + 1 < aux.scalar_vec_loop_rows) {
                  aux.scalar_vec_loop_last_row = row;
                  aux.scalar_vec_loop_nodes_since_write = 0;
            } else {
                  disarm_scalar_vec_loop();
            }
      }
      }
      return true;

}
__attribute__((always_inline)) inline bool
lean_write_of_a_confirmed_row_rvalue(const std::uintptr_t operation_plus_one,
                                     const Eigen::Index i,
                                     const std::uintptr_t raw) {

      stan::math::ChainableStack::AutodiffStackStorage* const tape_w = stan::math::ChainableStack::instance_;
      if (__builtin_expect(tape_w == nullptr, 0)) return false;
      const ::nico::made_once_per_chain::state_of_a_chain& ch = tape_w->nico_state_of_the_chain_;
      state_of_the_thread* const state_ptr = ch.state_of_the_engine;
      if (__builtin_expect(state_ptr == nullptr, 0)) return false;
      state_of_the_thread& state = *state_ptr;
      prediction_of_a_recurrence& prediction = state.recording;
      if (__builtin_expect(prediction.lean_fast_outside == 0, 0)) {
            return lean_write_miss_cold(state, operation_plus_one, i, raw, false);
      }
      const long row = static_cast<long>(i);
      const std::uintptr_t diff
          = (operation_plus_one ^ prediction.held_plus_one)
            | (static_cast<std::uintptr_t>(row) ^ static_cast<std::uintptr_t>(prediction.row))
            | (raw ^ prediction.expected_value_handle)
            | static_cast<std::uintptr_t>(static_cast<unsigned>(prediction.matched ^ prediction.n_nodes));
      if (__builtin_expect(diff != 0, 0)) {
            return lean_write_miss_cold(state, operation_plus_one, i, raw, true);
      }
      prediction.matched = 0;
      if (__builtin_expect(prediction.cols_written_in_row != 0, 0)) {
            prediction.cols_written_in_row = 0;
      }
      const bool advanced = advance_the_confirmed_prediction(prediction);
      if (__builtin_expect(advanced == false, 0)) {
            lean_write_stop_after_advance_fail(prediction, row);
      }
      if (__builtin_expect(ch.c09_chunk_active != 0, 0)) {
            off_tls_aux_tables& aux = static_cast<heap_state_of_the_thread&>(state).aux;
            if (ch.c09_chunk_escaped == 0 && aux.c09_ia_armed != 0) {
                  aux.c09_events_since_add = aux.c09_events_since_add + 1;
            }
      }
      if (ch.scalar_vec_loop_armed != 0) {
            off_tls_aux_tables& aux = static_cast<heap_state_of_the_thread&>(state).aux;
            if (__builtin_expect(row == aux.scalar_vec_loop_last_row + 1
                                 && row + 1 < aux.scalar_vec_loop_rows, 1)) {
                  aux.scalar_vec_loop_last_row = row;
                  aux.scalar_vec_loop_nodes_since_write = 0;
            } else {
                  disarm_scalar_vec_loop();
            }
      }
      return true;

}

template <typename V>
inline void materialize_partial_direct_row_write_if_any(V& x) {

      if constexpr (is_a_column_of_var<V>::value) {
            if (tail_row_fold_of_this_thread == nullptr || !storage_of(x).nico_holds_an_operation()) return;
            const std::uintptr_t cur_num = storage_of(x).nico_operation();
            state_of_the_thread& state = state_of_this_thread();
            tail_row_fold_state& aux = *tail_row_fold_of_this_thread;
            for (auto& dw : aux.direct_row_writes) {
                  if (dw.evaluation == state.evaluations && dw.op_plus_1 == cur_num) {
                        const long done = dw.next_row;
                        const long R = dw.rows;
                        dw = tail_row_fold_state::direct_row_write_entry{};
                        if (done > 0 && done < R) {
                              operand src_o;
                              src_o.kind = held_operation;
                              src_o.operation = static_cast<long>(cur_num) - 1;
                              src_o.rows = R;
                              bind_a_read_of_the_nuisance_block(src_o);
                              const operand head_o = range_of_an_operand(src_o, 0, done);
                              const operand tail_o = unwritten_values(R - done);
                              const long cat_k = next_operation();
                              operation& cat = state.pool[cat_k];
                              cat.name = static_cast<int>(::nico::chunked_var::call::of_append_row);
                              cat.propto = false;
                              cat.reads_the_nuisance_block = false;
                              cat.gathers = true;
                              cat.concatenates = true;
                              cat.source = 0;
                              cat.source_rows_of = &rows_of_concatenated_columns;
                              cat.folds = false;
                              cat.selects_one_row = false;
                              cat.scans = false;
                              cat.rows = nullptr;
                              cat.n_operands = 2;
                              cat.operands[0] = head_o;
                              cat.operands[1] = tail_o;
                              cat.R = R;
                              cat.one_piece = !rows_are_cut(R);
                              cat.whole = nullptr;
                              cat.part = nullptr;
                              cat.replay = &replay_of_concatenated_columns;
                              cat.forward = &forward_of_concatenated_columns;
                              cat.reverse = &reverse_of_concatenated_columns;
                              size_the_workspace(cat, 0, 0);
                              storage_of(x).nico_hold(static_cast<std::uintptr_t>(cat_k + 1), R);
                        }
                        break;
                  }
            }
      }

}
inline void written_overlay_set(written_elements_overlay& ov,
                                const long row,
                                const operand& val) {

      stan::math::vari* const const_sentinel
          = reinterpret_cast<stan::math::vari*>(std::uintptr_t{1});
      if (ov.nodes[row] == nullptr) {
            ++ov.written_count;
            if (ov.written_count >= ov.R) ov.all_written = true;
      }
      if (val.kind == one_var && val.node != nullptr) {
            ov.nodes[row] = val.node;
      } else {
            if (ov.consts == nullptr) {
                  ov.consts = numbers_kept_for_a_read(ov.R);
            }
            ov.nodes[row] = const_sentinel;
            ov.consts[row] = val.kind == one_var
                ? std::numeric_limits<double>::quiet_NaN()
                : val.number;
      }

}
inline void forward_of_written_elements_overlay(operation& op,
                                                const long b,
                                                const long n) {

      const auto& ov = *static_cast<const written_elements_overlay*>(op.operands[1].object);
      const stan::math::vari* const const_sentinel
          = reinterpret_cast<const stan::math::vari*>(std::uintptr_t{1});
      double* const y = op.values.data();
      if (!ov.all_written && ov.has_base) {
            const double* const x = column_of(op, 0, b, n, true);
            std::memcpy(y, x, static_cast<std::size_t>(n) * sizeof(double));
            for (long i = 0; i < n; i++) {
                  const long row = op.rows == nullptr ? b + i : op.rows[i];
                  const stan::math::vari* const vi = ov.nodes[row];
                  if (vi != nullptr) {
                        y[i] = vi == const_sentinel ? ov.consts[row] : vi->val_;
                  }
            }
            return;
      }
      for (long i = 0; i < n; i++) {
            const long row = op.rows == nullptr ? b + i : op.rows[i];
            const stan::math::vari* const vi = ov.nodes[row];
            y[i] = vi == const_sentinel
                ? ov.consts[row]
                : (vi != nullptr ? vi->val_ : std::numeric_limits<double>::quiet_NaN());
      }

}
inline void reverse_of_written_elements_overlay(operation& op,
                                                const long b,
                                                const long n) {

      const auto& ov = *static_cast<const written_elements_overlay*>(op.operands[1].object);
      const stan::math::vari* const const_sentinel
          = reinterpret_cast<const stan::math::vari*>(std::uintptr_t{1});
      Eigen::Map<Eigen::Array<double, -1, 1>> a(op.adjoints.data(), n);
      for (long i = 0; i < n; i++) {
            const long row = op.rows == nullptr ? b + i : op.rows[i];
            stan::math::vari* const vi = ov.nodes[row];
            if (vi == nullptr) continue;
            if (vi != const_sentinel) vi->adj_ += a.coeff(i);
            a.coeffRef(i) = 0.0;
      }
      if (!ov.all_written && ov.has_base && adjoints_go_to(op, 0)) {
            add_into_the_operand(op, 0, b, n, a);
      }

}
template <typename T>
inline void written_overlay_set_scalar(written_elements_overlay& ov,
                                       const long row,
                                       const T& val) {

      stan::math::vari* const const_sentinel
          = reinterpret_cast<stan::math::vari*>(std::uintptr_t{1});
      if (ov.nodes[row] == nullptr) {
            ++ov.written_count;
            if (ov.written_count >= ov.R) ov.all_written = true;
      }
      if constexpr (std::is_same<std::decay_t<T>, stan::math::var>::value) {
            stan::math::vari* vi = val.vi_.get();
            if (vi != nullptr) {
                  ov.nodes[row] = vi;
            } else {
                  if (ov.consts == nullptr) {
                        ov.consts = numbers_kept_for_a_read(ov.R);
                  }
                  ov.nodes[row] = const_sentinel;
                  ov.consts[row] = std::numeric_limits<double>::quiet_NaN();
            }
      } else {
            if (ov.consts == nullptr) {
                  ov.consts = numbers_kept_for_a_read(ov.R);
            }
            ov.nodes[row] = const_sentinel;
            ov.consts[row] = static_cast<double>(val);
      }

}
template <typename V>
inline written_elements_overlay* acquire_written_overlay(V& x,
                                                         long& op_k_out) {

      const long rows = static_cast<long>(x.size());
      std::uintptr_t prev_num = 0;
      bool x_waits = false;
      if constexpr (is_a_column_of_var<std::decay_t<V>>::value) {
            if (storage_of(x).nico_holds_an_operation()) prev_num = storage_of(x).nico_operation();
            else x_waits = storage_of(x).nico_waits();
      } else {
            using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
            const auto& st_r = reinterpret_cast<const row_storage&>(x);
            if (st_r.nico_holds_an_operation()) prev_num = st_r.nico_operation();
            else x_waits = st_r.nico_waits();
      }
      state_of_the_thread& st_w = state_of_this_thread();
      if (prev_num != 0) {
            const long prev_k = static_cast<long>(prev_num) - 1;
            if (prev_k >= 0 && prev_k < st_w.taken) {
                  operation& prev_op = st_w.pool[prev_k];
                  if (!prev_op.shared
                      && prev_op.name == static_cast<int>(::nico::chunked_var::call::of_an_element_written)
                      && prev_op.R == rows
                      && prev_op.whole == nullptr && prev_op.part == nullptr
                      && prev_op.run_in_evaluation != st_w.evaluations
                      && prev_op.evaluation_of_the_kept_rows != st_w.evaluations) {
                        if (prev_op.forward == &forward_of_written_elements_overlay
                            && prev_op.operands[1].kind == small_integers
                            && prev_op.operands[1].object != nullptr) {
                              op_k_out = prev_k;
                              return const_cast<written_elements_overlay*>(
                                  static_cast<const written_elements_overlay*>(prev_op.operands[1].object));
                        }
                        if (prev_op.forward == &kernel_of_append_row::forward
                            && prev_op.n_operands == 2 && !prev_op.gathers
                            && prev_op.winning_row >= 0 && prev_op.winning_row < rows) {
                              auto& ov = *new (bytes_on_the_arena(sizeof(written_elements_overlay)))
                                  written_elements_overlay();
                              ov.R = rows;
                              //// (its nodes in the store the main path below takes them from, never Stan's arena)
                              ov.nodes = pointers_kept_for_a_read<stan::math::vari*>(rows);
                              std::memset(ov.nodes, 0,
                                          static_cast<std::size_t>(rows) * sizeof(stan::math::vari*));
                              written_overlay_set(ov, prev_op.winning_row, prev_op.operands[1]);
                              operand ov_op;
                              ov_op.kind = small_integers;
                              ov_op.rows = rows;
                              ov_op.leading = rows;
                              ov_op.object = &ov;
                              prev_op.operands[1] = ov_op;
                              prev_op.winning_row = 0;
                              prev_op.forward = &forward_of_written_elements_overlay;
                              prev_op.reverse = &reverse_of_written_elements_overlay;
                              prev_op.replay = &replay_of_written_elements_overlay;
                              op_k_out = prev_k;
                              return &ov;
                        }
                  }
            }
      }
      operand base;
      if (!x_waits) {
            if (prev_num != 0 || vector_has_a_connection(x)) {
                  if (!bind_a_connected_vector(base, x)) return nullptr;
            } else {
                  if (!bind_stans_own_vars(base, x)) return nullptr;
            }
      }
      auto& ov = *new (bytes_on_the_arena(sizeof(written_elements_overlay)))
          written_elements_overlay();
      ov.R = rows;
      ov.has_base = !x_waits;
      ov.nodes = pointers_kept_for_a_read<stan::math::vari*>(rows);
      std::memset(ov.nodes, 0, static_cast<std::size_t>(rows) * sizeof(stan::math::vari*));
      operand ov_op;
      ov_op.kind = small_integers;
      ov_op.rows = rows;
      ov_op.leading = rows;
      ov_op.object = &ov;
      const long k = next_operation();
      operation& op = st_w.pool[k];
      op.name = static_cast<int>(::nico::chunked_var::call::of_an_element_written);
      op.propto = false;
      op.reads_the_nuisance_block = false;
      op.gathers = false;
      op.source = 0;
      op.source_rows_of = nullptr;
      op.folds = false;
      op.selects_one_row = false;
      op.scans = false;
      op.rows = nullptr;
      op.n_operands = 2;
      op.operands[0] = base;
      op.operands[1] = ov_op;
      op.R = rows;
      op.one_piece = !rows_are_cut(rows);
      op.whole = nullptr;
      op.part = nullptr;
      op.winning_row = 0;
      op.forward = &forward_of_written_elements_overlay;
      op.reverse = &reverse_of_written_elements_overlay;
      op.replay = &replay_of_written_elements_overlay;
      size_the_workspace(op, 0, 0);
      if constexpr (is_a_column_of_var<std::decay_t<V>>::value) {
            storage_of(x).nico_hold(static_cast<std::uintptr_t>(k + 1), rows);
      } else {
            using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
            reinterpret_cast<row_storage&>(x).nico_hold(static_cast<std::uintptr_t>(k + 1), rows);
      }
      op_k_out = k;
      return &ov;

}
template <typename V, typename T>
inline void write_an_element(V& x,
                             const T& y,
                             const Eigen::Index i) {

      //// (an element of a held column or row written: the element a held array's read of row i was given in this
      ////  evaluation, kept in the room of its operation, is let go before the write, so the next read of row i takes
      ////  it as written; set here, before every route below and its early returns)
      if constexpr (is_a_column_of_var<V>::value
                    || std::is_same<std::decay_t<V>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
            std::uintptr_t held = 0;
            if constexpr (is_a_column_of_var<V>::value) {
                  if (storage_of(x).nico_holds_an_operation()) held = storage_of(x).nico_operation();
            } else {
                  const auto& s = reinterpret_cast<
                      const Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>&>(x);
                  if (s.nico_holds_an_operation()) held = s.nico_operation();
            }
            if (held != 0) {
                  const long k = static_cast<long>(held) - 1;
                  operation& op = state_of_this_thread().pool[k];
                  if (op.room_of_its_held_reads != nullptr && op.operation_of_its_room == k
                      && op.evaluation_of_its_room == state_of_this_thread().evaluations
                      && static_cast<long>(i) < op.rows_of_its_room) {
                        op.room_of_its_held_reads[i].vi_ = nullptr;
                  }
            }
      }
      if constexpr (std::is_same<std::decay_t<T>, stan::math::var>::value) {
            if ((y.vi_.raw() & bit_of_a_handle) != 0) {
                  if (written_handle_is_folded(x, y, static_cast<long>(i))) return;
                  (void)y.vi_.get();
            }
            constexpr bool is_col_v = is_a_column_of_var<V>::value;
            constexpr bool is_row_v
                = std::is_same<std::decay_t<V>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value;
            if constexpr (is_col_v || is_row_v) {
                  bool is_waiting = false;
                  if constexpr (is_col_v) {
                        is_waiting = storage_of(x).nico_waits();
                  } else {
                        is_waiting = reinterpret_cast<
                            const Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>&>(x)
                                         .nico_waits();
                  }
                  if (is_waiting && (y.vi_.raw() & bit_of_a_handle) == 0) {
                        x.coeffRef(i) = y;
                        const long row_idx = static_cast<long>(i);
                        own_vector_written_last = static_cast<const void*>(&x);
                        own_vector_row_written_last = row_idx;
                        off_tls_aux().own_vec_clean_buf = static_cast<const void*>(x.data());
                        if (row_idx == 0 && chunking_is_on()) {
                              arm_scalar_vec_loop(
                                  static_cast<const void*>(&x),
                                  0,
                                  static_cast<long>(x.size()));
                        } else if (scalar_vec_loop_armed_of_this_chain() != 0) {
                              disarm_scalar_vec_loop();
                        }
                        return;
                  }
            }
            if constexpr (false) {
                  //// (a var of no row written into a declared vector that holds nothing yet: the vector's own
                  ////  buffer of vars, as Stan writes it, and no operation, so that the writes of a loop make no
                  ////  chain of operations of all the rows, each run again by every read of one element)
                  if (storage_of(x).nico_waits()) {
                        x.coeffRef(i) = y;
                        return;
                  }
            }
      }
      materialize_partial_direct_row_write_if_any(x);
      if (more_than_one_chunk() && evaluation_runs()) {
            std::uintptr_t prev_num = 0;
            if constexpr (is_a_column_of_var<V>::value) {
                  if (storage_of(x).nico_holds_an_operation()) prev_num = storage_of(x).nico_operation();
            } else {
                  using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
                  const auto& st_r = reinterpret_cast<const row_storage&>(x);
                  if (st_r.nico_holds_an_operation()) prev_num = st_r.nico_operation();
            }
            const long R_x = static_cast<long>(x.size());
            const long row_i = static_cast<long>(i);
            state_of_the_thread& st_w = state_of_this_thread();
            if (prev_num != 0 && row_i >= 0 && row_i < R_x) {
                  const long prev_k = static_cast<long>(prev_num) - 1;
                  if (prev_k >= 0 && prev_k < st_w.taken) {
                        operation& prev_op = st_w.pool[prev_k];
                        if (!prev_op.shared
                            && prev_op.name == static_cast<int>(::nico::chunked_var::call::of_an_element_written)
                            && prev_op.R == R_x
                            && prev_op.whole == nullptr && prev_op.part == nullptr
                            && prev_op.run_in_evaluation != st_w.evaluations
                            && prev_op.evaluation_of_the_kept_rows != st_w.evaluations) {
                              if (prev_op.forward == &forward_of_written_elements_overlay
                                  && prev_op.operands[1].kind == small_integers
                                  && prev_op.operands[1].object != nullptr) {
                                    operand val_o;
                                    (void)bind(val_o, y);
                                    auto& ov = *const_cast<written_elements_overlay*>(static_cast<const written_elements_overlay*>(prev_op.operands[1].object));
                                    written_overlay_set(ov, row_i, val_o);
                                    if (ov.all_written) prev_op.operands[0] = operand();
                                    return;
                              }
                              if (prev_op.forward == &kernel_of_append_row::forward
                                  && prev_op.n_operands == 2 && !prev_op.gathers
                                  && prev_op.winning_row >= 0 && prev_op.winning_row < R_x) {
                                    operand val_o;
                                    (void)bind(val_o, y);
                                    auto& ov = *new (bytes_on_the_arena(sizeof(written_elements_overlay)))
                                        written_elements_overlay();
                                    ov.R = R_x;
                                    ov.nodes = static_cast<stan::math::vari**>(
                                        bytes_on_the_arena(static_cast<std::size_t>(R_x)
                                                           * sizeof(stan::math::vari*)));
                                    std::memset(ov.nodes, 0,
                                                static_cast<std::size_t>(R_x) * sizeof(stan::math::vari*));
                                    written_overlay_set(ov, prev_op.winning_row, prev_op.operands[1]);
                                    written_overlay_set(ov, row_i, val_o);
                                    operand ov_op;
                                    ov_op.kind = small_integers;
                                    ov_op.rows = R_x;
                                    ov_op.leading = R_x;
                                    ov_op.object = &ov;
                                    if (ov.all_written) prev_op.operands[0] = operand();
                                    prev_op.operands[1] = ov_op;
                                    prev_op.winning_row = 0;
                                    prev_op.forward = &forward_of_written_elements_overlay;
                                    prev_op.reverse = &reverse_of_written_elements_overlay;
                                    prev_op.replay = &replay_of_written_elements_overlay;
                                    return;
                              }
                        }
                  }
            }
      }
      operand source;
      (void)bind_a_connected_vector(source, x);
      const long k = next_operation();
      operation& op = state_of_this_thread().pool[k];
      op.name = static_cast<int>(::nico::chunked_var::call::of_an_element_written);
      op.propto = false;
      op.reads_the_nuisance_block = false;
      op.gathers = false;
      op.source = 0;
      op.source_rows_of = nullptr;
      op.folds = false;
      op.selects_one_row = false;
      op.scans = false;
      op.rows = nullptr;
      op.n_operands = 2;
      op.operands[0] = source;
      (void)bind(op.operands[1], y);
      op.R = x.size();
      op.one_piece = !rows_are_cut(op.R);
      op.whole = nullptr;
      op.part = nullptr;
      op.winning_row = static_cast<long>(i);
      op.forward = &kernel_of_append_row::forward;
      op.reverse = &kernel_of_append_row::reverse;
      op.replay = &replay_of_a_written_element;
      op.position = static_cast<std::size_t>(k);
      walk_written_workspace().record_write(
          k,
          source.kind == held_operation ? source.operation : -1L,
          op.R,
          op.winning_row);
      size_the_workspace(op, 0, 0);
      if constexpr (is_a_column_of_var<V>::value) {
            storage_of(x).nico_hold(static_cast<std::uintptr_t>(k + 1), op.R);
      } else {
            using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
            reinterpret_cast<row_storage&>(x).nico_hold(static_cast<std::uintptr_t>(k + 1), op.R);
      }

}

//// (v[i] = y of the model, v a column that holds an operation: when v has fewer rows than a chunk and y is a
////  value of no row, v becomes Stan's own vector, its vars made once, and the element is written as Stan
////  writes it: an operation of all its rows for each element written, run again by the closings after it,
////  costs more than Stan's own writes)
template <typename V, typename T>
inline void write_an_element_of_a_vector_of_the_model(V& x,
                                                     const T& y,
                                                     const Eigen::Index i) {

      //// (cut RV2 (a): a row vector of vars written element by element: the column's fill, its target held through the
      ////  row storage (piece_07's row overloads), so a row_vector[N] filled in a loop is chunked as a vector[N] is)
      if constexpr (std::is_same<std::decay_t<V>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                    && (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value
                        || std::is_arithmetic<std::decay_t<T>>::value)) {
            const Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>& row_of_x
                = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>&>(x);
            if (row_of_x.nico_holds_an_operation() && vec_collapse_is_held_target(x)) {
                  if constexpr (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value) {
                        if (vec_collapse_write_row(x, y, static_cast<long>(i))) return;
                  } else if constexpr (std::is_arithmetic<std::decay_t<T>>::value) {
                        const stan::math::var_value<double> y_const(static_cast<double>(y));
                        if (vec_collapse_write_row(x, y_const, static_cast<long>(i))) return;
                  }
                  //// (as the column's TP1c g: a write the fill declines ends it, by name)
                  if (::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
                        vec_collapse_throw_if_recurrence_owner_failed(static_cast<const void*>(&x),
                                                                      static_cast<long>(x.size()));
                  } else {
                        vec_collapse_note_recurrence_failed(static_cast<const void*>(&x),
                                                            static_cast<long>(x.size()),
                                                            static_cast<long>(row_of_x.nico_operation()) - 1);
                  }
                  vec_collapse_disarm_clean();
                  throw std::runtime_error("auto-chunking: fused vector-fill loop was interrupted before filling all rows"
                      " (a row vector fill left its order at element "
                      + std::to_string(static_cast<long>(i) + 1) + ")");
            }
            if constexpr (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value) {
                  if ((y.vi_.raw() & bit_of_a_handle) != 0) {
                        if (written_handle_is_folded(x, y, static_cast<long>(i))) return;
                  }
                  if (!row_of_x.nico_holds_an_operation() && !row_of_x.nico_waits()) {
                        const int anchor_probe = 0;
                        vec_collapse_set_caller_anchor(reinterpret_cast<std::uintptr_t>(&anchor_probe));
                        if (rows_are_cut(static_cast<long>(x.size())) && vec_collapse_arm_at_row(x, y, static_cast<long>(i))) {
                              return;
                        }
                        if ((y.vi_.raw() & bit_of_a_handle) != 0) (void)y.vi_.get();
                        x.coeffRef(i) = y;
                        return;
                  }
                  write_an_element(x, y, i);
                  if (!row_of_x.nico_holds_an_operation() && !row_of_x.nico_waits() && i == 0
                      && rows_are_cut(static_cast<long>(x.size()))) {
                        const int anchor_probe = 0;
                        vec_collapse_set_caller_anchor(reinterpret_cast<std::uintptr_t>(&anchor_probe));
                        (void)vec_collapse_arm_at_row(x, y, 0);
                  }
                  return;
            }
      }
      if constexpr (is_a_column_of_var<V>::value
                    && (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value
                        || std::is_arithmetic<std::decay_t<T>>::value)) {
            if (storage_of(x).nico_holds_an_operation() && vec_collapse_is_held_target(x)) {
                  if constexpr (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value) {
                        if (vec_collapse_write_row(x, y, static_cast<long>(i))) return;
                  } else if constexpr (std::is_arithmetic<std::decay_t<T>>::value) {
                        const stan::math::var_value<double> y_const(static_cast<double>(y));
                        if (vec_collapse_write_row(x, y_const, static_cast<long>(i))) return;
                  }
                  //// (TP1c g: a write the fill declines (out of its order) ends it. The arm has already given
                  ////  row 0, and each flushed chunk its rows, to the consumer; left here, the fill would be
                  ////  disarmed at the next add with nothing said (piece_07 :4320-4324) and the consumer run
                  ////  again on its own path over rows already given. So it stops by name, before or after the
                  ////  seal, noted as :7423-7433 is, disarmed as the flush's stops are (piece_07 :5485-5502))
                  if (::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
                        vec_collapse_throw_if_recurrence_owner_failed(static_cast<const void*>(&x),
                                                                      static_cast<long>(x.size()));
                  } else {
                        vec_collapse_note_recurrence_failed(static_cast<const void*>(&x),
                                                            static_cast<long>(x.size()),
                                                            static_cast<long>(storage_of(x).nico_operation()) - 1);
                  }
                  vec_collapse_disarm_clean();
                  throw std::runtime_error("auto-chunking: fused vector-fill loop was interrupted before filling all rows"
                      " (a vector fill left its order at element "
                      + std::to_string(static_cast<long>(i) + 1) + ")");
            }
            if constexpr (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value) {
                  if ((y.vi_.raw() & bit_of_a_handle) != 0) {
                        if (written_handle_is_folded(x, y, static_cast<long>(i))) return;
                  }
                  if (!storage_of(x).nico_holds_an_operation() && !storage_of(x).nico_waits()) {
                        const int anchor_probe = 0;
                        vec_collapse_set_caller_anchor(reinterpret_cast<std::uintptr_t>(&anchor_probe));
                        if (rows_are_cut(static_cast<long>(x.size())) && vec_collapse_arm_at_row(x, y, static_cast<long>(i))) {
                              return;
                        }
                        if ((y.vi_.raw() & bit_of_a_handle) != 0) (void)y.vi_.get();
                        x.coeffRef(i) = y;
                        return;
                  }
            }
      }
      if constexpr (is_a_column_of_var<V>::value
                    && (std::is_arithmetic<std::decay_t<T>>::value
                        || std::is_same<std::decay_t<T>, stan::math::var>::value)) {
            //// (and a vector of few rows next to the N rows, as a model's cutpoints, cut at many chunks only)
            if (!rows_are_cut(static_cast<long>(x.size()))) {
                  bool a_handle = false;
                  if constexpr (std::is_same<std::decay_t<T>, stan::math::var>::value) {
                        a_handle = (y.vi_.raw() & bit_of_a_handle) != 0;
                  }
                  if constexpr (std::is_same<std::decay_t<T>, stan::math::var>::value) {
                        //// (no recurrence of a vector of fewer rows than a chunk: its rows are Stan's own)
                        if (a_handle) {
                              (void)y.vi_.get();
                              a_handle = (y.vi_.raw() & bit_of_a_handle) != 0;
                        }
                  }
                  if (!a_handle) {
                        x.coeffRef(i) = y;
                        return;
                  }
            }
      }
      //// (a column of cut rows filled element by element: after 16 writes in a row it is Stan's own vector)
      int written_before = 0;
      if constexpr (is_a_column_of_var<V>::value
                    && (std::is_arithmetic<std::decay_t<T>>::value
                        || std::is_same<std::decay_t<T>, stan::math::var>::value)) {
            if (storage_of(x).nico_holds_an_operation()) {
                  const operation& held
                      = state_of_this_thread().pool[static_cast<long>(storage_of(x).nico_operation()) - 1];
                  if (held.name == static_cast<int>(::nico::chunked_var::call::of_an_element_written) && held.n_operands == 2) {
                        written_before = held.writes_in_a_row;
                  }
            }
            if (written_before >= 16 && (!more_than_one_chunk() || !rows_are_cut(static_cast<long>(x.size())))) {
                  if constexpr (std::is_same<std::decay_t<T>, stan::math::var>::value) {
                        if ((y.vi_.raw() & bit_of_a_handle) != 0) {
                              if (written_handle_is_folded(x, y, static_cast<long>(i))) return;
                              (void)y.vi_.get();
                        }
                  }
                  x.coeffRef(i) = y;
                  return;
            }
      }
      if constexpr (is_a_column_of_var<V>::value) {
            if (storage_of(x).nico_holds_an_operation()
                && !vec_collapse_is_held_target(x)) {
                  const long prev_op = static_cast<long>(storage_of(x).nico_operation()) - 1;
                  //// (cut CS1: no stop here for a held op of a collapsed fill. A fill that ends early stops by name
                  ////  where it ends (TP1c g, IF1 a / b), so one met here COMPLETED; its x is written as any held vector
                  ////  is, k' over F, and the closing binds k', never F's completed entry)
                  if (rows_are_cut(static_cast<long>(x.size()))) {
                        if (::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
                              vec_collapse_throw_if_recurrence_owner_failed(
                                  static_cast<const void*>(&x),
                                  static_cast<long>(x.size()));
                        } else {
                              vec_collapse_note_recurrence_failed(
                                  static_cast<const void*>(&x),
                                  static_cast<long>(x.size()),
                                  prev_op);
                        }
                  }
            }
      }
      write_an_element(x, y, i);
      if constexpr (is_a_column_of_var<V>::value && std::is_same<std::decay_t<T>, stan::math::var>::value) {
            if (!storage_of(x).nico_holds_an_operation() && !storage_of(x).nico_waits()
                && i == 0 && rows_are_cut(static_cast<long>(x.size()))) {
                  const int anchor_probe = 0;
                  vec_collapse_set_caller_anchor(reinterpret_cast<std::uintptr_t>(&anchor_probe));
                  (void)vec_collapse_arm_at_row(x, y, 0);
            }
      }
      if constexpr (is_a_column_of_var<V>::value) {
            if (storage_of(x).nico_holds_an_operation() && !vec_collapse_is_held_target(x)) {
                  const long cur_op = static_cast<long>(storage_of(x).nico_operation()) - 1;
                  operation& now = state_of_this_thread().pool[cur_op];
                  if (now.name == static_cast<int>(::nico::chunked_var::call::of_an_element_written) && now.n_operands == 2) {
                        now.writes_in_a_row = written_before + 1;
                  }
                  if (rows_are_cut(static_cast<long>(x.size()))
                      && !::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
                        vec_collapse_note_recurrence_failed(static_cast<const void*>(&x),
                                                            static_cast<long>(x.size()),
                                                            cur_op);
                  }
            }
      }

}

inline bool lift_or_materialize_nuisance_array(std::vector<stan::math::var_value<double>>& x) {

      if (!is_a_nuisance_array(x)) return false;
      const std::size_t npos = nuisance_position_of_array(x);
      const Eigen::Index sz = static_cast<Eigen::Index>(x.size());
      if (!is_col_array_row_pos(npos) && more_than_one_chunk() && rows_are_cut(sz)) {
            std::vector<stan::math::var_value<double>> lifted
                = held_array(hold_a_read_of_the_nuisance_block(npos, sz), static_cast<long>(sz));
            x.swap(lifted);
            return true;
      }
      //// std::vector<stan::math::var_value<double>> plain(static_cast<std::size_t>(sz));
      //// (the array's vars in storage kept for the evaluation, after the 32 bytes of a buffer_of_vars header whose
      ////  tag 3 the allocator's deallocate leaves alone: the array owns no buffer, and none is made)
      constexpr long header_numbers = static_cast<long>(buffer_of_vars<stan::math::var_value<double>>::header / sizeof(double));
      double* const block = numbers_kept_for_a_read(header_numbers + static_cast<long>(sz));
      std::uint64_t* const hdr = reinterpret_cast<std::uint64_t*>(block);
      hdr[0] = 3;
      hdr[1] = static_cast<std::uint64_t>(header_numbers + static_cast<long>(sz)) * sizeof(double);
      hdr[2] = 0;
      hdr[3] = 0;
      stan::math::var_value<double>* const vars = reinterpret_cast<stan::math::var_value<double>*>(block + header_numbers);
      for (Eigen::Index i = 0; i < sz; i++) new (vars + i) stan::math::var_value<double>();
      if (sz > 0) fill_nuisance_values(vars, npos, sz);
      range_of_an_array<stan::math::var_value<double>> plain(vars, static_cast<std::size_t>(sz));
      invalidate_nuisance_array_hints_if_hit(&x);
      x.swap(plain);
      return false;

}

template <typename T>
inline bool array_element_is_written(std::vector<stan::math::var_value<double>>& x,
                                      const T& value,
                                      const Eigen::Index index) {

      if constexpr (!std::is_arithmetic<std::decay_t<T>>::value
                    && !std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value) {
            return false;
      } else {
            if (state_of_this_thread().inside != 0 || !evaluation_runs()) return false;
            if (is_a_nuisance_array(x)) {
                  if (!lift_or_materialize_nuisance_array(x)) {
                        x[static_cast<std::size_t>(index)] = value;
                        return true;
                  }
            }
            if constexpr (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value
                          || std::is_arithmetic<std::decay_t<T>>::value) {
                  if (is_a_held_op_array(x) && vec_collapse_is_held_array_target(x)) {
                        if constexpr (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value) {
                              if (vec_collapse_write_array_row(x, value, static_cast<long>(index))) return true;
                        } else if constexpr (std::is_arithmetic<std::decay_t<T>>::value) {
                              const stan::math::var_value<double> y_const(static_cast<double>(value));
                              if (vec_collapse_write_array_row(x, y_const, static_cast<long>(index))) return true;
                        }
                        //// (cut CS1 b: a write the array's fill declines (out of its order) ends it by name here, as
                        ////  TP1c g does for the vector: noted before the seal, the owner test after it, disarmed as the
                        ////  flush's stops are (piece_07 :5485-5502))
                        if (::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
                              vec_collapse_throw_if_recurrence_owner_failed(static_cast<const void*>(&x),
                                                                            static_cast<long>(x.size()));
                        } else {
                              vec_collapse_note_recurrence_failed(static_cast<const void*>(&x),
                                                                  static_cast<long>(x.size()),
                                                                  static_cast<long>(operation_of_a_held_array(x)) - 1);
                        }
                        vec_collapse_disarm_clean();
                        throw std::runtime_error("auto-chunking: fused vector-fill loop was interrupted before filling all rows"
                            " (an array fill left its order at element "
                            + std::to_string(static_cast<long>(index) + 1) + ")");
                  }
            }
            const long R = static_cast<long>(x.size());
            if (!is_a_held_op_array(x)) {
                  if constexpr (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value) {
                        const long row_idx = static_cast<long>(index);
                        if (chunking_is_on()
                            && rows_are_cut(R)
                            && row_idx >= 0
                            && row_idx < R
                            && !state_of_this_thread().reverse_ran) {
                              const void* const self = static_cast<const void*>(&x);
                              if ((value.vi_.raw() & bit_of_a_handle) == 0) {
                                    if (row_idx == 0) {
                                          const int anchor_probe = 0;
                                          vec_collapse_set_caller_anchor(reinterpret_cast<std::uintptr_t>(&anchor_probe));
                                          if (vec_collapse_arm_array_at_row(x, value, 0)) return true;
                                    }
                                    own_vector_written_last = self;
                                    own_vector_row_written_last = row_idx;
                                    x[static_cast<std::size_t>(row_idx)] = value;
                                    if (row_idx == 0) {
                                          arm_scalar_vec_loop(
                                              self,
                                              0,
                                              R);
                                    } else if (scalar_vec_loop_armed_of_this_chain() != 0) {
                                          disarm_scalar_vec_loop();
                                    }
                                    return true;
                              }
                              const bool in_turn = (row_idx == 0)
                                  || (self == own_vector_written_last
                                      && row_idx == own_vector_row_written_last + 1);
                              if (in_turn && row_idx == 0
                                  && (vec_collapse_has_planned_next_loop(R)
                                      || ::nico::made_once_per_chain::state_of_this_chain().is_sealed)) {
                                    const int anchor_probe = 0;
                                    vec_collapse_set_caller_anchor(reinterpret_cast<std::uintptr_t>(&anchor_probe));
                                    if (vec_collapse_arm_array_at_row(x, value, 0)) return true;
                              }
                              own_vector_written_last = self;
                              own_vector_row_written_last = row_idx;
                              if (in_turn) {
                                    state_of_the_thread& st = state_of_this_thread();
                                    write_the_held_nodes_into_the_ring(
                                        st.recording,
                                        true);
                                    row_being_written probe;
                                    probe.F = st.taken;
                                    probe.R = R;
                                    probe.i = row_idx;
                                    probe.row.first_row = row_idx;
                                    probe.row.last_row = row_idx;
                                    if (argument_of_the_row(
                                            probe,
                                            value.vi_.raw(),
                                            probe.row.value)
                                        && nodes_in_their_order(probe)) {
                                          stan::math::var_value<double>* const kept = vars_kept_for_a_read(R);
                                          std::memcpy(
                                              static_cast<void*>(kept),
                                              static_cast<const void*>(x.data()),
                                              static_cast<std::size_t>(R)
                                                  * sizeof(stan::math::var_value<double>));
                                          operand source;
                                          source.kind = cut_vars;
                                          source.vars = kept;
                                          source.rows = R;
                                          source.leading = R;
                                          source.stride = 1;
                                          source.cols = 1;
                                          const long F = folded_into_a_recurrence(
                                              source,
                                              R,
                                              value.vi_.raw(),
                                              row_idx,
                                              false);
                                          if (F >= 0) {
                                                operation& folded = st.pool[F];
                                                prepare_the_recording_prediction(
                                                    st,
                                                    folded,
                                                    st.recurrences[folded.recurrence]);
                                                std::vector<stan::math::var_value<double>> replacement
                                                    = held_array(
                                                        static_cast<std::uintptr_t>(F + 1),
                                                        R);
                                                x.swap(replacement);
                                                if (!::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
                                                      vec_collapse_note_owned_by_other_path(self, R, F, row_idx == 0);
                                                }
                                                advance_scalar_vec_loop(
                                                    self,
                                                    row_idx,
                                                    R);
                                                return true;
                                          }
                                    }
                                    disarm_scalar_vec_loop();
                                    vec_collapse_throw_if_recurrence_owner_failed(self, R);
                                    if (!::nico::made_once_per_chain::state_of_this_chain().is_sealed && row_idx == 0) {
                                          const int anchor_probe = 0;
                                          vec_collapse_set_caller_anchor(reinterpret_cast<std::uintptr_t>(&anchor_probe));
                                          if (vec_collapse_arm_array_at_row(x, value, 0)) return true;
                                    }
                              }
                        }
                  }
                  return false;
            }
            const std::uintptr_t prev_op = operation_of_a_held_array(x);
            //// (cut CS1: as the vector's, no stop for a held op of a COMPLETED collapsed fill; written over it)
            Eigen::Matrix<stan::math::var_value<double>, -1, 1> column;
            storage_of(column).nico_hold(
                prev_op,
                R);
            const std::uint8_t was_armed = scalar_vec_loop_armed_of_this_chain();
            const void* const prev_target = off_tls_aux().scalar_vec_loop_target;
            if (was_armed != 0 && prev_target == static_cast<const void*>(&x)) {
                  off_tls_aux().scalar_vec_loop_target = static_cast<const void*>(&column);
            }
            write_an_element(
                column,
                value,
                index);
            if (rows_are_cut(R)) {
                  const bool still_recurrence = storage_of(column).nico_holds_an_operation()
                      && state_of_this_thread().pool[static_cast<long>(storage_of(column).nico_operation()) - 1].recurrence >= 0;
                  if (!still_recurrence) {
                        if (::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
                              vec_collapse_throw_if_recurrence_owner_failed(static_cast<const void*>(&x), R);
                        } else {
                              vec_collapse_note_recurrence_failed(
                                  static_cast<const void*>(&x),
                                  R,
                                  static_cast<long>(prev_op) - 1);
                        }
                  }
            }
            if (scalar_vec_loop_armed_of_this_chain() != 0
                && off_tls_aux().scalar_vec_loop_target == static_cast<const void*>(&column)) {
                  off_tls_aux().scalar_vec_loop_target = static_cast<const void*>(&x);
            }
            const std::uintptr_t new_op = storage_of(column).nico_operation();
            if (new_op != prev_op) {
                  std::vector<stan::math::var_value<double>> replacement
                      = held_array(
                          new_op,
                          static_cast<long>(column.rows()));
                  x.swap(replacement);
            }
            return true;
      }

}

////

