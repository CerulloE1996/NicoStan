#pragma once
//// -------------------------------------------------------------------------------------
//// Deferred column-array writes for 2D arrays (std::vector of vector/row_vector/array)
//// when assigning a single column across a multi-row or range first index.
template <typename A>
inline void rebind_2d_column_array_storage(
    A& x,
    const Eigen::Index n_rows,
    const Eigen::Index cols,
    const std::uintptr_t* col_ops) {

      invalidate_nuisance_array_hints_if_hit(x.data());
      if constexpr (std::is_same<std::decay_t<A>,
                                 std::vector<std::vector<stan::math::var_value<double>>>>::value) {
            hold_column_array_fast(
                x,
                n_rows,
                cols,
                col_ops);
      } else {
            hold_column_array_fast(
                x.data(),
                n_rows,
                cols,
                col_ops);
      }

}

template <typename A, typename Y, typename I>
inline bool array_2d_column_index_is_written(
    A& x,
    const Y& y,
    const I& index,
    const Eigen::Index col_one_based,
    const char* name) {

      using A_decay = std::decay_t<A>;
      using Y_decay = std::decay_t<Y>;
      constexpr bool valid_x
          = std::is_same<A_decay, std::vector<std::vector<stan::math::var_value<double>>>>::value
            || std::is_same<A_decay, std::vector<Eigen::Matrix<stan::math::var_value<double>, -1, 1>>>::value
            || std::is_same<A_decay, std::vector<Eigen::Matrix<stan::math::var_value<double>, 1, -1>>>::value;
      constexpr bool valid_y
          = std::is_same<Y_decay, std::vector<stan::math::var_value<double>>>::value
            || std::is_same<Y_decay, std::vector<double>>::value;
      if constexpr (!valid_x || !valid_y) {
            return false;
      } else {
            if (state_of_this_thread().inside != 0 || !evaluation_runs() || !more_than_one_chunk()) {
                  return false;
            }
            const Eigen::Index n_rows = static_cast<Eigen::Index>(x.size());
            if (n_rows <= 0 || !rows_are_cut(static_cast<long>(n_rows))) {
                  return false;
            }
            const Eigen::Index y_size = static_cast<Eigen::Index>(y.size());
            if (y_size != static_cast<Eigen::Index>(index.size())) {
                  return false;
            }
            if (y_size == 0) {
                  return true;
            }
            const tail_row_fold_state::column_array_hint* hint = find_column_array_hint(x);
            Eigen::Index cols = 0;
            std::size_t base_pos = 0;
            std::size_t stride = 0;
            bool from_nuisance = false;
            if (hint != nullptr) {
                  cols = hint->cols;
            } else if (match_nuisance_array_layout(
                           x,
                           base_pos,
                           cols,
                           stride)) {
                  from_nuisance = true;
            } else {
                  return false;
            }
            if (cols <= 0) {
                  return false;
            }
            if (col_one_based < 1 || col_one_based > cols) {
                  return false;
            }
            for (Eigen::Index n = 0; n < y_size; n++) {
                  const long row_one_based = static_cast<long>(index[static_cast<std::size_t>(n)]);
                  if (row_one_based < 1 || row_one_based > static_cast<long>(n_rows)) {
                        return false;
                  }
            }
            //// (the column operations: the chain's vector of this place, one for every writer of a 2-d array (each
            ////  fills it and hands it on before it returns), made once and the same at every call; it grows only
            ////  before the seal, a larger size after it is an error naming it; no array on the stack)
            std::uintptr_t* const new_col_ops = reinterpret_cast<std::uintptr_t*>(
                ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2611240007L>>(
                    std::max(1L, static_cast<long>(cols))).data());
            if (from_nuisance) {
                  for (Eigen::Index c = 0; c < cols; c++) {
                        new_col_ops[c] = hold_a_strided_nuisance_column(
                            base_pos + static_cast<std::size_t>(c),
                            n_rows,
                            static_cast<Eigen::Index>(stride));
                  }
            } else {
                  for (Eigen::Index c = 0; c < cols; c++) {
                        new_col_ops[c] = hint->col_ops[c];
                  }
            }
            const Eigen::Index col_j = col_one_based - 1;
            //// (the column's handle: the chain's object made once, holding only an operation number, no element;
            ////  let go by nico_wait(0) on every exit, as its destructor did)
            // Eigen::Matrix<stan::math::var_value<double>, -1, 1> col_vector;
            Eigen::Matrix<stan::math::var_value<double>, -1, 1>& col_vector
                = ::nico::made_once_per_chain::object_made_once<
                    Eigen::Matrix<stan::math::var_value<double>, -1, 1>, std::integral_constant<long, 2611240101L>>();
            operation_is_shared(new_col_ops[col_j]);
            storage_of(col_vector).nico_hold(
                new_col_ops[col_j],
                static_cast<long>(n_rows));
            bool wrote = false;
            if constexpr (std::is_same<Y_decay, std::vector<double>>::value) {
                  const Eigen::Map<const Eigen::Matrix<double, -1, 1>> rhs_map(
                      y.data(),
                      y_size);
                  wrote = write_a_vector_index(
                      col_vector,
                      rhs_map,
                      index,
                      name);
            } else if (is_a_held_op_array(y)) {
                  // Eigen::Matrix<stan::math::var_value<double>, -1, 1> rhs_vector;
                  Eigen::Matrix<stan::math::var_value<double>, -1, 1>& rhs_vector
                      = ::nico::made_once_per_chain::object_made_once<
                          Eigen::Matrix<stan::math::var_value<double>, -1, 1>, std::integral_constant<long, 2611240102L>>();
                  const std::uintptr_t y_op = operation_of_a_held_array(y);
                  operation_is_shared(y_op);
                  storage_of(rhs_vector).nico_hold(
                      y_op,
                      static_cast<long>(y_size));
                  wrote = write_a_vector_index(
                      col_vector,
                      rhs_vector,
                      index,
                      name);
                  storage_of(rhs_vector).nico_wait(0);
            } else if (is_a_nuisance_array(y)) {
                  const std::size_t npos = nuisance_position_of_array(y);
                  if (!is_col_array_row_pos(npos)) {
                        // Eigen::Matrix<stan::math::var_value<double>, -1, 1> rhs_vector;
                        Eigen::Matrix<stan::math::var_value<double>, -1, 1>& rhs_vector
                            = ::nico::made_once_per_chain::object_made_once<
                                Eigen::Matrix<stan::math::var_value<double>, -1, 1>, std::integral_constant<long, 2611240102L>>();
                        storage_of(rhs_vector).nico_hold(
                            hold_a_read_of_the_nuisance_block(
                                npos,
                                y_size),
                            static_cast<long>(y_size));
                        wrote = write_a_vector_index(
                            col_vector,
                            rhs_vector,
                            index,
                            name);
                        storage_of(rhs_vector).nico_wait(0);
                  } else {
                        //// (the chain's vector of this place, made once and the same at every call; it grows only
                        ////  before the seal, a larger size after it is an error naming it; no array on the stack)
                        stan::math::var_value<double>* const rhs_buffer
                            = reinterpret_cast<stan::math::var_value<double>*>(
                                ::nico::made_once_per_chain::vector_of_the_chain<
                                    double, std::integral_constant<long, 2611240008L>>(
                                    std::max(1L, static_cast<long>(y_size))).data());
                        fill_nuisance_values(
                            rhs_buffer,
                            npos,
                            y_size);
                        const Eigen::Map<const Eigen::Matrix<stan::math::var_value<double>, -1, 1>> rhs_map(
                            rhs_buffer,
                            y_size);
                        wrote = write_a_vector_index(
                            col_vector,
                            rhs_map,
                            index,
                            name);
                  }
            } else {
                  const Eigen::Map<const Eigen::Matrix<stan::math::var_value<double>, -1, 1>> rhs_map(
                      y.data(),
                      y_size);
                  wrote = write_a_vector_index(
                      col_vector,
                      rhs_map,
                      index,
                      name);
            }
            if (!wrote || !storage_of(col_vector).nico_holds_an_operation()) {
                  storage_of(col_vector).nico_wait(0);
                  return false;
            }
            new_col_ops[col_j] = storage_of(col_vector).nico_operation();
            if (from_nuisance) {
                  invalidate_nuisance_array_hints_if_hit(x.data());
            }
            rebind_2d_column_array_storage(
                x,
                n_rows,
                cols,
                new_col_ops);
            storage_of(col_vector).nico_wait(0);
            return true;
      }

}
template <typename A, typename Y>
inline bool array_2d_column_range_is_written(
    A& x,
    const Y& y,
    const Eigen::Index first_zero_based,
    const Eigen::Index count,
    const Eigen::Index col_one_based) {

      using A_decay = std::decay_t<A>;
      using Y_decay = std::decay_t<Y>;
      constexpr bool valid_x
          = std::is_same<A_decay, std::vector<std::vector<stan::math::var_value<double>>>>::value
            || std::is_same<A_decay, std::vector<Eigen::Matrix<stan::math::var_value<double>, -1, 1>>>::value
            || std::is_same<A_decay, std::vector<Eigen::Matrix<stan::math::var_value<double>, 1, -1>>>::value;
      constexpr bool valid_y
          = std::is_same<Y_decay, std::vector<stan::math::var_value<double>>>::value
            || std::is_same<Y_decay, std::vector<double>>::value;
      if constexpr (!valid_x || !valid_y) {
            return false;
      } else {
            if (state_of_this_thread().inside != 0 || !evaluation_runs() || !more_than_one_chunk()) {
                  return false;
            }
            const Eigen::Index n_rows = static_cast<Eigen::Index>(x.size());
            if (n_rows <= 0 || !rows_are_cut(static_cast<long>(n_rows))) {
                  return false;
            }
            if (count == 0) {
                  return true;
            }
            if (count != static_cast<Eigen::Index>(y.size())
                || first_zero_based < 0
                || first_zero_based + count > n_rows) {
                  return false;
            }
            const tail_row_fold_state::column_array_hint* hint = find_column_array_hint(x);
            Eigen::Index cols = 0;
            std::size_t base_pos = 0;
            std::size_t stride = 0;
            bool from_nuisance = false;
            if (hint != nullptr) {
                  cols = hint->cols;
            } else if (match_nuisance_array_layout(
                           x,
                           base_pos,
                           cols,
                           stride)) {
                  from_nuisance = true;
            } else {
                  return false;
            }
            if (cols <= 0) {
                  return false;
            }
            if (col_one_based < 1 || col_one_based > cols) {
                  return false;
            }
            //// (the column operations: the chain's vector of this place, one for every writer of a 2-d array (each
            ////  fills it and hands it on before it returns), made once and the same at every call; it grows only
            ////  before the seal, a larger size after it is an error naming it; no array on the stack)
            std::uintptr_t* const new_col_ops = reinterpret_cast<std::uintptr_t*>(
                ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2611240007L>>(
                    std::max(1L, static_cast<long>(cols))).data());
            if (from_nuisance) {
                  for (Eigen::Index c = 0; c < cols; c++) {
                        new_col_ops[c] = hold_a_strided_nuisance_column(
                            base_pos + static_cast<std::size_t>(c),
                            n_rows,
                            static_cast<Eigen::Index>(stride));
                  }
            } else {
                  for (Eigen::Index c = 0; c < cols; c++) {
                        new_col_ops[c] = hint->col_ops[c];
                  }
            }
            const Eigen::Index col_j = col_one_based - 1;
            const bool full_column = (first_zero_based == 0 && count == n_rows);
            //// (the column's handle: the chain's object made once, holding only an operation number, no element;
            ////  let go by nico_wait(0) on every exit, as its destructor did)
            // Eigen::Matrix<stan::math::var_value<double>, -1, 1> col_vector;
            Eigen::Matrix<stan::math::var_value<double>, -1, 1>& col_vector
                = ::nico::made_once_per_chain::object_made_once<
                    Eigen::Matrix<stan::math::var_value<double>, -1, 1>, std::integral_constant<long, 2611240103L>>();
            operation_is_shared(new_col_ops[col_j]);
            storage_of(col_vector).nico_hold(
                new_col_ops[col_j],
                static_cast<long>(n_rows));
            bool wrote = false;
            if constexpr (std::is_same<Y_decay, std::vector<double>>::value) {
                  const Eigen::Map<const Eigen::Matrix<double, -1, 1>> rhs_map(
                      y.data(),
                      count);
                  wrote = write_a_vector_range(
                      col_vector,
                      rhs_map,
                      first_zero_based,
                      count);
            } else if (is_a_held_op_array(y)) {
                  const std::uintptr_t y_op = operation_of_a_held_array(y);
                  operation_is_shared(y_op);
                  if (full_column) {
                        storage_of(col_vector).nico_hold(
                            y_op,
                            static_cast<long>(n_rows));
                        wrote = true;
                  } else {
                        // Eigen::Matrix<stan::math::var_value<double>, -1, 1> rhs_vector;
                        Eigen::Matrix<stan::math::var_value<double>, -1, 1>& rhs_vector
                            = ::nico::made_once_per_chain::object_made_once<
                                Eigen::Matrix<stan::math::var_value<double>, -1, 1>, std::integral_constant<long, 2611240104L>>();
                        storage_of(rhs_vector).nico_hold(
                            y_op,
                            static_cast<long>(count));
                        wrote = write_a_vector_range(
                            col_vector,
                            rhs_vector,
                            first_zero_based,
                            count);
                        storage_of(rhs_vector).nico_wait(0);
                  }
            } else if (is_a_nuisance_array(y)) {
                  const std::size_t npos = nuisance_position_of_array(y);
                  if (!is_col_array_row_pos(npos)) {
                        const std::uintptr_t rhs_op = hold_a_read_of_the_nuisance_block(
                            npos,
                            count);
                        if (full_column) {
                              storage_of(col_vector).nico_hold(
                                  rhs_op,
                                  static_cast<long>(n_rows));
                              wrote = true;
                        } else {
                              // Eigen::Matrix<stan::math::var_value<double>, -1, 1> rhs_vector;
                              Eigen::Matrix<stan::math::var_value<double>, -1, 1>& rhs_vector
                                  = ::nico::made_once_per_chain::object_made_once<
                                      Eigen::Matrix<stan::math::var_value<double>, -1, 1>, std::integral_constant<long, 2611240104L>>();
                              storage_of(rhs_vector).nico_hold(
                                  rhs_op,
                                  static_cast<long>(count));
                              wrote = write_a_vector_range(
                                  col_vector,
                                  rhs_vector,
                                  first_zero_based,
                                  count);
                              storage_of(rhs_vector).nico_wait(0);
                        }
                  } else {
                        //// (the chain's vector of this place, made once and the same at every call; it grows only
                        ////  before the seal, a larger size after it is an error naming it; no array on the stack)
                        stan::math::var_value<double>* const rhs_buffer
                            = reinterpret_cast<stan::math::var_value<double>*>(
                                ::nico::made_once_per_chain::vector_of_the_chain<
                                    double, std::integral_constant<long, 2611240008L>>(
                                    std::max(1L, static_cast<long>(count))).data());
                        fill_nuisance_values(
                            rhs_buffer,
                            npos,
                            count);
                        const Eigen::Map<const Eigen::Matrix<stan::math::var_value<double>, -1, 1>> rhs_map(
                            rhs_buffer,
                            count);
                        wrote = write_a_vector_range(
                            col_vector,
                            rhs_map,
                            first_zero_based,
                            count);
                  }
            } else {
                  const Eigen::Map<const Eigen::Matrix<stan::math::var_value<double>, -1, 1>> rhs_map(
                      y.data(),
                      count);
                  wrote = write_a_vector_range(
                      col_vector,
                      rhs_map,
                      first_zero_based,
                      count);
            }
            if (!wrote || !storage_of(col_vector).nico_holds_an_operation()) {
                  storage_of(col_vector).nico_wait(0);
                  return false;
            }
            new_col_ops[col_j] = storage_of(col_vector).nico_operation();
            if (from_nuisance) {
                  invalidate_nuisance_array_hints_if_hit(x.data());
            }
            rebind_2d_column_array_storage(
                x,
                n_rows,
                cols,
                new_col_ops);
            storage_of(col_vector).nico_wait(0);
            return true;
      }

}

//// -------------------------------------------------------------------------------------
//// Deferred single-row assignment into a held 2D array of vars, vectors, or row_vectors
template <typename A, typename Y>
inline bool array_2d_row_is_written(
    A& x,
    const Y& y,
    const Eigen::Index row_zero_based,
    const char* name) {

      constexpr bool valid_x
          = std::is_same<std::decay_t<A>, std::vector<std::vector<stan::math::var_value<double>>>>::value
            || std::is_same<std::decay_t<A>, std::vector<Eigen::Matrix<stan::math::var_value<double>, -1, 1>>>::value
            || std::is_same<std::decay_t<A>, std::vector<Eigen::Matrix<stan::math::var_value<double>, 1, -1>>>::value;
      if constexpr (!valid_x) {
            return false;
      } else {
            if (state_of_this_thread().inside != 0
                || !evaluation_runs()
                || !more_than_one_chunk()) {
                  return false;
            }
            const Eigen::Index n_rows = static_cast<Eigen::Index>(x.size());
            if (n_rows <= 0
                || !rows_are_cut(static_cast<long>(n_rows))
                || row_zero_based < 0
                || row_zero_based >= n_rows) {
                  return false;
            }
            const tail_row_fold_state::column_array_hint* const hint = find_column_array_hint(x);
            Eigen::Index cols = 0;
            std::size_t base_pos = 0;
            std::size_t stride = 0;
            bool from_nuisance = false;
            if (hint != nullptr) {
                  cols = hint->cols;
            } else if (match_nuisance_array_layout(
                           x,
                           base_pos,
                           cols,
                           stride)) {
                  from_nuisance = true;
            } else {
                  return false;
            }
            if (cols <= 0) {
                  return false;
            }
            if (static_cast<Eigen::Index>(y.size()) != cols) {
                  stan::math::check_size_match(
                      "array[uni] assign",
                      name,
                      cols,
                      "right hand side",
                      static_cast<Eigen::Index>(y.size()));
                  return false;
            }
            //// (the column operations: the chain's vector of this place, one for every writer of a 2-d array (each
            ////  fills it and hands it on before it returns), made once and the same at every call; it grows only
            ////  before the seal, a larger size after it is an error naming it; no array on the stack)
            std::uintptr_t* const new_col_ops = reinterpret_cast<std::uintptr_t*>(
                ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2611240007L>>(
                    std::max(1L, static_cast<long>(cols))).data());
            if (from_nuisance) {
                  for (Eigen::Index c = 0; c < cols; c++) {
                        new_col_ops[c] = hold_a_strided_nuisance_column(
                            base_pos + static_cast<std::size_t>(c),
                            n_rows,
                            static_cast<Eigen::Index>(stride));
                  }
            } else {
                  for (Eigen::Index c = 0; c < cols; c++) {
                        new_col_ops[c] = hint->col_ops[c];
                  }
            }
            //// (the column's handle: the chain's object made once, holding only an operation number, no element;
            ////  held again for each column, let go by nico_wait(0) on every exit, as its destructor did)
            Eigen::Matrix<stan::math::var_value<double>, -1, 1>& col_vector
                = ::nico::made_once_per_chain::object_made_once<
                    Eigen::Matrix<stan::math::var_value<double>, -1, 1>, std::integral_constant<long, 2611240105L>>();
            for (Eigen::Index c = 0; c < cols; c++) {
                  // Eigen::Matrix<stan::math::var_value<double>, -1, 1> col_vector;
                  operation_is_shared(new_col_ops[c]);
                  storage_of(col_vector).nico_hold(
                      new_col_ops[c],
                      static_cast<long>(n_rows));
                  if constexpr (std::is_same<std::decay_t<Y>, std::vector<double>>::value) {
                        write_an_element(
                            col_vector,
                            y[static_cast<std::size_t>(c)],
                            static_cast<long>(row_zero_based));
                  } else if constexpr (std::is_same<std::decay_t<Y>,
                                                    std::vector<stan::math::var_value<double>>>::value) {
                        const stan::math::var_value<double> elem
                            = (is_a_held_op_array(y) || is_a_nuisance_array(y))
                                  ? element_of_a_held_vector(
                                        y,
                                        c)
                                  : y[static_cast<std::size_t>(c)];
                        write_an_element(
                            col_vector,
                            elem,
                            static_cast<long>(row_zero_based));
                  } else if constexpr (stan::is_eigen<std::decay_t<Y>>::value
                                       && stan::is_var<stan::value_type_t<std::decay_t<Y>>>::value) {
                        const stan::math::var_value<double> elem = element_is_the_engines(y)
                            ? element_of_a_held_vector(
                                  y,
                                  c)
                            : y.coeff(c);
                        write_an_element(
                            col_vector,
                            elem,
                            static_cast<long>(row_zero_based));
                  } else if constexpr (stan::is_eigen<std::decay_t<Y>>::value) {
                        write_an_element(
                            col_vector,
                            static_cast<double>(y.coeff(c)),
                            static_cast<long>(row_zero_based));
                  } else {
                        storage_of(col_vector).nico_wait(0);
                        return false;
                  }
                  if (!storage_of(col_vector).nico_holds_an_operation()) {
                        storage_of(col_vector).nico_wait(0);
                        return false;
                  }
                  new_col_ops[c] = storage_of(col_vector).nico_operation();
            }
            rebind_2d_column_array_storage(
                x,
                n_rows,
                cols,
                new_col_ops);
            storage_of(col_vector).nico_wait(0);
            return true;
      }

}

//// -------------------------------------------------------------------------------------
//// Deferred single-cell assignment into a held 2D array of vars, vectors, or row_vectors
template <typename A, typename Y>
inline bool array_2d_cell_is_written(
    A& x,
    const Y& y,
    const Eigen::Index row_zero_based,
    const Eigen::Index col_zero_based,
    const char* name) {

      constexpr bool valid_x
          = std::is_same<std::decay_t<A>, std::vector<std::vector<stan::math::var_value<double>>>>::value
            || std::is_same<std::decay_t<A>, std::vector<Eigen::Matrix<stan::math::var_value<double>, -1, 1>>>::value
            || std::is_same<std::decay_t<A>, std::vector<Eigen::Matrix<stan::math::var_value<double>, 1, -1>>>::value;
      constexpr bool valid_y
          = std::is_same<std::decay_t<Y>, stan::math::var_value<double>>::value
            || std::is_arithmetic<std::decay_t<Y>>::value;
      if constexpr (!valid_x || !valid_y) {
            return false;
      } else {
            if (state_of_this_thread().inside != 0
                || !evaluation_runs()
                || !more_than_one_chunk()) {
                  return false;
            }
            //// (cut TP1 (d) v2: x[i][j] = y over all n * J elements of an array of n vectors of J (J not cut, n * J
            ////  cut) is the fill of a vector of n * J rows, the collapse of a vector, armed at (0, 0), k = i * J + j.
            ////  The array is held in the engine's own 2-d form (hold_column_array_fast, by
            ////  rebind_2d_column_array_storage): J column ops, column j = F at row j with stride J, n rows, and one
            ////  handle word in each x[i]'s own storage; nothing along n. The probe is keyed by &x alone (vec_data
            ////  nullptr: x[0] holds only J elements, so piece_07 :4306 never reads past them). A write out of that
            ////  order ends the fill by name, as TP1c's and the vector's do)
            if (::nico::made_once_per_chain::this_thread_has_a_chain()) {
                  collapsed_vec_store& cst = collapsed_vec_store_of_this_chain();
                  const long n = static_cast<long>(x.size());
                  if (cst.active && cst.matrix_of_the_fill == static_cast<const void*>(&x)
                      && cst.target_vec == static_cast<const void*>(&x)) {
                        const long J = cst.columns_of_the_fill;
                        if (cst.order_of_the_fill == 0 && cst.last_row == 0) {
                              if (row_zero_based == 0 && col_zero_based == 1) {
                                    cst.order_of_the_fill = 2;
                              } else if (row_zero_based == 1 && col_zero_based == 0) {
                                    cst.order_of_the_fill = 1;
                                    cst.engine_holds_its_target = true;
                                    operand whole;
                                    whole.kind = held_operation;
                                    whole.operation = cst.target_op;
                                    whole.rows = n * J;
                                    if (J <= n) {
                                          std::uintptr_t* const col_ops = reinterpret_cast<std::uintptr_t*>(::nico::made_once_per_chain::vector_of_the_chain<
                                                  double, std::integral_constant<long, 2611240007L>>(J).data());
                                          for (long j = 0; j < J; j++) {
                                                col_ops[j] = static_cast<std::uintptr_t>(range_of_an_operand(whole, j * n, n, 1).operation + 1);
                                          }
                                          rebind_2d_column_array_storage(x, static_cast<Eigen::Index>(n),
                                                                         static_cast<Eigen::Index>(J), col_ops);
                                    } else {
                                          for (long i = 0; i < n; i++) {
                                                const std::uintptr_t view = static_cast<std::uintptr_t>(range_of_an_operand(whole, i, J, n).operation + 1);
                                                typename std::decay_t<A>::value_type& xi = x[static_cast<std::size_t>(i)];
                                                if constexpr (std::is_same<typename std::decay_t<A>::value_type, std::vector<stan::math::var_value<double>>>::value) {
                                                      const std::uint8_t saved_active = c09_chunk_active_of_this_chain();
                                                      c09_chunk_active_of_this_chain() = 0;
                                                      xi = held_array(view, J);
                                                      c09_chunk_active_of_this_chain() = saved_active;
                                                } else if constexpr (std::is_same<typename std::decay_t<A>::value_type, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
                                                      storage_of(xi).nico_hold(view, J);
                                                } else {
                                                      reinterpret_cast<Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>&>(xi).nico_hold(view, J);
                                                }
                                          }
                                    }
                                    cst.chunk_pool_mark = state_of_this_thread().taken;
                                    cst.engine_holds_its_target = false;
                              }
                        }
                        if (cst.order_of_the_fill != 0 && row_zero_based >= 0 && row_zero_based < n
                            && col_zero_based >= 0 && col_zero_based < J) {
                              const long k = cst.order_of_the_fill == 1
                                  ? static_cast<long>(row_zero_based) + static_cast<long>(col_zero_based) * n
                                  : static_cast<long>(row_zero_based) * J + static_cast<long>(col_zero_based);
                              if constexpr (std::is_same<std::decay_t<Y>, stan::math::var_value<double>>::value) {
                                    if (vec_collapse_write_row(x, y, k)) return true;
                              } else if constexpr (std::is_arithmetic<std::decay_t<Y>>::value) {
                                    const stan::math::var_value<double> y_const(static_cast<double>(y));
                                    if (vec_collapse_write_row(x, y_const, k)) return true;
                              }
                        }
                        cst.matrix_of_the_fill = nullptr;
                        if (::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
                              vec_collapse_throw_if_recurrence_owner_failed(static_cast<const void*>(&x), n * J);
                        } else {
                              vec_collapse_note_recurrence_failed(static_cast<const void*>(&x), n * J,
                                                                  cst.target_op);
                        }
                        vec_collapse_disarm_clean();
                        throw std::runtime_error("auto-chunking: fused vector-fill loop was interrupted before filling all rows"
                            " (an array fill left its one order at element ("
                            + std::to_string(static_cast<long>(row_zero_based) + 1) + ", "
                            + std::to_string(static_cast<long>(col_zero_based) + 1) + "))");
                  }
            }
            if constexpr (std::is_same<std::decay_t<Y>, stan::math::var_value<double>>::value) {
                  if (::nico::made_once_per_chain::this_thread_has_a_chain()) {
                        collapsed_vec_store& cst = collapsed_vec_store_of_this_chain();
                        const long n = static_cast<long>(x.size());
                        if (row_zero_based == 0 && col_zero_based == 0 && !cst.active && n > 0) {
                              const long J = static_cast<long>(x[0].size());
                              //// (SG1 (i): any J; with J cut the arm yields when it has no plan, below)
                              bool a_plain_fill = J > 0 && rows_are_cut(n * J)
                                  && find_column_array_hint(x) == nullptr;
                              for (long i = 1; a_plain_fill && i < n; i++) {
                                    if (static_cast<long>(x[i].size()) != J) a_plain_fill = false;
                              }
                              if (a_plain_fill) {
                                    const int anchor_probe = 0;
                                    vec_collapse_set_caller_anchor(reinterpret_cast<std::uintptr_t>(&anchor_probe));
                                    long F = -1;
                                    //// (SG1 (i): with J cut, no plan of its own after the seal hands off to the
                                    ////  per-vector arm of each x[i]; with J not cut, the no-plan stop stands)
                                    if (vec_collapse_arm_common(static_cast<const void*>(&x), nullptr, n * J, y, 0, F,
                                                                rows_are_cut(J), 0)) {
                                          operand whole;
                                          whole.kind = held_operation;
                                          whole.operation = F;
                                          whole.rows = n * J;
                                          //// (cut SG1 c: held along the SHORT side, as TP1c f
                                          ////  is, so no view is made along the side that grows: J <= n, the J column
                                          ////  views of the 2-d form; n < J, each x[i] its own view of rows i J ..)
                                          if (J <= n) {
                                                std::uintptr_t* const col_ops = reinterpret_cast<std::uintptr_t*>(::nico::made_once_per_chain::vector_of_the_chain<
                                                        double, std::integral_constant<long, 2611240007L>>(J).data());
                                                for (long j = 0; j < J; j++) {
                                                      col_ops[j] = static_cast<std::uintptr_t>(range_of_an_operand(whole, j, n, J).operation + 1);
                                                }
                                                rebind_2d_column_array_storage(x, static_cast<Eigen::Index>(n),
                                                                               static_cast<Eigen::Index>(J), col_ops);
                                          } else {
                                                for (long i = 0; i < n; i++) {
                                                      const std::uintptr_t view = static_cast<std::uintptr_t>(range_of_an_operand(whole, i * J, J, 1).operation + 1);
                                                      typename std::decay_t<A>::value_type& xi = x[static_cast<std::size_t>(i)];
                                                      if constexpr (std::is_same<typename std::decay_t<A>::value_type, std::vector<stan::math::var_value<double>>>::value) {
                                                            //// (as the array's arm does, piece_07 :5573-5576)
                                                            const std::uint8_t saved_active = c09_chunk_active_of_this_chain();
                                                            c09_chunk_active_of_this_chain() = 0;
                                                            xi = held_array(view, J);
                                                            c09_chunk_active_of_this_chain() = saved_active;
                                                      } else if constexpr (std::is_same<typename std::decay_t<A>::value_type, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
                                                            storage_of(xi).nico_hold(view, J);
                                                      } else {
                                                            reinterpret_cast<Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>&>(xi).nico_hold(view, J);
                                                      }
                                                }
                                          }
                                          //// (TP1c b: the views are the fill's, not the chunk's)
                                          cst.chunk_pool_mark = state_of_this_thread().taken;
                                          cst.matrix_of_the_fill = static_cast<const void*>(&x);
                                          cst.rows_of_the_fill = n;
                                          cst.columns_of_the_fill = J;
                                          cst.order_of_the_fill = 0;
                                          return true;
                                    }
                                    //// (cut IF1 d: in sizing the arm only probes, keyed by &x
                                    ////  with no vec_data; the probe is told where the fill's last row lives, so the add's
                                    ////  probe check (piece_07, IF1 c) can reject a fill whose loop body adds. Taken only
                                    ////  from a plain x[n - 1], through the const data(), which makes nothing whole)
                                    if (!::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
                                          typename std::decay_t<A>::value_type& tail = x[static_cast<std::size_t>(n - 1)];
                                          const void* last = nullptr;
                                          if constexpr (std::is_same<typename std::decay_t<A>::value_type, std::vector<stan::math::var_value<double>>>::value) {
                                                if (!is_a_nuisance_array(tail) && operation_of_a_held_array(tail) == 0) {
                                                      last = static_cast<const void*>(std::as_const(tail).data() + (J - 1));
                                                }
                                          } else if constexpr (std::is_same<typename std::decay_t<A>::value_type, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
                                                const auto& s = storage_of(tail);
                                                if (!s.nico_holds_an_operation() && !s.nico_waits() && !s.nico_is_a_nuisance()) {
                                                      last = static_cast<const void*>(std::as_const(tail).data() + (J - 1));
                                                }
                                          } else {
                                                const auto& s = reinterpret_cast<const Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>&>(tail);
                                                if (!s.nico_holds_an_operation() && !s.nico_waits() && !s.nico_is_a_nuisance_row()) {
                                                      last = static_cast<const void*>(std::as_const(tail).data() + (J - 1));
                                                }
                                          }
                                          if (last != nullptr) {
                                                for (std::size_t pi = cst.probes.size; pi-- > 0;) {
                                                      if (!cst.probes.data[pi].closed_by_rewrite
                                                          && cst.probes.data[pi].vec_obj == static_cast<const void*>(&x)) {
                                                            cst.probes.data[pi].last_element = last;
                                                            //// (NF1: its raw word now, by vi_.raw() only)
                                                            cst.probes.data[pi].raw_of_the_last_at_its_start
                                                                = static_cast<const stan::math::var_value<double>*>(last)->vi_.raw();
                                                            cst.probes.data[pi].knows_the_last_at_its_start = true;
                                                            break;
                                                      }
                                                }
                                          }
                                    }
                              }
                        }
                  }
            }
            const Eigen::Index n_rows = static_cast<Eigen::Index>(x.size());
            if (n_rows <= 0
                || !rows_are_cut(static_cast<long>(n_rows))
                || row_zero_based < 0
                || row_zero_based >= n_rows) {
                  return false;
            }
            const tail_row_fold_state::column_array_hint* const hint = find_column_array_hint(x);
            Eigen::Index cols = 0;
            std::size_t base_pos = 0;
            std::size_t stride = 0;
            bool from_nuisance = false;
            if (hint != nullptr) {
                  cols = hint->cols;
            } else if (match_nuisance_array_layout(
                           x,
                           base_pos,
                           cols,
                           stride)) {
                  from_nuisance = true;
            } else {
                  return false;
            }
            if (cols <= 0) {
                  return false;
            }
            stan::math::check_range(
                "array[uni, uni] assign",
                name,
                cols,
                col_zero_based + 1);
            //// (the column operations: the chain's vector of this place, one for every writer of a 2-d array (each
            ////  fills it and hands it on before it returns), made once and the same at every call; it grows only
            ////  before the seal, a larger size after it is an error naming it; no array on the stack)
            std::uintptr_t* const new_col_ops = reinterpret_cast<std::uintptr_t*>(
                ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2611240007L>>(
                    std::max(1L, static_cast<long>(cols))).data());
            if (from_nuisance) {
                  for (Eigen::Index c = 0; c < cols; c++) {
                        new_col_ops[c] = hold_a_strided_nuisance_column(
                            base_pos + static_cast<std::size_t>(c),
                            n_rows,
                            static_cast<Eigen::Index>(stride));
                  }
            } else {
                  for (Eigen::Index c = 0; c < cols; c++) {
                        new_col_ops[c] = hint->col_ops[c];
                  }
            }
            //// (the column's handle: the chain's object made once, holding only an operation number, no element;
            ////  let go by nico_wait(0) on every exit, as its destructor did)
            // Eigen::Matrix<stan::math::var_value<double>, -1, 1> col_vector;
            Eigen::Matrix<stan::math::var_value<double>, -1, 1>& col_vector
                = ::nico::made_once_per_chain::object_made_once<
                    Eigen::Matrix<stan::math::var_value<double>, -1, 1>, std::integral_constant<long, 2611240106L>>();
            operation_is_shared(new_col_ops[col_zero_based]);
            storage_of(col_vector).nico_hold(
                new_col_ops[col_zero_based],
                static_cast<long>(n_rows));
            if constexpr (std::is_same<std::decay_t<Y>, stan::math::var_value<double>>::value) {
                  write_an_element(
                      col_vector,
                      y,
                      static_cast<long>(row_zero_based));
            } else {
                  write_an_element(
                      col_vector,
                      static_cast<double>(y),
                      static_cast<long>(row_zero_based));
            }
            if (!storage_of(col_vector).nico_holds_an_operation()) {
                  storage_of(col_vector).nico_wait(0);
                  return false;
            }
            new_col_ops[col_zero_based] = storage_of(col_vector).nico_operation();
            rebind_2d_column_array_storage(
                x,
                n_rows,
                cols,
                new_col_ops);
            storage_of(col_vector).nico_wait(0);
            return true;
      }

}

//// -------------------------------------------------------------------------------------
//// Deferred 2D array slice assignment x[first..first+count-1] = y
template <typename A, typename Y>
inline bool array_2d_subarray_range_is_written(
    A& x,
    const Y& y,
    const Eigen::Index first_zero_based,
    const Eigen::Index count,
    const char* name) {

      constexpr bool valid_x
          = std::is_same<std::decay_t<A>, std::vector<std::vector<stan::math::var_value<double>>>>::value
            || std::is_same<std::decay_t<A>, std::vector<Eigen::Matrix<stan::math::var_value<double>, -1, 1>>>::value
            || std::is_same<std::decay_t<A>, std::vector<Eigen::Matrix<stan::math::var_value<double>, 1, -1>>>::value;
      constexpr bool y_is_var_2d
          = std::is_same<std::decay_t<Y>, std::vector<std::vector<stan::math::var_value<double>>>>::value
            || std::is_same<std::decay_t<Y>, std::vector<Eigen::Matrix<stan::math::var_value<double>, -1, 1>>>::value
            || std::is_same<std::decay_t<Y>, std::vector<Eigen::Matrix<stan::math::var_value<double>, 1, -1>>>::value;
      constexpr bool y_is_dbl_2d
          = std::is_same<std::decay_t<Y>, std::vector<std::vector<double>>>::value
            || std::is_same<std::decay_t<Y>, std::vector<Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<Y>, std::vector<Eigen::Matrix<double, 1, -1>>>::value;
      if constexpr (!valid_x || (!y_is_var_2d && !y_is_dbl_2d)) {
            return false;
      } else {
            if (state_of_this_thread().inside != 0
                || !evaluation_runs()
                || !more_than_one_chunk()) {
                  return false;
            }
            const Eigen::Index n_rows = static_cast<Eigen::Index>(x.size());
            if (n_rows <= 0 || !rows_are_cut(static_cast<long>(n_rows))) {
                  return false;
            }
            if (count == 0) {
                  return true;
            }
            if (count != static_cast<Eigen::Index>(y.size())
                || first_zero_based < 0
                || first_zero_based + count > n_rows) {
                  return false;
            }
            const bool full_replace = (first_zero_based == 0 && count == n_rows);
            Eigen::Index y_cols = 0;
            const tail_row_fold_state::column_array_hint* y_hint = nullptr;
            std::size_t y_base_pos = 0;
            std::size_t y_stride = 0;
            bool y_from_nuisance = false;
            if constexpr (y_is_var_2d) {
                  y_hint = find_column_array_hint(y);
                  if (y_hint != nullptr) {
                        y_cols = y_hint->cols;
                  } else if (match_nuisance_array_layout(
                                 y,
                                 y_base_pos,
                                 y_cols,
                                 y_stride)) {
                        y_from_nuisance = true;
                  } else {
                        return false;
                  }
            } else {
                  y_cols = static_cast<Eigen::Index>(y[0].size());
                  if (y_cols <= 0) {
                        return false;
                  }
                  for (Eigen::Index r = 1; r < count; r++) {
                        if (static_cast<Eigen::Index>(y[static_cast<std::size_t>(r)].size()) != y_cols) {
                              return false;
                        }
                  }
            }
            if (y_cols <= 0) {
                  return false;
            }
            const tail_row_fold_state::column_array_hint* const x_hint = find_column_array_hint(x);
            Eigen::Index x_cols = 0;
            std::size_t x_base_pos = 0;
            std::size_t x_stride = 0;
            bool x_from_nuisance = false;
            bool x_is_fresh_full = false;
            if (x_hint != nullptr) {
                  x_cols = x_hint->cols;
            } else if (match_nuisance_array_layout(
                           x,
                           x_base_pos,
                           x_cols,
                           x_stride)) {
                  x_from_nuisance = true;
            } else if (full_replace && buffer_can_wait(n_rows)) {
                  x_cols = y_cols;
                  x_is_fresh_full = true;
            } else {
                  return false;
            }
            if (x_cols != y_cols) {
                  stan::math::check_size_match(
                      "array[range] assign",
                      name,
                      x_cols,
                      "right hand side",
                      y_cols);
                  return false;
            }
            //// (the column operations: the chain's vector of this place, one for every writer of a 2-d array (each
            ////  fills it and hands it on before it returns), made once and the same at every call; it grows only
            ////  before the seal, a larger size after it is an error naming it; no array on the stack)
            std::uintptr_t* const new_col_ops = reinterpret_cast<std::uintptr_t*>(
                ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2611240007L>>(
                    std::max(1L, static_cast<long>(x_cols))).data());
            if (!full_replace) {
                  if (x_from_nuisance) {
                        for (Eigen::Index c = 0; c < x_cols; c++) {
                              new_col_ops[c] = hold_a_strided_nuisance_column(
                                  x_base_pos + static_cast<std::size_t>(c),
                                  n_rows,
                                  static_cast<Eigen::Index>(x_stride));
                        }
                  } else {
                        for (Eigen::Index c = 0; c < x_cols; c++) {
                              new_col_ops[c] = x_hint->col_ops[c];
                        }
                  }
            }
            for (Eigen::Index c = 0; c < x_cols; c++) {
                  if constexpr (y_is_var_2d) {
                        const std::uintptr_t y_col_op = y_from_nuisance
                            ? hold_a_strided_nuisance_column(
                                  y_base_pos + static_cast<std::size_t>(c),
                                  count,
                                  static_cast<Eigen::Index>(y_stride))
                            : y_hint->col_ops[c];
                        operation_is_shared(y_col_op);
                        if (full_replace) {
                              new_col_ops[c] = y_col_op;
                        } else {
                              //// (the two column handles: the chain's objects made once, holding only an operation
                              ////  number, no element; let go by nico_wait(0) at the end of the column and on every
                              ////  exit, as their destructors did)
                              // Eigen::Matrix<stan::math::var_value<double>, -1, 1> x_col_vec;
                              Eigen::Matrix<stan::math::var_value<double>, -1, 1>& x_col_vec
                                  = ::nico::made_once_per_chain::object_made_once<
                                      Eigen::Matrix<stan::math::var_value<double>, -1, 1>, std::integral_constant<long, 2611240107L>>();
                              operation_is_shared(new_col_ops[c]);
                              storage_of(x_col_vec).nico_hold(
                                  new_col_ops[c],
                                  static_cast<long>(n_rows));
                              // Eigen::Matrix<stan::math::var_value<double>, -1, 1> y_col_vec;
                              Eigen::Matrix<stan::math::var_value<double>, -1, 1>& y_col_vec
                                  = ::nico::made_once_per_chain::object_made_once<
                                      Eigen::Matrix<stan::math::var_value<double>, -1, 1>, std::integral_constant<long, 2611240108L>>();
                              storage_of(y_col_vec).nico_hold(
                                  y_col_op,
                                  static_cast<long>(count));
                              if (!write_a_vector_range(
                                      x_col_vec,
                                      y_col_vec,
                                      first_zero_based,
                                      count)
                                  || !storage_of(x_col_vec).nico_holds_an_operation()) {
                                    storage_of(y_col_vec).nico_wait(0);
                                    storage_of(x_col_vec).nico_wait(0);
                                    return false;
                              }
                              new_col_ops[c] = storage_of(x_col_vec).nico_operation();
                              storage_of(y_col_vec).nico_wait(0);
                              storage_of(x_col_vec).nico_wait(0);
                        }
                  } else {
                        double* const col_buf = numbers_kept_for_a_read(static_cast<long>(count));
                        for (Eigen::Index r = 0; r < count; r++) {
                              col_buf[r] = y[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)];
                        }
                        if (full_replace) {
                              operand num_op;
                              num_op.kind = rows_are_cut(static_cast<long>(n_rows)) ? cut_numbers : small_numbers;
                              num_op.numbers = col_buf;
                              num_op.rows = static_cast<long>(n_rows);
                              num_op.cols = 1;
                              num_op.leading = static_cast<long>(n_rows);
                              num_op.stride = 1;
                              operand one_op;
                              one_op.number = 1.0;
                              const long k_op = connect_two_operands(
                                  num_op,
                                  one_op,
                                  static_cast<long>(n_rows),
                                  true,
                                  ::nico::chunked_var::call::of_multiply);
                              new_col_ops[c] = static_cast<std::uintptr_t>(k_op + 1);
                        } else {
                              const Eigen::Map<const Eigen::Matrix<double, -1, 1>> rhs_map(
                                  col_buf,
                                  count);
                              // Eigen::Matrix<stan::math::var_value<double>, -1, 1> x_col_vec;
                              Eigen::Matrix<stan::math::var_value<double>, -1, 1>& x_col_vec
                                  = ::nico::made_once_per_chain::object_made_once<
                                      Eigen::Matrix<stan::math::var_value<double>, -1, 1>, std::integral_constant<long, 2611240107L>>();
                              operation_is_shared(new_col_ops[c]);
                              storage_of(x_col_vec).nico_hold(
                                  new_col_ops[c],
                                  static_cast<long>(n_rows));
                              if (!write_a_vector_range(
                                      x_col_vec,
                                      rhs_map,
                                      first_zero_based,
                                      count)
                                  || !storage_of(x_col_vec).nico_holds_an_operation()) {
                                    storage_of(x_col_vec).nico_wait(0);
                                    return false;
                              }
                              new_col_ops[c] = storage_of(x_col_vec).nico_operation();
                              storage_of(x_col_vec).nico_wait(0);
                        }
                  }
            }
            rebind_2d_column_array_storage(
                x,
                n_rows,
                x_cols,
                new_col_ops);
            return true;
      }

}

//// -------------------------------------------------------------------------------------
//// Deferred 2D array index_multi assignment x[idx] = y
template <typename A, typename Y, typename I>
inline bool array_2d_subarray_index_is_written(
    A& x,
    const Y& y,
    const I& idx_one_based,
    const char* name) {

      constexpr bool valid_x
          = std::is_same<std::decay_t<A>, std::vector<std::vector<stan::math::var_value<double>>>>::value
            || std::is_same<std::decay_t<A>, std::vector<Eigen::Matrix<stan::math::var_value<double>, -1, 1>>>::value
            || std::is_same<std::decay_t<A>, std::vector<Eigen::Matrix<stan::math::var_value<double>, 1, -1>>>::value;
      constexpr bool y_is_var_2d
          = std::is_same<std::decay_t<Y>, std::vector<std::vector<stan::math::var_value<double>>>>::value
            || std::is_same<std::decay_t<Y>, std::vector<Eigen::Matrix<stan::math::var_value<double>, -1, 1>>>::value
            || std::is_same<std::decay_t<Y>, std::vector<Eigen::Matrix<stan::math::var_value<double>, 1, -1>>>::value;
      constexpr bool y_is_dbl_2d
          = std::is_same<std::decay_t<Y>, std::vector<std::vector<double>>>::value
            || std::is_same<std::decay_t<Y>, std::vector<Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<Y>, std::vector<Eigen::Matrix<double, 1, -1>>>::value;
      if constexpr (!valid_x || (!y_is_var_2d && !y_is_dbl_2d)) {
            return false;
      } else {
            if (state_of_this_thread().inside != 0
                || !evaluation_runs()
                || !more_than_one_chunk()) {
                  return false;
            }
            const Eigen::Index n_rows = static_cast<Eigen::Index>(x.size());
            if (n_rows <= 0 || !rows_are_cut(static_cast<long>(n_rows))) {
                  return false;
            }
            const Eigen::Index count = static_cast<Eigen::Index>(idx_one_based.size());
            if (count == 0) {
                  return true;
            }
            if (count != static_cast<Eigen::Index>(y.size())) {
                  return false;
            }
            const tail_row_fold_state::column_array_hint* const x_hint = find_column_array_hint(x);
            Eigen::Index x_cols = 0;
            std::size_t x_base_pos = 0;
            std::size_t x_stride = 0;
            bool x_from_nuisance = false;
            if (x_hint != nullptr) {
                  x_cols = x_hint->cols;
            } else if (match_nuisance_array_layout(
                           x,
                           x_base_pos,
                           x_cols,
                           x_stride)) {
                  x_from_nuisance = true;
            } else {
                  return false;
            }
            Eigen::Index y_cols = 0;
            const tail_row_fold_state::column_array_hint* y_hint = nullptr;
            std::size_t y_base_pos = 0;
            std::size_t y_stride = 0;
            bool y_from_nuisance = false;
            if constexpr (y_is_var_2d) {
                  y_hint = find_column_array_hint(y);
                  if (y_hint != nullptr) {
                        y_cols = y_hint->cols;
                  } else if (match_nuisance_array_layout(
                                 y,
                                 y_base_pos,
                                 y_cols,
                                 y_stride)) {
                        y_from_nuisance = true;
                  } else {
                        return false;
                  }
            } else {
                  y_cols = static_cast<Eigen::Index>(y[0].size());
                  if (y_cols <= 0) {
                        return false;
                  }
                  for (Eigen::Index r = 1; r < count; r++) {
                        if (static_cast<Eigen::Index>(y[static_cast<std::size_t>(r)].size()) != y_cols) {
                              return false;
                        }
                  }
            }
            if (x_cols <= 0 || x_cols != y_cols) {
                  return false;
            }
            //// (the column operations: the chain's vector of this place, one for every writer of a 2-d array (each
            ////  fills it and hands it on before it returns), made once and the same at every call; it grows only
            ////  before the seal, a larger size after it is an error naming it; no array on the stack)
            std::uintptr_t* const new_col_ops = reinterpret_cast<std::uintptr_t*>(
                ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2611240007L>>(
                    std::max(1L, static_cast<long>(x_cols))).data());
            if (x_from_nuisance) {
                  for (Eigen::Index c = 0; c < x_cols; c++) {
                        new_col_ops[c] = hold_a_strided_nuisance_column(
                            x_base_pos + static_cast<std::size_t>(c),
                            n_rows,
                            static_cast<Eigen::Index>(x_stride));
                  }
            } else {
                  for (Eigen::Index c = 0; c < x_cols; c++) {
                        new_col_ops[c] = x_hint->col_ops[c];
                  }
            }
            //// (the two column handles: the chain's objects made once, holding only an operation number, no element;
            ////  let go by nico_wait(0) at the end of each column and on every exit, as their destructors did)
            Eigen::Matrix<stan::math::var_value<double>, -1, 1>& x_col_vec
                = ::nico::made_once_per_chain::object_made_once<
                    Eigen::Matrix<stan::math::var_value<double>, -1, 1>, std::integral_constant<long, 2611240109L>>();
            for (Eigen::Index c = 0; c < x_cols; c++) {
                  // Eigen::Matrix<stan::math::var_value<double>, -1, 1> x_col_vec;
                  operation_is_shared(new_col_ops[c]);
                  storage_of(x_col_vec).nico_hold(
                      new_col_ops[c],
                      static_cast<long>(n_rows));
                  if constexpr (y_is_var_2d) {
                        const std::uintptr_t y_col_op = y_from_nuisance
                            ? hold_a_strided_nuisance_column(
                                  y_base_pos + static_cast<std::size_t>(c),
                                  count,
                                  static_cast<Eigen::Index>(y_stride))
                            : y_hint->col_ops[c];
                        operation_is_shared(y_col_op);
                        // Eigen::Matrix<stan::math::var_value<double>, -1, 1> y_col_vec;
                        Eigen::Matrix<stan::math::var_value<double>, -1, 1>& y_col_vec
                            = ::nico::made_once_per_chain::object_made_once<
                                Eigen::Matrix<stan::math::var_value<double>, -1, 1>, std::integral_constant<long, 2611240110L>>();
                        storage_of(y_col_vec).nico_hold(
                            y_col_op,
                            static_cast<long>(count));
                        if (!write_a_vector_index(
                                x_col_vec,
                                y_col_vec,
                                idx_one_based,
                                name)
                            || !storage_of(x_col_vec).nico_holds_an_operation()) {
                              storage_of(y_col_vec).nico_wait(0);
                              storage_of(x_col_vec).nico_wait(0);
                              return false;
                        }
                        storage_of(y_col_vec).nico_wait(0);
                  } else {
                        double* const col_buf = numbers_kept_for_a_read(static_cast<long>(count));
                        for (Eigen::Index r = 0; r < count; r++) {
                              col_buf[r] = y[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)];
                        }
                        const Eigen::Map<const Eigen::Matrix<double, -1, 1>> rhs_map(
                            col_buf,
                            count);
                        if (!write_a_vector_index(
                                x_col_vec,
                                rhs_map,
                                idx_one_based,
                                name)
                            || !storage_of(x_col_vec).nico_holds_an_operation()) {
                              storage_of(x_col_vec).nico_wait(0);
                              return false;
                        }
                  }
                  new_col_ops[c] = storage_of(x_col_vec).nico_operation();
                  storage_of(x_col_vec).nico_wait(0);
            }
            rebind_2d_column_array_storage(
                x,
                n_rows,
                x_cols,
                new_col_ops);
            return true;
      }

}

inline operand affine_matrix_view(const var_matrix& x,
                                   const long first,
                                   const long count,
                                   const long stride) {

      const var_matrix_storage& storage = reinterpret_cast<const var_matrix_storage&>(x);
      if (storage.nico_holds_the_whole()) {
            const std::uintptr_t number = storage.nico_operation_of_the_whole();
            operation_is_shared(number);
            operand whole;
            whole.kind = held_operation;
            whole.operation = static_cast<long>(number) - 1;
            whole.rows = static_cast<long>(x.rows()) * static_cast<long>(x.cols());
            return range_of_an_operand(whole, first, count, stride);
      }
      const operand source = storage.nico_in_rows()
          ? connect_rows_of_a_vector(storage, x.cols(), 0, x.rows())
          : connect_columns_of_a_vector(storage, x.rows(), 0, x.cols());
      operand index;
      index.rows = count;
      index.number = static_cast<double>(first);
      index.stride = stride;
      const long k = next_operation();
      (void)gathered_column(source, index, k);
      state_of_this_thread().pool[k].source_rows_of = &rows_of_an_affine_view;
      state_of_this_thread().pool[k].replay = &replay_of_an_affine_view;
      operand out;
      out.kind = held_operation;
      out.operation = k;
      out.rows = count;
      return out;

}
inline long gp_cov_slice_op_from_storage(
    const var_matrix_storage& s,
    const Eigen::Index rows,
    const Eigen::Index cols,
    const Eigen::Index fixed_idx,
    const bool is_column);
//// A row or column becomes an existing vector operand; no element buffer is requested from held storage.
inline operand matrix_slice(const var_matrix& x,
                             const long index,
                             const bool across_columns) {

      const auto& storage = reinterpret_cast<const var_matrix_storage&>(x);
      operand out;
      out.rows = across_columns ? x.cols() : x.rows();
      if (is_gp_tagged_storage(storage)) {
            const long gp_op_k = gp_cov_slice_op_from_storage(
                storage,
                x.rows(),
                x.cols(),
                static_cast<Eigen::Index>(index),
                !across_columns);
            if (gp_op_k >= 0) {
                  out.kind = held_operation;
                  out.operation = gp_op_k;
                  return out;
            }
            (void)x.data();
      }
      if (storage.nico_holds_the_whole()) {
            const std::uintptr_t number = storage.nico_operation_of_the_whole();
            operation_is_shared(number);
            operand whole;
            whole.kind = held_operation;
            whole.operation = static_cast<long>(number) - 1;
            whole.rows = static_cast<long>(x.rows()) * static_cast<long>(x.cols());
            return range_of_an_operand(whole,
                                       across_columns ? index : index * static_cast<long>(x.rows()),
                                       out.rows,
                                       across_columns ? static_cast<long>(x.rows()) : 1L);
      }
      if ((across_columns && storage.nico_in_rows()) || (!across_columns && storage.nico_in_columns())) {
            const auto number = across_columns ? storage.nico_operation_of_the_row(index)
                                                : storage.nico_operation_of_the_column(index);
            if (number == 0) return unwritten_values(out.rows);
            out.kind = held_operation;
            out.operation = static_cast<long>(number) - 1;
      } else if (storage.nico_in_rows() || storage.nico_in_columns()) {
            return affine_matrix_view(x, across_columns ? index : index * x.rows(), out.rows,
                                       across_columns ? x.rows() : 1);
      } else {
            out.kind = rows_are_cut(out.rows) ? cut_vars : small_vars;
            out.vars = x.data() + (across_columns ? index : index * x.rows());
            ::nico::auto_chunking::a_pointer_is_bound(out.vars);
            out.stride = across_columns ? x.rows() : 1;
            keep_slice_vars_on_arena_if_local(out);
      }
      return out;

}
//// (the rows read last of matrices of the model in this evaluation, four matrices at a time: is row i the row
////  after the one read last of this matrix)
inline bool this_row_follows_the_row_read_before(const void* const matrix,
                                                 const long i) {

      auto& aux = off_tls_aux();
      const long evaluation = state_of_this_thread().evaluations;
      for (auto& r : aux.read_rows) {
            if (r.matrix == matrix && r.evaluation == evaluation) {
                  const bool follows = i == r.row + 1;
                  r.row = i;
                  return follows;
            }
      }
      auto& r = aux.read_rows[aux.next_read_row];
      aux.next_read_row = (aux.next_read_row + 1) % 32;
      r.matrix = matrix;
      r.evaluation = evaluation;
      r.row = i;
      return false;

}
template <typename M>
inline Eigen::Matrix<stan::math::var, 1, -1> row_of_a_matrix_slice(const M& x,
                                                      const Eigen::Index i,
                                                      const Eigen::Index col_start,
                                                      const Eigen::Index col_count) {

      using row_type = Eigen::Matrix<stan::math::var, 1, -1>;
      using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
      //// (an empty slice: an empty row, no element and no buffer)
      // if (col_count <= 0) return row_type(0);
      if (col_count <= 0) return {};
      const long R = static_cast<long>(x.rows());
      const long cs = static_cast<long>(col_start);
      const long cc = static_cast<long>(col_count);
      const bool full_row = cs == 0 && cc == static_cast<long>(x.cols());
      if constexpr (std::is_same<std::decay_t<M>, var_matrix>::value) {
            const var_matrix_storage& gp_s = reinterpret_cast<const var_matrix_storage&>(x);
            if (is_gp_tagged_storage(gp_s)) {
                  const long gp_op_k = gp_cov_slice_op_from_storage(
                      gp_s,
                      x.rows(),
                      x.cols(),
                      i,
                      false);
                  if (gp_op_k >= 0) {
                        if (full_row) {
                              Eigen::Matrix<stan::math::var_value<double>, 1, -1> gp_out;
                              reinterpret_cast<
                                  Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>&>(
                                  gp_out)
                                  .nico_hold(
                                      static_cast<std::uintptr_t>(gp_op_k + 1),
                                      cc);
                              return gp_out;
                        }
                        //// (a part of a GP covariance row: the slice taken by range_of_a_vector is itself a vector made
                        ////  during sampling, and the row of col_count vars made whole after it is a container, whatever
                        ////  its size: stopped by name, in front of the slice, whenever this route runs)
                        never_run_unchunked("row_of_a_matrix_slice (a slice of a GP covariance row made whole)",
                                            static_cast<long>(col_count));
                        // Eigen::Matrix<stan::math::var_value<double>, -1, 1>& full_vec
                        //     = ::nico::made_once_per_chain::object_made_once<
                        //         Eigen::Matrix<stan::math::var_value<double>, -1, 1>, std::integral_constant<long, 2611240112L>>();
                        // storage_of(full_vec).nico_hold(
                        //     static_cast<std::uintptr_t>(gp_op_k + 1),
                        //     x.cols());
                        // const Eigen::Matrix<stan::math::var_value<double>, -1, 1> sliced = range_of_a_vector(
                        //     full_vec,
                        //     col_start,
                        //     col_count);
                        // storage_of(full_vec).nico_wait(0);
                        // if (storage_of(sliced).nico_holds_an_operation()) {
                        //       const std::uintptr_t slice_handle = storage_of(sliced).nico_operation();
                        //       operation_is_shared(slice_handle);
                        //       Eigen::Matrix<stan::math::var_value<double>, 1, -1> gp_out;
                        //       reinterpret_cast<
                        //           Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>&>(
                        //           gp_out)
                        //           .nico_hold(
                        //               slice_handle,
                        //               cc);
                        //       return gp_out;
                        // }
                        // Eigen::Matrix<stan::math::var_value<double>, 1, -1> gp_out(
                        //     1,
                        //     col_count);
                        // for (Eigen::Index col_j = 0; col_j < col_count; col_j++) {
                        //       gp_out.coeffRef(col_j) = sliced.coeff(col_j);
                        // }
                        // return gp_out;
                        return {};
                  }
                  //// (a copy of the row of a GP covariance with no operation is a container made during sampling,
                  ////  whatever its size: stopped by name whenever this route runs)
                  never_run_unchunked("row_of_a_matrix_slice (a GP covariance row copied whole)",
                                      static_cast<long>(col_count));
                  // (void)x.data();
                  // return Eigen::Matrix<stan::math::var_value<double>, 1, -1>(
                  //     x.block(
                  //         i,
                  //         col_start,
                  //         1,
                  //         col_count));
                  return {};
            }
      }
      bool plain_var_matrix = false;
      if constexpr (std::is_same<std::decay_t<M>, var_matrix>::value) {
            const var_matrix_storage& s_plain = reinterpret_cast<const var_matrix_storage&>(x);
            plain_var_matrix = !s_plain.nico_in_columns() && !s_plain.nico_in_rows() && !s_plain.nico_holds_the_whole();
      }
      if (!element_is_the_engines(x)
          && !(plain_var_matrix && (!evaluation_runs() || state_of_this_thread().inside == 0))) {
            never_run_unchunked("row_of_a_matrix_slice (a row of a matrix the engine does not hold, copied whole)",
                                static_cast<long>(col_count));
            return {};
      }
      if constexpr (std::is_same<std::decay_t<M>, var_matrix>::value) {
            const auto& s = reinterpret_cast<const var_matrix_storage&>(x);
            if (s.nico_in_columns() && R >= 1 && cs >= 0 && cs + cc <= static_cast<long>(x.cols())
                && cc >= 1
                && i >= 0 && i < R) {
                  bool all_cols_held = true;
                  for (long j = 0; j < cc; j++) {
                        if (s.nico_operation_of_the_column(cs + j) == 0) {
                              all_cols_held = false;
                              break;
                        }
                  }
                  if (all_cols_held) {
                        state_of_the_thread& state = state_of_this_thread();
                        tail_row_fold_state& aux = tail_row_fold();
                        int hit = -1;
                        std::size_t victim = 0;
                        for (std::size_t k = 0; k < aux.row_slices.size(); k++) {
                              const auto& rs = aux.row_slices[k];
                              if (rs.evaluation == state.evaluations && rs.rows == R
                                  && rs.col_start == cs && rs.cols == cc && rs.col_ops != nullptr) {
                                    bool same = true;
                                    for (long j = 0; j < cc; j++) {
                                          if (rs.col_ops[j] != s.nico_operation_of_the_column(cs + j)) {
                                                same = false;
                                                break;
                                          }
                                    }
                                    if (same) {
                                          hit = static_cast<int>(k);
                                          break;
                                    }
                              }
                              if (rs.evaluation != state.evaluations || rs.stamp < aux.row_slices[victim].stamp) {
                                    victim = k;
                              }
                        }
                        const auto slice_of = [&](const Eigen::Index row_i) {
                              const operand full = matrix_slice(x, row_i, true);
                              if (full_row) return full;
                              return affine_matrix_view(
                                  x, static_cast<long>(row_i) + cs * R, cc, R);
                        };
                        if (hit < 0) {
                              auto& rs = aux.row_slices[victim];
                              rs = tail_row_fold_state::matrix_row_slice_entry{};
                              rs.evaluation = state.evaluations;
                              rs.rows = R;
                              rs.col_start = cs;
                              rs.cols = cc;
                              rs.col_ops = pointers_kept_for_a_read<std::uintptr_t>(static_cast<long>(cc));
                              for (long j = 0; j < cc; j++) {
                                    rs.col_ops[j] = s.nico_operation_of_the_column(cs + j);
                              }
                              const operand source = slice_of(i);
                              rs.view_op = source.operation;
                              rs.current_row = static_cast<long>(i);
                              rs.view_unshared = true;
                              rs.view_reusable = false;
                              rs.stamp = ++aux.row_slice_clock;
                              aux.active_row_slice_slot = static_cast<int>(victim);
                              row_type out;
                              reinterpret_cast<row_storage&>(out).nico_hold(
                                  static_cast<std::uintptr_t>(rs.view_op + 1), cc);
                              return out;
                        } else {
                              auto& rs = aux.row_slices[static_cast<std::size_t>(hit)];
                              rs.stamp = ++aux.row_slice_clock;
                              if (rs.view_reusable && rs.view_op >= 0 && rs.view_op < state.taken
                                  && state.pool[rs.view_op].whole == nullptr
                                  && state.pool[rs.view_op].part == nullptr) {
                                    state.pool[rs.view_op].operands[1].number
                                        = static_cast<double>(static_cast<long>(i) + cs * R);
                                    rs.current_row = static_cast<long>(i);
                                    rs.view_unshared = true;
                                    rs.view_reusable = false;
                                    aux.active_row_slice_slot = hit;
                                    row_type out;
                                    reinterpret_cast<row_storage&>(out).nico_hold(static_cast<std::uintptr_t>(rs.view_op + 1), cc);
                                    return out;
                              } else {
                                    const operand source = slice_of(i);
                                    rs.view_op = source.operation;
                                    rs.current_row = static_cast<long>(i);
                                    rs.view_unshared = true;
                                    rs.view_reusable = false;
                                    aux.active_row_slice_slot = hit;
                                    row_type out;
                                    reinterpret_cast<row_storage&>(out).nico_hold(
                                        static_cast<std::uintptr_t>(rs.view_op + 1), cc);
                                    return out;
                              }
                        }
                  }
            }
      }
      operand source;
      bool plain_outside_eval = false;
      if constexpr (std::is_same<std::decay_t<M>, var_matrix>::value) {
            if (plain_var_matrix) {
                  if (evaluation_runs()) {
                        source.rows = cc;
                        source.kind = rows_are_cut(cc) ? cut_vars : small_vars;
                        source.vars = x.data() + static_cast<long>(i) + cs * R;
                        ::nico::auto_chunking::a_pointer_is_bound(source.vars);
                        source.stride = R;
                        keep_slice_vars_on_arena_if_local(source);
                  } else {
                        plain_outside_eval = true;
                  }
            }
      }
      if (!plain_var_matrix) {
            source = full_row ? matrix_slice(x, i, true)
                              : affine_matrix_view(x, static_cast<long>(i) + cs * R, cc, R);
      }
      row_type out;
      if constexpr (std::is_same<std::decay_t<M>, var_matrix>::value) {
            if (plain_outside_eval) {
                  out = x.block(i, col_start, 1, col_count);
                  return out;
            }
      }
      hold_a_vector(out, source, cc);
      return out;

}
//// -------------------------------------------------------------------------------------
//// Chunked column and row extraction for GP covariance and Cholesky slots
struct gp_cov_slice_payload {

      int slot_idx;
      int is_column;
      long fixed_idx;

};
inline void gp_cov_slice_forward(
    operation& op,
    const long b,
    const long n) {

      if (n <= 0) {
            return;
      }
      const gp_cov_slice_payload& pl = *reinterpret_cast<const gp_cov_slice_payload*>(op.call_object);
      const gp_chol_thread_state& st = gp_chol_state();
      const gp_matrix_slot& slot = st.slots[static_cast<std::size_t>(pl.slot_idx)];
      const gp_matrix_slot& owner = gp_offdiag_owner(
          st,
          slot);
      const long N = slot.N;
      const long j = pl.fixed_idx;
      double* const out = op.values.data();
      const double sigma_sq = slot.sigma_val * slot.sigma_val;
      const double neg_half_inv_l2
          = slot.ard_length_scale ? 0.0 : (-0.5 / (slot.ls_scalar_val * slot.ls_scalar_val));
      for (long r = 0; r < n; r++) {
            const long row_i = op.rows != nullptr ? op.rows[r] : (b + r);
            if (row_i == j) {
                  out[r] = slot.has_diag_vec ? slot.diag_vec.coeff(j) : slot.diag_val;
                  continue;
            }
            const long lo = std::min(
                row_i,
                j);
            const long hi = std::max(
                row_i,
                j);
            const long pos = lo * N - (lo * (lo + 1L)) / 2L + (hi - lo - 1L);
            if (owner.offdiag_ready && pos < static_cast<long>(owner.offdiag_k.size())) {
                  out[r] = owner.offdiag_k.coeff(pos);
            } else if (!slot.ard_length_scale && owner.cached_dist_sq_low != nullptr) {
                  out[r] = sigma_sq * std::exp(owner.cached_dist_sq_low[pos] * neg_half_inv_l2);
            } else {
                  double sq_scaled = 0.0;
                  for (int d = 0; d < owner.D; d++) {
                        const double diff = owner.coords.coeff(
                                                row_i,
                                                d)
                                            - owner.coords.coeff(
                                                j,
                                                d);
                        const double lv = slot.ls_vec_val.coeff(d);
                        sq_scaled += (diff * diff) / (lv * lv);
                  }
                  out[r] = sigma_sq * std::exp(-0.5 * sq_scaled);
            }
      }

}
inline void gp_cov_slice_reverse(
    operation& op,
    const long b,
    const long n) {

      if (n <= 0) {
            return;
      }
      const gp_cov_slice_payload& pl = *reinterpret_cast<const gp_cov_slice_payload*>(op.call_object);
      const gp_chol_thread_state& st = gp_chol_state();
      const gp_matrix_slot& slot = st.slots[static_cast<std::size_t>(pl.slot_idx)];
      const gp_matrix_slot& owner = gp_offdiag_owner(
          st,
          slot);
      const long N = slot.N;
      const long j = pl.fixed_idx;
      const double* const vals = op.values.data();
      const double* const adj = op.adjoints.data();
      double adjsigma = 0.0;
      double adjl = 0.0;
      for (long r = 0; r < n; r++) {
            const double g = adj[r];
#if 0
            //// (cut ZS1: a row of adjoint 0 is no longer skipped; stock adds 0 times each partial, NaN for an Inf one)
            if (g == 0.0) {
                  continue;
            }
#endif
            const long row_i = op.rows != nullptr ? op.rows[r] : (b + r);
            if (row_i == j) {
                  if (slot.diag_varis != nullptr && slot.diag_varis[j] != nullptr) {
                        if (reinterpret_cast<std::uintptr_t>(slot.diag_varis[j]) > 1U) {
                              slot.diag_varis[j]->adj_ += g;
                        }
                  } else {
                        if (slot.sigma_vari != nullptr) {
                              slot.sigma_vari->adj_ += 2.0 * slot.sigma_val * g;
                        }
                        for (const gp_jitter_node* jn = slot.jitter_head; jn != nullptr; jn = jn->next) {
                              if (jn->mode == 1 && jn->scalar_vari != nullptr) {
                                    jn->scalar_vari->adj_ += g;
                              } else if (jn->mode == 2
                                         && jn->vec_varis != nullptr
                                         && jn->vec_varis[j] != nullptr) {
                                    jn->vec_varis[j]->adj_ += g;
                              }
                        }
                  }
                  continue;
            }
            const double gk = g * vals[r];
            if (slot.sigma_vari != nullptr) {
                  adjsigma += gk;
            }
            if (!slot.ard_length_scale) {
                  if (slot.ls_scalar_vari != nullptr && owner.cached_dist_sq_low != nullptr) {
                        const long lo = std::min(
                            row_i,
                            j);
                        const long hi = std::max(
                            row_i,
                            j);
                        const long pos = lo * N - (lo * (lo + 1L)) / 2L + (hi - lo - 1L);
                        adjl += gk * owner.cached_dist_sq_low[pos];
                  }
            } else if (slot.ls_vec_varis != nullptr) {
                  for (int d = 0; d < owner.D; d++) {
                        if (slot.ls_vec_varis[d] != nullptr) {
                              const double diff = owner.coords.coeff(
                                                      row_i,
                                                      d)
                                                  - owner.coords.coeff(
                                                      j,
                                                      d);
                              const double lv = slot.ls_vec_val.coeff(d);
                              slot.ls_vec_varis[d]->adj_ += gk * (diff * diff) / (lv * lv * lv);
                        }
                  }
            }
      }
      if (slot.sigma_vari != nullptr && adjsigma != 0.0) {
            slot.sigma_vari->adj_ += adjsigma * (2.0 / slot.sigma_val);
      }
      if (!slot.ard_length_scale && slot.ls_scalar_vari != nullptr && adjl != 0.0) {
            const double lv = slot.ls_scalar_val;
            slot.ls_scalar_vari->adj_ += adjl / (lv * lv * lv);
      }

}
inline void gp_chol_slice_forward(
    operation& op,
    const long b,
    const long n) {

      if (n <= 0) {
            return;
      }
      const gp_cov_slice_payload& pl = *reinterpret_cast<const gp_cov_slice_payload*>(op.call_object);
      gp_chol_thread_state& st = gp_chol_state();
      gp_matrix_slot& slot = st.slots[static_cast<std::size_t>(pl.slot_idx)];
      if (slot.lr_rank > 0 && !slot.lr_mat_initialized) {
            ensure_gp_chol_mat(slot);
      }
      double* const out = op.values.data();
      for (long r = 0; r < n; r++) {
            const long var_idx = op.rows != nullptr ? op.rows[r] : (b + r);
            const long row_i = (pl.is_column != 0) ? var_idx : pl.fixed_idx;
            const long col_j = (pl.is_column != 0) ? pl.fixed_idx : var_idx;
            if (row_i >= col_j) {
                  out[r] = slot.mat.coeff(
                      row_i,
                      col_j);
            } else {
                  out[r] = 0.0;
            }
      }

}
inline void gp_chol_slice_reverse(
    operation& op,
    const long b,
    const long n) {

      if (n <= 0) {
            return;
      }
      const gp_cov_slice_payload& pl = *reinterpret_cast<const gp_cov_slice_payload*>(op.call_object);
      gp_chol_thread_state& st = gp_chol_state();
      gp_matrix_slot& slot = st.slots[static_cast<std::size_t>(pl.slot_idx)];
      const long N = slot.N;
      ensure_gp_chol_L_adj(slot);
      if (!slot.L_adj_initialized) {
            for (long c = 0; c < N; c++) {
                  slot.L_adj.col(c).tail(N - c).setZero();
            }
            slot.L_adj_initialized = true;
      }
      const double* const adj = op.adjoints.data();
      for (long r = 0; r < n; r++) {
            const double g = adj[r];
#if 0
            //// (cut ZS1: a row of adjoint 0 is no longer skipped; stock adds 0 times each partial, NaN for an Inf one)
            if (g == 0.0) {
                  continue;
            }
#endif
            const long var_idx = op.rows != nullptr ? op.rows[r] : (b + r);
            const long row_i = (pl.is_column != 0) ? var_idx : pl.fixed_idx;
            const long col_j = (pl.is_column != 0) ? pl.fixed_idx : var_idx;
            if (row_i >= col_j) {
                  slot.L_adj.coeffRef(
                      row_i,
                      col_j) += g;
            }
      }

}
class gp_slot_trace_vari final : public stan::math::vari {

      const long slot_idx_;
      const long evaluation_;

 public:
      gp_slot_trace_vari(
          const long slot_idx,
          const double val)
          : stan::math::vari(val),
            slot_idx_(slot_idx),
            evaluation_(state_of_this_thread().evaluations) {}
      void chain() final {

            if (evaluation_ != state_of_this_thread().evaluations || adj_ == 0.0) {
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
            //// (cut PR1: in a loop chunk's probe pass the GP slot's change is no add, so the undo cannot mirror it)
            if (__builtin_expect(::nico::auto_chunking::off_tls_aux().c09_probe_pass_of_the_evaluation
                                     == ::nico::auto_chunking::state_of_this_thread().evaluations, 0)) {
                  ::nico::auto_chunking::off_tls_aux().c09_probe_reached_an_unmirrored_site = true;
            }
            //// (cut SA1: a loop chunk's seeded pass would change the GP slot, which the pass never sets back)
            if (__builtin_expect(off_tls_aux().c09_seeded_pass_of_the_evaluation == state_of_this_thread().evaluations, 0)) {
                  never_run_unchunked("a loop chunk's seeded pass runs gp_slot_trace_vari (its adds change the GP slot)", 0);
            }
            const long N = slot.N;
            const double g = adj_;
            if (slot.kind == gp_slot_cov) {
                  //// (cut CV1 (b): stock's trace adds g into each diagonal vari of the covariance; here into its slot's
                  ////  L_adj diagonal, onto what a later reader left (a first reader zeroes the lower first, as it writes
                  ////  only the diagonal); the covariance's own node, gp_cov_vari, runs its reverse once on the sum, the
                  ////  jitter, the diagonal varis and sigma included)
                  ensure_gp_chol_L_adj(slot);
                  if (!slot.L_adj_initialized) {
                        for (long c = 0; c < N; c++) slot.L_adj.col(c).tail(N - c).setZero();
                        slot.L_adj_initialized = true;
                  }
                  for (long j = 0; j < N; j++) slot.L_adj.coeffRef(j, j) += g;
            } else if (slot.kind == gp_slot_chol) {
                  ensure_gp_chol_L_adj(slot);
                  if (!slot.L_adj_initialized) {
                        for (long c = 0; c < N; c++) {
                              slot.L_adj.col(c).tail(N - c).setZero();
                        }
                        slot.L_adj_initialized = true;
                  }
                  for (long j = 0; j < N; j++) {
                        slot.L_adj.coeffRef(
                            j,
                            j) += g;
                  }
            }

      }

};
class gp_slice_replay_vari final : public stan::math::vari_base {

      const long slot_idx_;
      const long fixed_idx_;
      const bool is_column_;
      stan::math::vari_value<double>** const vis_;
      const long count_;
      const long evaluation_;

 public:
      gp_slice_replay_vari(
          const long slot_idx,
          const long fixed_idx,
          const bool is_column,
          stan::math::vari_value<double>** const vis,
          const long count)
          : slot_idx_(slot_idx),
            fixed_idx_(fixed_idx),
            is_column_(is_column),
            vis_(vis),
            count_(count),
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
            if (slot.eval != evaluation_) {
                  return;
            }
            //// (cut PR1: in a loop chunk's probe pass the GP slot's change is no add, so the undo cannot mirror it)
            if (__builtin_expect(::nico::auto_chunking::off_tls_aux().c09_probe_pass_of_the_evaluation
                                     == ::nico::auto_chunking::state_of_this_thread().evaluations, 0)) {
                  ::nico::auto_chunking::off_tls_aux().c09_probe_reached_an_unmirrored_site = true;
            }
            //// (cut SA1: a loop chunk's seeded pass would change the GP slot, which the pass never sets back)
            if (__builtin_expect(off_tls_aux().c09_seeded_pass_of_the_evaluation == state_of_this_thread().evaluations, 0)) {
                  never_run_unchunked("a loop chunk's seeded pass runs gp_slice_replay_vari (its adds change the GP slot)", 0);
            }
            const long N = slot.N;
            if (slot.kind == gp_slot_cov) {
                  const gp_matrix_slot& owner = gp_offdiag_owner(
                      st,
                      slot);
                  const long j = fixed_idx_;
                  double adjsigma = 0.0;
                  double adjl = 0.0;
                  for (long row_i = 0; row_i < count_; row_i++) {
                        const double g = vis_[row_i]->adj_;
#if 0
                        //// (cut ZS1: a row of adjoint 0 is no longer skipped, as stock skips none)
                        if (g == 0.0) {
                              continue;
                        }
#endif
                        if (row_i == j) {
                              if (slot.diag_varis != nullptr && slot.diag_varis[j] != nullptr) {
                                    if (reinterpret_cast<std::uintptr_t>(slot.diag_varis[j]) > 1U) {
                                          slot.diag_varis[j]->adj_ += g;
                                    }
                              } else {
                                    if (slot.sigma_vari != nullptr) {
                                          slot.sigma_vari->adj_ += 2.0 * slot.sigma_val * g;
                                    }
                                    for (const gp_jitter_node* jn = slot.jitter_head;
                                         jn != nullptr;
                                         jn = jn->next) {
                                          if (jn->mode == 1 && jn->scalar_vari != nullptr) {
                                                jn->scalar_vari->adj_ += g;
                                          } else if (jn->mode == 2
                                                     && jn->vec_varis != nullptr
                                                     && jn->vec_varis[j] != nullptr) {
                                                jn->vec_varis[j]->adj_ += g;
                                          }
                                    }
                              }
                              continue;
                        }
                        const double gk = g * vis_[row_i]->val_;
                        if (slot.sigma_vari != nullptr) {
                              adjsigma += gk;
                        }
                        if (!slot.ard_length_scale) {
                              if (slot.ls_scalar_vari != nullptr && owner.cached_dist_sq_low != nullptr) {
                                    const long lo = std::min(
                                        row_i,
                                        j);
                                    const long hi = std::max(
                                        row_i,
                                        j);
                                    const long pos = lo * N - (lo * (lo + 1L)) / 2L + (hi - lo - 1L);
                                    adjl += gk * owner.cached_dist_sq_low[pos];
                              }
                        } else if (slot.ls_vec_varis != nullptr) {
                              for (int d = 0; d < owner.D; d++) {
                                    if (slot.ls_vec_varis[d] != nullptr) {
                                          const double diff = owner.coords.coeff(
                                                                  row_i,
                                                                  d)
                                                              - owner.coords.coeff(
                                                                  j,
                                                                  d);
                                          const double lv = slot.ls_vec_val.coeff(d);
                                          slot.ls_vec_varis[d]->adj_ += gk * (diff * diff) / (lv * lv * lv);
                                    }
                              }
                        }
                  }
                  if (slot.sigma_vari != nullptr && adjsigma != 0.0) {
                        slot.sigma_vari->adj_ += adjsigma * (2.0 / slot.sigma_val);
                  }
                  if (!slot.ard_length_scale && slot.ls_scalar_vari != nullptr && adjl != 0.0) {
                        const double lv = slot.ls_scalar_val;
                        slot.ls_scalar_vari->adj_ += adjl / (lv * lv * lv);
                  }
            } else if (slot.kind == gp_slot_chol) {
                  ensure_gp_chol_L_adj(slot);
                  if (!slot.L_adj_initialized) {
                        for (long c = 0; c < N; c++) {
                              slot.L_adj.col(c).tail(N - c).setZero();
                        }
                        slot.L_adj_initialized = true;
                  }
                  for (long var_idx = 0; var_idx < count_; var_idx++) {
                        const double g = vis_[var_idx]->adj_;
#if 0
                        //// (cut ZS1: a row of adjoint 0 is no longer skipped, as stock skips none)
                        if (g == 0.0) {
                              continue;
                        }
#endif
                        const long row_i = is_column_ ? var_idx : fixed_idx_;
                        const long col_j = is_column_ ? fixed_idx_ : var_idx;
                        if (row_i >= col_j) {
                              slot.L_adj.coeffRef(
                                  row_i,
                                  col_j) += g;
                        }
                  }
            }

      }
      void set_zero_adjoint() noexcept final {

            if (evaluation_ != state_of_this_thread().evaluations) {
                  return;
            }
            for (long i = 0; i < count_; i++) {
                  vis_[i]->adj_ = 0.0;
            }

      }

};
inline const stan::math::var_value<double>* gp_slice_replay(operation& op) {

      const gp_cov_slice_payload& pl = *reinterpret_cast<const gp_cov_slice_payload*>(op.call_object);
      gp_chol_thread_state& st = gp_chol_state();
      gp_matrix_slot& slot = st.slots[static_cast<std::size_t>(pl.slot_idx)];
      const long N = op.R;
      stan::math::var_value<double>* const out = vars_kept_for_a_read(N);
      stan::math::vari_value<double>** const vis = pointers_kept_for_a_read<stan::math::vari_value<double>*>(N);
      const long j = pl.fixed_idx;
      if (slot.kind == gp_slot_cov) {
            const gp_matrix_slot& owner = gp_offdiag_owner(
                st,
                slot);
            const double sigma_sq = slot.sigma_val * slot.sigma_val;
            const double neg_half_inv_l2
                = slot.ard_length_scale ? 0.0 : (-0.5 / (slot.ls_scalar_val * slot.ls_scalar_val));
            for (long row_i = 0; row_i < N; row_i++) {
                  double val = 0.0;
                  if (row_i == j) {
                        val = slot.has_diag_vec ? slot.diag_vec.coeff(j) : slot.diag_val;
                  } else {
                        const long lo = std::min(
                            row_i,
                            j);
                        const long hi = std::max(
                            row_i,
                            j);
                        const long pos = lo * N - (lo * (lo + 1L)) / 2L + (hi - lo - 1L);
                        if (owner.offdiag_ready && pos < static_cast<long>(owner.offdiag_k.size())) {
                              val = owner.offdiag_k.coeff(pos);
                        } else if (!slot.ard_length_scale && owner.cached_dist_sq_low != nullptr) {
                              val = sigma_sq * std::exp(owner.cached_dist_sq_low[pos] * neg_half_inv_l2);
                        } else {
                              double sq_scaled = 0.0;
                              for (int d = 0; d < owner.D; d++) {
                                    const double diff = owner.coords.coeff(
                                                            row_i,
                                                            d)
                                                        - owner.coords.coeff(
                                                            j,
                                                            d);
                                    const double lv = slot.ls_vec_val.coeff(d);
                                    sq_scaled += (diff * diff) / (lv * lv);
                              }
                              val = sigma_sq * std::exp(-0.5 * sq_scaled);
                        }
                  }
                  vis[row_i] = new stan::math::vari_value<double>(
                      val,
                      false);
                  new (&out[row_i]) stan::math::var_value<double>(vis[row_i]);
            }
      } else {
            if (slot.lr_rank > 0 && !slot.lr_mat_initialized) {
                  ensure_gp_chol_mat(slot);
            }
            for (long var_idx = 0; var_idx < N; var_idx++) {
                  const long row_i = (pl.is_column != 0) ? var_idx : j;
                  const long col_j = (pl.is_column != 0) ? j : var_idx;
                  const double val = (row_i >= col_j)
                      ? slot.mat.coeff(
                            row_i,
                            col_j)
                      : 0.0;
                  vis[var_idx] = new stan::math::vari_value<double>(
                      val,
                      false);
                  new (&out[var_idx]) stan::math::var_value<double>(vis[var_idx]);
            }
      }
      (void)(new gp_slice_replay_vari(
          static_cast<long>(pl.slot_idx),
          j,
          pl.is_column != 0,
          vis,
          N));
      return out;

}
inline long gp_cov_slice_op_from_storage(
    const var_matrix_storage& s,
    const Eigen::Index rows,
    const Eigen::Index cols,
    const Eigen::Index fixed_idx,
    const bool is_column) {

      const long slot_idx = gp_matrix_slot_index(
          s,
          rows,
          cols);
      if (slot_idx < 0) {
            return -1;
      }
      const gp_chol_thread_state& st = gp_chol_state();
      const gp_matrix_slot& slot = st.slots[static_cast<std::size_t>(slot_idx)];
      if ((slot.kind != gp_slot_cov && slot.kind != gp_slot_chol)
          || fixed_idx < 0
          || fixed_idx >= slot.N) {
            return -1;
      }
      const long k = next_operation();
      operation& op = state_of_this_thread().pool[static_cast<std::size_t>(k)];
      op.name = static_cast<int>(::nico::chunked_var::call::of_col);
      op.propto = false;
      op.reads_the_nuisance_block = false;
      op.n_operands = 0;
      op.R = slot.N;
      op.one_piece = !rows_are_cut(slot.N);
      op.gathers = false;
      op.source = 0;
      op.source_rows_of = nullptr;
      op.folds = false;
      op.selects_one_row = false;
      op.scans = false;
      op.rows = nullptr;
      op.whole = nullptr;
      op.part = nullptr;
      if (slot.kind == gp_slot_cov) {
            op.forward = &gp_cov_slice_forward;
            op.reverse = &gp_cov_slice_reverse;
      } else {
            op.forward = &gp_chol_slice_forward;
            op.reverse = &gp_chol_slice_reverse;
      }
      op.replay = &gp_slice_replay;
      op.scratch_columns = 0;
      static_assert(
          sizeof(gp_cov_slice_payload) <= sizeof(op.call_object),
          "gp_cov_slice_payload must fit in operation::call_object");
      new (op.call_object) gp_cov_slice_payload{
          static_cast<int>(slot_idx),
          is_column ? 1 : 0,
          static_cast<long>(fixed_idx)};
      size_the_workspace(
          op,
          0,
          0);
      return k;

}
template <typename M>
inline Eigen::Matrix<stan::math::var, 1, -1> row_of_a_matrix(const M& x,
                                                const Eigen::Index i) {

      return row_of_a_matrix_slice(x, i, 0, x.cols());

}
template <typename M, typename I>
inline Eigen::Matrix<stan::math::var, 1, -1> indexed_row_of_a_matrix(const M& x,
                                                        const Eigen::Index i,
                                                        I&& index) {

      Eigen::Matrix<stan::math::var, 1, -1> out;
      if (index.size() == 0) return out;
      const operand source = matrix_slice(x, i, true);
      var_vector row;
      hold_a_vector(row, source, x.cols());
      const var_vector selected = gather_by_an_index(row, std::forward<I>(index));
      if (storage_of(selected).nico_holds_an_operation()) {
            const std::uintptr_t op_sel = storage_of(selected).nico_operation();
            operation_is_shared(op_sel);
            reinterpret_cast<Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>&>(out).nico_hold(op_sel,
                                                                                                                              selected.size());
            return out;
      }
      operand gathered;
      (void)bind_a_connected_vector(gathered, selected);
      gathered.object = nullptr;
      hold_a_vector(out, gathered, selected.size());
      return out;

}
template <typename M>
inline var_vector column_of_a_matrix(const M& x,
                                     const Eigen::Index j) {

      const var_matrix_storage& s = reinterpret_cast<const var_matrix_storage&>(x);
      if (is_gp_tagged_storage(s)) {
            const long op_k = gp_cov_slice_op_from_storage(
                s,
                x.rows(),
                x.cols(),
                j,
                true);
            if (op_k >= 0) {
                  var_vector column;
                  storage_of(column).nico_hold(
                      static_cast<std::uintptr_t>(op_k + 1),
                      x.rows());
                  return column;
            }
            (void)x.data();
      }
      //// (cut E1: a matrix held whole: column j is the range [j x R, (j + 1) x R) of its one operation, a view the column
      ////  holds, as a column of the 2-d form takes its range of one operation (:636))
      if (s.nico_holds_the_whole()) {
            const std::uintptr_t number = s.nico_operation_of_the_whole();
            operation_is_shared(number);
            operand whole;
            whole.kind = held_operation;
            whole.operation = static_cast<long>(number) - 1;
            whole.rows = static_cast<long>(x.rows()) * static_cast<long>(x.cols());
            const long start = static_cast<long>(j) * static_cast<long>(x.rows());
            var_vector whole_column;
            storage_of(whole_column).nico_hold(static_cast<std::uintptr_t>(range_of_an_operand(whole, start, x.rows(), 1).operation + 1),
                                               x.rows());
            return whole_column;
      }
      var_vector column;
      if (s.nico_in_columns() && s.nico_operation_of_the_column(j) != 0) {
            storage_of(column).nico_hold(s.nico_operation_of_the_column(j), x.rows());
      } else if (s.nico_in_rows() && x.rows() > 0
                 && rows_are_cut(static_cast<long>(x.cols())) && x.rows() < x.cols()) {
            bool all_rows_held = true;
            for (Eigen::Index i = 0; i < x.rows(); i++) {
                  if (s.nico_operation_of_the_row(i) == 0) { all_rows_held = false; break; }
            }
            if (all_rows_held) {
                  const long nr = static_cast<long>(x.rows());
                  const long col_l = static_cast<long>(j);
                  state_of_the_thread& st_w = state_of_this_thread();
                  const long k0 = static_cast<long>(s.nico_operation_of_the_row(0)) - 1;
                  //// (a tile of at most 48 rows, a multiple of 4 under chunk_size; its pointers and operations are the
                  ////  chain's vectors of these two places, made once and the same at every call, for both loops below;
                  ////  no array on the stack)
                  static_assert(sizeof(const stan::math::var_value<double>*) == sizeof(double), "a pointer fits in one number");
                  static_assert(sizeof(long) == sizeof(double), "a long fits in one number");
                  const long tile_rows = std::max(1L, std::min(48L, 4L * ((::nico::auto_chunking::chunk_size_of_the_model() - 1L) / 4L)));
                  const stan::math::var_value<double>** const ptrs
                      = reinterpret_cast<const stan::math::var_value<double>**>(
                          ::nico::made_once_per_chain::vector_of_the_chain<
                              double, std::integral_constant<long, 2611240010L>>(tile_rows).data());
                  long* const op_ks = reinterpret_cast<long*>(
                      ::nico::made_once_per_chain::vector_of_the_chain<
                          double, std::integral_constant<long, 2611240011L>>(tile_rows).data());
                  const bool can_window = st_w.inside == 0 && !st_w.reverse_ran && evaluation_runs();
                  const long chunk_len = can_window
                      ? std::max<long>(
                            1L,
                            chunk_size_of(static_cast<long>(x.cols())))
                      : 1L;
                  const long b_col = (col_l / chunk_len) * chunk_len;
                  if (bigger_than_min_of_50_and_chunk_size(nr) && can_window && k0 >= 0 && k0 < st_w.taken) {
                        operation& h0 = st_w.pool[static_cast<std::size_t>(k0)];
                        h0.rows_read_as_vars_one_after_the_other
                            = (col_l == h0.last_row_read_as_a_var + 1)
                                  ? (h0.rows_read_as_vars_one_after_the_other + 1)
                                  : ((col_l == h0.last_row_read_as_a_var)
                                         ? h0.rows_read_as_vars_one_after_the_other
                                         : 0L);
                        h0.last_row_read_as_a_var = col_l;
                  }
                  const bool seq_ready = can_window && k0 >= 0 && k0 < st_w.taken
                      && st_w.pool[static_cast<std::size_t>(k0)].rows_read_as_vars_one_after_the_other >= 1;
                  if (bigger_than_min_of_50_and_chunk_size(nr)) {
                        storage_of(column).nico_wait(nr);
                        long k_ov = -1;
                        if (written_elements_overlay* const ov = acquire_written_overlay(
                                column,
                                k_ov)) {
                              for (long r0 = 0; r0 < nr; r0 += tile_rows) {
                                    const long tile_len = std::min<long>(
                                        tile_rows,
                                        nr - r0);
                                    bool tile_done = false;
                                    if (can_window) {
                                          bool all_hit = true;
                                          for (long t = 0; t < tile_len; t++) {
                                                const long kr = static_cast<long>(s.nico_operation_of_the_row(r0 + t)) - 1;
                                                stan::math::var_value<double>* const cached = lookup_chunk_window_entry(
                                                    st_w.evaluations,
                                                    kr,
                                                    b_col);
                                                if (cached != nullptr) {
                                                      ptrs[t] = cached + (col_l - b_col);
                                                } else {
                                                      all_hit = false;
                                                      break;
                                                }
                                          }
                                          if (all_hit) {
                                                for (long t = 0; t < tile_len; t++) {
                                                      written_overlay_set_scalar(
                                                          *ov,
                                                          r0 + t,
                                                          *ptrs[t]);
                                                }
                                                tile_done = true;
                                          } else if (seq_ready) {
                                                for (long t = 0; t < tile_len; t++) {
                                                      op_ks[t] = static_cast<long>(s.nico_operation_of_the_row(r0 + t)) - 1;
                                                }
                                                long win_b = 0;
                                                long win_n = 0;
                                                if (batch_chunk_window_for_ops(
                                                        op_ks,
                                                        static_cast<int>(tile_len),
                                                        col_l,
                                                        ptrs,
                                                        win_b,
                                                        win_n)) {
                                                      const long off = col_l - win_b;
                                                      for (long t = 0; t < tile_len; t++) {
                                                            written_overlay_set_scalar(
                                                                *ov,
                                                                r0 + t,
                                                                ptrs[t][off]);
                                                      }
                                                      tile_done = true;
                                                }
                                          }
                                    }
                                    if (!tile_done) {
                                          for (long t = 0; t < tile_len; t++) {
                                                const long r = r0 + t;
                                                const operand row_op = matrix_slice(
                                                    x,
                                                    r,
                                                    true);
                                                const operand e = select_a_feature(
                                                    row_op,
                                                    col_l);
                                                if (e.kind == one_number) {
                                                      written_overlay_set_scalar(
                                                          *ov,
                                                          r,
                                                          e.number);
                                                } else if (e.kind == one_var && e.node != nullptr) {
                                                      written_overlay_set_scalar(
                                                          *ov,
                                                          r,
                                                          stan::math::var_value<double>(e.node));
                                                } else {
                                                      written_overlay_set_scalar(
                                                          *ov,
                                                          r,
                                                          row_of_an_operation(
                                                              static_cast<long>(s.nico_operation_of_the_row(r)) - 1,
                                                              col_l));
                                                }
                                          }
                                    }
                              }
                              ov->all_written = true;
                              return column;
                        }
                  }
                  //// (the nr vars of the column: the store made once (vars_kept_for_a_read), filled in place and
                  ////  viewed by the column, as the last branch of this function does; no buffer of the column's own)
                  // column.resize(nr);
                  stan::math::var_value<double>* const kept = vars_kept_for_a_read(nr);
                  for (long r = 0; r < nr; r++) new (&kept[r]) stan::math::var_value<double>();
                  for (long r0 = 0; r0 < nr; r0 += tile_rows) {
                        const long tile_len = std::min<long>(
                            tile_rows,
                            nr - r0);
                        bool tile_done = false;
                        if (can_window) {
                              bool all_hit = true;
                              for (long t = 0; t < tile_len; t++) {
                                    const long kr = static_cast<long>(s.nico_operation_of_the_row(r0 + t)) - 1;
                                    stan::math::var_value<double>* const cached = lookup_chunk_window_entry(
                                        st_w.evaluations,
                                        kr,
                                        b_col);
                                    if (cached != nullptr) {
                                          ptrs[t] = cached + (col_l - b_col);
                                    } else {
                                          all_hit = false;
                                          break;
                                    }
                              }
                              if (all_hit) {
                                    for (long t = 0; t < tile_len; t++) {
                                          // column.coeffRef(r0 + t) = *ptrs[t];
                                          kept[r0 + t] = *ptrs[t];
                                    }
                                    tile_done = true;
                              } else if (seq_ready) {
                                    for (long t = 0; t < tile_len; t++) {
                                          op_ks[t] = static_cast<long>(s.nico_operation_of_the_row(r0 + t)) - 1;
                                    }
                                    long win_b = 0;
                                    long win_n = 0;
                                    if (batch_chunk_window_for_ops(
                                            op_ks,
                                            static_cast<int>(tile_len),
                                            col_l,
                                            ptrs,
                                            win_b,
                                            win_n)) {
                                          const long off = col_l - win_b;
                                          for (long t = 0; t < tile_len; t++) {
                                                // column.coeffRef(r0 + t) = ptrs[t][off];
                                                kept[r0 + t] = ptrs[t][off];
                                          }
                                          tile_done = true;
                                    }
                              }
                        }
                        if (!tile_done) {
                              for (long t = 0; t < tile_len; t++) {
                                    const long r = r0 + t;
                                    //// (it was column.coeffRef(r), the same row_of_an_operation of row r)
                                    kept[r] = row_of_an_operation(static_cast<long>(s.nico_operation_of_the_row(r)) - 1,
                                                                  col_l);
                              }
                        }
                  }
                  storage_of(column).nico_view(kept, nr);
                  return column;
            }
            const operand source = affine_matrix_view(x, j * x.rows(), x.rows(), 1);
            storage_of(column).nico_hold(static_cast<std::uintptr_t>(source.operation + 1), x.rows());
      } else if (s.nico_in_columns() || s.nico_in_rows()) {
            const operand source = s.nico_in_rows()
                ? affine_matrix_view(x, j * x.rows(), x.rows(), 1) : unwritten_values(x.rows());
            storage_of(column).nico_hold(static_cast<std::uintptr_t>(source.operation + 1), x.rows());
      } else {
            //// (its vars as they are now, kept on the arena: the model may write the matrix again before the
            ////  reverse pass, and what read this column must give its adjoints to the vars it read)
            const Eigen::Index n = x.rows();
            const stan::math::var* const from = x.data() + j * n;
            stan::math::var* const kept = vars_kept_for_a_read(n);
            for (Eigen::Index i = 0; i < n; i++) new (&kept[i]) stan::math::var(from[i]);
            storage_of(column).nico_view(kept, n);
      }
      return column;

}
//// (element (i, j) of a matrix held in rows: row j of the operation that holds row i, a handle as any
////  element of a held vector; no operation is made for one element. False when the matrix is not held in
////  rows or row i has no operation yet)
template <typename M>
inline bool element_of_a_matrix_held_in_rows_raw(const M& x,
                                                 const Eigen::Index i,
                                                 const Eigen::Index j,
                                                 std::uintptr_t& out_raw) {

      const var_matrix_storage& s = reinterpret_cast<const var_matrix_storage&>(x);
      if (!s.nico_in_rows() || is_gp_tagged_storage(s)) return false;
      const std::uintptr_t number = s.nico_operation_of_the_row(i);
      if (number == 0) return false;
      //// (cut MR3: the lean read of a confirmed row first, as vector[uni]'s (rvalue.hpp): its handle, with no element
      ////  read of the operation; any other row as before)
      const std::uintptr_t handle = lean_read_of_a_confirmed_row(number, j);
      if (handle != 0) {
            out_raw = handle;
            return true;
      }
      out_raw = row_of_an_operation(static_cast<long>(number) - 1, static_cast<long>(j)).vi_.raw();
      return true;

}
template <typename M>
inline bool element_of_a_matrix_held_in_rows(const M& x,
                                             const Eigen::Index i,
                                             const Eigen::Index j,
                                             stan::math::var_value<double>& out) {

      std::uintptr_t raw = 0;
      if (!element_of_a_matrix_held_in_rows_raw(x, i, j, raw)) return false;
      out = stan::math::var_value<double>(reinterpret_cast<stan::math::vari_value<double>*>(raw));
      return true;

}
//// (columns first to first + count - 1: their operations held when every one of them waits)
template <typename M>
inline var_matrix columns_of_a_matrix(const M& x,
                                      const Eigen::Index first,
                                      const Eigen::Index count) {

      const var_matrix_storage& s = reinterpret_cast<const var_matrix_storage&>(x);
      var_matrix out;
      if (count <= 0) {
            out.resize(x.rows(), 0);
            return out;
      }
      if (is_gp_tagged_storage(s)) {
            const long first_op = gp_cov_slice_op_from_storage(
                s,
                x.rows(),
                x.cols(),
                first,
                true);
            if (first_op >= 0) {
                  var_matrix_storage& storage = reinterpret_cast<var_matrix_storage&>(out);
                  storage.nico_wait(
                      x.rows(),
                      count);
                  const std::uintptr_t h0 = static_cast<std::uintptr_t>(first_op + 1);
                  operation_is_shared(h0);
                  storage.nico_hold_the_column(
                      0,
                      h0);
                  for (Eigen::Index j = 1; j < count; j++) {
                        const long op_j = gp_cov_slice_op_from_storage(
                            s,
                            x.rows(),
                            x.cols(),
                            first + j,
                            true);
                        const std::uintptr_t hj = static_cast<std::uintptr_t>(op_j + 1);
                        operation_is_shared(hj);
                        storage.nico_hold_the_column(
                            j,
                            hj);
                  }
                  return out;
            }
            (void)x.data();
      }
      if (s.nico_in_rows()) {
            auto& storage = reinterpret_cast<var_matrix_storage&>(out);
            storage.nico_wait_in_rows(x.rows(), count);
            for (long i = 0; i < x.rows(); i++) {
                  operand source = matrix_slice(x, i, true);
                  operand index;
                  index.rows = count;
                  index.number = static_cast<double>(first);
                  const long k = next_operation();
                  (void)gathered_column(source, index, k);
                  state_of_this_thread().pool[k].source_rows_of = &rows_of_an_affine_view;
                  state_of_this_thread().pool[k].replay = &replay_of_an_affine_view;
                  storage.nico_hold_the_row(i, static_cast<std::uintptr_t>(k + 1));
            }
            return out;
      }
      bool held = s.nico_in_columns();
      for (Eigen::Index j = 0; held && j < count; j++) held = s.nico_operation_of_the_column(first + j) != 0;
      if (held) {
            auto& storage = reinterpret_cast<var_matrix_storage&>(out);
            storage.nico_wait(x.rows(), count);
            for (Eigen::Index j = 0; j < count; j++) {
                  const std::uintptr_t op_c = s.nico_operation_of_the_column(first + j);
                  operation_is_shared(op_c);
                  storage.nico_hold_the_column(j, op_c);
            }
            return out;
      }
      if (!s.nico_in_columns() && !s.nico_in_rows() && more_than_one_chunk()
          && state_of_this_thread().inside == 0 && evaluation_runs()
          && x.rows() > 0 && count > 0 && rows_are_cut(x.rows())
          && buffer_can_wait(x.rows())
          && vars_are_deserializer_parameters(x.data(), x.size())) {
            auto& storage = reinterpret_cast<var_matrix_storage&>(out);
            storage.nico_wait(x.rows(), count);
            const stan::math::var* base = x.data();
            for (Eigen::Index j = 0; j < count; j++) {
                  const std::uintptr_t op_c = hold_a_read_of_the_parameters(
                      base + (first + j) * x.rows(), x.rows(), 1);
                  operation_is_shared(op_c);
                  storage.nico_hold_the_column(j, op_c);
            }
            return out;
      }
      out = x.middleCols(first, count);
      return out;

}
//// (one index retained by the first column, shared by the remaining columns)
template <typename I>
inline var_matrix gather_matrix_by_an_index(const var_matrix& x,
                                            I&& index) {

      const long R = static_cast<long>(index.size());
      var_matrix out;
      if (state_of_this_thread().inside == 0
          && chunking_is_on()
          && R > 0
          && x.cols() > 0
          && evaluation_runs()
          && (element_is_the_engines(x)
              || is_gp_tagged_storage(reinterpret_cast<const var_matrix_storage&>(x))
              || rows_are_cut(R))) {
            const var_matrix_storage& source_check = reinterpret_cast<const var_matrix_storage&>(x);
            if (is_gp_tagged_storage(source_check)) {
                  const long gp_idx = gp_matrix_slot_index(
                      source_check,
                      x.rows(),
                      x.cols());
                  if (gp_idx < 0
                      || (gp_chol_state().slots[static_cast<std::size_t>(gp_idx)].kind != gp_slot_cov
                          && gp_chol_state().slots[static_cast<std::size_t>(gp_idx)].kind != gp_slot_chol)) {
                        (void)x.data();
                  }
            }
            auto& storage = reinterpret_cast<var_matrix_storage&>(out);
            const auto& source = reinterpret_cast<const var_matrix_storage&>(x);
            if (source.nico_in_rows()) {
                  storage.nico_wait_in_rows(R, x.cols());
                  for (long i = 0; i < R; i++) {
                        stan::math::check_range("matrix row indexing", "row", x.rows(), index[i]);
                        const std::uintptr_t op_r = source.nico_operation_of_the_row(index[i] - 1);
                        if (op_r != 0) operation_is_shared(op_r);
                        storage.nico_hold_the_row(i, op_r);
                  }
                  return out;
            }
            const Eigen::Matrix<stan::math::var_value<double>, -1, 1> first = gather_by_an_index(
                column_of_a_matrix(
                    x,
                    0),
                std::forward<I>(index));
            if (storage_of(first).nico_holds_an_operation()) {
                  storage.nico_wait(
                      R,
                      x.cols());
                  const long k = static_cast<long>(storage_of(first).nico_operation()) - 1;
                  storage.nico_hold_the_column(
                      0,
                      static_cast<std::uintptr_t>(k + 1));
                  const operand rows = state_of_this_thread().pool[k].operands[1];
                  for (long j = 1; j < x.cols(); j++) {
                        const Eigen::Matrix<stan::math::var_value<double>, -1, 1> column = column_of_a_matrix(
                            x,
                            j);
                        operand col_source;
                        (void)bind(
                            col_source,
                            column);
                        const Eigen::Matrix<stan::math::var_value<double>, -1, 1> gathered = gathered_column(
                            col_source,
                            rows,
                            next_operation());
                        storage.nico_hold_the_column(
                            j,
                            storage_of(gathered).nico_operation());
                  }
                  return out;
            }
      }
      //// (the R rows gathered by the index and copied whole are a container made during sampling, whatever their
      ////  size: stopped by name whenever this route runs)
      never_run_unchunked("rows of a matrix gathered by an index, copied whole",
                          static_cast<long>(R) * static_cast<long>(x.cols()));
      // out.resize(R, x.cols());
      // for (long j = 0; j < x.cols(); j++) {
      //       for (long i = 0; i < R; i++) out.coeffRef(i, j) = x.coeff(index[i] - 1, j);
      // }
      return out;

}

//// (the rows of the elements written last into matrices of the model in this evaluation, four matrices at a
////  time: is row i the row after the row of the element written last into this matrix)
inline bool this_element_is_of_the_row_after_the_one_written_before(const void* const matrix,
                                                                    const long i,
                                                                    const bool simple_matrix = false) {

      shared_closing_temps_of_the_thread& st = shared_closing_temps();
      const long evaluation = state_of_this_thread().evaluations;
      for (auto& w : st.matrix_write_last) {
            if (w.matrix == matrix && w.evaluation == evaluation) {
                  ++w.writes;
                  if (i == w.row + 1) {
                        w.row = i;
                        return true;
                  }
                  if (i != w.row) {
                        w.row = i;
                        ++w.distinct_rows;
                  }
                  return (simple_matrix && w.writes >= 2) || w.distinct_rows >= 4;
            }
      }
      auto& w = st.matrix_write_last[st.matrix_write_next];
      st.matrix_write_next = (st.matrix_write_next + 1) & 31;
      w.matrix = matrix;
      w.evaluation = evaluation;
      w.row = i;
      w.distinct_rows = 1;
      w.writes = 1;
      return false;

}
template <typename T>
inline bool matrix_element_is_written(var_matrix& x,
                                       const T& value,
                                       const Eigen::Index row,
                                       const Eigen::Index column) {

      if constexpr (!std::is_arithmetic<std::decay_t<T>>::value
                    && !std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value) {
            return false;
      } else {
            const auto& st_x = reinterpret_cast<const var_matrix_storage&>(x);
            //// (cut TP1c: M[i, j] = y over all R * C elements of a matrix of Stan's own vars is the fill of a
            ////  vector of R * C rows, the collapse of a vector, armed at (0, 0). The second write gives the order:
            ////  (1, 0) columns, k = i + j * R; (0, 1) rows, k = i * C + j. Every later write is row k of the
            ////  collapse, as the vector's write is.
            ////  TP1c f: the matrix is held along its SHORT side only, min(R, C) views of F, so
            ////  no view is made along the side that grows with N: in rows when R < C, else in columns. Each view
            ////  is F at a first row and a stride (range_of_an_operand, RS1), for the order: made at the arm for
            ////  the column order, made again at a (0, 1) second write for the row order)
            if (::nico::made_once_per_chain::this_thread_has_a_chain()) {
                  collapsed_vec_store& cst = collapsed_vec_store_of_this_chain();
                  const long R = static_cast<long>(x.rows());
                  const long C = static_cast<long>(x.cols());
                  const bool the_fill = cst.active && cst.matrix_of_the_fill == static_cast<const void*>(&x)
                      && cst.target_vec == static_cast<const void*>(&x);
                  long F_of_the_views = -1;
                  int order_of_the_views = 0;
                  bool armed_here = false;
                  //// (cut AF1 c: the arm's and the second write's waits and view holds of x are the engine's own)
                  cst.engine_holds_its_target = true;
                  if (the_fill) {
                        if (cst.order_of_the_fill == 0 && cst.last_row == 0) {
                              if (row == 1 && column == 0) {
                                    cst.order_of_the_fill = 1;
                              } else if (row == 0 && column == 1) {
                                    cst.order_of_the_fill = 2;
                                    F_of_the_views = cst.target_op;
                                    order_of_the_views = 2;
                              }
                        }
                  } else if constexpr (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value) {
                        if (row == 0 && column == 0 && !cst.active && !st_x.nico_in_columns()
                            && !st_x.nico_in_rows() && rows_are_cut(R * C)) {
                              const int anchor_probe = 0;
                              vec_collapse_set_caller_anchor(reinterpret_cast<std::uintptr_t>(&anchor_probe));
                              long F = -1;
                              //// (cut RP2: its shape on the store before the arm, for the arm's
                              ////  exact fit of a freed block (p1); form 3, a matrix, whose block is F, C and its views)
                              cst.rows_of_the_fill = R;
                              cst.columns_of_the_fill = C;
                              if (vec_collapse_arm_common(static_cast<const void*>(&x), static_cast<const void*>(x.data()),
                                                          R * C, value, 0, F, false, 3)) {
                                    armed_here = true;
                                    F_of_the_views = F;
                                    order_of_the_views = 1;
                                    cst.matrix_of_the_fill = static_cast<const void*>(&x);
                                    cst.rows_of_the_fill = R;
                                    cst.columns_of_the_fill = C;
                                    cst.order_of_the_fill = 0;
                              }
                        }
                  }
                  if (F_of_the_views >= 0) {
                        operand whole;
                        whole.kind = held_operation;
                        whole.operation = F_of_the_views;
                        whole.rows = R * C;
                        var_matrix_storage& held = reinterpret_cast<var_matrix_storage&>(x);
                        const bool held_in_rows = R < C;
                        if (held_in_rows) held.nico_wait_in_rows(R, C);
                        else held.nico_wait(R, C);
                        //// (view v: in rows, row v = k = v + j * R (columns) or v * C + j (rows); in columns,
                        ////  column v = k = i + v * R (columns) or i * C + v (rows))
                        const long n_views = held_in_rows ? R : C;
                        const long count = held_in_rows ? C : R;
                        const long step = held_in_rows ? (order_of_the_views == 1 ? 1 : C)
                                                       : (order_of_the_views == 1 ? R : 1);
                        const long stride = held_in_rows ? (order_of_the_views == 1 ? R : 1)
                                                         : (order_of_the_views == 1 ? 1 : C);
                        //// (cut RP2 p2: the views at given numbers when the fill's block
                        ////  holds them: a reused block's at the arm; at a (0, 1) second write, the arm's own views,
                        ////  abandoned here, so made fresh again at the same numbers after their sweep. Else new
                        ////  numbers, as before)
                        long first_view_number = -1;
                        if (order_of_the_views == 1 && cst.next_reused_view >= 0) {
                              first_view_number = cst.next_reused_view;
                        } else if (order_of_the_views == 2 && cst.block_is_whole
                                   && cst.end_of_the_block == F_of_the_views + 2 + n_views) {
                              first_view_number = F_of_the_views + 2;
                              forget_every_name_of_the_operations_given_back(first_view_number,
                                                                             first_view_number + n_views,
                                                                             first_view_number + n_views);
                        }
                        for (long v = 0; v < n_views; v++) {
                              const std::uintptr_t number = static_cast<std::uintptr_t>(range_of_an_operand(whole, v * step, count, stride,
                                                      first_view_number >= 0 ? first_view_number + v : -1)
                                      .operation
                                  + 1);
                              if (held_in_rows) held.nico_hold_the_row(v, number);
                              else held.nico_hold_the_column(v, number);
                        }
                        //// (cut RP2: F, C and these views are one block, whole, when it was reused or when they
                        ////  were the next numbers in order; a (0, 1) second write keeps the arm's answer)
                        if (order_of_the_views == 1) {
                              cst.block_is_whole = cst.next_reused_view >= 0
                                  || state_of_this_thread().taken == F_of_the_views + 2 + n_views;
                              cst.end_of_the_block = F_of_the_views + 2 + n_views;
                        } else if (first_view_number < 0) {
                              cst.block_is_whole = false;
                        }
                        //// (TP1c b: the views are the fill's, not the chunk's: the chunk's pool mark is taken
                        ////  after them, as the flush takes it between chunks)
                        cst.chunk_pool_mark = state_of_this_thread().taken;
                  }
                  cst.engine_holds_its_target = false;
                  if (armed_here) return true;
                  if (the_fill) {
                        if (cst.order_of_the_fill != 0) {
                              const long k = cst.order_of_the_fill == 2
                                  ? static_cast<long>(row) * C + static_cast<long>(column)
                                  : static_cast<long>(row) + static_cast<long>(column) * R;
                              if constexpr (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value) {
                                    if (vec_collapse_write_row(x, value, k)) return true;
                              } else if constexpr (std::is_arithmetic<std::decay_t<T>>::value) {
                                    const stan::math::var_value<double> y_const(static_cast<double>(value));
                                    if (vec_collapse_write_row(x, y_const, k)) return true;
                              }
                        }
                        //// (TP1c c + d: the first write the fill declines, an order-less second write
                        ////  included, ends the fill. The arm has already given row 0 to the consumer, and a
                        ////  fill left here is disarmed at the next add with nothing said (piece_07
                        ////  :4320-4324), so it stops by name, before or after the seal (an arm runs before it
                        ////  too once sizing has a plan): noted as the vector's is
                        ////  (piece_05 :7423-7433), disarmed as the flush's stops are (:5485-5502))
                        cst.matrix_of_the_fill = nullptr;
                        if (::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
                              vec_collapse_throw_if_recurrence_owner_failed(static_cast<const void*>(&x), R * C);
                        } else {
                              vec_collapse_note_recurrence_failed(static_cast<const void*>(&x), R * C,
                                                                  cst.target_op);
                        }
                        vec_collapse_disarm_clean();
                        throw std::runtime_error("auto-chunking: fused vector-fill loop was interrupted before filling all rows"
                            " (a matrix fill left its one order at element ("
                            + std::to_string(static_cast<long>(row) + 1) + ", "
                            + std::to_string(static_cast<long>(column) + 1) + "))");
                  }
            }
            if (!st_x.nico_in_columns() && !st_x.nico_in_rows()) return false;
            if (row == column && st_x.nico_in_columns() && state_of_this_thread().inside == 0
                && evaluation_runs() && row >= 0 && row < x.rows()) {
                  const long idx = gp_matrix_slot_index(st_x, x.rows(), x.cols());
                  if (idx >= 0) {
                        gp_matrix_slot& slot = gp_chol_state().slots[static_cast<std::size_t>(idx)];
                        if (slot.kind == gp_slot_cov) {
                              const long N = static_cast<long>(x.rows());
                              if (!slot.has_diag_vec) {
                                    //// (cut R0S: sized by the sizing gradients before the seal; a new size after it stops
                              ////  by name, gp_resize_persistent_vec's throw)
                              // if (slot.diag_vec.size() != N) slot.diag_vec.resize(N);
                              gp_resize_persistent_vec(slot.diag_vec, N);
                                    slot.diag_vec.setConstant(slot.diag_val);
                                    slot.has_diag_vec = true;
                              }
                              if (slot.diag_varis == nullptr) {
                                    slot.diag_varis = pointers_kept_for_a_read<stan::math::vari*>(N);
                                    std::memset(slot.diag_varis, 0,
                                                static_cast<std::size_t>(N)
                                                    * sizeof(stan::math::vari*));
                              }
                              if constexpr (std::is_same<std::decay_t<T>, stan::math::var>::value) {
                                    slot.diag_vec.coeffRef(row) = value.val();
                                    stan::math::vari* const vi = value.vi_.get();
                                    slot.diag_varis[row] = vi != nullptr
                                        ? vi
                                        : reinterpret_cast<stan::math::vari*>(std::uintptr_t{1});
                              } else {
                                    slot.diag_vec.coeffRef(row) = static_cast<double>(value);
                                    slot.diag_varis[row]
                                        = reinterpret_cast<stan::math::vari*>(std::uintptr_t{1});
                              }
                              return true;
                        }
                  }
            }
            if (!element_is_the_engines(x)) return false;
            auto& storage = reinterpret_cast<var_matrix_storage&>(x);
            const bool in_rows = storage.nico_in_rows();
            //// (a slice of fewer rows than a chunk: Stan's own write, the matrix made whole once; no
            ////  operation of all the slice's rows for each element written)
            if (!rows_are_cut(static_cast<long>(in_rows ? x.cols() : x.rows()))) return false;
            //// (elements written in rows one after the other, a loop over the rows of the matrix: at the first
            ////  element of the second row the matrix is made whole, its own vars, and that element and every
            ////  later one is written there as Stan writes it)
            if (!in_rows && !more_than_one_chunk()
                && this_element_is_of_the_row_after_the_one_written_before(
                       &x, static_cast<long>(row), can_materialize_simple_written_matrix(x))) {
                  (void)x.data();
                  return false;
            }
            const operand source = matrix_slice(x, in_rows ? row : column, in_rows);
            var_vector slice;
            hold_a_vector(slice, source, source.rows);
            write_an_element(slice, value, in_rows ? column : row);
            const auto number = storage_of(slice).nico_operation();
            if (in_rows) storage.nico_hold_the_row(row, number);
            else storage.nico_hold_the_column(column, number);
            return true;
      }

}

//// (a vector of Stan's own vars, or a row of them, or the transpose of either: its vars copied to the arena of
////  the evaluation, read by the engine where they are; false for anything else)
template <typename Y>
inline bool bind_stans_own_vars(operand& o,
                                const Y& y) {

      using T = std::decay_t<Y>;
      if constexpr (vector_is_a_transpose<T>::value) {
            return bind_stans_own_vars(o, y.nestedExpression());
      } else if constexpr (is_a_column_of_var<T>::value
                           || std::is_same<T, Eigen::Matrix<stan::math::var, 1, -1>>::value
                           || (stan::is_eigen_vector<T>::value
                               && std::is_same<stan::value_type_t<T>, stan::math::var>::value)) {
            const long n = static_cast<long>(y.size());
            if (n <= 0) return false;
            stan::math::var* const kept = vars_kept_for_a_read(n);
            for (long i = 0; i < n; i++) kept[i] = y.coeff(i);
            o = operand();
            o.vars = kept;
            o.rows = n;
            o.cols = 1;
            o.leading = n;
            o.kind = rows_are_cut(n) ? cut_vars : small_vars;
            return true;
      } else {
            return false;
      }

}
//// (the rows written last into matrices of the model in this evaluation, four matrices at a time: is row i the
////  row after the one written last into this matrix)
inline bool this_row_follows_the_row_written_before(const void* const matrix,
                                                    const long i) {

      auto& aux = off_tls_aux();
      const long evaluation = state_of_this_thread().evaluations;
      for (auto& w : aux.written_rows) {
            if (w.matrix == matrix && w.evaluation == evaluation) {
                  const bool follows = i != w.row;
                  w.row = i;
                  return follows;
            }
      }
      auto& w = aux.written_rows[aux.next_written_row];
      aux.next_written_row = (aux.next_written_row + 1) % 32;
      w.matrix = matrix;
      w.evaluation = evaluation;
      w.row = i;
      return false;

}
inline bool matrix_rows_can_be_initialized_fresh(const var_matrix& x) {

      const var_matrix_storage& s = reinterpret_cast<const var_matrix_storage&>(x);
      if (s.nico_in_columns() || s.nico_in_rows()) return false;
      if (!chunking_is_on() || state_of_this_thread().inside != 0 || !evaluation_runs()) return false;
      if (x.cols() <= 1 || x.rows() <= 0 || bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.rows()))) {
            return false;
      }
      if (!rows_are_cut(static_cast<long>(x.cols()))) return false;
      const long total = static_cast<long>(x.rows()) * static_cast<long>(x.cols());
      const stan::math::var* raw_buf = x.data();
      for (long idx = 0; idx < total; idx++) {
            if (raw_buf[idx].vi_.raw() != 0) {
                  const double val = raw_buf[idx].val();
                  if (val == val) return false;
            }
      }
      return true;

}
template <typename M, typename V>
inline bool row_is_held(M& x,
                        const V& y,
                        const Eigen::Index i) {

      using TV = std::decay_t<V>;
      constexpr bool v_is_var_row = std::is_same<TV, Eigen::Matrix<stan::math::var, 1, -1>>::value;
      constexpr bool v_is_dbl_row = stan::is_eigen<TV>::value && TV::RowsAtCompileTime == 1
          && std::is_same<stan::value_type_t<TV>, double>::value;
      if constexpr (!std::is_same<std::decay_t<M>, var_matrix>::value
                    || (!v_is_var_row && !v_is_dbl_row)) {
            return false;
      } else {
            if constexpr (v_is_var_row) {
                  if (y.size() == x.cols() && y.size() > 0 && matrix_rows_can_be_initialized_fresh(x)
                      && vector_has_a_connection(y)) {
                        operand replacement;
                        if (bind_a_connected_vector(replacement, y)) {
                              replacement.object = nullptr;
                              auto& storage = reinterpret_cast<var_matrix_storage&>(x);
                              storage.nico_wait_in_rows(x.rows(), x.cols());
                              const std::uintptr_t op_h = static_cast<std::uintptr_t>(replacement.operation + 1);
                              operation_is_shared(op_h);
                              storage.nico_hold_the_row(i, op_h);
                              return true;
                        }
                  }
            }
            if (!element_is_the_engines(x) || y.size() != x.cols()) return false;
            if (y.size() == 0) return true;
            const long x_rows = static_cast<long>(x.rows());
            const auto& x_st_chk = reinterpret_cast<const var_matrix_storage&>(x);
            const bool x_rows_cut = more_than_one_chunk() && rows_are_cut(x_rows);
            if (!x_st_chk.nico_in_rows() && x_rows_cut && x.cols() > 0) {
                  auto& storage = reinterpret_cast<var_matrix_storage&>(x);
                  if constexpr (v_is_dbl_row) {
                        for (long j = 0; j < x.cols(); j++) {
                              const operand col_src = matrix_slice(x, j, false);
                              var_vector col_v;
                              hold_a_vector(col_v, col_src, x_rows);
                              write_an_element(col_v, y.coeff(j), i);
                              storage.nico_hold_the_column(j, storage_of(col_v).nico_operation());
                        }
                        return true;
                  } else {
                        operand y_op;
                        const bool y_connected
                            = vector_has_a_connection(y) && bind_a_connected_vector(y_op, y);
                        for (long j = 0; j < x.cols(); j++) {
                              const operand col_src = matrix_slice(x, j, false);
                              var_vector col_v;
                              hold_a_vector(col_v, col_src, x_rows);
                              const stan::math::var elem = y_connected
                                  ? (y_op.kind == held_operation
                                         ? row_of_an_operation(y_op.operation, j)
                                         : one_row_of_an_operand(y_op, j))
                                  : element_of_a_connected_row(y, j);
                              write_an_element(col_v, elem, i);
                              storage.nico_hold_the_column(j, storage_of(col_v).nico_operation());
                        }
                        return true;
                  }
            }
            if constexpr (v_is_dbl_row) {
                  return false;
            } else {
            if (!x_st_chk.nico_in_rows()
                && (!rows_are_cut(x_rows)
                    || this_row_follows_the_row_written_before(&x, static_cast<long>(i)))) {
                  (void)x.data();
                  return false;
            }
            operand replacement;
            if (vector_has_a_connection(y)) {
                  if (!bind_a_connected_vector(replacement, y)) return false;
            } else {
                  //// (a row of Stan's own vars: an operation over them, read where they are)
                  if (state_of_this_thread().inside != 0 || !evaluation_runs()) return false;
                  if (!bind_stans_own_vars(replacement, y)) return false;
                  const operand zero;
                  replacement.operation = connect_two_operands(replacement, zero, y.size(), false);
                  replacement.kind = held_operation;
                  replacement.rows = y.size();
                  replacement.vars = nullptr;
            }
            replacement.object = nullptr;
            auto& storage = reinterpret_cast<var_matrix_storage&>(x);
            if (storage.nico_in_rows()) {
                  const std::uintptr_t op_h = static_cast<std::uintptr_t>(replacement.operation + 1);
                  operation_is_shared(op_h);
                  storage.nico_hold_the_row(i, op_h);
                  return true;
            }
            for (long j = 0; j < x.cols(); j++) {
                  const operand original = matrix_slice(x, j, false);
                  operand column = range_of_an_operand(replacement, j, 1);
                  if (i > 0) {
                        const operand prefix = range_of_an_operand(original, 0, i);
                        column = connect_columns_of_a_vector(prefix, column);
                  }
                  if (i + 1 < x.rows()) {
                        const operand suffix = range_of_an_operand(original, i + 1, x.rows() - i - 1);
                        column = connect_columns_of_a_vector(column, suffix);
                  }
                  storage.nico_hold_the_column(j, static_cast<std::uintptr_t>(column.operation + 1));
            }
            return true;
            }
      }

}
inline bool matrix_columns_can_be_initialized_fresh(const var_matrix& x) {

      const var_matrix_storage& s = reinterpret_cast<const var_matrix_storage&>(x);
      if (s.nico_in_columns() || s.nico_in_rows()) return false;
      if (!chunking_is_on() || state_of_this_thread().inside != 0 || !evaluation_runs()) return false;
      if (x.rows() <= 1 || x.cols() <= 0 || bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.cols()))) {
            return false;
      }
      const long total = static_cast<long>(x.rows()) * static_cast<long>(x.cols());
      const stan::math::var* raw_buf = x.data();
      for (long idx = 0; idx < total; idx++) {
            if (raw_buf[idx].vi_.raw() != 0) {
                  const double val = raw_buf[idx].val();
                  if (val == val) return false;
            }
      }
      return true;

}
template <typename M, typename V>
inline bool column_is_held(M& x,
                           const V& y,
                           const Eigen::Index j) {

      using TV = std::decay_t<V>;
      constexpr bool v_is_dbl_col
          = stan::is_eigen<TV>::value && std::is_same<stan::value_type_t<TV>, double>::value;
      if constexpr (is_a_column_of_var<TV>::value) {
            var_matrix_storage& s = reinterpret_cast<var_matrix_storage&>(x);
            if (y.rows() != x.rows()) return false;
            if (s.nico_in_rows() && element_is_the_engines(x)
                && x.rows() > 0 && rows_are_cut(static_cast<long>(x.cols()))) {
                  operand y_op;
                  const bool y_connected
                      = vector_has_a_connection(y) && bind_a_connected_vector(y_op, y);
                  const long x_cols = static_cast<long>(x.cols());
                  for (long i = 0; i < x.rows(); i++) {
                        const operand row_src = matrix_slice(x, i, true);
                        var_vector row_v;
                        hold_a_vector(row_v, row_src, x_cols);
                        const stan::math::var elem = y_connected
                            ? (y_op.kind == held_operation
                                   ? row_of_an_operation(y_op.operation, i)
                                   : one_row_of_an_operand(y_op, i))
                            : element_of_a_held_vector(y, i);
                        write_an_element(row_v, elem, j);
                        s.nico_hold_the_row(i, storage_of(row_v).nico_operation());
                  }
                  return true;
            }
            if (is_gp_tagged_storage(s)) {
                  return false;
            }
            const var_vector_storage& v = storage_of(y);
            if (!v.nico_holds_an_operation()) return false;
            operation_is_shared(v.nico_operation());
            if (s.nico_in_columns()) {
                  s.nico_hold_the_column(j, v.nico_operation());
                  return true;
            }
            if (matrix_columns_can_be_initialized_fresh(x)) {
                  s.nico_wait(x.rows(), x.cols());
                  s.nico_hold_the_column(j, v.nico_operation());
                  return true;
            }
            if (!s.nico_in_rows() || !element_is_the_engines(x)) return false;
            operand replacement;
            if (!bind_a_connected_vector(replacement, y)) return false;
            replacement.object = nullptr;
            for (long i = 0; i < x.rows(); i++) {
                  const operand original = matrix_slice(x, i, true);
                  operand row = range_of_an_operand(replacement, i, 1);
                  if (j > 0) {
                        const operand prefix = range_of_an_operand(original, 0, j);
                        row = connect_columns_of_a_vector(prefix, row);
                  }
                  if (j + 1 < x.cols()) {
                        const operand suffix = range_of_an_operand(original, j + 1, x.cols() - j - 1);
                        row = connect_columns_of_a_vector(row, suffix);
                  }
                  s.nico_hold_the_row(i, static_cast<std::uintptr_t>(row.operation + 1));
            }
            return true;
      } else if constexpr (v_is_dbl_col) {
            var_matrix_storage& s = reinterpret_cast<var_matrix_storage&>(x);
            if (static_cast<long>(y.size()) != static_cast<long>(x.rows())
                || !s.nico_in_rows() || !element_is_the_engines(x)
                || x.rows() <= 0 || !rows_are_cut(static_cast<long>(x.cols()))) {
                  return false;
            }
            const long x_cols = static_cast<long>(x.cols());
            for (long i = 0; i < x.rows(); i++) {
                  const operand row_src = matrix_slice(x, i, true);
                  var_vector row_v;
                  hold_a_vector(row_v, row_src, x_cols);
                  write_an_element(row_v, y.coeff(i), j);
                  s.nico_hold_the_row(i, storage_of(row_v).nico_operation());
            }
            return true;
      } else {
            return false;
      }

}

template <typename M, typename V, typename I>
inline bool write_a_matrix_column_index(M& x,
                                         const V& y,
                                         const I& index,
                                         const Eigen::Index j,
                                         const char* name) {

      using U = std::decay_t<V>;
      constexpr bool eig_vec = stan::is_eigen_vector<U>::value
                               && (std::is_same<stan::value_type_t<U>, double>::value
                                   || std::is_same<stan::value_type_t<U>, stan::math::var>::value);
      if constexpr (!std::is_same<std::decay_t<M>, var_matrix>::value || !eig_vec) {
            return false;
      } else {
            if (!element_is_the_engines(x) && vector_has_a_connection(y)
                && matrix_columns_can_be_initialized_fresh(x)) {
                  reinterpret_cast<var_matrix_storage&>(x).nico_wait(x.rows(), x.cols());
            }
            if (!element_is_the_engines(x) || !chunking_is_on()) {
                  if (reports()) {
                        std::fprintf(stderr, "WRITE NOT TAKEN matrix column: engines %d, connected %d\n",
                                     static_cast<int>(element_is_the_engines(x)),
                                     static_cast<int>(vector_has_a_connection(y)));
                  }
                  return false;
            }
            stan::math::check_size_match("vector[multi] assign", name, index.size(),
                                         "right hand side", y.size());
            if (index.size() == 0) return true;
            if (x.rows() == 0) {
                  stan::math::check_range("vector[multi] assign", name, x.rows(), index[0]);
            }
            auto& storage = reinterpret_cast<var_matrix_storage&>(x);
            const bool in_rows = storage.nico_in_rows();
            operand flattened;
            operand original;
            if (in_rows) {
                  flattened = connect_rows_of_a_vector(storage, x.cols(), 0, x.rows());
                  original = range_of_an_operand(flattened, j * x.rows(), x.rows());
            } else {
                  original = matrix_slice(x, j, false);
            }
            var_vector column;
            hold_a_vector(column, original, x.rows());
            const auto before = storage_of(column).nico_operation();
            const auto install = [&]() {

                  const auto number = storage_of(column).nico_operation();
                  if (number == before) return;
                  if (in_rows) {
                        const long rows = x.rows();
                        const long cols = x.cols();
                        storage.nico_wait(rows, cols);
                        for (long k = 0; k < cols; k++) {
                              if (k == j) continue;
                              const operand source = range_of_an_operand(flattened, k * rows, rows);
                              storage.nico_hold_the_column(k, static_cast<std::uintptr_t>(source.operation + 1));
                        }
                  }
                  storage.nico_hold_the_column(j, number);

            };
            try {
                  if (!write_a_vector_index(column, y, index, name)) return false;
            } catch (const std::out_of_range&) {
                  install();
                  throw;
            }
            install();
            return true;
      }

}

}  // namespace auto_chunking
}  // namespace nico

////
//// ---- The entries every Stan Math function calls ---------------------------------------------------------------
////
namespace nico {
namespace chunked_var {

//// (a call that makes vars: its numbers' vectors on the tape while it runs; any other call as Stan runs it)
template <typename F>
inline std::invoke_result_t<const F&> stans_own_body(const F& f) {

      if constexpr (stan::is_var<stan::scalar_type_t<std::decay_t<std::invoke_result_t<const F&>>>>::value) {
            ::nico::auto_chunking::inside_stans_own_body scope;
            return f();
      } else {
            return f();
      }

}

template <typename P>
inline void check_finite_input(const char* function,
                                const char* name,
                                const P& input) {

      namespace ac = ::nico::auto_chunking;
      using T = std::decay_t<P>;
      if constexpr (std::is_same<T, ac::var_matrix>::value) {
            const auto& storage = reinterpret_cast<const ac::var_matrix_storage&>(input);
            if (ac::is_gp_tagged_storage(storage)) {
                  ac::check_finite_gp_matrix(function, name, storage, input.rows(), input.cols());
                  return;
            }
            if (storage.nico_in_rows()) {
                  for (long i = 0; i < input.rows(); i++) {
                        const ac::operand row = ac::matrix_slice(input, i, true);
                        ac::check_finite_held_input(function, name, row);
                  }
                  return;
            }
            if (storage.nico_in_columns()) {
                  for (long j = 0; j < input.cols(); j++) {
                        ac::operand column = ac::matrix_slice(input, j, false);
                        ac::bind_a_read_of_the_nuisance_block(column);
                        ac::check_finite_held_input(function, name, column);
                  }
                  return;
            }
      }
      if constexpr (ac::is_a_column_of_var<T>::value) {
            ac::operand column;
            if (ac::storage_of(input).nico_holds_an_operation() && ac::bind(column, input)) {
                  ac::check_finite_held_input(function, name, column);
                  return;
            }
      }
      if constexpr (std::is_same<T, std::vector<stan::math::var>>::value) {
            ac::operand array;
            if (ac::is_a_held_array(input) && ac::bind(array, input)) {
                  ac::check_finite_held_input(function, name, array);
                  return;
            }
      }
      if constexpr (stan::is_eigen<T>::value) {
            const auto chunk = [&](const long b, const long n) {

                  for (long j = 0; j < input.cols(); j++) {
                        for (long i = 0; i < n; i++) {
                              if constexpr (std::is_same<typename T::Scalar, stan::math::var>::value) {
                                    stan::math::check_finite(function, name, input.coeff(b + i, j).val());
                              } else {
                                    stan::math::check_finite(function, name, input.coeff(b + i, j));
                              }
                        }
                  }

            };
            if (ac::rows_are_cut(input.rows())) {
                  ac::for_each_chunk(input.rows(), chunk);
            } else {
                  chunk(0, input.rows());
            }
      } else if constexpr (std::is_same<T, stan::math::var>::value) {
            stan::math::check_finite(function, name, input.val());
      } else {
            stan::math::check_finite(function, name, input);
      }

}

//// (pointwise matrix calls: bind each column, never ask a held matrix for its elements)
template <typename P>
struct matrix_operand_is_a_scalar
    : std::integral_constant<bool, std::is_arithmetic<std::decay_t<P>>::value
                                       || std::is_same<std::decay_t<P>, stan::math::var>::value> {};
template <typename P>
struct matrix_operand_is_a_matrix : std::is_same<std::decay_t<P>, ::nico::auto_chunking::var_matrix> {};

template <typename A, typename B,
          bool = stan::is_eigen<std::decay_t<A>>::value && stan::is_eigen<std::decay_t<B>>::value>
struct matrix_call_is_a_data_outer_product : std::false_type {};
template <typename A, typename B>
struct matrix_call_is_a_data_outer_product<A, B, true>
    : std::integral_constant<bool,
                            std::is_same<typename std::decay_t<A>::Scalar, double>::value
                                && ::nico::auto_chunking::has_direct_access<std::decay_t<A>>::value
                                && std::decay_t<A>::ColsAtCompileTime == 1
                                && std::is_same<typename std::decay_t<B>::Scalar, stan::math::var>::value
                                && std::decay_t<B>::RowsAtCompileTime == 1> {};

//// (a matrix product reads columns without materializing a held matrix or transpose)
template <typename P>
struct product_operand_is_a_transpose : std::false_type {};
template <typename P>
struct product_operand_is_a_transpose<Eigen::Transpose<P>> : std::true_type {};

template <typename P, bool = stan::is_eigen<std::decay_t<P>>::value>
struct product_operand_is_a_matrix : std::false_type {};
template <typename P>
struct product_operand_is_a_matrix<P, true>
    : std::integral_constant<bool,
                            std::is_same<typename std::decay_t<P>::Scalar, stan::math::var>::value
                                && (std::is_same<std::decay_t<P>, ::nico::auto_chunking::var_matrix>::value
                                    || ::nico::auto_chunking::is_a_column_of_var<std::decay_t<P>>::value
                                    || product_operand_is_a_transpose<std::decay_t<P>>::value
                                    || std::is_same<std::decay_t<P>,
                                                    Eigen::Matrix<stan::math::var, 1, -1>>::value)> {};

template <typename P>
inline bool bind_a_product_column(::nico::auto_chunking::operand& column,
                                  const P& input,
                                  const long j) {

      namespace ac = ::nico::auto_chunking;
      using T = std::decay_t<P>;
      if constexpr (std::is_same<T, ac::var_matrix>::value) {
            const auto& storage = reinterpret_cast<const ac::var_matrix_storage&>(input);
            if (ac::is_gp_tagged_storage(storage)) (void)input.data();
            if (storage.nico_in_rows()) {
                  column = ac::matrix_slice(input, j, false);
                  return true;
            }
            if (storage.nico_in_columns()) {
                  const std::uintptr_t number = storage.nico_operation_of_the_column(j);
                  if (number == 0) {
                        column = ac::unwritten_values(input.rows());
                        return true;
                  }
                  column = ac::operand();
                  column.kind = ac::held_operation;
                  column.operation = static_cast<long>(number) - 1;
                  column.rows = input.rows();
                  ac::bind_a_read_of_the_nuisance_block(column);
                  return true;
            }
            column = ac::operand();
            column.kind = ac::rows_are_cut(input.rows()) ? ac::cut_vars : ac::small_vars;
            column.vars = input.rows() == 0 ? input.data() : input.data() + j * input.rows();
            ::nico::auto_chunking::a_pointer_is_bound(column.vars);
            column.rows = input.rows();
            column.leading = input.rows();
            ac::keep_slice_vars_on_arena_if_local(column);
            return true;
      } else if constexpr (ac::is_a_column_of_var<T>::value) {
            if (j != 0) return false;
            if (ac::vector_has_a_connection(input)) return ac::bind_a_connected_vector(column, input);
            return ac::bind(column, input);
      } else {
            return false;
      }

}
template <typename P>
inline bool product_column_is_available(const P& input,
                                         const long j) {

      using T = std::decay_t<P>;
      if constexpr (std::is_same<T, ::nico::auto_chunking::var_matrix>::value
                    || ::nico::auto_chunking::is_a_column_of_var<T>::value) {
            return j >= 0 && j < input.cols();
      } else {
            return false;
      }

}
template <typename P>
inline bool bind_a_product_row(::nico::auto_chunking::operand& row,
                               const P& input) {

      namespace ac = ::nico::auto_chunking;
      using T = std::decay_t<P>;
      if (ac::vector_has_a_connection(input)) return ac::bind_a_connected_vector(row, input);
      if constexpr (product_operand_is_a_transpose<T>::value) {
            if constexpr (ac::is_a_column_of_var<
                              std::decay_t<decltype(input.nestedExpression())>>::value) {
                  return ac::bind(row, input.nestedExpression());
            }
      } else if constexpr (std::is_same<T, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            row.rows = input.size();
            row.kind = ac::rows_are_cut(row.rows) ? ac::cut_vars : ac::small_vars;
            row.vars = input.data();
            ::nico::auto_chunking::a_pointer_is_bound(row.vars);
            ac::keep_slice_vars_on_arena_if_local(row);
            return true;
      }
      return false;

}
template <typename P>
inline bool outer_product_row_is_available(const P& input) {

      using T = std::decay_t<P>;
      if constexpr (product_operand_is_a_transpose<T>::value) {
            return ::nico::auto_chunking::is_a_column_of_var<
                std::decay_t<decltype(input.nestedExpression())>>::value;
      } else {
            return ::nico::auto_chunking::has_direct_access<T>::value;
      }

}
template <typename P>
inline bool bind_an_outer_product_row(::nico::auto_chunking::operand& row,
                                      const P& input) {

      namespace ac = ::nico::auto_chunking;
      using T = std::decay_t<P>;
      if constexpr (product_operand_is_a_transpose<T>::value) {
            return bind_a_product_row(row, input);
      } else if constexpr (std::is_same<T, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            return bind_a_product_row(row, input);
      } else if constexpr (ac::has_direct_access<T>::value) {
            row.rows = input.size();
            row.kind = ac::rows_are_cut(row.rows) ? ac::cut_vars : ac::small_vars;
            row.vars = input.data();
            ::nico::auto_chunking::a_pointer_is_bound(row.vars);
            row.stride = input.innerStride();
            ac::keep_slice_vars_on_arena_if_local(row);
            return true;
      } else {
            return false;
      }

}
template <typename P>
inline bool product_row_is_available(const P&) {

      using T = std::decay_t<P>;
      if constexpr (product_operand_is_a_transpose<T>::value) {
            return ::nico::auto_chunking::is_a_column_of_var<
                std::decay_t<decltype(std::declval<const T&>().nestedExpression())>>::value;
      } else {
            return std::is_same<T, Eigen::Matrix<stan::math::var, 1, -1>>::value;
      }

}
//// (a matrix held in rows, each row a read of the nuisance block or a column of it read with a stride)
inline bool rows_are_reads_of_the_nuisance_block(const ::nico::auto_chunking::var_matrix& m) {

      namespace ac = ::nico::auto_chunking;
      const auto& storage = reinterpret_cast<const ac::var_matrix_storage&>(m);
      if (!storage.nico_in_rows()) return false;
      for (long h = 0; h < m.rows(); h++) {
            const std::uintptr_t number = storage.nico_operation_of_the_row(h);
            if (number == 0) return false;
            const ac::operation& row = ac::state_of_this_thread().pool[static_cast<long>(number) - 1];
            if (!row.reads_the_nuisance_block && row.forward != &ac::forward_of_a_nuisance_column) {
                  return false;
            }
      }
      return true;

}
template <typename P>
inline bool product_operand_is_held_storage(const P& p) {

      namespace ac = ::nico::auto_chunking;
      using T = std::decay_t<P>;
      if constexpr (std::is_same<T, ac::var_matrix>::value) {
            const ::nico::auto_chunking::var_matrix_storage& st
                = reinterpret_cast<const ::nico::auto_chunking::var_matrix_storage&>(p);
            return !::nico::auto_chunking::is_gp_tagged_storage(st)
                   && (st.nico_in_columns() || st.nico_in_rows());
      } else if constexpr (ac::is_a_column_of_var<T>::value
                           || std::is_same<T, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            return ac::vector_has_a_connection(p);
      } else if constexpr (product_operand_is_a_transpose<T>::value) {
            return product_operand_is_held_storage(p.nestedExpression());
      } else {
            return false;
      }

}
template <typename A, typename B>
inline bool matrix_product_is_taken(const A& a,
                                     const B& b) {

      namespace ac = ::nico::auto_chunking;
      using L = std::decay_t<A>;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()
            || !ac::chunking_is_on()) return false;
      if constexpr (!product_operand_is_a_matrix<A>::value || !product_operand_is_a_matrix<B>::value) {
            return false;
      } else {
            if (a.cols() != b.rows() || a.rows() <= 0 || b.cols() <= 0) return false;
            if (!product_operand_is_held_storage(a) && !product_operand_is_held_storage(b)
                && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(a.rows()) * a.cols()) && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(a.cols()) * b.cols()) && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(a.rows()) * b.cols())) {
                  return false;
            }
            if constexpr (product_operand_is_a_transpose<L>::value
                          || std::is_same<L, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
                  if (a.rows() != 1 || !product_row_is_available(a)) return false;
                  if (ac::rows_are_cut(a.cols()) && ac::rows_are_cut(b.cols())) return false;
                  //// (a row of a few values: times a matrix of vars of many columns the result is the rows
                  ////  of that matrix, each times its value, added over all the columns: taken; times
                  ////  anything else each element of the result would be a closing of a few rows: Stan's)
                  if (!ac::rows_are_cut(a.cols())) {
                        if constexpr (std::is_same<std::decay_t<B>, ac::var_matrix>::value) {
                              return !ac::rows_can_wait(a.cols()) && ac::rows_can_wait(b.cols())
                                     && b.cols() > b.rows() && rows_are_reads_of_the_nuisance_block(b);
                        } else {
                              return false;
                        }
                  }
            } else {
                  //// (the right factor is small; contracted rows that grow with N need their own schedule)
                  if (ac::rows_are_cut(b.rows())
                      && (b.rows() > a.rows()
                          || ac::bigger_than_min_of_50_and_chunk_size(static_cast<long>(b.rows())))) {
                        return false;
                  }
                  //// (a left factor of a few rows: a small matrix of vars, Stan's own, times a matrix of
                  ////  vars of many columns is taken in rows, each row of the result the rows of the right
                  ////  one, each times a value of the left one, added; else each column of the result would
                  ////  be an operation of a few rows: Stan's)
                  if (!ac::rows_are_cut(a.rows())) {
                        if constexpr (std::is_same<L, ac::var_matrix>::value
                                      && std::is_same<std::decay_t<B>, ac::var_matrix>::value) {
                              return !ac::rows_can_wait(a.rows()) && !ac::rows_can_wait(a.cols())
                                     && ac::rows_can_wait(b.cols()) && b.cols() > b.rows()
                                     && rows_are_reads_of_the_nuisance_block(b);
                        } else {
                              //// (a result bigger than min(50, chunk_size) is never made whole (Rule 0): taken, each
                              ////  column of the result an operation of the left factor's few rows, held, as below; a
                              ////  result of at most min(50, chunk_size) stays Stan's)
                              if (!ac::bigger_than_min_of_50_and_chunk_size(static_cast<long>(a.rows()) * b.cols())) {
                                    return false;
                              }
                        }
                  }
                  for (long j = 0; j < a.cols(); j++) {
                        if (!product_column_is_available(a, j)) return false;
                  }
            }
            for (long j = 0; j < b.cols(); j++) {
                  if (!product_column_is_available(b, j)) return false;
            }
            return true;
      }

}
inline stan::math::var product_of_a_row_and_column(::nico::auto_chunking::operand left,
                                                              ::nico::auto_chunking::operand right) {

      namespace ac = ::nico::auto_chunking;
      const long k = ac::next_operation();
      ac::operation& op = ac::state_of_this_thread().pool[k];
      op.name = static_cast<int>(::nico::chunked_var::call::of_dot_product);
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
      op.operands[0] = left;
      op.operands[1] = right;
      op.R = left.rows;
      op.one_piece = !ac::rows_are_cut(op.R);
      op.whole = nullptr;
      op.part = nullptr;
      op.replay = nullptr;
      ac::kernel_of<::nico::chunked_var::call::of_dot_product>::choose(op);
      ac::size_the_workspace(op, 0, 0);
      const double seed = ::nico::auto_chunking::seed_of_the_last_gradient(op);
      const double value = ac::run_the_closing(k, seed, -1);
      return stan::math::var(new ac::closing_node(value, k, seed));

}
template <typename ColFn, typename ValFn>
inline long held_connect_linear_comb_blocked(ColFn&& col_fn,
                                               ValFn&& val_fn,
                                               const long K,
                                               const long N) {

      namespace ac = ::nico::auto_chunking;
      //// (stay: the operand slots of one operation of connect_columns_each_times_a_value, blk_cap = 16 of each, a
      ////  fixed count of slots; each slot names a column or a value, never holds the model's data)
      constexpr long blk_cap = 16;
      ac::operand col_blk[blk_cap];
      ac::operand val_blk[blk_cap];
      ac::operand acc;
      bool has_acc = false;
      long cnt = 0;
      auto flush = [&]() {
            if (cnt == 0) return;
            const long op_blk = ac::connect_columns_each_times_a_value(
                col_blk, val_blk, static_cast<int>(cnt), N);
            cnt = 0;
            if (!has_acc) {
                  acc.kind = ac::held_operation;
                  acc.operation = op_blk;
                  acc.rows = N;
                  has_acc = true;
            } else {
                  ac::operand cur;
                  cur.kind = ac::held_operation;
                  cur.operation = op_blk;
                  cur.rows = N;
                  acc.operation = ac::connect_two_operands(acc, cur, N, false);
            }
      };
      for (long h = 0; h < K; h++) {
            const ac::operand v = val_fn(h);
#if 0
            //// (cut ZS1: a term whose value is the number 0 is no longer dropped; stock multiplies it as any other)
            if (v.kind == ac::one_number && v.number == 0.0) continue;
#endif
            col_blk[cnt] = col_fn(h);
            val_blk[cnt] = v;
            ++cnt;
            if (cnt == blk_cap) flush();
      }
      flush();
      if (!has_acc) {
            const ac::operand zero;
            return ac::connect_two_operands(zero, zero, N, true);
      }
      return acc.operation;

}

template <typename Result, ::nico::chunked_var::call mul_name = ::nico::chunked_var::call::of_multiply, typename A, typename B>
inline Result matrix_product_taken(const A& a,
                                   const B& b) {

      namespace ac = ::nico::auto_chunking;
      using L = std::decay_t<A>;
      stan::math::check_multiplicable("multiply", "A", a, "B", b);
      if constexpr (std::is_same<Result, stan::math::var>::value) {
            ac::operand left;
            ac::operand right;
            (void)bind_a_product_row(left, a);
            (void)bind_a_product_column(right, b, 0);
            return product_of_a_row_and_column(left, right);
      } else {
      Result result;
      if constexpr (product_operand_is_a_transpose<L>::value
                          || std::is_same<L, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            ac::operand left;
            (void)bind_a_product_row(left, a);
            if constexpr (std::is_same<std::decay_t<B>, ac::var_matrix>::value
                          && std::is_same<Result, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
                  if (!ac::rows_are_cut(a.cols())) {
                        ac::operand sum;
                        sum.rows = b.cols();
                        if (a.cols() > 0) {
                              auto get_col = [&](const long h) -> ac::operand {
                                    return ac::matrix_slice(b, h, true);
                              };
                              auto get_val = [&](const long h) -> ac::operand {
                                    return ac::select_a_feature(left, h);
                              };
                              sum.kind = ac::held_operation;
                              sum.operation = held_connect_linear_comb_blocked(
                                  get_col, get_val, a.cols(), b.cols());
                        }
                        if (a.cols() == 0) {
                              const ac::operand zero;
                              sum.kind = ac::held_operation;
                              sum.operation = ac::connect_two_operands(zero, zero, b.cols(), true);
                        }
                        ac::hold_a_vector(result, sum, b.cols());
                        return result;
                  }
                  //// (cut RT2: a row of cut length: each value of the result the dot product of the row and one column of
                  ////  the matrix, one closing over the row's length run by chunks (product_of_a_row_and_column, the 1 x 1
                  ////  product's own, taking both operands by value), kept in the store made once (vars_kept_for_a_read)
                  ////  and held by the row through one operation: as many operations as the matrix has columns, whatever
                  ////  the row's length. A row and a matrix both of cut lengths never come here: matrix_product_is_taken
                  ////  refuses them first)
                  if (ac::evaluation_runs()) {
                        const long columns_of_the_result = static_cast<long>(b.cols());
                        stan::math::var_value<double>* const kept = ac::vars_kept_for_a_read(columns_of_the_result);
                        for (long j = 0; j < columns_of_the_result; j++) {
                              ac::operand right;
                              (void)bind_a_product_column(right, b, j);
                              new (&kept[j]) stan::math::var_value<double>(product_of_a_row_and_column(left, right));
                        }
                        ac::operand of_the_row;
                        of_the_row.kind = ac::small_vars;
                        of_the_row.vars = kept;
                        of_the_row.rows = columns_of_the_result;
                        of_the_row.leading = columns_of_the_result;
                        ac::hold_a_vector(result, of_the_row, columns_of_the_result);
                        return result;
                  }
            }
            //// (the 1 x cols product made whole is a container made during sampling, whatever its size: stopped by
            ////  name whenever this route runs)
            ac::never_run_unchunked("a row times a matrix of vars, the product row made whole",
                                    static_cast<long>(b.cols()));
            // result.resize(1, b.cols());
            // for (long j = 0; j < b.cols(); j++) {
            //       ac::operand right;
            //       (void)bind_a_product_column(right, b, j);
            //       result.coeffRef(0, j) = product_of_a_row_and_column(left, right);
            // }
      } else {
            //// (a small matrix of vars times a matrix of vars of many columns: in rows)
            if constexpr (std::is_same<L, ac::var_matrix>::value
                          && std::is_same<std::decay_t<B>, ac::var_matrix>::value
                          && std::is_same<Result, ac::var_matrix>::value) {
                  if (!ac::rows_are_cut(a.rows())) {
                        auto& storage = reinterpret_cast<ac::var_matrix_storage&>(result);
                        storage.nico_wait_in_rows(a.rows(), b.cols());
                        for (long i = 0; i < a.rows(); i++) {
                              ac::operand sum;
                              sum.rows = b.cols();
                              if (a.cols() > 0) {
                                    auto get_col = [&](const long h) -> ac::operand {
                                          return ac::matrix_slice(b, h, true);
                                    };
                                    auto get_val = [&](const long h) -> ac::operand {
                                          ac::operand v;
                                          (void)ac::bind(v, a.coeff(i, h));
                                          v.object = nullptr;
                                          return v;
                                    };
                                    sum.kind = ac::held_operation;
                                    sum.operation = held_connect_linear_comb_blocked(
                                        get_col, get_val, a.cols(), b.cols());
                              }
                              if (a.cols() == 0) {
                                    const ac::operand zero;
                                    sum.kind = ac::held_operation;
                                    sum.operation = ac::connect_two_operands(zero, zero, b.cols(), true);
                              }
                              storage.nico_hold_the_row(i, static_cast<std::uintptr_t>(sum.operation + 1));
                        }
                        return result;
                  }
            }
            if constexpr (std::is_same<Result, ac::var_matrix>::value) {
                  reinterpret_cast<ac::var_matrix_storage&>(result).nico_wait(a.rows(), b.cols());
            }
            for (long j = 0; j < b.cols(); j++) {
                  ac::operand right;
                  (void)bind_a_product_column(right, b, j);
                  ac::operand sum;
                  sum.rows = a.rows();
                  if (a.cols() > 0) {
                        if constexpr (mul_name == ::nico::chunked_var::call::of_multiply) {
                              auto get_col = [&](const long h) -> ac::operand {
                                    ac::operand left;
                                    (void)bind_a_product_column(left, a, h);
                                    return left;
                              };
                              auto get_val = [&](const long h) -> ac::operand {
                                    return ac::select_a_feature(right, h);
                              };
                              sum.kind = ac::held_operation;
                              sum.operation = held_connect_linear_comb_blocked(
                                  get_col, get_val, a.cols(), a.rows());
                        } else {
                              for (long h = 0; h < a.cols(); h++) {
                                    ac::operand left;
                                    (void)bind_a_product_column(left, a, h);
                                    const ac::operand coefficient = ac::select_a_feature(right, h);
                                    const long product = ac::connect_two_operands(left, coefficient, a.rows(), true, mul_name);
                                    ac::operand term;
                                    term.kind = ac::held_operation;
                                    term.operation = product;
                                    term.rows = a.rows();
                                    if (h == 0) {
                                          sum = term;
                                    } else {
                                          sum.operation = ac::connect_two_operands(sum, term, a.rows(), false);
                                    }
                              }
                        }
                  }
                  if (a.cols() == 0) {
                        ac::operand zero;
                        sum.kind = ac::held_operation;
                        sum.operation = ac::connect_two_operands(zero, zero, a.rows(), true);
                  }
                  if constexpr (std::is_same<Result, ac::var_matrix>::value) {
                        auto& storage = reinterpret_cast<ac::var_matrix_storage&>(result);
                        storage.nico_hold_the_column(j, sum.operation + 1);
                  } else {
                        ac::storage_of(result).nico_hold(sum.operation + 1, a.rows());
                  }
            }
      }
      return result;
      }

}

//// Unified chunked matrix products (zero containers of min(49, chunk_size) elements or more):
//// (1) wide(K,N) * tall(N,M) contracted cut-inner product across all var/double combinations (K<=48, M<=48)
//// (2) small(M,K) * wide_row_held(K,N) for ANY row-held var_matrix (not just raw nuisance reads) & double left
//// (3) tall/wide outer products col_vec * row_vec across var*var, var*double, double*var
template <typename T>
struct held_is_var_dense_eigen
    : std::integral_constant<bool,
                             std::is_same<std::decay_t<T>, ::nico::auto_chunking::var_matrix>::value
                                 || std::is_same<std::decay_t<T>, ::nico::auto_chunking::var_vector>::value
                                 || std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, 1, -1>>::value> {};

template <typename T, typename = void>
struct held_is_direct_double_matrix : std::false_type {};
template <typename T>
struct held_is_direct_double_matrix<
    T,
    std::enable_if_t<stan::is_eigen<std::decay_t<T>>::value
                     && std::is_same<stan::value_type_t<std::decay_t<T>>, double>::value
                     && (std::decay_t<T>::RowsAtCompileTime == -1)
                     && (std::decay_t<T>::ColsAtCompileTime == -1)
                     && !std::decay_t<T>::IsRowMajor
                     && ::nico::auto_chunking::has_direct_access<std::decay_t<T>>::value
                     && (std::decay_t<T>::InnerStrideAtCompileTime == 1)>> : std::true_type {};

template <typename T, typename = void>
struct held_is_direct_double_vector : std::false_type {};
template <typename T>
struct held_is_direct_double_vector<
    T,
    std::enable_if_t<stan::is_eigen<std::decay_t<T>>::value
                     && std::is_same<stan::value_type_t<std::decay_t<T>>, double>::value
                     && ((std::decay_t<T>::RowsAtCompileTime == 1 && std::decay_t<T>::ColsAtCompileTime == -1)
                         || (std::decay_t<T>::RowsAtCompileTime == -1 && std::decay_t<T>::ColsAtCompileTime == 1))
                     && ::nico::auto_chunking::has_direct_access<std::decay_t<T>>::value
                     && (std::decay_t<T>::InnerStrideAtCompileTime == 1)>> : std::true_type {};

template <typename T>
struct held_is_double_dense_eigen
    : std::integral_constant<bool,
                             held_is_direct_double_matrix<T>::value
                                 || held_is_direct_double_vector<T>::value> {};

template <typename T>
struct held_is_double_eigen
    : std::integral_constant<bool,
                             stan::is_eigen<std::decay_t<T>>::value
                                 && std::is_same<stan::value_type_t<std::decay_t<T>>, double>::value> {};

template <typename T>
struct held_is_contracted_left
    : std::integral_constant<bool,
                             std::is_same<std::decay_t<T>, ::nico::auto_chunking::var_matrix>::value
                                 || std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, 1, -1>>::value
                                 || held_is_double_eigen<T>::value> {};

template <typename T>
struct held_is_contracted_right
    : std::integral_constant<bool,
                             std::is_same<std::decay_t<T>, ::nico::auto_chunking::var_matrix>::value
                                 || std::is_same<std::decay_t<T>, ::nico::auto_chunking::var_vector>::value
                                 || held_is_double_eigen<T>::value> {};

template <typename A>
inline bool held_bind_wide_row(::nico::auto_chunking::operand& out,
                                 const A& a,
                                 const long i) {

      namespace ac = ::nico::auto_chunking;
      using T = std::decay_t<A>;
      out = ac::operand();
      if constexpr (std::is_same<T, ac::var_matrix>::value) {
            const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(a);
            if (ac::is_gp_tagged_storage(st)) return false;
            if (st.nico_in_rows()) {
                  out = ac::matrix_slice(a, i, true);
                  if (out.kind == ac::held_operation) {
                        ac::operation_is_shared(static_cast<std::uintptr_t>(out.operation + 1));
                        ac::bind_a_read_of_the_nuisance_block(out);
                  }
                  return true;
            }
            if (st.nico_in_columns()) return false;
            out.kind = ac::rows_are_cut(a.cols()) ? ac::cut_vars : ac::small_vars;
            out.vars = a.data() + i;
            ac::a_pointer_is_bound(out.vars);
            out.rows = a.cols();
            out.leading = a.cols();
            out.stride = a.rows();
            ac::keep_slice_vars_on_arena_if_local(out);
            return true;
      } else if constexpr (std::is_same<T, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            if (i != 0) return false;
            if (!bind_a_product_row(out, a)) return false;
            if (out.kind == ac::held_operation) {
                  ac::operation_is_shared(static_cast<std::uintptr_t>(out.operation + 1));
                  ac::bind_a_read_of_the_nuisance_block(out);
            }
            return true;
      } else if constexpr (held_is_direct_double_matrix<T>::value) {
            out.kind = ac::rows_are_cut(a.cols()) ? ac::cut_numbers : ac::small_numbers;
            out.numbers = a.data() + i;
            out.rows = a.cols();
            out.leading = a.cols();
            out.stride = a.outerStride();
            ac::keep_slice_numbers_on_arena_if_local(out, a);
            return true;
      } else if constexpr (held_is_direct_double_vector<T>::value && T::RowsAtCompileTime == 1) {
            if (i != 0) return false;
            out.kind = ac::rows_are_cut(a.cols()) ? ac::cut_numbers : ac::small_numbers;
            out.numbers = a.data();
            out.rows = a.cols();
            out.leading = a.cols();
            out.stride = 1;
            ac::keep_slice_numbers_on_arena_if_local(out, a);
            return true;
      } else if constexpr (held_is_double_eigen<T>::value) {
            const long N = static_cast<long>(a.cols());
            double* kept = ac::numbers_kept_for_a_read(N);
            const auto copy_row = [&](const long first, const long n) {
                  for (long c = first; c < first + n; c++) kept[c] = a.coeff(i, c);
            };
            ac::for_each_chunk(N, copy_row);
            out.kind = ac::rows_are_cut(N) ? ac::cut_numbers : ac::small_numbers;
            out.numbers = kept;
            out.rows = N;
            out.leading = N;
            out.stride = 1;
            return true;
      } else {
            return false;
      }

}

template <typename B>
inline bool held_bind_tall_col(::nico::auto_chunking::operand& out,
                                 const B& b,
                                 const long j) {

      namespace ac = ::nico::auto_chunking;
      using T = std::decay_t<B>;
      out = ac::operand();
      if constexpr (std::is_same<T, ac::var_matrix>::value) {
            const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(b);
            if (ac::is_gp_tagged_storage(st) || st.nico_in_rows()) return false;
            if (st.nico_in_columns()) {
                  out = ac::matrix_slice(b, j, false);
                  if (out.kind == ac::held_operation) {
                        ac::operation_is_shared(static_cast<std::uintptr_t>(out.operation + 1));
                        ac::bind_a_read_of_the_nuisance_block(out);
                  }
                  return true;
            }
            out.kind = ac::rows_are_cut(b.rows()) ? ac::cut_vars : ac::small_vars;
            out.vars = b.data() + j * b.rows();
            ac::a_pointer_is_bound(out.vars);
            out.rows = b.rows();
            out.leading = b.rows();
            out.stride = 1;
            ac::keep_slice_vars_on_arena_if_local(out);
            return true;
      } else if constexpr (std::is_same<T, ac::var_vector>::value) {
            if (j != 0) return false;
            if (!bind_a_product_column(out, b, 0)) return false;
            if (out.kind == ac::held_operation) {
                  ac::operation_is_shared(static_cast<std::uintptr_t>(out.operation + 1));
                  ac::bind_a_read_of_the_nuisance_block(out);
            }
            return true;
      } else if constexpr (held_is_direct_double_matrix<T>::value) {
            out.kind = ac::rows_are_cut(b.rows()) ? ac::cut_numbers : ac::small_numbers;
            out.numbers = b.data() + j * b.outerStride();
            out.rows = b.rows();
            out.leading = b.rows();
            out.stride = 1;
            ac::keep_slice_numbers_on_arena_if_local(out, b);
            return true;
      } else if constexpr (held_is_direct_double_vector<T>::value && T::ColsAtCompileTime == 1) {
            if (j != 0) return false;
            out.kind = ac::rows_are_cut(b.rows()) ? ac::cut_numbers : ac::small_numbers;
            out.numbers = b.data();
            out.rows = b.rows();
            out.leading = b.rows();
            out.stride = 1;
            ac::keep_slice_numbers_on_arena_if_local(out, b);
            return true;
      } else if constexpr (held_is_double_eigen<T>::value) {
            const long N = static_cast<long>(b.rows());
            double* kept = ac::numbers_kept_for_a_read(N);
            const auto copy_col = [&](const long first, const long n) {
                  for (long r = first; r < first + n; r++) kept[r] = b.coeff(r, j);
            };
            ac::for_each_chunk(N, copy_col);
            out.kind = ac::rows_are_cut(N) ? ac::cut_numbers : ac::small_numbers;
            out.numbers = kept;
            out.rows = N;
            out.leading = N;
            out.stride = 1;
            return true;
      } else {
            return false;
      }

}

template <typename Plain, typename A, typename B>
inline bool held_contracted_is_taken(const A& a,
                                       const B& b) {

      namespace ac = ::nico::auto_chunking;
      if constexpr (!held_is_contracted_left<A>::value || !held_is_contracted_right<B>::value
                    || !(held_is_var_dense_eigen<A>::value || held_is_var_dense_eigen<B>::value)
                    || !(std::is_same<Plain, stan::math::var>::value
                         || std::is_same<Plain, ac::var_vector>::value
                         || std::is_same<Plain, Eigen::Matrix<stan::math::var, 1, -1>>::value
                         || std::is_same<Plain, ac::var_matrix>::value)) {
            return false;
      } else {
            if (ac::chunking_is_on() == false || ac::state_of_this_thread().inside != 0
                || ac::evaluation_runs() == false) {
                  return false;
            }
            const long K = static_cast<long>(a.rows());
            const long N = static_cast<long>(a.cols());
            const long M = static_cast<long>(b.cols());
            const bool any_held = product_operand_is_held_storage(a) || product_operand_is_held_storage(b);
            if (N != static_cast<long>(b.rows()) || !ac::rows_are_cut(N)
                || K < 1 || M < 1) {
                  return false;
            }
            if (!ac::bigger_than_min_of_50_and_chunk_size(N * std::max(K, M)) && !any_held) {
                  return false;
            }
            if constexpr (std::is_same<Plain, stan::math::var>::value) {
                  if (K != 1 || M != 1) return false;
            } else if constexpr (std::is_same<Plain, ac::var_vector>::value) {
                  if (M != 1) return false;
            } else if constexpr (std::is_same<Plain, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
                  if (K != 1) return false;
            }
            if constexpr (std::is_same<std::decay_t<A>, ac::var_matrix>::value) {
                  const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(a);
                  if (ac::is_gp_tagged_storage(st) || st.nico_in_columns()) return false;
            }
            if constexpr (std::is_same<std::decay_t<B>, ac::var_matrix>::value) {
                  const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(b);
                  if (ac::is_gp_tagged_storage(st) || st.nico_in_rows()) return false;
            }
            return true;
      }

}

template <typename Plain, typename A, typename B>
inline Plain held_contracted_taken(const A& a,
                                     const B& b) {

      namespace ac = ::nico::auto_chunking;
      stan::math::check_multiplicable("multiply", "A", a, "B", b);
      const long K = static_cast<long>(a.rows());
      const long M = static_cast<long>(b.cols());
      if constexpr (std::is_same<Plain, stan::math::var>::value) {
            ac::operand r0, c0;
            (void)held_bind_wide_row(r0, a, 0);
            (void)held_bind_tall_col(c0, b, 0);
            return product_of_a_row_and_column(r0, c0);
      } else if constexpr (std::is_same<Plain, ac::var_vector>::value) {
            ac::operand c0;
            (void)held_bind_tall_col(c0, b, 0);
            if (ac::bigger_than_min_of_50_and_chunk_size(K)) {
                  Plain out;
                  ac::storage_of(out).nico_wait(K);
                  long op_k = -1;
                  ac::written_elements_overlay* ov = ac::acquire_written_overlay(out, op_k);
                  for (long i = 0; i < K; i++) {
                        ac::operand ri;
                        (void)held_bind_wide_row(ri, a, i);
                        ac::written_overlay_set_scalar(*ov, i, product_of_a_row_and_column(ri, c0));
                  }
                  ov->all_written = true;
                  return out;
            }
            Plain out(K);
            for (long i = 0; i < K; i++) {
                  ac::operand ri;
                  (void)held_bind_wide_row(ri, a, i);
                  out.coeffRef(i) = product_of_a_row_and_column(ri, c0);
            }
            return out;
      } else if constexpr (std::is_same<Plain, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            ac::operand r0;
            (void)held_bind_wide_row(r0, a, 0);
            if (ac::bigger_than_min_of_50_and_chunk_size(M)) {
                  Plain out;
                  using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
                  reinterpret_cast<row_storage&>(out).nico_wait(M);
                  long op_k = -1;
                  ac::written_elements_overlay* ov = ac::acquire_written_overlay(out, op_k);
                  for (long j = 0; j < M; j++) {
                        ac::operand cj;
                        (void)held_bind_tall_col(cj, b, j);
                        ac::written_overlay_set_scalar(*ov, j, product_of_a_row_and_column(r0, cj));
                  }
                  ov->all_written = true;
                  return out;
            }
            Plain out(1, M);
            for (long j = 0; j < M; j++) {
                  ac::operand cj;
                  (void)held_bind_tall_col(cj, b, j);
                  out.coeffRef(0, j) = product_of_a_row_and_column(r0, cj);
            }
            return out;
      } else {
            if (ac::rows_are_cut(K) || (ac::bigger_than_min_of_50_and_chunk_size(K * M) && K >= M)) {
                  Plain out;
                  auto& sout = reinterpret_cast<ac::var_matrix_storage&>(out);
                  sout.nico_wait(K, M);
                  ac::written_elements_overlay** col_ovs
                      = static_cast<ac::written_elements_overlay**>(ac::bytes_on_the_arena(
                          static_cast<std::size_t>(M) * sizeof(ac::written_elements_overlay*)));
                  for (long j = 0; j < M; j++) {
                        ac::var_vector col_v;
                        ac::storage_of(col_v).nico_wait(K);
                        long op_k = -1;
                        col_ovs[j] = ac::acquire_written_overlay(col_v, op_k);
                        const std::uintptr_t op_num = static_cast<std::uintptr_t>(op_k + 1);
                        ac::operation_is_shared(op_num);
                        sout.nico_hold_the_column(j, op_num);
                  }
                  for (long i = 0; i < K; i++) {
                        ac::operand ri;
                        (void)held_bind_wide_row(ri, a, i);
                        for (long j = 0; j < M; j++) {
                              ac::operand cj;
                              (void)held_bind_tall_col(cj, b, j);
                              ac::written_overlay_set_scalar(
                                  *col_ovs[j], i, product_of_a_row_and_column(ri, cj));
                        }
                  }
                  for (long j = 0; j < M; j++) col_ovs[j]->all_written = true;
                  return out;
            }
            if (ac::rows_are_cut(M) || ac::bigger_than_min_of_50_and_chunk_size(K * M)) {
                  Plain out;
                  auto& sout = reinterpret_cast<ac::var_matrix_storage&>(out);
                  sout.nico_wait_in_rows(K, M);
                  using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
                  //// (the row's handle: the chain's object made once, waiting for its M elements in an overlay, no
                  ////  element of its own; let go by nico_wait(0) after the last row, as its destructor did)
                  Eigen::Matrix<stan::math::var, 1, -1>& row_v
                      = ::nico::made_once_per_chain::object_made_once<
                          Eigen::Matrix<stan::math::var, 1, -1>, std::integral_constant<long, 2611240111L>>();
                  for (long i = 0; i < K; i++) {
                        ac::operand ri;
                        (void)held_bind_wide_row(ri, a, i);
                        // Eigen::Matrix<stan::math::var, 1, -1> row_v;
                        reinterpret_cast<row_storage&>(row_v).nico_wait(M);
                        long op_k = -1;
                        ac::written_elements_overlay* ov = ac::acquire_written_overlay(row_v, op_k);
                        for (long j = 0; j < M; j++) {
                              ac::operand cj;
                              (void)held_bind_tall_col(cj, b, j);
                              ac::written_overlay_set_scalar(
                                  *ov, j, product_of_a_row_and_column(ri, cj));
                        }
                        ov->all_written = true;
                        const std::uintptr_t op_num = static_cast<std::uintptr_t>(op_k + 1);
                        ac::operation_is_shared(op_num);
                        sout.nico_hold_the_row(i, op_num);
                  }
                  reinterpret_cast<row_storage&>(row_v).nico_wait(0);
                  return out;
            }
            Plain out(K, M);
            for (long i = 0; i < K; i++) {
                  ac::operand ri;
                  (void)held_bind_wide_row(ri, a, i);
                  for (long j = 0; j < M; j++) {
                        ac::operand cj;
                        (void)held_bind_tall_col(cj, b, j);
                        out.coeffRef(i, j) = product_of_a_row_and_column(ri, cj);
                  }
            }
            return out;
      }

}

template <typename B>
inline ::nico::auto_chunking::operand held_bind_dbl_row_i(const B& b, const long h) {

      namespace ac = ::nico::auto_chunking;
      using TB = std::decay_t<B>;
      const long N = static_cast<long>(b.cols());
      ac::operand s;
      s.rows = N;
      s.cols = 1;
      s.leading = N;
      s.kind = ac::rows_are_cut(N) ? ac::cut_numbers : ac::small_numbers;
      constexpr bool direct
          = (static_cast<unsigned>(Eigen::internal::traits<TB>::Flags) & Eigen::DirectAccessBit) != 0;
      if constexpr (direct) {
            if (b.innerStride() == 1) {
                  if constexpr (TB::IsRowMajor) {
                        s.numbers = b.data() + h * static_cast<long>(b.outerStride());
                        s.stride = 1;
                        ac::keep_slice_numbers_on_arena_if_local(s, b);
                        return s;
                  } else {
                        s.numbers = b.data() + h;
                        s.stride = (N > 1) ? static_cast<long>(b.outerStride()) : 1;
                        ac::keep_slice_numbers_on_arena_if_local(s, b);
                        return s;
                  }
            }
      }
      double* kept = ac::numbers_kept_for_a_read(N);
      const auto copy_row = [&](const long first_c, const long n_c) {
            for (long j = first_c; j < first_c + n_c; j++) kept[j] = b.coeff(h, j);
      };
      ac::for_each_chunk(N, copy_row);
      s.numbers = kept;
      s.stride = 1;
      return s;

}


template <typename Plain, typename A, typename B>
inline bool held_small_left_wide_right_is_taken(const A& a,
                                                  const B& b) {

      namespace ac = ::nico::auto_chunking;
      using TA = std::decay_t<A>;
      using TB = std::decay_t<B>;
      constexpr bool b_is_var_mat = std::is_same<TB, ac::var_matrix>::value;
      constexpr bool b_is_dbl_eig = held_is_double_eigen<TB>::value;
      if constexpr (!(b_is_var_mat || (b_is_dbl_eig && held_is_var_dense_eigen<TA>::value))
                    || !held_is_contracted_left<A>::value
                    || !(std::is_same<Plain, ac::var_matrix>::value
                         || std::is_same<Plain, Eigen::Matrix<stan::math::var, 1, -1>>::value)) {
            return false;
      } else {
            if (ac::chunking_is_on() == false || ac::state_of_this_thread().inside != 0
                || ac::evaluation_runs() == false) {
                  return false;
            }
            if constexpr (b_is_var_mat) {
                  const auto& b_st = reinterpret_cast<const ac::var_matrix_storage&>(b);
                  if (!b_st.nico_in_rows() || ac::is_gp_tagged_storage(b_st)) return false;
            }
            const long M = static_cast<long>(a.rows());
            const long K = static_cast<long>(a.cols());
            const long N = static_cast<long>(b.cols());
            if (K != static_cast<long>(b.rows()) || !ac::rows_are_cut(N)
                || M < 1 || K < 1) {
                  return false;
            }
            if constexpr (!b_is_var_mat) {
                  if (M >= N || K >= N) return false;
                  if (!ac::bigger_than_min_of_50_and_chunk_size(N * std::max(K, M)) && !product_operand_is_held_storage(a)) return false;
            }
            if constexpr (std::is_same<Plain, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
                  if (M != 1) return false;
            }
            return true;
      }

}

template <typename Plain, typename A, typename B>
inline Plain held_small_left_wide_right_taken(const A& a,
                                                const B& b) {

      namespace ac = ::nico::auto_chunking;
      using TA = std::decay_t<A>;
      using TB = std::decay_t<B>;
      constexpr bool b_is_var_mat = std::is_same<TB, ac::var_matrix>::value;
      constexpr bool b_is_dbl_eig = held_is_double_eigen<TB>::value;
      if constexpr (!(b_is_var_mat || (b_is_dbl_eig && held_is_var_dense_eigen<TA>::value))
                    || !held_is_contracted_left<A>::value
                    || !(std::is_same<Plain, ac::var_matrix>::value
                         || std::is_same<Plain, Eigen::Matrix<stan::math::var, 1, -1>>::value)) {
            return Plain{};
      } else {
      stan::math::check_multiplicable("multiply", "A", a, "B", b);
      const long M = static_cast<long>(a.rows());
      const long K = static_cast<long>(a.cols());
      const long N = static_cast<long>(b.cols());
      double* kept_b = nullptr;
      if constexpr (b_is_var_mat) {
            for (long h = 0; h < K; h++) {
                  ac::operand bh = ac::matrix_slice(b, h, true);
                  if (bh.kind == ac::held_operation) {
                        ac::operation_is_shared(static_cast<std::uintptr_t>(bh.operation + 1));
                        ac::bind_a_read_of_the_nuisance_block(bh);
                  }
            }
      } else {
            constexpr bool direct
                = (static_cast<unsigned>(Eigen::internal::traits<TB>::Flags) & Eigen::DirectAccessBit) != 0;
            if (!(direct && b.innerStride() == 1)) {
                  kept_b = ac::numbers_kept_for_a_read(K * N);
                  for (long h = 0; h < K; h++) {
                        double* const dst = kept_b + h * N;
                        const auto copy_row = [&](const long first_c, const long n_c) {
                              for (long j = first_c; j < first_c + n_c; j++) dst[j] = b.coeff(h, j);
                        };
                        ac::for_each_chunk(N, copy_row);
                  }
            }
      }
      auto get_b_row = [&](const long h) -> ac::operand {
            if constexpr (b_is_var_mat) {
                  ac::operand bh = ac::matrix_slice(b, h, true);
                  if (bh.kind == ac::held_operation) {
                        ac::bind_a_read_of_the_nuisance_block(bh);
                  }
                  return bh;
            } else {
                  if (kept_b != nullptr) {
                        ac::operand s;
                        s.rows = N;
                        s.cols = 1;
                        s.leading = N;
                        s.kind = ac::rows_are_cut(N) ? ac::cut_numbers : ac::small_numbers;
                        s.numbers = kept_b + h * N;
                        s.stride = 1;
                        return s;
                  }
                  return held_bind_dbl_row_i(b, h);
            }
      };
      Plain result;
      if constexpr (std::is_same<Plain, ac::var_matrix>::value) {
            reinterpret_cast<ac::var_matrix_storage&>(result).nico_wait_in_rows(M, N);
      }
      for (long i = 0; i < M; i++) {
            ac::operand arow_held;
            bool a_is_row_held = false;
            bool a_is_col_held = false;
            if constexpr (std::is_same<TA, ac::var_matrix>::value) {
                  const auto& a_st = reinterpret_cast<const ac::var_matrix_storage&>(a);
                  if (a_st.nico_in_rows() && !ac::is_gp_tagged_storage(a_st)) {
                        a_is_row_held = true;
                        arow_held = ac::matrix_slice(a, i, true);
                  } else if (a_st.nico_in_columns() && !ac::is_gp_tagged_storage(a_st)) {
                        a_is_col_held = true;
                  }
            }
            auto get_a_val = [&](const long h) -> ac::operand {
                  if constexpr (std::is_same<TA, ac::var_matrix>::value) {
                        if (a_is_row_held) {
                              return ac::select_a_feature(arow_held, h);
                        } else if (a_is_col_held) {
                              ac::operand acol = ac::matrix_slice(a, h, false);
                              return ac::select_a_feature(acol, i);
                        } else {
                              ac::operand v;
                              (void)ac::bind(v, a.coeff(i, h));
                              v.object = nullptr;
                              return v;
                        }
                  } else if constexpr (std::is_same<TA, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
                        ac::operand v;
                        const stan::math::var av = ac::element_of_a_connected_row(a, h);
                        (void)ac::bind(v, av);
                        v.object = nullptr;
                        return v;
                  } else if constexpr (std::is_same<TA, ac::var_vector>::value) {
                        ac::operand v;
                        const stan::math::var av = ac::element_of_a_held_vector(a, i);
                        (void)ac::bind(v, av);
                        v.object = nullptr;
                        return v;
                  } else {
                        ac::operand v;
                        v.kind = ac::one_number;
                        v.number = a.coeff(i, h);
                        v.rows = 1;
                        return v;
                  }
            };
            const long op_k = held_connect_linear_comb_blocked(get_b_row, get_a_val, K, N);
            if constexpr (std::is_same<Plain, ac::var_matrix>::value) {
                  reinterpret_cast<ac::var_matrix_storage&>(result).nico_hold_the_row(
                      i, static_cast<std::uintptr_t>(op_k + 1));
            } else {
                  ac::operand out_op;
                  out_op.kind = ac::held_operation;
                  out_op.operation = op_k;
                  out_op.rows = N;
                  ac::hold_a_vector(result, out_op, N);
            }
      }
      return result;
      }

}

template <typename Plain, typename A, typename B>
inline bool held_outer_product_is_taken(const A& a,
                                          const B& b) {

      namespace ac = ::nico::auto_chunking;
      using TA = std::decay_t<A>;
      using TB = std::decay_t<B>;
      if constexpr (std::is_same<Plain, ac::var_matrix>::value == false
                    || (std::is_same<TA, ac::var_vector>::value
                        || (held_is_double_eigen<TA>::value && TA::ColsAtCompileTime == 1)) == false
                    || (std::is_same<TB, Eigen::Matrix<stan::math::var, 1, -1>>::value
                        || (held_is_double_eigen<TB>::value && TB::RowsAtCompileTime == 1)) == false
                    || (held_is_var_dense_eigen<TA>::value || held_is_var_dense_eigen<TB>::value) == false) {
            return false;
      } else {
            if (ac::chunking_is_on() == false || ac::state_of_this_thread().inside != 0
                || ac::evaluation_runs() == false) {
                  return false;
            }
            const long R = static_cast<long>(a.rows());
            const long C = static_cast<long>(b.cols());
            if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R) * C) == false
                && product_operand_is_held_storage(a) == false
                && product_operand_is_held_storage(b) == false) {
                  return false;
            }
            const bool tall = ac::rows_are_cut(R) && C >= 1 && C <= R;
            const bool wide = ac::rows_are_cut(C) && R >= 1 && R < C;
            return tall || wide;
      }

}

template <typename Plain, ::nico::chunked_var::call mul_name = ::nico::chunked_var::call::of_multiply, typename A, typename B>
inline Plain held_outer_product_taken(const A& a,
                                        const B& b) {

      namespace ac = ::nico::auto_chunking;
      using TA = std::decay_t<A>;
      using TB = std::decay_t<B>;
      if constexpr (std::is_same<Plain, ac::var_matrix>::value == false
                    || (std::is_same<TA, ac::var_vector>::value
                        || (held_is_double_eigen<TA>::value && TA::ColsAtCompileTime == 1)) == false
                    || (std::is_same<TB, Eigen::Matrix<stan::math::var, 1, -1>>::value
                        || (held_is_double_eigen<TB>::value && TB::RowsAtCompileTime == 1)) == false
                    || (held_is_var_dense_eigen<TA>::value || held_is_var_dense_eigen<TB>::value) == false) {
            return Plain{};
      } else {
      stan::math::check_multiplicable("multiply", "A", a, "B", b);
      const long R = static_cast<long>(a.rows());
      const long C = static_cast<long>(b.cols());
      Plain result;
      auto& st = reinterpret_cast<ac::var_matrix_storage&>(result);
      if (ac::rows_are_cut(R) && C <= R) {
            ac::operand col_op;
            (void)held_bind_tall_col(col_op, a, 0);
            st.nico_wait(R, C);
            for (long j = 0; j < C; j++) {
                  ac::operand sj;
                  if constexpr (held_is_double_eigen<TB>::value) {
                        sj.kind = ac::one_number;
                        sj.number = b.coeff(0, j);
                        sj.rows = 1;
                  } else {
                        const stan::math::var bj = ac::element_of_a_connected_row(b, j);
                        (void)ac::bind(sj, bj);
                        sj.object = nullptr;
                  }
                  const long op_j = ac::connect_two_operands(col_op, sj, R, true, mul_name);
                  st.nico_hold_the_column(j, static_cast<std::uintptr_t>(op_j + 1));
            }
            return result;
      }
      ac::operand row_op;
      (void)held_bind_wide_row(row_op, b, 0);
      st.nico_wait_in_rows(R, C);
      for (long i = 0; i < R; i++) {
            ac::operand si;
            if constexpr (held_is_double_eigen<TA>::value) {
                  si.kind = ac::one_number;
                  si.number = a.coeff(i, 0);
                  si.rows = 1;
            } else {
                  const stan::math::var ai = ac::element_of_a_held_vector(a, i);
                  (void)ac::bind(si, ai);
                  si.object = nullptr;
            }
            const long op_i = ac::connect_two_operands(si, row_op, C, true, mul_name);
            st.nico_hold_the_row(i, static_cast<std::uintptr_t>(op_i + 1));
      }
      return result;
      }

}

template <typename Plain, typename A, typename B>
inline bool held_tall_double_expr_times_var_is_taken(const A& a,
                                                       const B& b) {

      namespace ac = ::nico::auto_chunking;
      using TA = std::decay_t<A>;
      using TB = std::decay_t<B>;
      if constexpr (!stan::is_eigen<TA>::value
                    || !std::is_same<stan::value_type_t<TA>, double>::value
                    || !(std::is_same<TB, ac::var_matrix>::value
                         || std::is_same<TB, ac::var_vector>::value)
                    || !(std::is_same<Plain, ac::var_matrix>::value
                         || std::is_same<Plain, ac::var_vector>::value)) {
            return false;
      } else {
            if (ac::chunking_is_on() == false || ac::state_of_this_thread().inside != 0
                || ac::evaluation_runs() == false) {
                  return false;
            }
            const long R = static_cast<long>(a.rows());
            const long K = static_cast<long>(a.cols());
            const long M = static_cast<long>(b.cols());
            if (K != static_cast<long>(b.rows()) || !ac::rows_are_cut(R)
                || K < 1 || M < 1 || K >= R || M > R) {
                  return false;
            }
            if (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) && !product_operand_is_held_storage(b)) return false;
            if constexpr (std::is_same<Plain, ac::var_vector>::value) {
                  if (M != 1) return false;
            }
            return true;
      }

}

template <typename Plain, typename A, typename B>
inline Plain held_tall_double_expr_times_var_taken(const A& a,
                                                     const B& b) {

      namespace ac = ::nico::auto_chunking;
      using TA = std::decay_t<A>;
      using TB = std::decay_t<B>;
      if constexpr (!stan::is_eigen<TA>::value
                    || !std::is_same<stan::value_type_t<TA>, double>::value
                    || !(std::is_same<TB, ac::var_matrix>::value
                         || std::is_same<TB, ac::var_vector>::value)
                    || !(std::is_same<Plain, ac::var_matrix>::value
                         || std::is_same<Plain, ac::var_vector>::value)) {
            return Plain{};
      } else {
      stan::math::check_multiplicable("multiply", "A", a, "B", b);
      const long R = static_cast<long>(a.rows());
      const long K = static_cast<long>(a.cols());
      const long M = static_cast<long>(b.cols());
      double* kept = ac::numbers_kept_for_a_read(R * K);
      for (long h = 0; h < K; h++) {
            const auto copy_col = [&](const long first, const long n) {
                  for (long i = first; i < first + n; i++) kept[h * R + i] = a.coeff(i, h);
            };
            ac::for_each_chunk(R, copy_col);
      }
      auto get_a_col = [&](const long h) -> ac::operand {
            ac::operand c;
            c.kind = ac::cut_numbers;
            c.numbers = kept + h * R;
            c.rows = R;
            c.leading = R;
            c.stride = 1;
            return c;
      };
      Plain result;
      if constexpr (std::is_same<Plain, ac::var_matrix>::value) {
            reinterpret_cast<ac::var_matrix_storage&>(result).nico_wait(R, M);
      }
      for (long j = 0; j < M; j++) {
            ac::operand bcol;
            (void)bind_a_product_column(bcol, b, j);
            auto get_b_val = [&](const long h) -> ac::operand {
                  return ac::select_a_feature(bcol, h);
            };
            const long op_j = held_connect_linear_comb_blocked(get_a_col, get_b_val, K, R);
            if constexpr (std::is_same<Plain, ac::var_matrix>::value) {
                  reinterpret_cast<ac::var_matrix_storage&>(result).nico_hold_the_column(
                      j, static_cast<std::uintptr_t>(op_j + 1));
            } else {
                  ac::storage_of(result).nico_hold(static_cast<std::uintptr_t>(op_j + 1), R);
            }
      }
      return result;
      }

}

template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_held_trace_quad_form : std::false_type {};
template <typename A, typename B>
struct call_is_held_trace_quad_form<stan::math::var, ::nico::chunked_var::call::of_trace_quad_form, A, B>
    : std::integral_constant<bool,
          (std::is_same<std::decay_t<A>, ::nico::auto_chunking::var_matrix>::value
           || held_is_double_eigen<std::decay_t<A>>::value)
          && std::is_same<std::decay_t<B>, ::nico::auto_chunking::var_matrix>::value> {};

template <typename A, typename B>
inline bool held_trace_quad_form_is_taken(const A& a, const B& b) {

      //// (cut TQ1: stock's trace_quad_form of a matrix of vars is one vari, value B.cwiseProduct(A * B).sum() and its
      ////  two chain lines; this route's product node and dots of rows are another chain, so the call goes to Stan's own
      ////  trace_quad_form and its chunked file, which reads a held B (cut TQ2))
      (void)a;
      (void)b;
      return false;
#if 0
      namespace ac = ::nico::auto_chunking;
      if (!ac::more_than_one_chunk() || ac::state_of_this_thread().inside != 0
          || !ac::evaluation_runs()) {
            return false;
      }
      const auto& b_st = reinterpret_cast<const ac::var_matrix_storage&>(b);
      if (!b_st.nico_in_rows() || ac::is_gp_tagged_storage(b_st)) return false;
      const long K = static_cast<long>(b.rows());
      const long N = static_cast<long>(b.cols());
      if (static_cast<long>(a.rows()) != K || static_cast<long>(a.cols()) != K
          || !ac::rows_are_cut(N) || K < 1 || K >= N) {
            return false;
      }
      return true;
#endif

}

template <typename A, typename B>
inline stan::math::var held_trace_quad_form_taken(const A& a, const B& b) {

      namespace ac = ::nico::auto_chunking;
      stan::math::check_square("trace_quad_form", "A", a);
      stan::math::check_multiplicable("trace_quad_form", "A", a, "B", b);
      const ac::var_matrix ab = held_small_left_wide_right_taken<ac::var_matrix>(a, b);
      const long K = static_cast<long>(b.rows());
      stan::math::var acc(0.0);
      for (long i = 0; i < K; i++) {
            ac::operand bi = ac::matrix_slice(b, i, true);
            if (bi.kind == ac::held_operation) {
                  ac::operation_is_shared(static_cast<std::uintptr_t>(bi.operation + 1));
                  ac::bind_a_read_of_the_nuisance_block(bi);
            }
            ac::operand abi = ac::matrix_slice(ab, i, true);
            if (abi.kind == ac::held_operation) {
                  ac::operation_is_shared(static_cast<std::uintptr_t>(abi.operation + 1));
                  ac::bind_a_read_of_the_nuisance_block(abi);
            }
            acc += product_of_a_row_and_column(bi, abi);
      }
      return acc;

}

template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_held_mixed_product : std::false_type {};
template <typename Plain, ::nico::chunked_var::call name, typename A, typename B>
struct call_is_held_mixed_product<Plain, name, A, B>
    : std::integral_constant<bool,
                             (name == ::nico::chunked_var::call::of_multiply || name == ::nico::chunked_var::call::of_nico_multiply)
                                 && (held_is_var_dense_eigen<A>::value || held_is_var_dense_eigen<B>::value)
                                 && (held_is_var_dense_eigen<A>::value || held_is_double_eigen<A>::value)
                                 && (held_is_var_dense_eigen<B>::value || held_is_double_eigen<B>::value)
                                 && (std::is_same<Plain, stan::math::var>::value
                                     || std::is_same<Plain, ::nico::auto_chunking::var_vector>::value
                                     || std::is_same<Plain, Eigen::Matrix<stan::math::var, 1, -1>>::value
                                     || std::is_same<Plain, ::nico::auto_chunking::var_matrix>::value)> {};

template <typename A, typename B, typename = void>
struct product_has_row_and_column_types : std::false_type {};
template <typename A, typename B>
struct product_has_row_and_column_types<A, B,
    std::void_t<decltype(std::decay_t<A>::RowsAtCompileTime),
                decltype(std::decay_t<B>::ColsAtCompileTime)>>
    : std::integral_constant<bool, std::decay_t<A>::RowsAtCompileTime == 1
                                       && std::decay_t<B>::ColsAtCompileTime == 1> {};

template <typename Result, ::nico::chunked_var::call name, typename... P>
struct call_is_a_matrix_product : std::false_type {};
template <typename Result, ::nico::chunked_var::call name, typename A, typename B>
struct call_is_a_matrix_product<Result, name, A, B>
    : std::integral_constant<bool,
                            (name == ::nico::chunked_var::call::of_multiply || name == ::nico::chunked_var::call::of_nico_multiply)
                                && (every_call_is_a_var_eigen<Result>::value
                                    || (std::is_same<Result, stan::math::var>::value
                                        && product_has_row_and_column_types<A, B>::value))
                                && product_operand_is_a_matrix<A>::value
                                && product_operand_is_a_matrix<B>::value> {};

//// (k x P values, k too few rows to wait, times a P x C matrix of vars held in rows that read one vector at its
////  stretches: one operation over the stretches; the result a row, or a matrix)
template <typename Plain, typename A, typename B>
inline bool product_by_stretches_is_taken(const A& a,
                                          const B& b) {

      namespace ac = ::nico::auto_chunking;
      if constexpr (!std::is_same<std::decay_t<B>, ac::var_matrix>::value
                    || !(std::is_same<Plain, ac::var_matrix>::value
                         || std::is_same<Plain, Eigen::Matrix<stan::math::var, 1, -1>>::value)) {
            return false;
      } else {
            if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs() || !ac::chunking_is_on()) {
                  return false;
            }
            const long k = a.rows();
            if (a.cols() != b.rows() || k < 1 || b.cols() < 1
                || ac::rows_can_wait(k)) return false;
            if (std::is_same<Plain, Eigen::Matrix<stan::math::var, 1, -1>>::value && k != 1) return false;
            const auto& storage = reinterpret_cast<const ac::var_matrix_storage&>(b);
            ac::operand source;
            long base = 0;
            int of_row[ac::max_operands] = {};
            long others[ac::max_operands] = {};
            int n_others = 0;
            return ac::rows_read_stretches_of_one_vector(storage, b.rows(), b.cols(), source, base, of_row,
                                                         others, n_others);
      }

}
template <typename Plain, typename A, typename B>
inline Plain product_by_stretches_taken(const A& a,
                                       const B& b) {

      namespace ac = ::nico::auto_chunking;
      if constexpr (!std::is_same<std::decay_t<B>, ac::var_matrix>::value
                    || !(std::is_same<Plain, ac::var_matrix>::value
                         || std::is_same<Plain, Eigen::Matrix<stan::math::var, 1, -1>>::value)) {
            return matrix_product_taken<Plain>(a, b);
      } else {
            stan::math::check_multiplicable("multiply", "A", a, "B", b);
            const long k = a.rows();
            const long P = b.rows();
            const long C = b.cols();
            const auto& storage = reinterpret_cast<const ac::var_matrix_storage&>(b);
            ac::operand source;
            long base = 0;
            int of_row[ac::max_operands] = {};
            long others[ac::max_operands] = {};
            int n_others = 0;
            (void)ac::rows_read_stretches_of_one_vector(storage, P, C, source, base, of_row, others, n_others);
            //// (the few values: Stan's vars, made whole where they are held)
            stan::math::var* const left = ac::vars_kept_for_a_read(k * P);
            for (long p = 0; p < P; p++) {
                  for (long i = 0; i < k; i++) left[i + p * k] = a.coeff(i, p);
            }
            auto* const made = new (ac::bytes_on_the_arena(sizeof(ac::stretches_of_a_product)))
                ac::stretches_of_a_product();
            made->left = left;
            made->k = k;
            made->P = P;
            made->columns = C;
            made->base = base;
            for (long p = 0; p < P; p++) made->operand_of_row[p] = of_row[p];
            const ac::operand product = ac::connect_a_product_by_stretches(source, others, n_others, made);
            const auto number = static_cast<std::uintptr_t>(product.operation + 1);
            Plain result;
            if constexpr (std::is_same<Plain, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
                  ac::hold_a_vector(result, product, C);
            } else {
                  auto& held = reinterpret_cast<ac::var_matrix_storage&>(result);
                  if (k == 1 && C > 1) {
                        held.nico_wait_in_rows(1, C);
                        held.nico_hold_the_row(0, number);
                  } else if (C > k) {
                        //// (row i of the product: its rows i + c k)
                        held.nico_wait_in_rows(k, C);
                        for (long i = 0; i < k; i++) {
                              const ac::operand row = ac::range_of_an_operand(product, i, C, k);
                              held.nico_hold_the_row(
                                  i, static_cast<std::uintptr_t>(row.operation + 1));
                        }
                  } else {
                        //// (column c of the product: its rows c k to c k + k - 1)
                        held.nico_wait(k, C);
                        for (long c = 0; c < C; c++) {
                              const ac::operand column = k == 1 && C == 1
                                  ? product : ac::range_of_an_operand(product, c * k, k);
                              held.nico_hold_the_column(c, static_cast<std::uintptr_t>(column.operation + 1));
                        }
                  }
            }
            return result;
      }

}

//// (calls of two operands, each row of the result from the same row of both: taken column by column or row by row)
template <typename P>
struct matrix_operand_is_a_double_matrix
    : held_is_direct_double_matrix<P> {};
template <typename P>
struct matrix_operand_is_any_matrix
    : std::integral_constant<bool, matrix_operand_is_a_matrix<P>::value
                                       || matrix_operand_is_a_double_matrix<P>::value> {};

template <::nico::chunked_var::call name>
struct matrix_call_is_pointwise_of_two
    : std::integral_constant<bool, name == ::nico::chunked_var::call::of_subtract || name == ::nico::chunked_var::call::of_elt_multiply
                                       || name == ::nico::chunked_var::call::of_elt_divide> {};

template <::nico::chunked_var::call name, typename... P>
struct matrix_call_has_column_operands : std::false_type {};
template <::nico::chunked_var::call name, typename A, typename B>
struct matrix_call_has_column_operands<name, A, B>
    : std::integral_constant<bool,
                            ((name == ::nico::chunked_var::call::of_add || name == ::nico::chunked_var::call::of_multiply || name == ::nico::chunked_var::call::of_subtract
                              || name == ::nico::chunked_var::call::of_divide || name == ::nico::chunked_var::call::of_elt_divide)
                             && ((matrix_operand_is_any_matrix<A>::value && matrix_operand_is_a_scalar<B>::value)
                                 || (matrix_operand_is_a_scalar<A>::value
                                     && matrix_operand_is_any_matrix<B>::value)))
                                || ((name == ::nico::chunked_var::call::of_add || matrix_call_is_pointwise_of_two<name>::value)
                                    && matrix_operand_is_any_matrix<A>::value
                                    && matrix_operand_is_any_matrix<B>::value
                                    && (matrix_operand_is_a_matrix<A>::value
                                        || matrix_operand_is_a_matrix<B>::value))
                                || (name == ::nico::chunked_var::call::of_multiply
                                    && matrix_call_is_a_data_outer_product<A, B>::value)> {};

//// (a function of one operand, row by row, of a matrix: its kernel on each column or row)
template <::nico::chunked_var::call name, typename = void>
struct kernel_is_pointwise_of_one : std::false_type {};
template <::nico::chunked_var::call name>
struct kernel_is_pointwise_of_one<name,
                                  std::void_t<decltype(::nico::auto_chunking::kernel_of<name>::pointwise_of_one)>>
    : std::integral_constant<bool, name != ::nico::chunked_var::call::of_to_vector && name != ::nico::chunked_var::call::of_an_index> {};
// (matrix_call_is_pointwise_of_one moved to namespace chunked_var #2 after auto_chunking kernels)

template <typename P>
inline void report_a_matrix_operand(const P& p) {

      using T = std::decay_t<P>;
      if constexpr (std::is_same<T, ::nico::auto_chunking::var_matrix>::value) {
            const auto& storage = reinterpret_cast<const ::nico::auto_chunking::var_matrix_storage&>(p);
            long held = 0;
            if (storage.nico_in_columns()) {
                  for (long j = 0; j < p.cols(); j++) held += storage.nico_operation_of_the_column(j) != 0;
            }
            std::fprintf(stderr, " [matrix %ld x %ld, in columns %d, columns held %ld]", static_cast<long>(p.rows()),
                         static_cast<long>(p.cols()), static_cast<int>(storage.nico_in_columns()), held);
      } else {
            std::fprintf(stderr, " [%s]", typeid(T).name());
      }

}
template <typename P>
inline bool matrix_operand_is_taken(const P& p) {

      using T = std::decay_t<P>;
      if constexpr (matrix_operand_is_any_matrix<T>::value) {
            return p.rows() > 0 && p.cols() > 0;
      } else {
            return std::is_arithmetic<T>::value || std::is_same<T, stan::math::var>::value;
      }

}
template <typename P>
inline long matrix_operand_rows(const P& p) {

      if constexpr (matrix_operand_is_any_matrix<std::decay_t<P>>::value) {
            return p.rows();
      } else {
            return 0;
      }

}
template <typename P>
inline long matrix_operand_cols(const P& p) {

      if constexpr (matrix_operand_is_any_matrix<std::decay_t<P>>::value) {
            return p.cols();
      } else {
            return 0;
      }

}
template <typename P>
inline decltype(auto) matrix_operand_column(const P& p,
                                           const long j) {

      if constexpr (std::is_same<std::decay_t<P>, ::nico::auto_chunking::var_matrix>::value) {
            return ::nico::auto_chunking::column_of_a_matrix(p, j);
      } else if constexpr (matrix_operand_is_a_double_matrix<std::decay_t<P>>::value) {
            return p.col(j);
      } else {
            return (p);
      }

}
template <typename P>
inline decltype(auto) matrix_operand_row_as_col(const P& p,
                                                const long i) {

      namespace ac = ::nico::auto_chunking;
      if constexpr (std::is_same<std::decay_t<P>, ac::var_matrix>::value) {
            ac::operand s = ac::matrix_slice(p, i, true);
            ac::var_vector col;
            if (s.kind == ac::held_operation) {
                  ac::operation_is_shared(static_cast<std::uintptr_t>(s.operation + 1));
                  ac::bind_a_read_of_the_nuisance_block(s);
                  ac::storage_of(col).nico_hold(static_cast<std::uintptr_t>(s.operation + 1), p.cols());
            } else {
                  const long kop = ac::connect_two_operands(s, ac::operand(), p.cols(), false);
                  ac::storage_of(col).nico_hold(static_cast<std::uintptr_t>(kop + 1), p.cols());
            }
            return col;
      } else {
            return (p);
      }

}
//// (a scalar, or a matrix whose every column is held by an operation)
template <typename P>
inline bool matrix_operand_is_held(const P& p) {

      if constexpr (std::is_same<std::decay_t<P>, ::nico::auto_chunking::var_matrix>::value) {
            const auto& storage
                = reinterpret_cast<const ::nico::auto_chunking::var_matrix_storage&>(p);
            if (!storage.nico_in_columns()
                || ::nico::auto_chunking::is_gp_tagged_storage(storage)) {
                  return false;
            }
            for (long j = 0; j < p.cols(); j++) {
                  if (storage.nico_operation_of_the_column(j) == 0) return false;
            }
      }
      return true;

}
template <typename P>
inline bool matrix_operand_is_not_gp(const P& p) {

      if constexpr (std::is_same<std::decay_t<P>, ::nico::auto_chunking::var_matrix>::value) {
            const auto& storage
                = reinterpret_cast<const ::nico::auto_chunking::var_matrix_storage&>(p);
            return !::nico::auto_chunking::is_gp_tagged_storage(storage);
      }
      return true;

}
template <typename P>
inline bool matrix_operand_is_row_held(const P& p) {

      if constexpr (std::is_same<std::decay_t<P>, ::nico::auto_chunking::var_matrix>::value) {
            const auto& storage
                = reinterpret_cast<const ::nico::auto_chunking::var_matrix_storage&>(p);
            if (!storage.nico_in_rows()
                || ::nico::auto_chunking::is_gp_tagged_storage(storage)) {
                  return false;
            }
            for (long i = 0; i < p.rows(); i++) {
                  if (storage.nico_operation_of_the_row(i) == 0) return false;
            }
            return true;
      }
      return false;

}
template <typename P>
inline bool matrix_operand_is_actually_held(const P& p) {

      if constexpr (std::is_same<std::decay_t<P>, ::nico::auto_chunking::var_matrix>::value) {
            const auto& storage
                = reinterpret_cast<const ::nico::auto_chunking::var_matrix_storage&>(p);
            return !::nico::auto_chunking::is_gp_tagged_storage(storage)
                   && (storage.nico_in_columns() || storage.nico_in_rows());
      }
      return false;

}
//// (cut E1: today's routes of a call on two matrix operands, unchanged; matrix_call_is_taken below adds the whole form)
template <::nico::chunked_var::call name, typename A, typename B>
inline bool matrix_call_is_taken_by_its_routes(const A& a,
                                               const B& b) {

      namespace ac = ::nico::auto_chunking;
      if constexpr (name != ::nico::chunked_var::call::of_add && name != ::nico::chunked_var::call::of_multiply && name != ::nico::chunked_var::call::of_subtract
                    && name != ::nico::chunked_var::call::of_divide && !matrix_call_is_pointwise_of_two<name>::value) {
            return false;
      }
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()
            || !ac::chunking_is_on()) return false;
      if constexpr (name == ::nico::chunked_var::call::of_multiply && matrix_call_is_a_data_outer_product<A, B>::value) {
            if (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(a.rows()) * b.cols()) && !product_operand_is_held_storage(b)) return false;
            ac::operand column;
            return a.cols() == 1 && b.rows() == 1 && b.cols() > 0 && a.innerStride() == 1
                   && outer_product_row_is_available(b)
                   && ((ac::rows_are_cut(a.rows()) && !ac::rows_are_cut(b.size()))
                       || (ac::rows_are_cut(b.size()) && b.size() > a.rows())) && ac::bind(column, a);
      }
      if (!matrix_operand_is_taken(a) || !matrix_operand_is_taken(b)) return false;
      if (!matrix_operand_is_not_gp(a) || !matrix_operand_is_not_gp(b)) return false;
      const long ra = matrix_operand_rows(a);
      const long rb = matrix_operand_rows(b);
      if (ra == 0 && rb == 0) return false;
      if (ra != 0 && rb != 0) {
            if constexpr (name == ::nico::chunked_var::call::of_multiply || name == ::nico::chunked_var::call::of_divide) return false;
            if (ra != rb || matrix_operand_cols(a) != matrix_operand_cols(b)) return false;
      }
      const long R = std::max(ra, rb);
      const long C = std::max(matrix_operand_cols(a), matrix_operand_cols(b));
      if (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R) * C)
          && !matrix_operand_is_actually_held(a) && !matrix_operand_is_actually_held(b)) {
            return false;
      }
      const bool any_row_held = matrix_operand_is_row_held(a) || matrix_operand_is_row_held(b);
      const bool wide = (ac::rows_are_cut(C) && C > R) || (R == 1 && ac::rows_are_cut(C)) || any_row_held;
      if (wide) {
            if constexpr (matrix_operand_is_a_double_matrix<A>::value
                          || matrix_operand_is_a_double_matrix<B>::value) {
                  return (name == ::nico::chunked_var::call::of_add || name == ::nico::chunked_var::call::of_subtract
                          || name == ::nico::chunked_var::call::of_multiply || name == ::nico::chunked_var::call::of_elt_multiply
                          || name == ::nico::chunked_var::call::of_divide || name == ::nico::chunked_var::call::of_elt_divide)
                         && (ac::rows_are_cut(C)
                             || matrix_operand_is_actually_held(a) || matrix_operand_is_actually_held(b));
            }
            return ac::rows_are_cut(C) || any_row_held;
      }
      if constexpr (name == ::nico::chunked_var::call::of_add || name == ::nico::chunked_var::call::of_multiply) {
            if constexpr (!matrix_operand_is_a_double_matrix<A>::value
                          && !matrix_operand_is_a_double_matrix<B>::value) {
                  return true;
            }
            return ac::rows_are_cut(R);
      }
      if (matrix_operand_is_held(a) && matrix_operand_is_held(b)) return true;
      return ac::rows_are_cut(R);

}
//// (cut E1: a matrix of vars held whole, rows x cols elements of one operation)
template <typename P>
inline bool matrix_operand_holds_the_whole(const P& p) {

      if constexpr (std::is_same<std::decay_t<P>, ::nico::auto_chunking::var_matrix>::value) {
            return reinterpret_cast<const ::nico::auto_chunking::var_matrix_storage&>(p).nico_holds_the_whole();
      } else {
            return false;
      }

}
//// (cut E1: an operand the whole form takes: a matrix of vars held whole, a plain matrix of vars (no table, not a
////  cell, not gp, its elements one after another), a matrix of numbers stored column after column with no gap, or a
////  scalar)
template <typename P>
inline bool matrix_operand_may_go_whole(const P& p) {

      namespace ac = ::nico::auto_chunking;
      if constexpr (std::is_same<std::decay_t<P>, ac::var_matrix>::value) {
            const auto& storage = reinterpret_cast<const ac::var_matrix_storage&>(p);
            if (ac::is_gp_tagged_storage(storage) || storage.nico_is_a_cell()) return false;
            return storage.nico_holds_the_whole() || (!storage.nico_in_columns() && !storage.nico_in_rows());
      } else if constexpr (matrix_operand_is_a_double_matrix<std::decay_t<P>>::value) {
            return p.innerStride() == 1 && p.outerStride() == p.rows();
      } else {
            return std::is_arithmetic<std::decay_t<P>>::value || std::is_same<std::decay_t<P>, stan::math::var>::value;
      }

}
//// (cut E1: the whole form of a call on two operands: rows x cols of min(49, chunk_size) elements or more, NEITHER side
////  cut, every operand one the whole form takes; the call is then run as one column of rows x cols by the vector
////  route, its result a matrix held whole. Reached only where today's routes say no (where b03 stopped by name), or
////  when an operand is already held whole)
template <::nico::chunked_var::call name, typename A, typename B>
inline bool matrix_call_takes_the_whole_form(const A& a,
                                             const B& b) {

      namespace ac = ::nico::auto_chunking;
      if constexpr (name != ::nico::chunked_var::call::of_add && name != ::nico::chunked_var::call::of_multiply
                    && name != ::nico::chunked_var::call::of_subtract && name != ::nico::chunked_var::call::of_divide
                    && !matrix_call_is_pointwise_of_two<name>::value) {
            return false;
      } else {
            if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs() || !ac::chunking_is_on()) return false;
            if (!matrix_operand_is_taken(a) || !matrix_operand_is_taken(b)) return false;
            const long ra = matrix_operand_rows(a);
            const long rb = matrix_operand_rows(b);
            if (ra == 0 && rb == 0) return false;
            if (ra != 0 && rb != 0) {
                  //// (two matrices under multiply or divide are a product or a solve, never elementwise)
                  if constexpr (name == ::nico::chunked_var::call::of_multiply || name == ::nico::chunked_var::call::of_divide) {
                        return false;
                  }
                  if (ra != rb || matrix_operand_cols(a) != matrix_operand_cols(b)) return false;
            }
            const long R = std::max(ra, rb);
            const long C = std::max(matrix_operand_cols(a), matrix_operand_cols(b));
            if (!ac::bigger_than_min_of_50_and_chunk_size(R * C) || ac::rows_are_cut(R) || ac::rows_are_cut(C)) {
                  return false;
            }
            return matrix_operand_may_go_whole(a) && matrix_operand_may_go_whole(b);
      }

}
//// (cut E1: an operand handed on as one column of n = rows x cols: a matrix held whole as a vector holding its one
////  operation (read again, so shared, as matrix_operand_row_as_col does), a plain matrix as a Map of its own elements
////  (no copy), a scalar as it is; then the call given)
template <typename P, typename Then>
inline ::nico::auto_chunking::var_vector matrix_operand_as_one_column(const P& p,
                                                                      const long n,
                                                                      const Then& then) {

      namespace ac = ::nico::auto_chunking;
      if constexpr (std::is_same<std::decay_t<P>, ac::var_matrix>::value) {
            const auto& storage = reinterpret_cast<const ac::var_matrix_storage&>(p);
            if (storage.nico_holds_the_whole()) {
                  const std::uintptr_t number = storage.nico_operation_of_the_whole();
                  ac::operation_is_shared(number);
                  ac::var_vector column;
                  ac::storage_of(column).nico_hold(number, n);
                  return then(column);
            }
            return then(Eigen::Map<const ac::var_vector>(p.data(), n));
      } else if constexpr (matrix_operand_is_a_double_matrix<std::decay_t<P>>::value) {
            return then(Eigen::Map<const Eigen::Matrix<double, -1, 1>>(p.data(), n));
      } else {
            return then(p);
      }

}
//// (cut E1: an operand held whole decides by the whole form first, so a matrix held whole never goes column by
////  column; otherwise today's routes, and the whole form only where they say no)
template <::nico::chunked_var::call name, typename A, typename B>
inline bool matrix_call_is_taken(const A& a,
                                 const B& b) {

      if (matrix_operand_holds_the_whole(a) || matrix_operand_holds_the_whole(b)) {
            return matrix_call_takes_the_whole_form<name>(a, b) || matrix_call_is_taken_by_its_routes<name>(a, b);
      }
      return matrix_call_is_taken_by_its_routes<name>(a, b) || matrix_call_takes_the_whole_form<name>(a, b);

}
//// (cut E1: the whole form run: the same call the columns branch makes for each column, on one column of rows x cols;
////  a result the vector route did not hold has number 0, which nico_wait_whole stops by name)
template <::nico::chunked_var::call name, bool propto, typename F, typename A, typename B>
inline ::nico::auto_chunking::var_matrix matrix_call_taken_whole(const F& f,
                                                                const A& a,
                                                                const B& b) {

      namespace ac = ::nico::auto_chunking;
      const long R = std::max(matrix_operand_rows(a), matrix_operand_rows(b));
      const long C = std::max(matrix_operand_cols(a), matrix_operand_cols(b));
      const long n = R * C;
      const ac::var_vector whole = matrix_operand_as_one_column(a, n, [&](const auto& x) -> ac::var_vector {
            return matrix_operand_as_one_column(b, n, [&](const auto& y) -> ac::var_vector {
                  return every_call_taken<ac::var_vector, name, propto>(f, x, y);
            });
      });
      ac::var_matrix result;
      auto& storage = reinterpret_cast<ac::var_matrix_storage&>(result);
      storage.nico_wait_whole(R, C, ac::storage_of(whole).nico_operation());
      return result;

}
template <::nico::chunked_var::call name, bool propto, typename F, typename A, typename B>
inline ::nico::auto_chunking::var_matrix matrix_call_taken(const F& f,
                                                          const A& a,
                                                          const B& b) {

      namespace ac = ::nico::auto_chunking;
      if constexpr (name == ::nico::chunked_var::call::of_multiply && matrix_call_is_a_data_outer_product<A, B>::value) {
            ac::operand data;
            (void)ac::bind(data, a);
            ac::operand row;
            (void)bind_an_outer_product_row(row, b);
            ac::var_matrix result;
            auto& storage = reinterpret_cast<ac::var_matrix_storage&>(result);
            if (ac::rows_are_cut(b.size()) && b.size() > a.rows()) {
                  storage.nico_wait_in_rows(a.rows(), b.cols());
                  for (long i = 0; i < a.rows(); i++) {
                        ac::operand coefficient;
                        (void)ac::bind(coefficient, a.coeff(i));
                        const long k = ac::connect_two_operands(coefficient, row, b.size(), true);
                        storage.nico_hold_the_row(i, static_cast<std::uintptr_t>(k + 1));
                  }
                  return result;
            }
            storage.nico_wait(a.rows(), b.cols());
            for (long j = 0; j < b.cols(); j++) {
                  const ac::operand coefficient = ac::select_a_feature(row, j);
                  const long k = ac::connect_two_operands(data, coefficient, a.rows(), true);
                  storage.nico_hold_the_column(j, static_cast<std::uintptr_t>(k + 1));
            }
            return result;
      } else {
      //// (cut E1: the whole form first when an operand is held whole and it takes it, or when today's routes would not
      ////  have taken the call, the one decision matrix_call_is_taken made)
      if (((matrix_operand_holds_the_whole(a) || matrix_operand_holds_the_whole(b))
           && matrix_call_takes_the_whole_form<name>(a, b))
          || !matrix_call_is_taken_by_its_routes<name>(a, b)) {
            return matrix_call_taken_whole<name, propto>(f, a, b);
      }
      const long R = std::max(matrix_operand_rows(a), matrix_operand_rows(b));
      const long C = std::max(matrix_operand_cols(a), matrix_operand_cols(b));
      ac::var_matrix result;
      auto& storage = reinterpret_cast<ac::var_matrix_storage&>(result);
      const bool wide = (ac::rows_are_cut(C) && C > R) || (R == 1 && ac::rows_are_cut(C))
                        || matrix_operand_is_row_held(a) || matrix_operand_is_row_held(b);
      if (wide) {
            storage.nico_wait_in_rows(R, C);
            if constexpr (name == ::nico::chunked_var::call::of_add || name == ::nico::chunked_var::call::of_subtract
                          || name == ::nico::chunked_var::call::of_multiply || name == ::nico::chunked_var::call::of_elt_multiply
                          || name == ::nico::chunked_var::call::of_divide || name == ::nico::chunked_var::call::of_elt_divide) {
                  auto slice_row_any = [&](const auto& p, const long i) -> ac::operand {
                        using TP = std::decay_t<decltype(p)>;
                        if constexpr (matrix_operand_is_a_matrix<TP>::value) {
                              ac::operand s = ac::matrix_slice(p, i, true);
                              if (s.kind == ac::held_operation) {
                                    ac::operation_is_shared(static_cast<std::uintptr_t>(s.operation + 1));
                                    ac::bind_a_read_of_the_nuisance_block(s);
                              }
                              return s;
                        } else if constexpr (matrix_operand_is_a_double_matrix<TP>::value) {
                              ac::operand s;
                              s.rows = p.cols();
                              s.cols = 1;
                              s.leading = s.rows;
                              s.kind = ac::rows_are_cut(s.rows) ? ac::cut_numbers : ac::small_numbers;
                              s.numbers = p.data() + i;
                              s.stride = p.outerStride();
                              ac::keep_slice_numbers_on_arena_if_local(s, p);
                              return s;
                        } else {
                              ac::operand s;
                              (void)ac::bind(s, p);
                              return s;
                        }
                  };
                  for (long i = 0; i < R; i++) {
                        const ac::operand x = slice_row_any(a, i);
                        const ac::operand y = slice_row_any(b, i);
                        long k = -1;
                        if constexpr (name == ::nico::chunked_var::call::of_add || name == ::nico::chunked_var::call::of_multiply
                                      || name == ::nico::chunked_var::call::of_elt_multiply) {
                              k = ac::connect_two_operands(
                                  x, y, C, name == ::nico::chunked_var::call::of_multiply || name == ::nico::chunked_var::call::of_elt_multiply);
                        } else {
                              k = ac::connect_two_operands(x, y, C, false);
                              ac::operation& op = ac::state_of_this_thread().pool[k];
                              if constexpr (name == ::nico::chunked_var::call::of_subtract) {
                                    op.name = static_cast<int>(::nico::chunked_var::call::of_subtract);
                                    ac::kernel_of_two_operands<ac::values_of_difference_of_two>::choose(op);
                                    op.replay = &ac::replay_of_two_operands<::nico::chunked_var::call::of_subtract>;
                              } else {
                                    op.name = static_cast<int>(name);
                                    ac::kernel_of_two_operands<ac::values_of_quotient_of_two>::choose(op);
                                    op.replay = &ac::replay_of_two_operands<name>;
                              }
                        }
                        storage.nico_hold_the_row(i, static_cast<std::uintptr_t>(k + 1));
                  }
                  return result;
            } else if constexpr (!matrix_operand_is_a_double_matrix<A>::value
                                 && !matrix_operand_is_a_double_matrix<B>::value) {
                  for (long i = 0; i < R; i++) {
                        const ac::var_vector row_v = every_call_taken<ac::var_vector, name, propto>(
                            f, matrix_operand_row_as_col(a, i), matrix_operand_row_as_col(b, i));
                        storage.nico_hold_the_row(i, ac::storage_of(row_v).nico_operation());
                  }
                  return result;
            }
      }
      storage.nico_wait(R, C);
      for (long j = 0; j < C; j++) {
            const ac::var_vector column = every_call_taken<ac::var_vector, name, propto>(
                f, matrix_operand_column(a, j), matrix_operand_column(b, j));
            storage.nico_hold_the_column(j, ac::storage_of(column).nico_operation());
      }
      return result;
      }

}
//// (cut E1: today's routes of a pointwise call on a matrix, unchanged; pointwise_matrix_call_is_taken below adds the
////  whole form)
template <typename A>
inline bool pointwise_matrix_call_is_taken_by_its_routes(const A& a) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs() || !ac::chunking_is_on()) {
            return false;
      }
      if (a.rows() <= 0 || a.cols() <= 0 || !matrix_operand_is_not_gp(a)) return false;
      if (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(a.rows()) * a.cols()) && !matrix_operand_is_actually_held(a)) return false;
      if ((ac::rows_are_cut(a.cols()) && a.cols() > a.rows()) || matrix_operand_is_row_held(a)) {
            return true;
      }
      if (matrix_operand_is_held(a)) return true;
      return ac::rows_are_cut(a.rows());

}
//// (cut E1: the whole form of a pointwise call, the one decision both _is_taken and _taken read: rows x cols of
////  min(49, chunk_size) elements or more, neither side cut, the matrix held whole or plain (no table, not a cell, not
////  gp))
template <typename A>
inline bool pointwise_matrix_call_takes_the_whole_form(const A& a) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs() || !ac::chunking_is_on()) return false;
      if (a.rows() <= 0 || a.cols() <= 0) return false;
      const long R = static_cast<long>(a.rows());
      const long C = static_cast<long>(a.cols());
      if (!ac::bigger_than_min_of_50_and_chunk_size(R * C) || ac::rows_are_cut(R) || ac::rows_are_cut(C)) return false;
      return matrix_operand_may_go_whole(a);

}
template <typename A>
inline bool pointwise_matrix_call_is_taken(const A& a) {

      if (matrix_operand_holds_the_whole(a)) {
            return pointwise_matrix_call_takes_the_whole_form(a) || pointwise_matrix_call_is_taken_by_its_routes(a);
      }
      return pointwise_matrix_call_is_taken_by_its_routes(a) || pointwise_matrix_call_takes_the_whole_form(a);

}
template <::nico::chunked_var::call name, bool propto, typename F, typename A>
inline ::nico::auto_chunking::var_matrix pointwise_matrix_call_taken(const F& f,
                                                                    const A& a) {

      namespace ac = ::nico::auto_chunking;
      ac::var_matrix result;
      auto& storage = reinterpret_cast<ac::var_matrix_storage&>(result);
      //// (cut E1: the whole form first when the matrix is held whole and it takes it, or when today's routes would not
      ////  have taken the call: the call on one column of rows x cols, its result a matrix held whole)
      if ((matrix_operand_holds_the_whole(a) && pointwise_matrix_call_takes_the_whole_form(a))
          || !pointwise_matrix_call_is_taken_by_its_routes(a)) {
            const long n = static_cast<long>(a.rows()) * static_cast<long>(a.cols());
            const ac::var_vector whole = matrix_operand_as_one_column(a, n, [&](const auto& x) -> ac::var_vector {
                  return every_call_taken<ac::var_vector, name, propto>(f, x);
            });
            storage.nico_wait_whole(a.rows(), a.cols(), ac::storage_of(whole).nico_operation());
            return result;
      }
      if ((ac::rows_are_cut(a.cols()) && a.cols() > a.rows()) || matrix_operand_is_row_held(a)) {
            storage.nico_wait_in_rows(a.rows(), a.cols());
            for (long i = 0; i < a.rows(); i++) {
                  const ac::var_vector row_v = every_call_taken<ac::var_vector, name, propto>(
                      f, matrix_operand_row_as_col(a, i));
                  storage.nico_hold_the_row(i, ac::storage_of(row_v).nico_operation());
            }
            return result;
      }
      storage.nico_wait(a.rows(), a.cols());
      for (long j = 0; j < a.cols(); j++) {
            const ac::var_vector column = every_call_taken<ac::var_vector, name, propto>(
                f, ac::column_of_a_matrix(a, j));
            storage.nico_hold_the_column(j, ac::storage_of(column).nico_operation());
      }
      return result;

}

//// (a matrix of held columns times a small matrix or vector of numbers: each column of the result the sum of the
//// columns times their numbers)
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_a_matrix_times_numbers : std::false_type {};
template <typename Plain, ::nico::chunked_var::call name, typename A, typename B>
struct call_is_a_matrix_times_numbers<Plain, name, A, B>
    : std::integral_constant<bool, (name == ::nico::chunked_var::call::of_multiply || name == ::nico::chunked_var::call::of_nico_multiply)
                                       && std::is_same<std::decay_t<A>, ::nico::auto_chunking::var_matrix>::value
                                       && stan::is_eigen<std::decay_t<B>>::value
                                       && std::is_same<stan::value_type_t<std::decay_t<B>>, double>::value
                                       && (std::is_same<Plain, ::nico::auto_chunking::var_vector>::value
                                           || std::is_same<Plain, ::nico::auto_chunking::var_matrix>::value)> {};
template <typename A, typename B>
inline bool matrix_times_numbers_is_taken(const A& a,
                                          const B& b) {

      namespace ac = ::nico::auto_chunking;
      const auto& a_st = reinterpret_cast<const ac::var_matrix_storage&>(a);
      if (a_st.nico_in_rows() || ac::is_gp_tagged_storage(a_st)) return false;
      if (!matrix_operand_is_actually_held(a) && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(a.rows()) * a.cols()) && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(a.cols()) * b.cols()) && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(a.rows()) * b.cols())) {
            return false;
      }
      return ac::state_of_this_thread().inside == 0 && ac::evaluation_runs() && ac::chunking_is_on()
            && a.cols() == b.rows()
             && a.cols() > 0 && b.cols() > 0
             && !(ac::rows_are_cut(b.rows())
                  && (b.rows() > a.rows()
                      || ac::bigger_than_min_of_50_and_chunk_size(static_cast<long>(b.rows()))))
             && !(ac::rows_are_cut(b.cols())
                  && (b.cols() > a.rows()
                      || ac::bigger_than_min_of_50_and_chunk_size(static_cast<long>(b.cols()))))
             && (matrix_operand_is_held(a) || ac::rows_are_cut(a.rows()));

}
template <typename Plain, ::nico::chunked_var::call mul_name = ::nico::chunked_var::call::of_multiply, typename A, typename B>
inline Plain matrix_times_numbers_taken(const A& a,
                                        const B& b) {

      namespace ac = ::nico::auto_chunking;
      const long R = a.rows();
      Plain result;
      if constexpr (std::is_same<Plain, ac::var_matrix>::value) {
            reinterpret_cast<ac::var_matrix_storage&>(result).nico_wait(R, b.cols());
      }
      for (long k = 0; k < b.cols(); k++) {
            ac::operand sum;
            if constexpr (mul_name == ::nico::chunked_var::call::of_multiply) {
                  auto get_col = [&](const long j) -> ac::operand {
                        ac::operand col = ac::matrix_slice(a, j, false);
                        if (col.kind == ac::held_operation) {
                              ac::operation_is_shared(static_cast<std::uintptr_t>(col.operation + 1));
                              ac::bind_a_read_of_the_nuisance_block(col);
                        }
                        return col;
                  };
                  auto get_val = [&](const long j) -> ac::operand {
                        ac::operand coefficient;
                        coefficient.number = b.coeff(j, k);
                        return coefficient;
                  };
                  sum.kind = ac::held_operation;
                  sum.rows = R;
                  sum.operation = held_connect_linear_comb_blocked(get_col, get_val, a.cols(), R);
            } else {
                  for (long j = 0; j < a.cols(); j++) {
                        ac::operand col = ac::matrix_slice(a, j, false);
                        if (col.kind == ac::held_operation) {
                              ac::operation_is_shared(static_cast<std::uintptr_t>(col.operation + 1));
                              ac::bind_a_read_of_the_nuisance_block(col);
                        }
                        const double w = b.coeff(j, k);
                        ac::operand term;
                        if (w == 1.0 && a.cols() >= 2 && col.kind == ac::held_operation && ac::rows_are_cut(R)) {
                              term = col;
                        } else {
                              ac::operand coefficient;
                              coefficient.number = w;
                              //// (stays: the two operands of one product; never data of the model)
                              ac::operand mul_ops[2] = {col, coefficient};
                              const long ch = ac::rows_are_cut(R)
                                  ? ac::chain_in_one_operation(ac::chain_multiply, mul_ops, 2, nullptr)
                                  : -1L;
                              term.kind = ac::held_operation;
                              term.rows = R;
                              term.operation = ch >= 0 ? ch : ac::connect_two_operands(col, coefficient, R, true, mul_name);
                              ac::bind_a_read_of_the_nuisance_block(term);
                        }
                        if (j > 0) {
                              //// (stays: the two operands of one sum; never data of the model)
                              ac::operand add_ops[2] = {sum, term};
                              const long ch = ac::rows_are_cut(R)
                                  ? ac::chain_in_one_operation(ac::chain_add, add_ops, 2, nullptr)
                                  : -1L;
                              ac::operand next_sum;
                              next_sum.kind = ac::held_operation;
                              next_sum.rows = R;
                              next_sum.operation = ch >= 0 ? ch : ac::connect_two_operands(sum, term, R, false);
                              ac::bind_a_read_of_the_nuisance_block(next_sum);
                              sum = next_sum;
                        } else {
                              sum = term;
                        }
                  }
            }
            if constexpr (std::is_same<Plain, ac::var_matrix>::value) {
                  reinterpret_cast<ac::var_matrix_storage&>(result).nico_hold_the_column(
                      k, static_cast<std::uintptr_t>(sum.operation + 1));
            } else {
                  ac::storage_of(result).nico_hold(static_cast<std::uintptr_t>(sum.operation + 1), R);
            }
      }
      return result;

}

#ifdef NICOSTAN_A4_FUSED
//// (nico_rows_mean_plus_effects_times_loadings_t: z of cut rows, a matrix of vars held in
////  columns, in rows or Stan's own; the mean and transposed_loadings of K values, numbers or vars: each column k
////  of the result one operation of NicoSIMD's row map, f(z_0 TL(0, k) + ... + z_{K-1} TL(K-1, k) + mean_k))
constexpr ::nico::chunked_var::call of_rows_of_mean_plus_random_effects
    = ::nico::chunked_var::call::of_nico_rows_of_mean_plus_random_effects_times_transposed_loadings;
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_rows_of_mean_plus_random_effects : std::false_type {};
template <typename Z, typename M, typename L, typename E>
struct call_is_rows_of_mean_plus_random_effects<::nico::auto_chunking::var_matrix,
                                                of_rows_of_mean_plus_random_effects, Z, M, L, E>
    : std::integral_constant<bool, std::is_same<std::decay_t<Z>, ::nico::auto_chunking::var_matrix>::value
                                       && std::is_integral<std::decay_t<E>>::value> {};
template <typename M>
struct values_of_a_row_map_are_bound
    : std::integral_constant<bool, std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix>::value
                                       || std::is_same<std::decay_t<M>,
                                                       Eigen::Matrix<stan::math::var, 1, -1>>::value
                                       || std::is_same<stan::value_type_t<std::decay_t<M>>, double>::value> {};
template <typename Z, typename M, typename L, typename E>
inline bool rows_of_mean_plus_random_effects_are_taken(const Z& z,
                                                       const M& mean,
                                                       const L& transposed_loadings,
                                                       const E& exponentiate) {

      namespace ac = ::nico::auto_chunking;
      if constexpr (!values_of_a_row_map_are_bound<M>::value || !values_of_a_row_map_are_bound<L>::value
                    || std::is_same<std::decay_t<M>, ac::var_matrix>::value) {
            return false;
      } else {
            if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs() || !ac::chunking_is_on()) {
                  return false;
            }
            const long K = z.cols();
            //// (left as it is: an A4 path, never in an A1 build; its one caller is operations_piece_12.hpp:274, under
            ////  #ifdef NICOSTAN_A4_FUSED, for nico_rows_of_mean_plus_random_effects)
            if (K < 1 || K > 64 || !ac::rows_are_cut(z.rows())) return false;
            if (mean.size() != K || transposed_loadings.rows() != K || transposed_loadings.cols() != K) {
                  return false;
            }
            if (exponentiate != 0 && exponentiate != 1) return false;
            const auto& storage = reinterpret_cast<const ac::var_matrix_storage&>(z);
            if (ac::is_gp_tagged_storage(storage)) return false;
            if (storage.nico_in_columns()) {
                  for (long j = 0; j < K; j++) {
                        if (storage.nico_operation_of_the_column(j) == 0) return false;
                  }
            }
            if constexpr (std::is_same<std::decay_t<L>, ac::var_matrix>::value) {
                  const auto& loadings = reinterpret_cast<const ac::var_matrix_storage&>(transposed_loadings);
                  if (ac::is_gp_tagged_storage(loadings)) return false;
                  if (loadings.nico_in_columns()) {
                        for (long k = 0; k < K; k++) {
                              if (loadings.nico_operation_of_the_column(k) == 0) return false;
                        }
                  }
            }
            return true;
      }

}
template <typename Z, typename M, typename L, typename E>
inline ::nico::auto_chunking::var_matrix rows_of_mean_plus_random_effects_taken(const Z& z,
                                                                                const M& mean,
                                                                                const L& transposed_loadings,
                                                                                const E& exponentiate) {

      namespace ac = ::nico::auto_chunking;
      constexpr bool mean_of_vars = std::is_same<std::decay_t<M>, Eigen::Matrix<stan::math::var, 1, -1>>::value;
      const long R = z.rows();
      const long K = z.cols();
      ac::operand columns[64];
      ac::operand values[64];
      for (long j = 0; j < K; j++) (void)bind_a_product_column(columns[j], z, j);
      ac::operand row_of_the_mean;
      if constexpr (mean_of_vars) (void)bind_a_product_row(row_of_the_mean, mean);
      ac::operand switch_of_f;
      switch_of_f.number = exponentiate == 1 ? 1.0 : 0.0;
      ac::var_matrix result;
      auto& storage = reinterpret_cast<ac::var_matrix_storage&>(result);
      storage.nico_wait(R, K);
      for (long k = 0; k < K; k++) {
            if constexpr (std::is_same<std::decay_t<L>, ac::var_matrix>::value) {
                  ac::operand column_of_the_loadings;
                  (void)bind_a_product_column(column_of_the_loadings, transposed_loadings, k);
                  for (long j = 0; j < K; j++) values[j] = ac::select_a_feature(column_of_the_loadings, j);
            } else {
                  for (long j = 0; j < K; j++) {
                        values[j] = ac::operand();
                        values[j].number = transposed_loadings.coeff(j, k);
                  }
            }
            ac::operand mean_k;
            if constexpr (mean_of_vars) {
                  mean_k = ac::select_a_feature(row_of_the_mean, k);
            } else {
                  mean_k.number = mean.coeff(k);
            }
            const long made = ac::connect_a_row_map_of_NicoSIMD<
                ::nico::chunked_var::kernel_nico_rows_of_mean_plus_random_effects_times_transposed_loadings>(
                columns, values, static_cast<int>(K), mean_k, switch_of_f, R);
            storage.nico_hold_the_column(k, static_cast<std::uintptr_t>(made + 1));
      }
      return result;

}

//// (nico_two_cmpt_first_order_exps_and_coeffs: the rates a matrix of vars of cut rows,
////  5 columns, held in columns (each an operation) or Stan's own, the separation a number: each of the 7
////  columns of the result one operation of NicoSIMD's rows of the call)
constexpr ::nico::chunked_var::call of_two_compartment_exponents_and_coefficients
    = ::nico::chunked_var::call::of_nico_two_compartment_first_order_input_exponents_and_coefficients;
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_two_compartment_exponents_and_coefficients : std::false_type {};
template <typename R, typename M>
struct call_is_two_compartment_exponents_and_coefficients<::nico::auto_chunking::var_matrix,
                                                          of_two_compartment_exponents_and_coefficients, R, M>
    : std::integral_constant<bool, std::is_same<std::decay_t<R>, ::nico::auto_chunking::var_matrix>::value
                                       && std::is_arithmetic<std::decay_t<M>>::value> {};
template <typename R, typename M>
inline bool two_compartment_exponents_and_coefficients_are_taken(const R& rates,
                                                                 const M&) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()) return false;
      if (!ac::chunking_is_on() || rates.cols() != 5 || !ac::rows_are_cut(rates.rows())) return false;
      const auto& storage = reinterpret_cast<const ac::var_matrix_storage&>(rates);
      if (ac::is_gp_tagged_storage(storage)) return false;
      if (storage.nico_in_columns()) {
            for (long j = 0; j < 5; j++) {
                  if (storage.nico_operation_of_the_column(j) == 0) return false;
            }
      }
      return true;

}
template <typename R, typename M>
inline ::nico::auto_chunking::var_matrix two_compartment_exponents_and_coefficients_taken(const R& rates,
                                                                                         const M& minimum) {

      namespace ac = ::nico::auto_chunking;
      const long N = rates.rows();
      ac::operand columns[5];
      for (long j = 0; j < 5; j++) (void)bind_a_product_column(columns[j], rates, j);
      ac::var_matrix result;
      auto& storage = reinterpret_cast<ac::var_matrix_storage&>(result);
      storage.nico_wait(N, 7);
      for (int c = 0; c < 7; c++) {
            const long made
                = ac::connect_a_column_of_the_two_compartment_call(columns, static_cast<double>(minimum), c, N);
            storage.nico_hold_the_column(c, static_cast<std::uintptr_t>(made + 1));
      }
      return result;

}

template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_sum_of_exponentials_by_group : std::false_type {};
template <typename T_t, typename T_g, typename T_A, typename T_B>
struct call_is_sum_of_exponentials_by_group<::nico::auto_chunking::var_vector,
                                            ::nico::chunked_var::call::of_nico_sum_of_exponentials_by_group, T_t, T_g, T_A, T_B>
    : std::true_type {};
template <typename M>
inline bool matrix_is_ready_for_sum_of_exponentials_by_group(const M& m) {

      namespace ac = ::nico::auto_chunking;
      if constexpr (std::is_same<std::decay_t<M>, ac::var_matrix>::value) {
            const auto& s = reinterpret_cast<const ac::var_matrix_storage&>(m);
            if (ac::is_gp_tagged_storage(s)) return false;
            if (s.nico_in_columns()) {
                  for (long k = 0; k < m.cols(); k++) {
                        if (s.nico_operation_of_the_column(k) == 0) return false;
                  }
            } else if (s.nico_in_rows()) {
                  for (long i = 0; i < m.rows(); i++) {
                        if (s.nico_operation_of_the_row(i) == 0) return false;
                  }
            }
      }
      return true;

}
template <typename M>
inline ::nico::auto_chunking::operand gathered_operand_for_soe_column(const M& m,
                                                                      const long k,
                                                                      const ::nico::auto_chunking::operand& rows,
                                                                      const long S) {

      namespace ac = ::nico::auto_chunking;
      const long G = m.rows();
      ac::operand source;
      if constexpr (std::is_same<std::decay_t<M>, ac::var_matrix>::value) {
            const auto& s = reinterpret_cast<const ac::var_matrix_storage&>(m);
            if (s.nico_in_columns() || s.nico_in_rows()) {
                  const ac::var_vector col = ac::column_of_a_matrix(m, k);
                  (void)ac::bind(source, col);
                  source.object = nullptr;
            } else {
                  stan::math::var* const kept = ac::vars_kept_for_a_read(G);
                  const stan::math::var* const from = m.data() + k * m.outerStride();
                  for (long i = 0; i < G; i++) new (&kept[i]) stan::math::var(from[i]);
                  source.kind = ac::rows_are_cut(G) ? ac::cut_vars : ac::small_vars;
                  source.vars = kept;
                  source.rows = G;
                  source.leading = G;
            }
      } else if constexpr (std::is_same<typename std::decay_t<M>::Scalar, stan::math::var>::value) {
            stan::math::var* const kept = ac::vars_kept_for_a_read(G);
            for (long i = 0; i < G; i++) new (&kept[i]) stan::math::var(m.coeff(i, k));
            source.kind = ac::rows_are_cut(G) ? ac::cut_vars : ac::small_vars;
            source.vars = kept;
            source.rows = G;
            source.leading = G;
      } else {
            bool direct = false;
            if constexpr (ac::has_direct_access<std::decay_t<M>>::value && !std::decay_t<M>::IsRowMajor) {
                  if (ac::bound_numbers_outlive_their_owner(m) && m.innerStride() == 1) {
                        source.kind = ac::rows_are_cut(G) ? ac::cut_numbers : ac::small_numbers;
                        source.numbers = m.data() + k * m.outerStride();
                        source.rows = G;
                        source.leading = G;
                        direct = true;
                  }
            }
            if (!direct) {
                  double* const kept = ac::numbers_kept_for_a_read(G);
                  Eigen::Map<Eigen::Matrix<double, -1, 1>>(kept, G) = m.col(k);
                  source.kind = ac::rows_are_cut(G) ? ac::cut_numbers : ac::small_numbers;
                  source.numbers = kept;
                  source.rows = G;
                  source.leading = G;
            }
      }
      const ac::var_vector g = ac::gathered_column(source, rows, ac::next_operation());
      ac::operand out;
      out.kind = ac::held_operation;
      out.operation = static_cast<long>(ac::storage_of(g).nico_operation()) - 1;
      out.rows = S;
      ac::operation_is_shared(ac::storage_of(g).nico_operation());
      return out;

}
template <typename T_t, typename T_g, typename T_A, typename T_B>
inline bool sum_of_exponentials_by_group_are_taken(const T_t& t,
                                                   const T_g& group,
                                                   const T_A& A,
                                                   const T_B& B) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()) return false;
      if (!ac::chunking_is_on()) return false;
      const long S = static_cast<long>(t.size());
      const long G = static_cast<long>(A.rows());
      const long K = static_cast<long>(A.cols());
      if (S <= 0 || !ac::rows_are_cut(S) || G <= 0 || K <= 0) return false;
      if (static_cast<long>(group.size()) != S || B.rows() != G || B.cols() != K) return false;
      return matrix_is_ready_for_sum_of_exponentials_by_group(A)
             && matrix_is_ready_for_sum_of_exponentials_by_group(B);

}
template <typename T_t, typename T_g, typename T_A, typename T_B>
inline ::nico::auto_chunking::var_vector sum_of_exponentials_by_group_taken(const T_t& t,
                                                                            const T_g& group,
                                                                            const T_A& A,
                                                                            const T_B& B) {

      namespace ac = ::nico::auto_chunking;
      const long S = static_cast<long>(t.size());
      const long K = static_cast<long>(A.cols());
      ac::operand t_op;
      if (!ac::bind(t_op, t)) {
            double* const kept = ac::numbers_kept_for_a_read(S);
            Eigen::Map<Eigen::Matrix<double, -1, 1>>(kept, S) = t;
            t_op = ac::operand();
            t_op.kind = ac::cut_numbers;
            t_op.numbers = kept;
            t_op.rows = S;
            t_op.leading = S;
      }
      t_op.object = nullptr;
      ac::integers_of_an_index idx(group);
      ac::operand rows;
      rows.kind = ac::cut_integers;
      rows.rows = S;
      rows.leading = S;
      rows.integers = (idx.views() || idx.keeps()) ? idx.data() : ac::integers_kept_once(idx, S);
      long sum = -1;
      for (long first = 0; first < K; first += 7) {
            const int m = static_cast<int>(std::min<long>(7, K - first));
            ac::operand A_cols[7];
            ac::operand B_cols[7];
            for (int j = 0; j < m; j++) {
                  A_cols[j] = gathered_operand_for_soe_column(A, first + j, rows, S);
                  B_cols[j] = gathered_operand_for_soe_column(B, first + j, rows, S);
            }
            const long made = ac::connect_a_block_of_sum_of_exponentials_by_group(t_op, A_cols, B_cols, m, S);
            if (sum < 0) {
                  sum = made;
            } else {
                  ac::operand left;
                  left.kind = ac::held_operation;
                  left.operation = sum;
                  left.rows = S;
                  ac::operand right;
                  right.kind = ac::held_operation;
                  right.operation = made;
                  right.rows = S;
                  sum = ac::connect_two_operands(left, right, S, false);
            }
      }
      ac::var_vector out;
      ac::storage_of(out).nico_hold(static_cast<std::uintptr_t>(sum + 1), S);
      return out;

}

#endif
//// (a matrix of numbers, read where it is, or its rows at an index (Stan's x[idx, ...]) read by one gather per
//// column, times a small matrix or vector of vars: each column of the result the sum of its columns times a var)
template <typename T, typename = void>
struct numbers_are_held_by_a_holder : std::false_type {};
template <typename T>
struct numbers_are_held_by_a_holder<T, std::void_t<decltype(std::declval<const T&>().m_arg),
                                                   decltype(std::declval<const T&>().m_unique_ptrs)>>
    : std::true_type {};
template <typename T, typename = void>
struct numbers_are_rows_of_an_index : std::false_type {};
template <typename T>
struct numbers_are_rows_of_an_index<T, std::void_t<decltype(std::declval<const T&>().rowIndices()[0]),
                                                   decltype(std::declval<const T&>().colIndices()[0]),
                                                   decltype(std::declval<const T&>().nestedExpression())>>
    : std::true_type {};
template <typename T>
struct numbers_are_a_block : std::false_type {};
template <typename X, int R, int C, bool I>
struct numbers_are_a_block<Eigen::Block<X, R, C, I>> : std::true_type {};
template <typename T>
struct numbers_are_a_map : std::false_type {};
template <typename P, int O, typename S>
struct numbers_are_a_map<Eigen::Map<P, O, S>> : std::true_type {};

template <typename A>
inline decltype(auto) numbers_of_a_product(const A& a) {

      if constexpr (numbers_are_held_by_a_holder<A>::value) {
            return numbers_of_a_product(a.m_arg);
      } else {
            return (a);
      }

}
//// (columns of numbers where they are, column-major: the matrix's own, or those of the matrix an index reads)
template <typename M, bool = numbers_are_rows_of_an_index<M>::value>
struct numbers_are_columns
    : std::integral_constant<bool, ::nico::auto_chunking::has_direct_access<M>::value && !M::IsRowMajor> {};
template <typename M>
struct numbers_are_columns<M, true>
    : numbers_are_columns<std::decay_t<decltype(std::declval<const M&>().nestedExpression())>, false> {};
template <typename A, typename = void>
struct numbers_of_a_product_are_columns : std::false_type {};
template <typename A>
struct numbers_of_a_product_are_columns<A, std::enable_if_t<stan::is_eigen<A>::value>>
    : numbers_are_columns<std::decay_t<decltype(numbers_of_a_product(std::declval<const A&>()))>> {};
template <typename A, typename = void>
struct numbers_of_a_product_are_rows_of_an_index : std::false_type {};
template <typename A>
struct numbers_of_a_product_are_rows_of_an_index<A, std::enable_if_t<stan::is_eigen<A>::value>>
    : numbers_are_rows_of_an_index<std::decay_t<decltype(numbers_of_a_product(std::declval<const A&>()))>> {};
//// (what the numbers live as long as: a block's matrix, a map or a matrix itself; else nothing. A map copied
//// into an expression or made for the call lives on the stack or in a holder, whatever storage it maps)
template <typename X>
inline const void* owner_of_the_numbers(const X& x) {

      using T = std::decay_t<X>;
      if constexpr (numbers_are_a_block<T>::value) {
            return owner_of_the_numbers(x.nestedExpression());
      } else if constexpr (numbers_are_a_map<T>::value) {
            return ::nico::auto_chunking::map_owner_outlives_evaluation(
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
//// (a temporary of the call, moved by Stan into the holder of its expression, dies with the call, and so does
//// anything inside it)
template <typename A>
inline bool numbers_die_with_the_call(const A& a,
                                      const void* owner) {

      if constexpr (numbers_are_held_by_a_holder<A>::value) {
            const auto o = reinterpret_cast<std::uintptr_t>(owner);
            bool held = false;
            std::apply([&](const auto&... p) {

                  ((held = held || (o >= reinterpret_cast<std::uintptr_t>(p.get())
                                    && o < reinterpret_cast<std::uintptr_t>(p.get()) + sizeof(*p))), ...);

            }, a.m_unique_ptrs);
            return held || numbers_die_with_the_call(a.m_arg, owner);
      } else {
            return false;
      }

}
//// (the model's own numbers, column-major, never on the stack of the thread, made for the call or inside Stan's
//// own body)
template <typename A>
inline bool numbers_of_a_product_are_read(const A& a) {

      namespace ac = ::nico::auto_chunking;
      const auto& m = numbers_of_a_product(a);
      const void* owner = nullptr;
      if constexpr (numbers_are_rows_of_an_index<std::decay_t<decltype(m)>>::value) {
            owner = owner_of_the_numbers(m.nestedExpression());
      } else {
            owner = owner_of_the_numbers(m);
      }
      return owner != nullptr && ac::state_of_this_thread().stan_bodies == 0 && !ac::is_on_the_stack(owner)
             && !numbers_die_with_the_call(a, owner);

}
//// (a matrix read where it is times a vector is kernel_of<::nico::chunked_var::call::of_multiply>'s, one operation)
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_numbers_times_a_small_matrix : std::false_type {};
template <typename Plain, ::nico::chunked_var::call name, typename A, typename B>
struct call_is_numbers_times_a_small_matrix<Plain, name, A, B>
    : std::integral_constant<bool, (name == ::nico::chunked_var::call::of_multiply || name == ::nico::chunked_var::call::of_nico_multiply)
                                       && stan::is_eigen<std::decay_t<A>>::value
                                       && std::is_same<stan::value_type_t<std::decay_t<A>>, double>::value
                                       && numbers_of_a_product_are_columns<std::decay_t<A>>::value
                                       && (numbers_of_a_product_are_rows_of_an_index<std::decay_t<A>>::value
                                           || std::is_same<Plain, ::nico::auto_chunking::var_matrix>::value
                                           || std::is_same<Plain, ::nico::auto_chunking::var_vector>::value)
                                       && (std::is_same<std::decay_t<B>, ::nico::auto_chunking::var_matrix>::value
                                           || ::nico::auto_chunking::is_a_column_of_var<std::decay_t<B>>::value)
                                       && (std::is_same<Plain, ::nico::auto_chunking::var_vector>::value
                                           || std::is_same<Plain, ::nico::auto_chunking::var_matrix>::value)> {};
template <typename A, typename B>
inline bool numbers_times_a_small_matrix_is_taken(const A& a,
                                                  const B& b) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()
            || !ac::chunking_is_on()) return false;
      if (a.cols() != b.rows() || a.cols() <= 0 || b.cols() <= 0 || !ac::rows_are_cut(a.rows())
          || (ac::rows_are_cut(b.cols())
              && ac::bigger_than_min_of_50_and_chunk_size(static_cast<long>(b.cols())))) {
            return false;
      }
      if (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(a.rows()) * a.cols()) && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(a.cols()) * b.cols()) && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(a.rows()) * b.cols()) && !product_operand_is_held_storage(b)) {
            return false;
      }
      //// (a small vector/matrix of K rows < a.rows(), K fewer than min(49, chunk_size): taken at every chunk count)
      if (ac::rows_are_cut(b.rows())) {
            bool one_operation = false;
            if constexpr (ac::is_a_column_of_var<std::decay_t<B>>::value) {
                  one_operation = b.cols() == 1 && b.rows() < a.rows();
            } else if constexpr (std::is_same<std::decay_t<B>, ac::var_matrix>::value) {
                  one_operation = b.rows() < a.rows()
                                  && !ac::bigger_than_min_of_50_and_chunk_size(static_cast<long>(b.rows()))
                                  && !ac::bigger_than_min_of_50_and_chunk_size(static_cast<long>(b.cols()));
            }
            if (!one_operation) return false;
      }
      for (long j = 0; j < b.cols(); j++) {
            if (!product_column_is_available(b, j)) return false;
      }
      return true;

}
template <typename Plain, ::nico::chunked_var::call mul_name = ::nico::chunked_var::call::of_multiply, typename A, typename B>
inline Plain numbers_times_a_small_matrix_taken(const A& a,
                                                const B& b) {

      namespace ac = ::nico::auto_chunking;
      const auto& m = numbers_of_a_product(a);
      using M = std::decay_t<decltype(m)>;
      const long R = a.rows();
      //// (numbers that may die before the reverse pass: copied once onto the arena, read as cut columns)
      double* kept = nullptr;
      if (!numbers_of_a_product_are_read(a)) {
            kept = ac::numbers_kept_for_a_read(R * a.cols());
            for (long j = 0; j < a.cols(); j++) {
                  const auto copy = [&](const long first, const long n) {

                        for (long i = first; i < first + n; i++) kept[j * R + i] = m.coeff(i, j);

                  };
                  ac::for_each_chunk(R, copy);
            }
      }
      Plain result;
      if constexpr (std::is_same<Plain, ac::var_matrix>::value) {
            reinterpret_cast<ac::var_matrix_storage&>(result).nico_wait(R, b.cols());
      }
      ac::operand rows;
      ac::operand columns;
      //// (the index kept on the arena by the first to read it, 1-based, shared by the others)
      const auto keep_the_index = [&]() {

            if constexpr (numbers_are_rows_of_an_index<M>::value) {
                  if (rows.integers != nullptr) return;
                  int* index = ac::integers_kept_for_a_read(R);
                  const auto& positions = m.rowIndices();
                  const auto keep = [&](const long first, const long n) {

                        for (long i = first; i < first + n; i++) index[i] = static_cast<int>(positions[i]) + 1;

                  };
                  ac::for_each_chunk(R, keep);
                  rows.kind = ac::cut_integers;
                  rows.rows = R;
                  rows.leading = R;
                  rows.integers = index;
            }

      };
      for (long k = 0; k < b.cols(); k++) {
            ac::operand right;
            (void)bind_a_product_column(right, b, k);
            //// (a vector that is held or waits, as many rows as the matrix has columns, never rows of N: its
            ////  vars made, read whole by the one operation at each chunk)
            if (right.kind == ac::held_operation && right.operation >= 0 && right.cols == 1 && right.stride == 1
                && ac::state_of_this_thread().pool[right.operation].R == a.cols()
                && !ac::rows_are_cut(a.cols())) {
                  const stan::math::var* whole = ac::whole_vars_of_the_operation(
                      static_cast<std::uintptr_t>(right.operation + 1));
                  right = ac::operand();
                  right.kind = ac::rows_are_cut(a.cols()) ? ac::cut_vars : ac::small_vars;
                  right.vars = whole;
                  right.rows = a.cols();
                  right.leading = a.cols();
            }
            const bool a_vector = (right.kind == ac::small_vars || right.kind == ac::small_numbers
                                   || right.kind == ac::cut_vars || right.kind == ac::cut_numbers)
                && right.cols == 1 && right.stride == 1 && right.rows == a.cols();
            ac::operand sum;
            //// (numbers read where they are at the rows of an index, times a small vector of vars or numbers: one
            ////  operation, the matrix read at the index's rows by each chunk, no column of it gathered first)
            bool one_operation = false;
            if constexpr (numbers_are_rows_of_an_index<M>::value) {
                  //// (made under the chunking-only switch too: an index read of data and a product run together a
                  ////  chunk is chunking, as a chain of arithmetic is; under the switch its kernel is the scalar loop a
                  ////  row, not the hand-unrolled one)
                  if (kept == nullptr && a_vector) {
                        const auto& x = m.nestedExpression();
                        keep_the_index();
                        if (columns.integers == nullptr) {
                              int* chosen = ac::integers_kept_for_a_read(a.cols());
                              for (long j = 0; j < a.cols(); j++) chosen[j] = static_cast<int>(m.colIndices()[j]);
                              columns.kind = ac::small_integers;
                              columns.rows = a.cols();
                              columns.leading = a.cols();
                              columns.integers = chosen;
                        }
                        ac::operand matrix;
                        matrix.kind = ac::rows_are_cut(x.rows()) ? ac::cut_numbers : ac::small_numbers;
                        matrix.numbers = x.data();
                        matrix.rows = x.rows();
                        matrix.cols = x.cols();
                        matrix.leading = x.outerStride();
                        sum.kind = ac::held_operation;
                        sum.rows = R;
                        sum.operation = ac::connect_rows_at_an_index_times_a_vector(matrix, right, rows, columns, R, mul_name);
                        one_operation = true;
                  }
            }
            //// (numbers copied onto the arena, or a matrix with no index read where it is, times a vector: one
            ////  operation too, each chunk reading its rows of the columns side by side)
            if (!one_operation && a_vector) {
                  ac::operand matrix;
                  matrix.kind = ac::cut_numbers;
                  matrix.rows = R;
                  matrix.cols = a.cols();
                  if (kept != nullptr) {
                        matrix.numbers = kept;
                        matrix.leading = R;
                        one_operation = true;
                  } else if constexpr (!numbers_are_rows_of_an_index<M>::value) {
                        matrix.numbers = m.data();
                        matrix.leading = m.outerStride();
                        one_operation = true;
                  }
                  if (one_operation) {
                        sum.kind = ac::held_operation;
                        sum.rows = R;
                        sum.operation = ac::connect_rows_of_a_matrix_times_a_vector(matrix, right, R, mul_name);
                  }
            }
            if (!one_operation && a.cols() > 0) {
                  auto get_col = [&](const long j) -> ac::operand {
                        ac::operand column;
                        if (kept != nullptr) {
                              column.kind = ac::cut_numbers;
                              column.numbers = kept + j * R;
                              column.rows = R;
                              column.leading = R;
                        } else if constexpr (numbers_are_rows_of_an_index<M>::value) {
                              const auto& x = m.nestedExpression();
                              ac::operand source;
                              source.rows = x.rows();
                              source.leading = source.rows;
                              source.kind = ac::rows_are_cut(source.rows) ? ac::cut_numbers : ac::small_numbers;
                              source.numbers = x.data() + static_cast<long>(m.colIndices()[j]) * x.outerStride();
                              const long g = ac::next_operation();
                              keep_the_index();
                              (void)ac::gathered_column(source, rows, g);
                              column.kind = ac::held_operation;
                              column.operation = g;
                              column.rows = R;
                        } else {
                              column.kind = ac::cut_numbers;
                              column.numbers = m.data() + j * m.outerStride();
                              column.rows = R;
                              column.leading = R;
                        }
                        return column;
                  };
                  auto get_val = [&](const long j) -> ac::operand {
                        return ac::select_a_feature(right, j);
                  };
                  sum.kind = ac::held_operation;
                  sum.rows = R;
                  sum.operation = held_connect_linear_comb_blocked(get_col, get_val, a.cols(), R);
            }
            if constexpr (std::is_same<Plain, ac::var_matrix>::value) {
                  reinterpret_cast<ac::var_matrix_storage&>(result).nico_hold_the_column(
                      k, static_cast<std::uintptr_t>(sum.operation + 1));
            } else {
                  ac::storage_of(result).nico_hold(static_cast<std::uintptr_t>(sum.operation + 1), R);
            }
      }
      return result;

}

template <typename M, typename I>
inline bool column_call_is_taken(const M& x,
                                  const I&) {

      namespace ac = ::nico::auto_chunking;
      if constexpr (std::is_same<std::decay_t<M>, ac::var_matrix>::value) {
            const auto& storage = reinterpret_cast<const ac::var_matrix_storage&>(x);
            if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()) {
                  return false;
            }
            if (ac::is_gp_tagged_storage(storage)) {
                  const long slot_idx = ac::gp_matrix_slot_index(
                      storage,
                      x.rows(),
                      x.cols());
                  return slot_idx >= 0
                         && (::nico::auto_chunking::gp_chol_state()
                                     .slots[static_cast<std::size_t>(slot_idx)]
                                     .kind
                                 == ::nico::auto_chunking::gp_slot_cov
                             || ::nico::auto_chunking::gp_chol_state()
                                        .slots[static_cast<std::size_t>(slot_idx)]
                                        .kind
                                    == ::nico::auto_chunking::gp_slot_chol);
            }
            return storage.nico_in_rows() || storage.nico_in_columns();
      } else {
            return false;
      }

}
template <typename M, typename I>
inline ::nico::auto_chunking::var_vector column_call_taken(const M& x,
                                                           const I& j) {

      stan::math::check_range("col", "j", x.cols(), j);
      return ::nico::auto_chunking::column_of_a_matrix(x, static_cast<long>(j) - 1);

}

template <typename M>
inline Eigen::Matrix<stan::math::var_value<double>, 1, -1> row_call_taken(const M& x,
                                                                       const std::size_t i) {

      stan::math::check_row_index("row", "i", x, i);
      return ::nico::auto_chunking::row_of_a_matrix(x, static_cast<Eigen::Index>(i) - 1);

}

template <::nico::chunked_var::call name, typename... P>
struct matrix_call_is_a_transpose : std::false_type {};
template <typename P>
struct matrix_call_is_a_transpose<::nico::chunked_var::call::of_transpose, P> : matrix_operand_is_a_matrix<P> {};

inline bool transpose_is_taken(const ::nico::auto_chunking::var_matrix& x) {

      namespace ac = ::nico::auto_chunking;
      const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(x);
      return ac::state_of_this_thread().inside == 0 && ac::evaluation_runs()
             && ac::chunking_is_on() && !ac::is_gp_tagged_storage(st)
             && x.rows() > 0 && x.cols() > 0
             && (st.nico_in_columns() || st.nico_in_rows() || ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.rows()) * x.cols()));

}
inline ::nico::auto_chunking::var_matrix transpose_taken(const ::nico::auto_chunking::var_matrix& x) {

      namespace ac = ::nico::auto_chunking;
      const auto& source = reinterpret_cast<const ac::var_matrix_storage&>(x);
      const bool across_columns = source.nico_in_rows()
          || (!source.nico_in_columns() && ac::rows_are_cut(x.cols()) && x.cols() > x.rows());
      const long count = across_columns ? x.rows() : x.cols();
      const long rows = across_columns ? x.cols() : x.rows();
      ac::var_matrix out;
      auto& storage = reinterpret_cast<ac::var_matrix_storage&>(out);
      if (across_columns) storage.nico_wait(x.cols(), x.rows());
      else storage.nico_wait_in_rows(x.cols(), x.rows());
      for (long j = 0; j < count; j++) {
            ac::operand slice = ac::matrix_slice(x, j, across_columns);
            if (slice.kind != ac::held_operation) {
                  ac::operand zero;
                  slice.operation = ac::connect_two_operands(slice, zero, rows, false);
            }
            const auto number = static_cast<std::uintptr_t>(slice.operation + 1);
            if (across_columns) storage.nico_hold_the_column(j, number);
            else storage.nico_hold_the_row(j, number);
      }
      return out;

}

//// (block(m, i, j, nrows, ncols) of a matrix whose columns or rows the engine holds: the same columns or rows,
////  each its range of the block, so the block is held as its source is and nothing is made whole)
template <::nico::chunked_var::call name, typename... P>
struct matrix_call_is_a_block : std::false_type {};
template <typename M, typename I, typename J, typename R, typename C>
struct matrix_call_is_a_block<::nico::chunked_var::call::of_block, M, I, J, R, C>
    : std::integral_constant<bool, matrix_operand_is_a_matrix<M>::value
                                       && std::is_integral<std::decay_t<I>>::value
                                       && std::is_integral<std::decay_t<J>>::value
                                       && std::is_integral<std::decay_t<R>>::value
                                       && std::is_integral<std::decay_t<C>>::value> {};

inline bool block_is_taken(const ::nico::auto_chunking::var_matrix& x,
                           const std::size_t i,
                           const std::size_t j,
                           const std::size_t nrows,
                           const std::size_t ncols) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs() || !ac::chunking_is_on()) return false;
      //// (an index out of range: Stan's own body runs and throws as Stan throws)
      if (i < 1 || j < 1 || nrows == 0 || ncols == 0 || i + nrows - 1 > static_cast<std::size_t>(x.rows())
          || j + ncols - 1 > static_cast<std::size_t>(x.cols())) {
            return false;
      }
      const auto& storage = reinterpret_cast<const ac::var_matrix_storage&>(x);
      return !ac::is_gp_tagged_storage(storage)
             && (storage.nico_in_columns() || storage.nico_in_rows());

}
inline ::nico::auto_chunking::var_matrix block_taken(const ::nico::auto_chunking::var_matrix& x,
                                                     const std::size_t i,
                                                     const std::size_t j,
                                                     const std::size_t nrows,
                                                     const std::size_t ncols) {

      namespace ac = ::nico::auto_chunking;
      const auto& source = reinterpret_cast<const ac::var_matrix_storage&>(x);
      const bool in_rows = source.nico_in_rows();
      const long first_row = static_cast<long>(i) - 1;
      const long first_col = static_cast<long>(j) - 1;
      const long R = static_cast<long>(nrows);
      const long C = static_cast<long>(ncols);
      //// (held as the source is: its rows when it holds rows, else its columns)
      const long count = in_rows ? R : C;
      const long first = in_rows ? first_col : first_row;
      const long length = in_rows ? C : R;
      const long full = in_rows ? x.cols() : x.rows();
      ac::var_matrix out;
      auto& storage = reinterpret_cast<ac::var_matrix_storage&>(out);
      if (in_rows) storage.nico_wait_in_rows(R, C);
      else storage.nico_wait(R, C);
      for (long k = 0; k < count; k++) {
            ac::operand slice = ac::matrix_slice(x, (in_rows ? first_row : first_col) + k, in_rows);
            if (slice.kind != ac::held_operation || first != 0 || length != full) {
                  slice = ac::range_of_an_operand(slice, first, length);
            }
            const auto number = static_cast<std::uintptr_t>(slice.operation + 1);
            if (in_rows) storage.nico_hold_the_row(k, number);
            else storage.nico_hold_the_column(k, number);
      }
      return out;

}

//// (append_col of matrices whose columns the engine holds or of column vectors it holds, any mix: the columns of
////  both side by side, each held as it is, so nothing is made whole)
template <typename T>
struct append_col_operand_is_valid
    : std::integral_constant<bool,
          matrix_operand_is_a_matrix<T>::value
          || std::is_same<std::decay_t<T>, ::nico::auto_chunking::var_vector>::value
          || held_is_double_eigen<T>::value> {};
template <typename T>
struct append_row_operand_is_valid
    : std::integral_constant<bool,
          matrix_operand_is_a_matrix<T>::value
          || std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
          || held_is_double_eigen<T>::value> {};
template <::nico::chunked_var::call name, typename... P>
struct matrix_call_is_an_append_of_columns : std::false_type {};
template <typename A, typename B>
struct matrix_call_is_an_append_of_columns<::nico::chunked_var::call::of_append_col, A, B>
    : std::integral_constant<bool, append_col_operand_is_valid<A>::value
                                       && append_col_operand_is_valid<B>::value> {};
template <::nico::chunked_var::call name, typename... P>
struct matrix_call_is_an_append_of_rows : std::false_type {};
template <typename A, typename B>
struct matrix_call_is_an_append_of_rows<::nico::chunked_var::call::of_append_row, A, B>
    : std::integral_constant<bool, append_row_operand_is_valid<A>::value
                                       && append_row_operand_is_valid<B>::value> {};

template <typename V>
inline bool held_is_not_gp_matrix(const V& x) {
      namespace ac = ::nico::auto_chunking;
      if constexpr (matrix_operand_is_a_matrix<V>::value) {
            return !ac::is_gp_tagged_storage(reinterpret_cast<const ac::var_matrix_storage&>(x));
      } else {
            return true;
      }
}
template <typename V>
inline bool held_is_col_held_mat(const V& x) {
      namespace ac = ::nico::auto_chunking;
      if constexpr (matrix_operand_is_a_matrix<V>::value) {
            const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(x);
            return !ac::is_gp_tagged_storage(st) && st.nico_in_columns();
      } else {
            return false;
      }
}
template <typename V>
inline bool held_is_row_held_mat(const V& x) {
      namespace ac = ::nico::auto_chunking;
      if constexpr (matrix_operand_is_a_matrix<V>::value) {
            const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(x);
            return !ac::is_gp_tagged_storage(st) && st.nico_in_rows();
      } else {
            return false;
      }
}
template <typename V>
inline ::nico::auto_chunking::operand held_bind_col_j(const V& x, const long j) {
      namespace ac = ::nico::auto_chunking;
      using T = std::decay_t<V>;
      if constexpr (matrix_operand_is_a_matrix<T>::value) {
            ac::operand s = ac::matrix_slice(x, j, false);
            if (s.kind == ac::held_operation) {
                  ac::operation_is_shared(static_cast<std::uintptr_t>(s.operation + 1));
                  ac::bind_a_read_of_the_nuisance_block(s);
            }
            return s;
      } else if constexpr (held_is_double_eigen<T>::value) {
            const long R = static_cast<long>(x.rows());
            ac::operand s;
            s.rows = R;
            s.cols = 1;
            s.leading = R;
            s.stride = 1;
            s.kind = ac::rows_are_cut(R) ? ac::cut_numbers : ac::small_numbers;
            constexpr bool direct = (static_cast<unsigned>(Eigen::internal::traits<T>::Flags) & Eigen::DirectAccessBit) != 0;
            if constexpr (direct) {
                  if (x.innerStride() == 1 && !T::IsRowMajor) {
                        s.numbers = x.data() + j * static_cast<long>(x.outerStride());
                        ac::keep_slice_numbers_on_arena_if_local(s, x);
                        return s;
                  }
            }
            double* kept = ac::numbers_kept_for_a_read(R);
            const auto copy_col = [&](const long first_c, const long n_c) {
                  for (long i = first_c; i < first_c + n_c; i++) kept[i] = x.coeff(i, j);
            };
            ac::for_each_chunk(R, copy_col);
            s.numbers = kept;
            return s;
      } else if constexpr (std::is_same<T, ac::var_vector>::value) {
            ac::operand s;
            if (!ac::bind_a_connected_vector(s, x)) (void)ac::bind(s, x);
            return s;
      } else {
            stan::math::var* cell = ac::vars_on_the_arena(1);
            if constexpr (std::is_same<T, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
                  using row_st = Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>;
                  if (reinterpret_cast<const row_st&>(x).nico_holds_an_operation()) {
                        new (cell) stan::math::var(ac::element_of_a_held_vector(x, j));
                  } else {
                        new (cell) stan::math::var(x.coeff(j));
                  }
            } else {
                  new (cell) stan::math::var(x.coeff(j));
            }
            ac::operand s;
            s.kind = ac::small_vars;
            s.vars = cell;
            s.rows = 1;
            s.cols = 1;
            s.leading = 1;
            s.stride = 1;
            return s;
      }
}
template <typename V>
inline ::nico::auto_chunking::operand held_bind_row_i(const V& x, const long i) {
      namespace ac = ::nico::auto_chunking;
      using T = std::decay_t<V>;
      if constexpr (matrix_operand_is_a_matrix<T>::value) {
            ac::operand s = ac::matrix_slice(x, i, true);
            if (s.kind == ac::held_operation) {
                  ac::operation_is_shared(static_cast<std::uintptr_t>(s.operation + 1));
                  ac::bind_a_read_of_the_nuisance_block(s);
            }
            return s;
      } else if constexpr (held_is_double_eigen<T>::value) {
            const long C = static_cast<long>(x.cols());
            ac::operand s;
            s.rows = C;
            s.cols = 1;
            s.leading = C;
            s.kind = ac::rows_are_cut(C) ? ac::cut_numbers : ac::small_numbers;
            constexpr bool direct = (static_cast<unsigned>(Eigen::internal::traits<T>::Flags) & Eigen::DirectAccessBit) != 0;
            if constexpr (direct) {
                  if (x.innerStride() == 1 && !T::IsRowMajor) {
                        s.numbers = x.data() + i;
                        s.stride = (C > 1) ? static_cast<long>(x.outerStride()) : 1;
                        ac::keep_slice_numbers_on_arena_if_local(s, x);
                        return s;
                  }
            }
            double* kept = ac::numbers_kept_for_a_read(C);
            const auto copy_row = [&](const long first_c, const long n_c) {
                  for (long j = first_c; j < first_c + n_c; j++) kept[j] = x.coeff(i, j);
            };
            ac::for_each_chunk(C, copy_row);
            s.numbers = kept;
            s.stride = 1;
            return s;
      } else if constexpr (std::is_same<T, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
            ac::operand s;
            if (!ac::bind_a_connected_vector(s, x)) (void)ac::bind(s, x);
            return s;
      } else {
            stan::math::var* cell = ac::vars_on_the_arena(1);
            if constexpr (std::is_same<T, ac::var_vector>::value) {
                  if (ac::storage_of(x).nico_holds_an_operation()) {
                        new (cell) stan::math::var(ac::element_of_a_held_vector(x, i));
                  } else {
                        new (cell) stan::math::var(x.coeff(i));
                  }
            } else {
                  new (cell) stan::math::var(x.coeff(i));
            }
            ac::operand s;
            s.kind = ac::small_vars;
            s.vars = cell;
            s.rows = 1;
            s.cols = 1;
            s.leading = 1;
            s.stride = 1;
            return s;
      }
}
template <typename V>
inline long columns_of_an_append_operand(const V& x) {
      return static_cast<long>(x.cols());
}
template <typename V>
inline long rows_of_an_append_operand(const V& x) {
      return static_cast<long>(x.rows());
}
template <typename A, typename B>
inline bool append_of_columns_is_taken(const A& a,
                                       const B& b) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()) return false;
      if (!ac::chunking_is_on()) return false;
      if (!held_is_not_gp_matrix(a) || !held_is_not_gp_matrix(b)) return false;
      const long R = static_cast<long>(a.rows());
      if (R <= 0 || static_cast<long>(b.rows()) != R) return false;
      const long C1 = columns_of_an_append_operand(a);
      const long C2 = columns_of_an_append_operand(b);
      if (C1 <= 0 || C2 <= 0) return false;
      if (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R) * (C1 + C2))
          && !product_operand_is_held_storage(a) && !product_operand_is_held_storage(b)) {
            return false;
      }
      // Wide mode: row-held matrices (or total cols C1+C2 cut and wider than R)
      if ((held_is_row_held_mat(a) || held_is_row_held_mat(b))
          || (ac::rows_are_cut(C1 + C2) && C1 + C2 > R
              && !held_is_col_held_mat(a) && !held_is_col_held_mat(b))) {
            return !held_is_col_held_mat(a) && !held_is_col_held_mat(b);
      }
      // Tall mode: column-held matrices/vectors (any mix with double matrices/vectors)
      if (!ac::rows_are_cut(R)) return false;
      if (held_is_row_held_mat(a) || held_is_row_held_mat(b)) return false;
      return true;

}
template <typename V>
inline void hold_the_columns_of_an_append_operand(::nico::auto_chunking::var_matrix_storage& storage,
                                                  const V& x,
                                                  long& next) {

      namespace ac = ::nico::auto_chunking;
      const long rows = static_cast<long>(x.rows());
      const long cols = columns_of_an_append_operand(x);
      for (long j = 0; j < cols; j++) {
            ac::operand slice = held_bind_col_j(x, j);
            if (slice.kind != ac::held_operation) {
                  ac::operand zero;
                  slice.operation = ac::connect_two_operands(slice, zero, rows, false);
            }
            storage.nico_hold_the_column(next++, static_cast<std::uintptr_t>(slice.operation + 1));
      }

}
template <typename A, typename B>
inline ::nico::auto_chunking::var_matrix append_of_columns_taken(const A& a,
                                                                const B& b) {

      namespace ac = ::nico::auto_chunking;
      const long R = static_cast<long>(a.rows());
      const long C1 = columns_of_an_append_operand(a);
      const long C2 = columns_of_an_append_operand(b);
      const bool wide = (held_is_row_held_mat(a) || held_is_row_held_mat(b))
                        || (ac::rows_are_cut(C1 + C2) && C1 + C2 > R
                            && !held_is_col_held_mat(a) && !held_is_col_held_mat(b));
      ac::var_matrix out;
      auto& storage = reinterpret_cast<ac::var_matrix_storage&>(out);
      if (wide) {
            storage.nico_wait_in_rows(R, C1 + C2);
            for (long i = 0; i < R; i++) {
                  ac::operand left_r = held_bind_row_i(a, i);
                  ac::operand right_r = held_bind_row_i(b, i);
                  ac::operand cat = ac::connect_columns_of_a_vector(left_r, right_r);
                  storage.nico_hold_the_row(i, static_cast<std::uintptr_t>(cat.operation + 1));
            }
            return out;
      }
      storage.nico_wait(R, C1 + C2);
      long next = 0;
      hold_the_columns_of_an_append_operand(storage, a, next);
      hold_the_columns_of_an_append_operand(storage, b, next);
      return out;

}

template <typename A, typename B>
inline bool append_of_rows_is_taken(const A& a,
                                    const B& b) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()) return false;
      if (!ac::chunking_is_on()) return false;
      if (!held_is_not_gp_matrix(a) || !held_is_not_gp_matrix(b)) return false;
      const long C = static_cast<long>(a.cols());
      if (C <= 0 || static_cast<long>(b.cols()) != C) return false;
      const long R1 = rows_of_an_append_operand(a);
      const long R2 = rows_of_an_append_operand(b);
      if (R1 <= 0 || R2 <= 0) return false;
      if (!ac::bigger_than_min_of_50_and_chunk_size((R1 + R2) * C)
          && !product_operand_is_held_storage(a) && !product_operand_is_held_storage(b)) {
            return false;
      }
      // Wide mode: stack rows of row-held matrices / row_vectors (C cut and wider than R1+R2)
      if ((held_is_row_held_mat(a) || held_is_row_held_mat(b))
          || (ac::rows_are_cut(C) && C > R1 + R2
              && !held_is_col_held_mat(a) && !held_is_col_held_mat(b))) {
            return ac::rows_are_cut(C)
                   && !held_is_col_held_mat(a) && !held_is_col_held_mat(b);
      }
      // Tall mode: concatenate each column of two tall matrices/rows
      if (held_is_row_held_mat(a) || held_is_row_held_mat(b)) return false;
      return ac::rows_are_cut(R1 + R2) || held_is_col_held_mat(a) || held_is_col_held_mat(b);

}
template <typename A, typename B>
inline ::nico::auto_chunking::var_matrix append_of_rows_taken(const A& a,
                                                             const B& b) {

      namespace ac = ::nico::auto_chunking;
      const long C = static_cast<long>(a.cols());
      const long R1 = rows_of_an_append_operand(a);
      const long R2 = rows_of_an_append_operand(b);
      const bool wide = (held_is_row_held_mat(a) || held_is_row_held_mat(b))
                        || (ac::rows_are_cut(C) && C > R1 + R2
                            && !held_is_col_held_mat(a) && !held_is_col_held_mat(b));
      ac::var_matrix out;
      auto& storage = reinterpret_cast<ac::var_matrix_storage&>(out);
      if (wide) {
            storage.nico_wait_in_rows(R1 + R2, C);
            long next = 0;
            auto hold_rows = [&](const auto& x, const long nr) {
                  for (long i = 0; i < nr; i++) {
                        ac::operand r = held_bind_row_i(x, i);
                        if (r.kind != ac::held_operation) {
                              ac::operand zero;
                              r.operation = ac::connect_two_operands(r, zero, C, false);
                        }
                        storage.nico_hold_the_row(next++, static_cast<std::uintptr_t>(r.operation + 1));
                  }
            };
            hold_rows(a, R1);
            hold_rows(b, R2);
            return out;
      }
      storage.nico_wait(R1 + R2, C);
      for (long j = 0; j < C; j++) {
            ac::operand top_c = held_bind_col_j(a, j);
            ac::operand bot_c = held_bind_col_j(b, j);
            ac::operand cat = ac::connect_columns_of_a_vector(top_c, bot_c);
            storage.nico_hold_the_column(j, static_cast<std::uintptr_t>(cat.operation + 1));
      }
      return out;

}

template <typename T>
struct replication_is_a_transpose : std::false_type {};
template <typename T>
struct replication_is_a_transpose<Eigen::Transpose<T>> : std::true_type {};

template <typename V>
inline bool replication_operand_can_bind(const V& x) {

      namespace ac = ::nico::auto_chunking;
      using T = std::decay_t<V>;
      if constexpr (replication_is_a_transpose<T>::value) {
            return replication_operand_can_bind(x.nestedExpression());
      } else if constexpr (ac::is_a_column_of_var<T>::value) {
            if (ac::storage_of(x).nico_holds_an_operation()) return true;
            return x.innerStride() == 1;
      } else if constexpr (ac::has_direct_access<T>::value) {
            return x.innerStride() == 1;
      } else {
            return false;
      }

}
template <typename V>
inline ::nico::auto_chunking::operand bind_replication_operand(const V& x) {

      namespace ac = ::nico::auto_chunking;
      using T = std::decay_t<V>;
      if constexpr (replication_is_a_transpose<T>::value) {
            return bind_replication_operand(x.nestedExpression());
      } else {
            ac::operand out;
            if (ac::vector_has_a_connection(x)) {
                  (void)ac::bind_a_connected_vector(out, x);
                  return out;
            }
            if constexpr (ac::is_a_column_of_var<T>::value) {
                  (void)ac::bind(out, x);
                  return out;
            }
            if constexpr (ac::has_direct_access<T>::value) {
                  out.kind = ac::rows_are_cut(x.size()) ? ac::cut_vars : ac::small_vars;
                  out.vars = x.data();
                  ::nico::auto_chunking::a_pointer_is_bound(out.vars);
                  out.rows = x.size();
                  out.leading = out.rows;
                  out.stride = x.innerStride();
                  ac::keep_slice_vars_on_arena_if_local(out);
            }
            return out;
      }

}
template <::nico::chunked_var::call name, typename... P>
struct matrix_call_is_a_replication : std::false_type {};
template <typename V, typename I>
struct matrix_call_is_a_replication<::nico::chunked_var::call::of_rep_matrix, V, I>
    : std::integral_constant<bool, stan::is_eigen_vector<std::decay_t<V>>::value
                                       && ::nico::chunked_var::every_call_is_a_var_eigen<std::decay_t<V>>::value
                                       && std::is_integral<std::decay_t<I>>::value> {};

template <typename V, typename I>
inline bool replication_is_taken(const V& x,
                                  const I& count) {

      namespace ac = ::nico::auto_chunking;
      const long total = static_cast<long>(count) * static_cast<long>(x.size());
      if (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(total)
          && !product_operand_is_held_storage(x)) {
            return false;
      }
      return ac::state_of_this_thread().inside == 0 && ac::evaluation_runs() && ac::chunking_is_on()
             && replication_operand_can_bind(x);

}
template <typename V, typename I>
inline ::nico::auto_chunking::var_matrix replication_taken(const V& x,
                                                           const I& count) {

      namespace ac = ::nico::auto_chunking;
      constexpr bool row_vector = std::decay_t<V>::RowsAtCompileTime == 1;
      const long copies = static_cast<long>(count);
      stan::math::check_nonnegative("rep_matrix", row_vector ? "rows" : "cols", count);
      const long length = x.size();
      const long rows = row_vector ? copies : length;
      const long cols = row_vector ? length : copies;
      ac::var_matrix out;
      if (copies == 0 || length == 0) {
            out.resize(rows, cols);
            return out;
      }
      ac::operand source = bind_replication_operand(x);
      auto& storage = reinterpret_cast<ac::var_matrix_storage&>(out);
      const bool along_source = !ac::rows_are_cut(copies) || length >= copies;
      const bool in_rows = along_source ? row_vector : !row_vector;
      if (in_rows) storage.nico_wait_in_rows(rows, cols);
      else storage.nico_wait(rows, cols);
      if (along_source) {
            if (source.kind != ac::held_operation) {
                  ac::operand one;
                  one.number = 1.0;
                  source.operation = ac::connect_two_operands(source, one, length, true);
            }
            const auto number = static_cast<std::uintptr_t>(source.operation + 1);
            for (long j = 0; j < copies; j++) {
                  if (in_rows) storage.nico_hold_the_row(j, number);
                  else storage.nico_hold_the_column(j, number);
            }
      } else {
            ac::operand one;
            one.number = 1.0;
            for (long j = 0; j < length; j++) {
                  const ac::operand element = ac::select_a_feature(source, j);
                  const long k = ac::connect_two_operands(element, one, copies, true);
                  const auto number = static_cast<std::uintptr_t>(k + 1);
                  if (in_rows) storage.nico_hold_the_row(j, number);
                  else storage.nico_hold_the_column(j, number);
            }
      }
      return out;

}

//// (to_array_1d of a held vector or of a held array: an array that holds the same operation)
template <typename Result, ::nico::chunked_var::call name, typename... P>
struct call_is_an_array_of_a_held_operation : std::false_type {};
template <typename V>
struct call_is_an_array_of_a_held_operation<std::vector<stan::math::var>, ::nico::chunked_var::call::of_to_array_1d, V>
    : std::integral_constant<bool, ::nico::auto_chunking::is_a_column_of_var<V>::value
                                       || std::is_same<V, std::vector<stan::math::var>>::value
                                       || std::is_same<V,
                                           Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value> {};

template <typename P>
inline bool array_source_is_held(const P& x) {

      if constexpr (std::is_same<std::decay_t<P>,
                                Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
            using storage_type = Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>;
            return reinterpret_cast<const storage_type&>(x).nico_holds_an_operation();
      } else {
            return ::nico::auto_chunking::is_a_held_vector(x) || ::nico::auto_chunking::is_a_held_array(x);
      }

}

template <typename Result, ::nico::chunked_var::call name, typename... P>
struct call_is_a_vector_of_a_held_array : std::false_type {};
template <typename V>
struct call_is_a_vector_of_a_held_array<::nico::auto_chunking::var_vector, ::nico::chunked_var::call::of_to_vector, V>
    : std::is_same<V, std::vector<stan::math::var_value<double>>> {};

template <typename V>
struct call_is_a_vector_of_a_held_array<Eigen::Matrix<stan::math::var_value<double>, 1, -1>,
                                       ::nico::chunked_var::call::of_to_row_vector, V>
    : std::is_same<V, std::vector<stan::math::var_value<double>>> {};

template <typename Result, typename V>
inline Result vector_of_a_held_array(const V& x) {

      namespace ac = ::nico::auto_chunking;
      if (ac::is_a_nuisance_array(x)) {
            const std::size_t pos = ac::nuisance_position_of_array(x);
            const long sz = static_cast<long>(x.size());
            Result out;
            if (!ac::rows_are_cut(sz) || ac::is_col_array_row_pos(pos)) {
                  //// (the sz nuisance values made whole as their own vector is a container made during sampling,
                  ////  whatever its size: stopped by name whenever this route runs)
                  ac::never_run_unchunked("vector_of_a_held_array (a held nuisance array made whole)",
                                          sz);
                  // out.resize(sz);
                  // if (ac::is_col_array_row_pos(pos)) {
                  //       for (long i = 0; i < sz; i++) {
                  //             out.coeffRef(i) = ac::col_array_element_at(pos, i);
                  //       }
                  // } else {
                  //       for (long i = 0; i < sz; i++) {
                  //             out.coeffRef(i) = ac::nuisance_value(pos + static_cast<std::size_t>(i));
                  //       }
                  // }
                  return out;
            }
            if constexpr (std::is_same<Result, ac::var_vector>::value) {
                  ac::storage_of(out).nico_hold(ac::hold_a_read_of_the_nuisance_block(pos, sz), sz);
            } else {
                  using row_st = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
                  reinterpret_cast<row_st&>(out).nico_hold_nuisance_row(pos, sz);
            }
            return out;
      }
      ac::operand source;
      (void)ac::bind(source, x);
      Result out;
      ac::hold_a_vector(out, source, static_cast<long>(x.size()));
      return out;

}

template <typename Result, ::nico::chunked_var::call name, typename... P>
struct call_is_a_vector_transpose : std::false_type {};
template <typename Result, typename V>
struct call_is_a_vector_transpose<Result, ::nico::chunked_var::call::of_transpose, V>
    : std::integral_constant<bool,
                            std::is_same<Result, ::nico::auto_chunking::var_vector>::value
                                || std::is_same<Result,
                                    Eigen::Matrix<stan::math::var, 1, -1>>::value> {};
template <>
struct call_is_a_vector_transpose<::nico::auto_chunking::var_vector,
                                  ::nico::chunked_var::call::of_to_vector,
                                  Eigen::Matrix<stan::math::var, 1, -1>> : std::true_type {};
template <>
struct call_is_a_vector_transpose<Eigen::Matrix<stan::math::var, 1, -1>,
                                  ::nico::chunked_var::call::of_to_row_vector,
                                  ::nico::auto_chunking::var_vector> : std::true_type {};

template <typename Result, typename V>
inline Result vector_transpose_taken(const V& x) {

      namespace ac = ::nico::auto_chunking;
      if constexpr (std::is_same<std::decay_t<V>, Eigen::Matrix<stan::math::var, 1, -1>>::value
                    && std::is_same<Result, ac::var_vector>::value) {
            if (ac::tail_row_fold_of_this_thread != nullptr) {
                  const auto& aux = *ac::tail_row_fold_of_this_thread;
                  if (aux.active_row_slice_slot >= 0) {
                        using row_storage
                            = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
                        const auto& st = reinterpret_cast<const row_storage&>(x);
                        const auto& rs = aux.row_slices[static_cast<std::size_t>(aux.active_row_slice_slot)];
                        if (rs.evaluation == ac::state_of_this_thread().evaluations
                            && st.nico_holds_an_operation() && rs.view_op >= 0
                            && st.nico_operation() == static_cast<std::uintptr_t>(rs.view_op + 1)) {
                              Result out;
                              ac::storage_of(out).nico_hold(st.nico_operation(), x.size());
                              return out;
                        }
                  }
            }
      }
      ac::operand source;
      (void)ac::bind_a_connected_vector(source, x);
      if (source.kind != ac::held_operation
          && !(source.kind == ac::cut_numbers_with_adjoints && source.operation >= 0)) {
            source = ac::range_of_an_operand(source, 0, x.size(), 1);
      }
      Result out;
      ac::hold_a_vector(out, source, x.size());
      return out;

}
template <typename Result, ::nico::chunked_var::call name, typename... P>
struct call_is_a_scaled_vector : std::false_type {};
template <typename Result, ::nico::chunked_var::call name, typename A, typename B>
struct call_is_a_scaled_vector<Result, name, A, B>
    : std::integral_constant<bool,
                            (name == ::nico::chunked_var::call::of_multiply || name == ::nico::chunked_var::call::of_nico_multiply)
                                && std::is_same<Result, Eigen::Matrix<stan::math::var, 1, -1>>::value
                                && (matrix_operand_is_a_scalar<A>::value
                                    != matrix_operand_is_a_scalar<B>::value)> {};

template <typename V>
inline bool held_scaled_row_source_is_taken(const V& v) {

      namespace ac = ::nico::auto_chunking;
      if (ac::vector_has_a_connection(v)) return true;
      if constexpr (std::is_same<std::decay_t<V>, Eigen::Matrix<double, 1, -1>>::value) {
            return ac::rows_are_cut(static_cast<long>(v.size()));
      } else if constexpr (std::is_same<std::decay_t<V>, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            return ac::rows_are_cut(static_cast<long>(v.size()));
      } else {
            return false;
      }

}
template <typename V>
inline void held_bind_scaled_row_source(::nico::auto_chunking::operand& source,
                                          const V& v) {

      namespace ac = ::nico::auto_chunking;
      source = ac::operand();
      if (ac::vector_has_a_connection(v)) {
            (void)ac::bind_a_connected_vector(source, v);
      } else if constexpr (std::is_same<std::decay_t<V>, Eigen::Matrix<double, 1, -1>>::value) {
            source.kind = ac::cut_numbers;
            source.numbers = v.data();
            source.rows = static_cast<long>(v.size());
            source.leading = source.rows;
            source.stride = 1;
            ac::keep_slice_numbers_on_arena_if_local(source, v);
      } else if constexpr (std::is_same<std::decay_t<V>, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            source.kind = ac::cut_vars;
            source.vars = v.data();
            ac::a_pointer_is_bound(source.vars);
            source.rows = static_cast<long>(v.size());
            source.leading = source.rows;
            source.stride = 1;
            ac::keep_slice_vars_on_arena_if_local(source);
      }

}
template <typename A, typename B>
inline bool scaled_vector_is_taken(const A& a,
                                   const B& b) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()
          || !ac::chunking_is_on()) {
            return false;
      }
      if constexpr (matrix_operand_is_a_scalar<A>::value) {
            return held_scaled_row_source_is_taken(b);
      } else {
            return held_scaled_row_source_is_taken(a);
      }

}
template <typename Result, typename A, typename B>
inline Result scaled_vector_taken(const A& a,
                                   const B& b) {

      namespace ac = ::nico::auto_chunking;
      ac::operand scalar;
      ac::operand source;
      if constexpr (matrix_operand_is_a_scalar<A>::value) {
            (void)ac::bind(scalar, a);
            held_bind_scaled_row_source(source, b);
      } else {
            (void)ac::bind(scalar, b);
            held_bind_scaled_row_source(source, a);
      }
      const long rows = source.rows;
      source.operation = ac::connect_two_operands(scalar, source, rows, true);
      Result out;
      ac::hold_a_vector(out, source, rows);
      return out;

}


