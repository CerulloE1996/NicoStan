#pragma once
//// -------------------------------------------------------------------------------------
//// Deferred head / tail / segment slicing for column vectors, row vectors, and 1D arrays.
template <typename T>
struct slice_is_a_vector_of_var
    : std::integral_constant<bool,
                             std::is_same<T, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                                 || std::is_same<T, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                                 || std::is_same<T, std::vector<stan::math::var_value<double>>>::value> {};
template <typename Result, ::nico::chunked_var::call name, typename... P>
struct call_is_a_vector_slice : std::false_type {};
template <typename Result, ::nico::chunked_var::call name, typename V, typename I>
struct call_is_a_vector_slice<Result, name, V, I>
    : std::integral_constant<bool,
                             (name == ::nico::chunked_var::call::of_head || name == ::nico::chunked_var::call::of_tail) && std::is_integral<I>::value
                                 && slice_is_a_vector_of_var<Result>::value> {};
template <typename Result, typename V, typename I, typename N>
struct call_is_a_vector_slice<Result, ::nico::chunked_var::call::of_segment, V, I, N>
    : std::integral_constant<bool,
                             std::is_integral<I>::value && std::is_integral<N>::value
                                 && slice_is_a_vector_of_var<Result>::value> {};

//// (a column vector of vars already on the tape: no operation held in it, no row waiting, no nuisance; bound where
////  it is by bind_a_connected_vector)
template <typename V>
inline bool a_column_of_vars_on_the_tape(const V& x) {

      using T = std::decay_t<V>;
      if constexpr (::nico::auto_chunking::is_a_column_of_var<T>::value) {
            const auto& st = ::nico::auto_chunking::storage_of(x);
            return !st.nico_holds_an_operation() && !st.nico_waits() && !st.nico_is_a_nuisance();
      } else {
            return false;
      }

}
template <typename V, typename... I>
inline bool vector_slice_is_taken(
    const V& x,
    const I...) {

      if (::nico::auto_chunking::state_of_this_thread().inside != 0
          || !::nico::auto_chunking::evaluation_runs()
          || !::nico::auto_chunking::chunking_is_on()) {
            return false;
      }
      if constexpr (std::is_same<std::decay_t<V>, std::vector<stan::math::var_value<double>>>::value) {
            return ::nico::auto_chunking::is_a_held_op_array(x)
                   || ::nico::auto_chunking::is_a_nuisance_array(x);
      } else {
            return ::nico::auto_chunking::vector_has_a_connection(x) || a_column_of_vars_on_the_tape(x);
      }

}
template <typename Result, typename V>
inline Result connected_vector_slice(
    const V& x,
    const Eigen::Index first,
    const Eigen::Index count) {

      if (count == 0) {
            return Result(0);
      }
      if constexpr (std::is_same<Result, std::vector<stan::math::var_value<double>>>::value) {
            if (::nico::auto_chunking::is_a_nuisance_array(x)) {
                  const std::size_t npos = ::nico::auto_chunking::nuisance_position_of_array(x);
                  if (::nico::auto_chunking::is_col_array_row_pos(npos)) {
                        // std::vector<stan::math::var_value<double>> out(static_cast<std::size_t>(count));
                        // for (Eigen::Index i = 0; i < count; i++) {
                        //       out[static_cast<std::size_t>(i)] = ::nico::auto_chunking::col_array_element_at(
                        //           npos,
                        //           first + i);
                        // }
                        // return out;
                        //// (a row of an array of vectors gathers one row of each column's own operation: there is no
                        ////  slot of the workspace for it yet, so it stops by name, never a container made here)
                        throw std::domain_error("auto-chunking: a slice of a row of an array of vectors is not "
                                                "chunked yet (connected_vector_slice, a row of an array of vectors)");
                  }
                  const std::size_t base_pos = npos + static_cast<std::size_t>(first);
                  // if (::nico::auto_chunking::rows_are_cut(static_cast<long>(count))) {
                  //       return ::nico::auto_chunking::make_a_held_op_array(
                  //           ::nico::auto_chunking::hold_a_read_of_the_nuisance_block(
                  //               base_pos,
                  //               count),
                  //           static_cast<long>(count));
                  // }
                  // std::vector<stan::math::var_value<double>> out(static_cast<std::size_t>(count));
                  // for (Eigen::Index i = 0; i < count; i++) {
                  //       out[static_cast<std::size_t>(i)] = ::nico::auto_chunking::nuisance_value(
                  //           base_pos + static_cast<std::size_t>(i));
                  // }
                  // return out;
                  //// (a slice of the nuisance block of any length: the held read the cut case already used, its
                  ////  rows read from the block through the op's workspace, never a vector made here)
                  const std::uintptr_t read_of_the_block = ::nico::auto_chunking::hold_a_read_of_the_nuisance_block(base_pos,
                                                                                                                  count);
                  return ::nico::auto_chunking::make_a_held_op_array(read_of_the_block,
                                                                     static_cast<long>(count));
            }
            return ::nico::auto_chunking::range_of_a_held_array(
                x,
                first,
                count);
      } else {
            ::nico::auto_chunking::operand source;
            (void)::nico::auto_chunking::bind_a_connected_vector(
                source,
                x);
            source = ::nico::auto_chunking::range_of_an_operand(
                source,
                first,
                count,
                1);
            Result out;
            ::nico::auto_chunking::hold_a_vector(
                out,
                source,
                count);
            return out;
      }

}
template <typename Result, ::nico::chunked_var::call name, typename V, typename I>
inline Result vector_slice_taken(
    const V& x,
    const I count) {

      const std::size_t n = static_cast<std::size_t>(count);
      if (n != 0) {
            if constexpr (std::is_same<std::decay_t<V>, std::vector<stan::math::var_value<double>>>::value) {
                  stan::math::check_std_vector_index(
                      name == ::nico::chunked_var::call::of_head ? "head" : "tail",
                      "n",
                      x,
                      n);
            } else {
                  stan::math::check_vector_index(
                      name == ::nico::chunked_var::call::of_head ? "head" : "tail",
                      "n",
                      x,
                      n);
            }
      }
      const Eigen::Index first = name == ::nico::chunked_var::call::of_head
          ? 0
          : static_cast<Eigen::Index>(x.size()) - static_cast<Eigen::Index>(n);
      return connected_vector_slice<Result>(
          x,
          first,
          static_cast<Eigen::Index>(n));

}
template <typename Result, ::nico::chunked_var::call name, typename V, typename I, typename N>
inline Result vector_slice_taken(
    const V& x,
    const I start,
    const N count) {

      const std::size_t i = static_cast<std::size_t>(start);
      const std::size_t n = static_cast<std::size_t>(count);
      if constexpr (std::is_same<std::decay_t<V>, std::vector<stan::math::var_value<double>>>::value) {
            stan::math::check_greater(
                "segment",
                "i",
                i,
                0.0);
            stan::math::check_less_or_equal(
                "segment",
                "i",
                i,
                x.size());
            if (n != 0) {
                  stan::math::check_greater(
                      "segment",
                      "i+n-1",
                      i + n - 1,
                      0.0);
                  stan::math::check_less_or_equal(
                      "segment",
                      "i+n-1",
                      i + n - 1,
                      static_cast<std::size_t>(x.size()));
            }
      } else {
            stan::math::check_greater(
                "segment",
                "n",
                i,
                0.0);
            stan::math::check_less_or_equal(
                "segment",
                "n",
                i,
                static_cast<std::size_t>(x.size()));
            if (n != 0) {
                  stan::math::check_greater(
                      "segment",
                      "n",
                      i + n - 1,
                      0.0);
                  stan::math::check_less_or_equal(
                      "segment",
                      "n",
                      i + n - 1,
                      static_cast<std::size_t>(x.size()));
            }
      }
      return connected_vector_slice<Result>(
          x,
          static_cast<Eigen::Index>(i - 1),
          static_cast<Eigen::Index>(n));

}

template <typename Result, ::nico::chunked_var::call name, typename... P>
struct call_is_a_vector_reshape : std::false_type {};
template <typename V>
struct call_is_a_vector_reshape<::nico::auto_chunking::var_matrix, ::nico::chunked_var::call::of_to_matrix, V>
    : stan::is_eigen_vector<std::decay_t<V>> {};
template <typename V, typename R, typename C>
struct call_is_a_vector_reshape<::nico::auto_chunking::var_matrix, ::nico::chunked_var::call::of_to_matrix, V, R, C>
    : std::integral_constant<bool, std::is_integral<R>::value && std::is_integral<C>::value> {};
template <typename V, typename R, typename C, typename B>
struct call_is_a_vector_reshape<::nico::auto_chunking::var_matrix, ::nico::chunked_var::call::of_to_matrix, V, R, C, B>
    : std::integral_constant<
          bool,
          std::is_integral<R>::value && std::is_integral<C>::value && std::is_same<std::decay_t<B>, bool>::value> {};

template <typename V, typename R, typename C>
inline bool vector_reshape_is_taken(
    const V& x,
    const R,
    const C) {

      if (::nico::auto_chunking::state_of_this_thread().inside != 0
          || !::nico::auto_chunking::evaluation_runs()
          || !::nico::auto_chunking::chunking_is_on()) {
            return false;
      }
      if constexpr (std::is_same<std::decay_t<V>, std::vector<stan::math::var_value<double>>>::value) {
            return ::nico::auto_chunking::is_a_held_op_array(x)
                   || ::nico::auto_chunking::is_a_nuisance_array(x);
      } else if constexpr (std::is_same<std::decay_t<V>, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
            const auto& st = reinterpret_cast<const row_storage&>(x);
            return ::nico::auto_chunking::vector_has_a_connection(x)
                   || (!st.nico_holds_an_operation() && !st.nico_waits() && !st.nico_is_a_nuisance_row());
      } else {
            return ::nico::auto_chunking::vector_has_a_connection(x) || a_column_of_vars_on_the_tape(x);
      }

}
template <typename V, typename R, typename C>
inline bool vector_reshape_is_taken(
    const V& x,
    const R rows,
    const C cols,
    const bool) {

      return vector_reshape_is_taken(
          x,
          rows,
          cols);

}
template <typename V, typename R, typename C>
inline Eigen::Matrix<stan::math::var_value<double>, -1, -1> vector_reshape_taken(
    const V& x,
    const R rows,
    const C cols,
    const bool column_major) {

      namespace ac = ::nico::auto_chunking;
      stan::math::check_nonnegative(
          "to_matrix",
          "rows",
          rows);
      stan::math::check_nonnegative(
          "to_matrix",
          "cols",
          cols);
      stan::math::check_size_match(
          "to_matrix",
          "rows * cols",
          static_cast<long>(rows) * cols,
          "vector size",
          x.size());
      Eigen::Matrix<stan::math::var_value<double>, -1, -1> out;
      if (rows == 0 || cols == 0) {
            out.resize(
                rows,
                cols);
            return out;
      }
      ::nico::auto_chunking::operand source;
      if constexpr (std::is_same<std::decay_t<V>, std::vector<stan::math::var_value<double>>>::value) {
            (void)::nico::auto_chunking::bind(
                source,
                x);
      } else if constexpr (std::is_same<std::decay_t<V>, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            if (!::nico::auto_chunking::bind_a_connected_vector(
                    source,
                    x)) {
                  const long elements = static_cast<long>(x.size());
                  stan::math::var* kept = ac::vars_kept_for_a_read(elements);
                  std::memcpy(
                      kept,
                      x.data(),
                      static_cast<std::size_t>(elements) * sizeof(stan::math::var));
                  source.kind = ac::rows_are_cut(elements) ? ac::cut_vars : ac::small_vars;
                  source.vars = kept;
                  source.rows = elements;
            }
      } else {
            (void)::nico::auto_chunking::bind_a_connected_vector(
                source,
                x);
      }
      auto& storage = reinterpret_cast<ac::var_matrix_storage&>(out);
      //// (more columns than rows, or a few rows with multiple columns: store in rows)
      const bool in_rows = rows < cols
          || (cols > 1 && !ac::rows_can_wait(static_cast<long>(rows)));
      if (in_rows) {
            storage.nico_wait_in_rows(
                rows,
                cols);
      } else {
            storage.nico_wait(
                rows,
                cols);
      }
      const long count = in_rows ? rows : cols;
      const long length = in_rows ? cols : rows;
      for (long j = 0; j < count; j++) {
            const long first = column_major
                ? (in_rows ? j : j * static_cast<long>(rows))
                : (in_rows ? j * static_cast<long>(cols) : j);
            const long stride = column_major
                ? (in_rows ? static_cast<long>(rows) : 1L)
                : (in_rows ? 1L : static_cast<long>(cols));
            const ac::operand slice = ac::range_of_an_operand(
                source,
                first,
                length,
                stride);
            const std::uintptr_t number = ac::held_operation_handle_of(
                slice,
                length);
            ac::operation_is_shared(number);
            if (in_rows) {
                  storage.nico_hold_the_row(
                      j,
                      number);
            } else {
                  storage.nico_hold_the_column(
                      j,
                      number);
            }
      }
      return out;

}
template <typename V, typename R, typename C>
inline Eigen::Matrix<stan::math::var_value<double>, -1, -1> vector_reshape_taken(
    const V& x,
    const R rows,
    const C cols) {

      return vector_reshape_taken(
          x,
          rows,
          cols,
          true);

}

template <typename V>
inline bool vector_reshape_is_taken(const V& x) {

      return vector_reshape_is_taken(x, x.rows(), x.cols());

}
template <typename V>
inline ::nico::auto_chunking::var_matrix vector_reshape_taken(const V& x) {

      return vector_reshape_taken(x, x.rows(), x.cols());

}

template <typename T>
struct vector_is_a_numeric_constant : std::false_type {};
template <typename S, typename M>
struct vector_is_a_numeric_constant<Eigen::CwiseNullaryOp<Eigen::internal::scalar_constant_op<S>, M>>
    : std::integral_constant<bool, std::is_arithmetic<S>::value && M::ColsAtCompileTime == 1> {};

template <typename Result, ::nico::chunked_var::call name, typename... P>
struct call_is_a_vector_append : std::false_type {};
template <typename Result, typename A, typename B>
struct call_is_a_vector_append<Result, ::nico::chunked_var::call::of_append_row, A, B>
    : std::is_same<Result, ::nico::auto_chunking::var_vector> {};
template <typename Result, typename A, typename B>
struct call_is_a_vector_append<Result, ::nico::chunked_var::call::of_append_col, A, B>
    : std::is_same<Result, Eigen::Matrix<stan::math::var_value<double>, 1, -1>> {};
template <typename Result, typename A, typename B>
struct call_is_a_vector_append<Result, ::nico::chunked_var::call::of_append_array, A, B>
    : std::is_same<Result, std::vector<stan::math::var_value<double>>> {};

template <typename V>
inline bool vector_for_append_is_available(const V& x) {

      namespace ac = ::nico::auto_chunking;
      if (ac::vector_has_a_connection(x)) return true;
      if constexpr (vector_is_a_numeric_constant<std::decay_t<V>>::value) return true;
      ac::operand out;
      return ac::bind(out, x) && out.cols == 1;

}
template <typename V>
inline void bind_a_vector_for_append(::nico::auto_chunking::operand& out,
                                     const V& x) {

      namespace ac = ::nico::auto_chunking;
      if constexpr (vector_is_a_numeric_constant<std::decay_t<V>>::value) {
            out.number = static_cast<double>(x.functor()());
            out.rows = x.size();
      } else {
            if (ac::vector_has_a_connection(x)) (void)ac::bind_a_connected_vector(out, x);
            else (void)ac::bind(out, x);
      }

}
template <typename V>
inline bool vector_or_array_has_cut_or_connection(const V& x) {

      namespace ac = ::nico::auto_chunking;
      if (ac::vector_has_a_connection(x)) return true;
      if constexpr (std::is_same<std::decay_t<V>, std::vector<stan::math::var_value<double>>>::value) {
            return ac::is_a_held_array(x) || ac::is_a_nuisance_array(x)
                   || ac::rows_are_cut(static_cast<long>(x.size()));
      } else if constexpr (ac::is_a_column_of_var<std::decay_t<V>>::value
                           || std::is_same<std::decay_t<V>,
                                           Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
            return ac::rows_are_cut(static_cast<long>(x.size()));
      } else {
            return false;
      }

}
template <typename A, typename B>
inline bool vector_append_is_taken(const A& a,
                                    const B& b) {

      namespace ac = ::nico::auto_chunking;
      return ac::state_of_this_thread().inside == 0 && ac::evaluation_runs() && ac::chunking_is_on()
             && (vector_or_array_has_cut_or_connection(a) || vector_or_array_has_cut_or_connection(b))
             && vector_for_append_is_available(a) && vector_for_append_is_available(b);

}
template <typename Plain, typename A, typename B>
inline Plain vector_append_taken(const A& a,
                                 const B& b) {

      namespace ac = ::nico::auto_chunking;
      ac::operand left;
      ac::operand right;
      (void)bind_a_vector_for_append(left, a);
      (void)bind_a_vector_for_append(right, b);
      for (ac::operand* source : {&left, &right}) {
            if (ac::is_one(*source)) {
                  const long k = ac::connect_two_operands(*source, ac::operand(), source->rows, false);
                  source->kind = ac::held_operation;
                  source->operation = k;
            }
      }
      const ac::operand joined = ac::connect_columns_of_a_vector(left, right);
      if constexpr (std::is_same<Plain, std::vector<stan::math::var_value<double>>>::value) {
            return ac::held_array(static_cast<std::uintptr_t>(joined.operation + 1), joined.rows);
      } else {
            Plain out;
            ac::hold_a_vector(out, joined, joined.rows);
            return out;
      }

}

//// -------------------------------------------------------------------------------------
//// Deferred 2D append_array for held column-arrays of var, vector, and row_vector
template <typename Result, ::nico::chunked_var::call name, typename... P>
struct call_is_a_2d_array_append : std::false_type {};
template <typename Result, typename A, typename B>
struct call_is_a_2d_array_append<Result, ::nico::chunked_var::call::of_append_array, A, B>
    : std::integral_constant<
          bool,
          std::is_same<std::decay_t<A>, Result>::value
              && std::is_same<std::decay_t<B>, Result>::value
              && (std::is_same<Result, std::vector<std::vector<stan::math::var_value<double>>>>::value
                  || std::is_same<Result, std::vector<Eigen::Matrix<stan::math::var_value<double>, -1, 1>>>::value
                  || std::is_same<Result, std::vector<Eigen::Matrix<stan::math::var_value<double>, 1, -1>>>::value)> {};

template <typename A>
inline bool array_2d_append_layout(
    const A& arr,
    Eigen::Index& cols_out,
    const std::uintptr_t*& col_ops_out,
    int& source_kind_out,
    std::size_t& base_pos_out,
    std::size_t& stride_out,
    const stan::math::var_value<double>*& param_base_out,
    Eigen::Index& param_stride_out) {

      cols_out = 0;
      col_ops_out = nullptr;
      source_kind_out = 0;
      base_pos_out = 0;
      stride_out = 0;
      param_base_out = nullptr;
      param_stride_out = 0;
      if (arr.empty()) {
            return false;
      }
      const ::nico::auto_chunking::tail_row_fold_state::column_array_hint* const hint
          = ::nico::auto_chunking::find_column_array_hint(arr);
      if (hint != nullptr && hint->cols >= 1) {
            cols_out = hint->cols;
            col_ops_out = hint->col_ops;
            source_kind_out = 1;
            return true;
      }
      if (::nico::auto_chunking::match_nuisance_array_layout(
              arr,
              base_pos_out,
              cols_out,
              stride_out)
          && cols_out >= 1) {
            source_kind_out = 2;
            return true;
      }
      if (::nico::auto_chunking::match_parameter_array_layout(
              arr,
              param_base_out,
              cols_out,
              param_stride_out)
          && cols_out >= 1) {
            source_kind_out = 3;
            return true;
      }
      return false;

}

template <typename A, typename B>
inline bool array_2d_append_is_taken(
    const A& a,
    const B& b) {

      if (::nico::auto_chunking::state_of_this_thread().inside != 0
          || !::nico::auto_chunking::evaluation_runs()
          || !::nico::auto_chunking::chunking_is_on()) {
            return false;
      }
      const Eigen::Index rows_a = static_cast<Eigen::Index>(a.size());
      const Eigen::Index rows_b = static_cast<Eigen::Index>(b.size());
      const Eigen::Index total_rows = rows_a + rows_b;
      if (total_rows <= 0 || !::nico::auto_chunking::rows_are_cut(static_cast<long>(total_rows))) {
            return false;
      }
      Eigen::Index cols_a = 0;
      const std::uintptr_t* ops_a = nullptr;
      int kind_a = 0;
      std::size_t base_a = 0;
      std::size_t stride_a = 0;
      const stan::math::var_value<double>* pbase_a = nullptr;
      Eigen::Index pstride_a = 0;
      Eigen::Index cols_b = 0;
      const std::uintptr_t* ops_b = nullptr;
      int kind_b = 0;
      std::size_t base_b = 0;
      std::size_t stride_b = 0;
      const stan::math::var_value<double>* pbase_b = nullptr;
      Eigen::Index pstride_b = 0;
      if (rows_a == 0) {
            return array_2d_append_layout(
                b,
                cols_b,
                ops_b,
                kind_b,
                base_b,
                stride_b,
                pbase_b,
                pstride_b);
      }
      if (rows_b == 0) {
            return array_2d_append_layout(
                a,
                cols_a,
                ops_a,
                kind_a,
                base_a,
                stride_a,
                pbase_a,
                pstride_a);
      }
      const bool ok_a = array_2d_append_layout(
          a,
          cols_a,
          ops_a,
          kind_a,
          base_a,
          stride_a,
          pbase_a,
          pstride_a);
      const bool ok_b = array_2d_append_layout(
          b,
          cols_b,
          ops_b,
          kind_b,
          base_b,
          stride_b,
          pbase_b,
          pstride_b);
      return ok_a && ok_b && cols_a == cols_b && cols_a >= 1;

}

template <typename Plain, typename A, typename B>
inline Plain array_2d_append_taken(
    const A& a,
    const B& b) {

      const Eigen::Index rows_a = static_cast<Eigen::Index>(a.size());
      const Eigen::Index rows_b = static_cast<Eigen::Index>(b.size());
      const Eigen::Index total_rows = rows_a + rows_b;
      Eigen::Index cols_a = 0;
      const std::uintptr_t* ops_a = nullptr;
      int kind_a = 0;
      std::size_t base_a = 0;
      std::size_t stride_a = 0;
      const stan::math::var_value<double>* pbase_a = nullptr;
      Eigen::Index pstride_a = 0;
      Eigen::Index cols_b = 0;
      const std::uintptr_t* ops_b = nullptr;
      int kind_b = 0;
      std::size_t base_b = 0;
      std::size_t stride_b = 0;
      const stan::math::var_value<double>* pbase_b = nullptr;
      Eigen::Index pstride_b = 0;
      if (rows_a > 0) {
            (void)array_2d_append_layout(
                a,
                cols_a,
                ops_a,
                kind_a,
                base_a,
                stride_a,
                pbase_a,
                pstride_a);
      }
      if (rows_b > 0) {
            (void)array_2d_append_layout(
                b,
                cols_b,
                ops_b,
                kind_b,
                base_b,
                stride_b,
                pbase_b,
                pstride_b);
      }
      const Eigen::Index cols = (rows_a > 0) ? cols_a : cols_b;
      //// (the joined column operations: the chain's vector of this place, made once and the same at every call; it
      ////  grows only before the seal, a larger size after it is an error naming it; no array on the stack)
      std::uintptr_t* const joined_ops = reinterpret_cast<std::uintptr_t*>(
          ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2611240006L>>(
              std::max(1L, static_cast<long>(cols))).data());
      for (Eigen::Index c = 0; c < cols; c++) {
            std::uintptr_t op_a = 0;
            if (rows_a > 0) {
                  if (kind_a == 2) {
                        op_a = ::nico::auto_chunking::hold_a_strided_nuisance_column(
                            base_a + static_cast<std::size_t>(c),
                            rows_a,
                            static_cast<Eigen::Index>(stride_a));
                  } else if (kind_a == 3) {
                        op_a = ::nico::auto_chunking::hold_a_read_of_the_parameters(
                            pbase_a + c,
                            rows_a,
                            pstride_a);
                  } else {
                        op_a = ops_a[c];
                  }
                  ::nico::auto_chunking::operation_is_shared(op_a);
            }
            std::uintptr_t op_b = 0;
            if (rows_b > 0) {
                  if (kind_b == 2) {
                        op_b = ::nico::auto_chunking::hold_a_strided_nuisance_column(
                            base_b + static_cast<std::size_t>(c),
                            rows_b,
                            static_cast<Eigen::Index>(stride_b));
                  } else if (kind_b == 3) {
                        op_b = ::nico::auto_chunking::hold_a_read_of_the_parameters(
                            pbase_b + c,
                            rows_b,
                            pstride_b);
                  } else {
                        op_b = ops_b[c];
                  }
                  ::nico::auto_chunking::operation_is_shared(op_b);
            }
            if (rows_a > 0 && rows_b > 0) {
                  const ::nico::auto_chunking::operand left_op
                      = ::nico::auto_chunking::operand_of_an_operation(
                            static_cast<long>(op_a) - 1);
                  const ::nico::auto_chunking::operand right_op
                      = ::nico::auto_chunking::operand_of_an_operation(
                            static_cast<long>(op_b) - 1);
                  const ::nico::auto_chunking::operand joined
                      = ::nico::auto_chunking::connect_columns_of_a_vector(
                            left_op,
                            right_op);
                  joined_ops[c] = static_cast<std::uintptr_t>(joined.operation + 1);
            } else if (rows_a > 0) {
                  joined_ops[c] = op_a;
            } else {
                  joined_ops[c] = op_b;
            }
      }
      Plain out(static_cast<std::size_t>(total_rows));
      ::nico::auto_chunking::rebind_2d_column_array_storage(
          out,
          total_rows,
          cols,
          joined_ops);
      return out;

}

template <typename T>
struct row_operand_is_a_block : std::false_type {};
template <typename T, int R, int C, bool Panel>
struct row_operand_is_a_block<Eigen::Block<T, R, C, Panel>> : std::true_type {};
template <typename T>
struct row_operand_has_a_block : row_operand_is_a_block<T> {};
template <typename T>
struct row_operand_has_a_block<Eigen::Transpose<T>> : row_operand_has_a_block<std::decay_t<T>> {};

template <bool Bind, typename V>
inline bool connect_a_block_row(::nico::auto_chunking::operand& out,
                                 const V& x,
                                 const long first_row,
                                 const long first_column,
                                 const long count,
                                 const bool across_columns) {

      namespace ac = ::nico::auto_chunking;
      using T = std::decay_t<V>;
      if constexpr (row_operand_is_a_block<T>::value) {
            return connect_a_block_row<Bind>(out, x.nestedExpression(), first_row + x.startRow(),
                                              first_column + x.startCol(), count, across_columns);
      } else if constexpr (product_operand_is_a_transpose<T>::value) {
            return connect_a_block_row<Bind>(out, x.nestedExpression(), first_column, first_row,
                                              count, !across_columns);
      } else if constexpr (std::is_same<T, ac::var_matrix>::value
                           || ac::is_a_column_of_var<T>::value
                           || std::is_same<T, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            if (count <= 0 || first_row < 0 || first_column < 0
                || first_row >= x.rows() || first_column >= x.cols()) return false;
            if (count > (across_columns ? x.cols() - first_column : x.rows() - first_row)) return false;
            bool held;
            if constexpr (std::is_same<T, ac::var_matrix>::value) {
                  held = ac::element_is_the_engines(x);
            } else {
                  held = ac::vector_has_a_connection(x);
            }
            if (!held) {
                  if (count != 1) return false;
                  if constexpr (Bind) {
                        (void)ac::bind(out, x.coeff(first_row, first_column));
                        out.object = nullptr;
                  }
                  return true;
            }
            if constexpr (Bind) {
                  ac::operand source;
                  if constexpr (std::is_same<T, ac::var_matrix>::value) {
                        source = ac::matrix_slice(x, across_columns ? first_row : first_column,
                                                   across_columns);
                  } else {
                        if (!ac::bind_a_connected_vector(source, x)) return false;
                  }
                  const long first = std::is_same<T, ac::var_matrix>::value
                      ? (across_columns ? first_column : first_row) : first_row + first_column;
                  out = first == 0 && count == source.rows
                      ? source : ac::range_of_an_operand(source, first, count);
                  out.object = nullptr;
            }
            return true;
      } else {
            return false;
      }

}

template <typename V>
inline bool row_operand_is_available(const V& x) {

      if constexpr (matrix_operand_is_a_scalar<V>::value) {
            return true;
      } else if constexpr (row_operand_has_a_block<std::decay_t<V>>::value) {
            ::nico::auto_chunking::operand source;
            return x.rows() == 1 && connect_a_block_row<false>(source, x, 0, 0, x.cols(), true);
      } else if constexpr (every_call_is_an_eigen<std::decay_t<V>>::value) {
            return product_row_is_available(x)
                   && (::nico::auto_chunking::vector_has_a_connection(x) || x.size() == 1);
      } else {
            return false;
      }

}
//// (a vector or row that holds an operation; one of Stan's own vars, of more than one element)
template <typename V>
inline bool row_operand_is_held(const V& x) {

      using T = std::decay_t<V>;
      if constexpr (product_operand_is_a_transpose<T>::value) {
            return row_operand_is_held(x.nestedExpression());
      } else if constexpr (::nico::auto_chunking::is_a_column_of_var<T>::value
                           || std::is_same<T, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            return ::nico::auto_chunking::vector_has_a_connection(x);
      } else {
            return false;
      }

}
//// (the elements of a row operand: one for a scalar)
template <typename V>
inline long row_operand_size(const V& x) {

      if constexpr (matrix_operand_is_a_scalar<V>::value) {
            return 1;
      } else {
            return static_cast<long>(x.size());
      }

}
template <typename V>
inline bool row_operand_is_stans_own(const V& x) {

      using T = std::decay_t<V>;
      if constexpr (product_operand_is_a_transpose<T>::value) {
            return row_operand_is_stans_own(x.nestedExpression());
      } else if constexpr (::nico::auto_chunking::is_a_column_of_var<T>::value
                           || std::is_same<T, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            return !::nico::auto_chunking::vector_has_a_connection(x) && x.size() > 1;
      } else if constexpr (stan::is_eigen_vector<T>::value
                           && std::is_same<stan::value_type_t<T>, double>::value) {
            return x.size() > 1;
      } else {
            return false;
      }

}
template <typename V>
inline bool bind_a_row_operand(::nico::auto_chunking::operand& out,
                                const V& x) {

      namespace ac = ::nico::auto_chunking;
      using T = std::decay_t<V>;
      if constexpr (matrix_operand_is_a_scalar<V>::value) {
            return ac::bind(out, x);
      } else if constexpr (stan::is_eigen_vector<T>::value
                           && std::is_same<stan::value_type_t<T>, double>::value) {
            return ac::bind(out, x);
      } else if constexpr (row_operand_has_a_block<T>::value) {
            return x.rows() == 1 && connect_a_block_row<true>(out, x, 0, 0, x.cols(), true);
      } else if constexpr (product_operand_is_a_transpose<T>::value) {
            return bind_a_row_operand(out, x.nestedExpression());
      } else if constexpr (ac::is_a_column_of_var<T>::value
                           || std::is_same<T, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            if (ac::vector_has_a_connection(x)) return ac::bind_a_connected_vector(out, x);
            //// (Stan's own vars beside a held row: read where they are)
            if (x.size() != 1) return ac::bind_stans_own_vars(out, x);
            const bool bound = ac::bind(out, x.coeff(0));
            out.object = nullptr;
            return bound;
      } else {
            return false;
      }

}
//// (what a row operand is made of, under its blocks and transposes, holds nothing of the engine's: a scalar, or
////  vars of Stan's own)
template <typename V>
inline bool row_operand_is_made_of_stans_own(const V& x) {

      namespace ac = ::nico::auto_chunking;
      using T = std::decay_t<V>;
      if constexpr (matrix_operand_is_a_scalar<V>::value) {
            return true;
      } else if constexpr (row_operand_is_a_block<T>::value || product_operand_is_a_transpose<T>::value) {
            return row_operand_is_made_of_stans_own(x.nestedExpression());
      } else if constexpr (std::is_same<T, ac::var_matrix>::value) {
            return !ac::element_is_the_engines(x);
      } else if constexpr (ac::is_a_column_of_var<T>::value
                           || std::is_same<T, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            return !ac::vector_has_a_connection(x);
      } else {
            return false;
      }

}
//// (one value with nothing of the engine's in it: a scalar, or one element of Stan's own vars)
template <typename V>
inline bool row_operand_is_one_value_of_stans_own(const V& x) {

      return row_operand_size(x) == 1 && row_operand_is_made_of_stans_own(x);

}
template <::nico::chunked_var::call name, typename... P>
struct row_binary_name : std::false_type {};
template <::nico::chunked_var::call name, typename A, typename B>
struct row_binary_name<name, A, B>
    : std::integral_constant<bool, name == ::nico::chunked_var::call::of_add || name == ::nico::chunked_var::call::of_subtract
                                       || name == ::nico::chunked_var::call::of_elt_multiply || name == ::nico::chunked_var::call::of_elt_divide
                                       || name == ::nico::chunked_var::call::of_divide || name == ::nico::chunked_var::call::of_fmin
                                       || name == ::nico::chunked_var::call::of_fmax
                                       || (name == ::nico::chunked_var::call::of_multiply
                                           && (matrix_operand_is_a_scalar<A>::value
                                               != matrix_operand_is_a_scalar<B>::value))> {};
template <typename A, typename B>
inline bool row_binary_is_taken(const A& a,
                                 const B& b) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()
            || !ac::chunking_is_on()) return false;
      if (row_operand_is_available(a) && row_operand_is_available(b)) {
            //// (two single values with nothing of the engine's in either: Stan's own call, no operation made)
            return !(row_operand_is_one_value_of_stans_own(a) && row_operand_is_one_value_of_stans_own(b));
      }
      //// (a held row and a row of Stan's own vars of the same size: taken, the vars read where they are)
      return (row_operand_is_held(a) && row_operand_is_stans_own(b)
              && row_operand_size(b) == row_operand_size(a))
             || (row_operand_is_held(b) && row_operand_is_stans_own(a)
                 && row_operand_size(a) == row_operand_size(b));

}
template <typename Result, ::nico::chunked_var::call name, typename A, typename B>
inline Result row_binary_taken(const A& a,
                                const B& b) {

      namespace ac = ::nico::auto_chunking;
      if constexpr (!matrix_operand_is_a_scalar<A>::value && !matrix_operand_is_a_scalar<B>::value) {
            stan::math::check_matching_dims(names_of_the_calls[static_cast<int>(name)], "a", a, "b", b);
      }
      ac::operand left;
      ac::operand right;
      (void)bind_a_row_operand(left, a);
      (void)bind_a_row_operand(right, b);
      const long rows = ac::is_one(left) ? right.rows : left.rows;
      const long k = ac::connect_two_operands(left, right, rows, false);
      ac::operation& op = ac::state_of_this_thread().pool[k];
      op.name = static_cast<int>(name);
      if constexpr (name == ::nico::chunked_var::call::of_subtract) {
            ac::kernel_of_two_operands<ac::values_of_difference_of_two>::choose(op);
      } else if constexpr (name == ::nico::chunked_var::call::of_elt_multiply || name == ::nico::chunked_var::call::of_multiply) {
            ac::kernel_of_two_operands<ac::values_of_product_of_two>::choose(op);
      } else if constexpr (name == ::nico::chunked_var::call::of_elt_divide || name == ::nico::chunked_var::call::of_divide) {
            ac::kernel_of_two_operands<ac::values_of_quotient_of_two>::choose(op);
      } else if constexpr (name == ::nico::chunked_var::call::of_fmin || name == ::nico::chunked_var::call::of_fmax) {
            ac::kernel_of<name>::choose(op);
      }
      op.replay = &ac::replay_of_two_operands<name>;
      ac::operand source;
      source.kind = ac::held_operation;
      source.rows = rows;
      source.operation = k;
      Result result;
      ac::hold_a_vector(result, source, rows);
      return result;

}

//// (dot product of corresponding rows of two matrices of equal dimensions, returning a column vector)
template <typename P>
struct rows_dot_product_operand_is_numbers
    : std::integral_constant<bool, stan::is_eigen<std::decay_t<P>>::value
                                       && stan::is_constant_all<std::decay_t<P>>::value
                                       && std::is_same<stan::value_type_t<std::decay_t<P>>, double>::value> {};
template <typename P>
struct rows_dot_product_operand_is_vars
    : std::integral_constant<bool, std::is_same<std::decay_t<P>, ::nico::auto_chunking::var_matrix>::value
                                       || ::nico::auto_chunking::is_a_column_of_var<std::decay_t<P>>::value> {};
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_rows_dot_product : std::false_type {};
template <typename A, typename B>
struct call_is_rows_dot_product<::nico::auto_chunking::var_vector, ::nico::chunked_var::call::of_rows_dot_product, A, B>
    : std::integral_constant<bool, (rows_dot_product_operand_is_numbers<A>::value
                                        || rows_dot_product_operand_is_vars<A>::value)
                                       && (rows_dot_product_operand_is_numbers<B>::value
                                           || rows_dot_product_operand_is_vars<B>::value)> {};
template <typename P>
inline bool rows_dot_product_operand_is_held(const P& p) {

      namespace ac = ::nico::auto_chunking;
      using T = std::decay_t<P>;
      if constexpr (std::is_same<T, ::nico::auto_chunking::var_matrix>::value) {
            const ::nico::auto_chunking::var_matrix_storage& storage
                = reinterpret_cast<const ::nico::auto_chunking::var_matrix_storage&>(p);
            return !::nico::auto_chunking::is_gp_tagged_storage(storage)
                   && (storage.nico_in_columns() || storage.nico_in_rows());
      } else if constexpr (::nico::auto_chunking::is_a_column_of_var<T>::value) {
            return ac::vector_has_a_connection(p);
      } else {
            return false;
      }

}
template <typename P>
inline bool rows_dot_product_operand_ready(const P& p) {

      namespace ac = ::nico::auto_chunking;
      using T = std::decay_t<P>;
      if constexpr (std::is_same<T, ::nico::auto_chunking::var_matrix>::value) {
            const ::nico::auto_chunking::var_matrix_storage& storage
                = reinterpret_cast<const ::nico::auto_chunking::var_matrix_storage&>(p);
            if (::nico::auto_chunking::is_gp_tagged_storage(storage)) {
                  const long gp_idx = ::nico::auto_chunking::gp_matrix_slot_index(
                      storage,
                      p.rows(),
                      p.cols());
                  if (gp_idx < 0) {
                        return false;
                  }
                  const ::nico::auto_chunking::gp_slot_kind gp_k
                      = ::nico::auto_chunking::gp_chol_state()
                            .slots[static_cast<std::size_t>(gp_idx)]
                            .kind;
                  return gp_k == ::nico::auto_chunking::gp_slot_cov
                         || gp_k == ::nico::auto_chunking::gp_slot_chol;
            }
            return true;
      } else {
            return true;
      }

}
template <typename A, typename B>
inline bool rows_dot_product_is_taken(const A& a,
                                      const B& b) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs() || !ac::chunking_is_on()) {
            return false;
      }
      const long R = a.rows();
      const long C = a.cols();
      if (R <= 0 || C <= 0 || b.rows() != R || b.cols() != C) return false;
      if (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R) * C) && !rows_dot_product_operand_is_held(a)
          && !rows_dot_product_operand_is_held(b)) {
            return false;
      }
      if (!rows_dot_product_operand_ready(a) || !rows_dot_product_operand_ready(b)) return false;
      return ac::rows_are_cut(R) || rows_dot_product_operand_is_held(a)
             || rows_dot_product_operand_is_held(b);

}
template <typename P>
inline double* keep_numbers_for_rows_dot_product(const P& p,
                                                 const long R,
                                                 const long C) {

      namespace ac = ::nico::auto_chunking;
      if constexpr (rows_dot_product_operand_is_numbers<P>::value) {
            using T = std::decay_t<P>;
            if constexpr (numbers_of_a_product_are_columns<T>::value
                          && !numbers_of_a_product_are_rows_of_an_index<T>::value) {
                  const auto& m = numbers_of_a_product(p);
                  if (numbers_of_a_product_are_read(p) && m.innerStride() == 1) {
                        return nullptr;
                  }
            }
            double* const kept = ac::numbers_kept_for_a_read(R * C);
            for (long j = 0; j < C; j++) {
                  const auto copy = [&](const long first, const long n) {
                        for (long i = first; i < first + n; i++) kept[j * R + i] = p.coeff(i, j);
                  };
                  if (ac::rows_are_cut(R)) ac::for_each_chunk(R, copy);
                  else copy(0, R);
            }
            return kept;
      } else {
            return nullptr;
      }

}
template <typename P>
inline void bind_rows_dot_product_column(::nico::auto_chunking::operand& column,
                                         const P& p,
                                         const double* kept,
                                         const long R,
                                         const long j) {

      namespace ac = ::nico::auto_chunking;
      using T = std::decay_t<P>;
      if constexpr (rows_dot_product_operand_is_numbers<P>::value) {
            column = ac::operand();
            column.kind = ac::rows_are_cut(R) ? ac::cut_numbers : ac::small_numbers;
            column.rows = R;
            column.leading = R;
            column.stride = 1;
            if (kept != nullptr) {
                  column.numbers = kept + j * R;
            } else if constexpr (numbers_of_a_product_are_columns<T>::value
                                 && !numbers_of_a_product_are_rows_of_an_index<T>::value) {
                  const auto& m = numbers_of_a_product(p);
                  column.numbers = m.data() + j * m.outerStride();
            }
      } else if constexpr (std::is_same<T, ::nico::auto_chunking::var_matrix>::value) {
            const ::nico::auto_chunking::var_matrix_storage& storage
                = reinterpret_cast<const ::nico::auto_chunking::var_matrix_storage&>(p);
            if (::nico::auto_chunking::is_gp_tagged_storage(storage)) {
                  const long gp_op_k = ::nico::auto_chunking::gp_cov_slice_op_from_storage(
                      storage,
                      p.rows(),
                      p.cols(),
                      static_cast<Eigen::Index>(j),
                      true);
                  if (gp_op_k >= 0) {
                        column = ::nico::auto_chunking::operand();
                        column.kind = ::nico::auto_chunking::held_operation;
                        column.rows = R;
                        column.operation = gp_op_k;
                        ::nico::auto_chunking::operation_is_shared(
                            static_cast<std::uintptr_t>(gp_op_k + 1));
                        return;
                  }
            }
            if (storage.nico_in_columns()) {
                  const std::uintptr_t number = storage.nico_operation_of_the_column(j);
                  if (number == 0) {
                        column = ac::unwritten_values(R);
                        return;
                  }
                  column = ac::operand();
                  column.kind = ac::held_operation;
                  column.rows = R;
                  column.operation = static_cast<long>(number) - 1;
                  ac::operation_is_shared(number);
                  ac::bind_a_read_of_the_nuisance_block(column);
                  return;
            }
            if (storage.nico_in_rows()) {
                  const ac::var_vector col = ac::column_of_a_matrix(p, j);
                  (void)ac::bind(column, col);
                  return;
            }
            stan::math::var* const copy = ac::vars_kept_for_a_read(R);
            const stan::math::var* const from = p.data() + j * R;
            for (long i = 0; i < R; i++) new (&copy[i]) stan::math::var(from[i]);
            column = ac::operand();
            column.kind = ac::rows_are_cut(R) ? ac::cut_vars : ac::small_vars;
            column.rows = R;
            column.leading = R;
            column.vars = copy;
      } else {
            (void)ac::bind(column, p);
      }

}
template <typename M>
inline ::nico::auto_chunking::operand held_matrix_slice_any(const M& m,
                                                             const long index,
                                                             const bool across_columns);
inline stan::math::var held_dot_operands(const ::nico::auto_chunking::operand& a,
                                          const ::nico::auto_chunking::operand& b,
                                          const long R);

template <typename A, typename B>
inline ::nico::auto_chunking::var_vector rows_dot_product_taken(const A& a,
                                                                const B& b) {

      namespace ac = ::nico::auto_chunking;
      stan::math::check_matching_sizes("rows_dot_product", "v1", a, "v2", b);
      const long R = a.rows();
      const long C = a.cols();
      constexpr bool a_direct_or_vm = std::is_same<std::decay_t<A>, ac::var_matrix>::value
          || held_is_direct_double_matrix<A>::value;
      constexpr bool b_direct_or_vm = std::is_same<std::decay_t<B>, ac::var_matrix>::value
          || held_is_direct_double_matrix<B>::value;
      if constexpr (a_direct_or_vm && b_direct_or_vm) {
            bool any_row_held = false;
            bool any_col_held = false;
            if constexpr (std::is_same<std::decay_t<A>, ac::var_matrix>::value) {
                  const auto& sta = reinterpret_cast<const ac::var_matrix_storage&>(a);
                  if (sta.nico_in_rows()) any_row_held = true;
                  if (sta.nico_in_columns()) any_col_held = true;
            }
            if constexpr (std::is_same<std::decay_t<B>, ac::var_matrix>::value) {
                  const auto& stb = reinterpret_cast<const ac::var_matrix_storage&>(b);
                  if (stb.nico_in_rows()) any_row_held = true;
                  if (stb.nico_in_columns()) any_col_held = true;
            }
            if (ac::rows_are_cut(C) && any_row_held && !any_col_held) {
                  auto compute_row_dot = [&](const long i) -> stan::math::var {
                        ac::operand ra = held_matrix_slice_any(a, i, true);
                        ac::operand rb = held_matrix_slice_any(b, i, true);
                        if (ra.kind == ac::held_operation) {
                              ac::operation_is_shared(static_cast<std::uintptr_t>(ra.operation + 1));
                              ac::bind_a_read_of_the_nuisance_block(ra);
                        }
                        if (rb.kind == ac::held_operation) {
                              ac::operation_is_shared(static_cast<std::uintptr_t>(rb.operation + 1));
                              ac::bind_a_read_of_the_nuisance_block(rb);
                        }
                        return held_dot_operands(ra, rb, C);
                  };
                  if (ac::rows_are_cut(R)) {
                        ac::var_vector out;
                        ac::storage_of(out).nico_wait(R);
                        long op_k = -1;
                        ac::written_elements_overlay* ov = ac::acquire_written_overlay(out, op_k);
                        for (long i = 0; i < R; i++) {
                              ac::written_overlay_set_scalar(*ov, i, compute_row_dot(i));
                        }
                        return out;
                  }
                  ac::var_vector out(R);
                  for (long i = 0; i < R; i++) out.coeffRef(i) = compute_row_dot(i);
                  return out;
            }
      }
      const double* const kept_a = keep_numbers_for_rows_dot_product(a, R, C);
      const double* const kept_b = keep_numbers_for_rows_dot_product(b, R, C);
      ac::operand sum;
      for (long j = 0; j < C; j++) {
            ac::operand left;
            ac::operand right;
            bind_rows_dot_product_column(left, a, kept_a, R, j);
            bind_rows_dot_product_column(right, b, kept_b, R, j);
            ac::operand prod;
            prod.kind = ac::held_operation;
            prod.rows = R;
            prod.operation = ac::connect_two_operands(left, right, R, true);
            if (j == 0) {
                  sum = prod;
            } else {
                  sum.operation = ac::connect_two_operands(sum, prod, R, false);
            }
      }
      ac::var_vector result;
      ac::storage_of(result).nico_hold(static_cast<std::uintptr_t>(sum.operation + 1), R);
      return result;

}

template <typename Result, ::nico::chunked_var::call name, typename... P>
struct call_is_a_diagonal_product : std::false_type {};
template <typename Result, ::nico::chunked_var::call name, typename A, typename B>
struct call_is_a_diagonal_product<Result, name, A, B>
    : std::integral_constant<bool,
          name == ::nico::chunked_var::call::of_diag_post_multiply
          && std::is_same<Result, ::nico::auto_chunking::var_matrix>::value
          && (matrix_operand_is_a_matrix<A>::value
              || held_is_direct_double_matrix<A>::value)
          && (::nico::auto_chunking::is_a_column_of_var<std::decay_t<B>>::value
              || std::is_same<std::decay_t<B>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
              || (matrix_operand_is_a_matrix<A>::value
                  && held_is_direct_double_vector<B>::value))> {};
template <typename M, typename V>
inline bool diagonal_product_is_taken(const M& x,
                                       const V& diagonal) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs() || !ac::chunking_is_on()) {
            return false;
      }
      const long R = x.rows();
      const long C = x.cols();
      if (R <= 0 || C <= 0 || static_cast<long>(diagonal.size()) != C) return false;
      if (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R) * C) && !product_operand_is_held_storage(x) && !product_operand_is_held_storage(diagonal)) {
            return false;
      }
      bool x_in_rows = false;
      if constexpr (std::is_same<std::decay_t<M>, ac::var_matrix>::value) {
            const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(x);
            if (ac::is_gp_tagged_storage(st)) return false;
            x_in_rows = st.nico_in_rows();
            if (ac::element_is_the_engines(x) && ac::vector_has_a_connection(diagonal)) return true;
      }
      return ac::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R) * C)
             || ac::rows_are_cut(R) || (ac::rows_are_cut(C) && (C > R || x_in_rows));

}
template <typename M, typename V>
inline ::nico::auto_chunking::var_matrix diagonal_product_taken(const M& x,
                                                                const V& diagonal) {

      namespace ac = ::nico::auto_chunking;
      stan::math::check_size_match("diag_post_multiply", "m2.size()", diagonal.size(), "m1.cols()", x.cols());
      ac::operand scale;
      if constexpr (ac::is_a_column_of_var<std::decay_t<V>>::value
                    || std::is_same<std::decay_t<V>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
            if (ac::vector_has_a_connection(diagonal)) {
                  (void)ac::bind_a_connected_vector(scale, diagonal);
            } else {
                  (void)ac::bind(scale, diagonal);
            }
      } else {
            (void)ac::bind(scale, diagonal);
      }
      scale.object = nullptr;
      const long R = x.rows();
      const long C = x.cols();
      bool x_in_rows = false;
      if constexpr (std::is_same<std::decay_t<M>, ac::var_matrix>::value) {
            x_in_rows = reinterpret_cast<const ac::var_matrix_storage&>(x).nico_in_rows();
      }
      ac::var_matrix out;
      auto& storage = reinterpret_cast<ac::var_matrix_storage&>(out);
      auto slice_x = [&](const long idx, const bool by_row) -> ac::operand {
            if constexpr (std::is_same<std::decay_t<M>, ac::var_matrix>::value) {
                  return ac::matrix_slice(x, idx, by_row);
            } else {
                  ac::operand s;
                  s.rows = by_row ? x.cols() : x.rows();
                  s.cols = 1;
                  s.leading = s.rows;
                  s.kind = ac::rows_are_cut(s.rows) ? ac::cut_numbers : ac::small_numbers;
                  s.numbers = x.data() + (by_row ? idx : idx * x.outerStride());
                  s.stride = by_row ? x.outerStride() : 1;
                  ac::keep_slice_numbers_on_arena_if_local(s, x);
                  return s;
            }
      };
      if ((ac::rows_are_cut(C) && (C > R || x_in_rows)) || R == 1 || x_in_rows) {
            storage.nico_wait_in_rows(R, C);
            for (long i = 0; i < R; i++) {
                  const ac::operand row = slice_x(i, true);
                  const long k = ac::connect_two_operands(row, scale, C, true);
                  storage.nico_hold_the_row(i, static_cast<std::uintptr_t>(k + 1));
            }
      } else {
            storage.nico_wait(R, C);
            for (long j = 0; j < C; j++) {
                  const ac::operand column = slice_x(j, false);
                  const ac::operand coefficient = ac::select_a_feature(scale, j);
                  const long k = ac::connect_two_operands(column, coefficient, R, true);
                  storage.nico_hold_the_column(j, static_cast<std::uintptr_t>(k + 1));
            }
      }
      return out;

}

//// Matrix and vector structural and composed chunked handlers
template <typename M>
inline ::nico::auto_chunking::operand held_matrix_slice_any(const M& m,
                                                             const long index,
                                                             const bool across_columns) {

      namespace ac = ::nico::auto_chunking;
      using T = std::decay_t<M>;
      if constexpr (std::is_same<T, ac::var_matrix>::value) {
            return ac::matrix_slice(m, index, across_columns);
      } else {
            ac::operand out;
            out.rows = across_columns ? m.cols() : m.rows();
            out.cols = 1;
            out.leading = out.rows;
            out.kind = ac::rows_are_cut(out.rows) ? ac::cut_numbers : ac::small_numbers;
            out.numbers = m.data() + (across_columns ? index : index * m.outerStride());
            out.stride = across_columns ? m.outerStride() : 1;
            ac::keep_slice_numbers_on_arena_if_local(out, m);
            return out;
      }

}


template <typename Result, ::nico::chunked_var::call name, typename... P>
struct call_is_a_diag_pre_multiply : std::false_type {};
template <typename V, typename M>
struct call_is_a_diag_pre_multiply<::nico::auto_chunking::var_matrix, ::nico::chunked_var::call::of_diag_pre_multiply, V, M>
    : std::integral_constant<bool,
          (std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix>::value
           || held_is_direct_double_matrix<std::decay_t<M>>::value)
          && (::nico::auto_chunking::is_a_column_of_var<std::decay_t<V>>::value
              || std::is_same<std::decay_t<V>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
              || (std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix>::value
                  && held_is_direct_double_vector<V>::value))> {};

template <typename V, typename M>
inline bool diag_pre_multiply_is_taken(const V& v, const M& m) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs() || !ac::chunking_is_on()) {
            return false;
      }
      const long R = m.rows();
      const long C = m.cols();
      if (R <= 0 || C <= 0 || static_cast<long>(v.size()) != R) return false;
      if (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R) * C) && !product_operand_is_held_storage(v) && !product_operand_is_held_storage(m)) {
            return false;
      }
      bool m_in_rows = false;
      if constexpr (std::is_same<std::decay_t<M>, ac::var_matrix>::value) {
            const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(m);
            if (ac::is_gp_tagged_storage(st)) return false;
            m_in_rows = st.nico_in_rows();
      }
      return ac::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R) * C)
             || ac::rows_are_cut(R) || (ac::rows_are_cut(C) && (C > R || m_in_rows));

}

template <typename V, typename M>
inline ::nico::auto_chunking::var_matrix diag_pre_multiply_taken(const V& v, const M& m) {

      namespace ac = ::nico::auto_chunking;
      stan::math::check_size_match("diag_pre_multiply", "v.size()", v.size(), "m.rows()", m.rows());
      ac::operand scale;
      if constexpr (ac::is_a_column_of_var<std::decay_t<V>>::value
                    || std::is_same<std::decay_t<V>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
            if (ac::vector_has_a_connection(v)) {
                  (void)ac::bind_a_connected_vector(scale, v);
            } else {
                  (void)ac::bind(scale, v);
            }
      } else {
            (void)ac::bind(scale, v);
      }
      scale.object = nullptr;
      const long R = m.rows();
      const long C = m.cols();
      bool m_in_rows = false;
      if constexpr (std::is_same<std::decay_t<M>, ac::var_matrix>::value) {
            m_in_rows = reinterpret_cast<const ac::var_matrix_storage&>(m).nico_in_rows();
      }
      ac::var_matrix out;
      auto& storage = reinterpret_cast<ac::var_matrix_storage&>(out);
      if ((ac::rows_are_cut(C) && (C > R || m_in_rows)) || m_in_rows) {
            storage.nico_wait_in_rows(R, C);
            for (long i = 0; i < R; i++) {
                  const ac::operand row = held_matrix_slice_any(m, i, true);
                  const ac::operand coef = ac::select_a_feature(scale, i);
                  const long k = ac::connect_two_operands(row, coef, C, true);
                  storage.nico_hold_the_row(i, static_cast<std::uintptr_t>(k + 1));
            }
      } else {
            storage.nico_wait(R, C);
            for (long j = 0; j < C; j++) {
                  const ac::operand col = held_matrix_slice_any(m, j, false);
                  const long k = ac::connect_two_operands(col, scale, R, true);
                  storage.nico_hold_the_column(j, static_cast<std::uintptr_t>(k + 1));
            }
      }
      return out;

}

inline stan::math::var held_dot_operands(const ::nico::auto_chunking::operand& a,
                                          const ::nico::auto_chunking::operand& b,
                                          const long R) {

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
      op.operands[0] = a;
      op.operands[1] = b;
      op.R = R;
      op.one_piece = !ac::rows_are_cut(R);
      op.whole = nullptr;
      op.part = nullptr;
      const long small_rows = ac::kernel_of<::nico::chunked_var::call::of_dot_product>::choose(op);
      ac::size_the_workspace(op, small_rows, 0);
      const double seed = ac::seed_of_the_last_gradient(op);
      return ac::value_of_a_closing(k, seed);

}

inline stan::math::var held_dot_self_operand(const ::nico::auto_chunking::operand& a,
                                              const long R) {

      namespace ac = ::nico::auto_chunking;
      const long k = ac::next_operation();
      ac::operation& op = ac::state_of_this_thread().pool[k];
      op.name = static_cast<int>(::nico::chunked_var::call::of_dot_self);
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
      op.operands[0] = a;
      op.R = R;
      op.one_piece = !ac::rows_are_cut(R);
      op.whole = nullptr;
      op.part = nullptr;
      const long small_rows = ac::kernel_of<::nico::chunked_var::call::of_dot_self>::choose(op);
      ac::size_the_workspace(op, small_rows, 0);
      const double seed = ac::seed_of_the_last_gradient(op);
      return ac::value_of_a_closing(k, seed);

}

//// ---- rows_dot_self(M) ----
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_rows_dot_self : std::false_type {};
template <typename M>
struct call_is_rows_dot_self<::nico::auto_chunking::var_vector, ::nico::chunked_var::call::of_rows_dot_self, M>
    : std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix> {};

template <typename M>
inline bool rows_dot_self_is_taken(const M& m) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs() || !ac::chunking_is_on()) {
            return false;
      }
      const long R = m.rows();
      const long C = m.cols();
      if (R <= 0 || C <= 0) return false;
      const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(m);
      if (ac::is_gp_tagged_storage(st)) return false;
      if (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R) * C) && !st.nico_in_columns() && !st.nico_in_rows()) return false;
      if (ac::rows_are_cut(R) && !st.nico_in_rows()) return true;
      if (ac::rows_are_cut(C) && !st.nico_in_columns()) return true;
      return false;

}

template <typename M>
inline bool held_mat_in_rows(const M& m) {

      namespace ac = ::nico::auto_chunking;
      if constexpr (std::is_same<std::decay_t<M>, ac::var_matrix>::value) {
            const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(m);
            return !ac::is_gp_tagged_storage(st) && st.nico_in_rows();
      } else {
            return false;
      }

}

template <typename M>
inline bool held_mat_in_cols(const M& m) {

      namespace ac = ::nico::auto_chunking;
      if constexpr (std::is_same<std::decay_t<M>, ac::var_matrix>::value) {
            const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(m);
            return !ac::is_gp_tagged_storage(st) && st.nico_in_columns();
      } else {
            return false;
      }

}

template <typename M>
inline ::nico::auto_chunking::var_vector rows_dot_self_taken(const M& m) {

      namespace ac = ::nico::auto_chunking;
      const long R = m.rows();
      const long C = m.cols();
      const auto& st_rds = reinterpret_cast<const ac::var_matrix_storage&>(m);
      if (ac::rows_are_cut(C) && (st_rds.nico_in_rows() || (!st_rds.nico_in_columns() && (C > R || !ac::rows_are_cut(R))))) {
            auto compute_row_self = [&](const long i) -> stan::math::var {
                  ac::operand row = ac::matrix_slice(m, i, true);
                  if (row.kind == ac::held_operation) {
                        ac::operation_is_shared(static_cast<std::uintptr_t>(row.operation + 1));
                        ac::bind_a_read_of_the_nuisance_block(row);
                  }
                  return held_dot_self_operand(row, C);
            };
            if (ac::rows_are_cut(R)) {
                  ac::var_vector out;
                  ac::storage_of(out).nico_wait(R);
                  long op_k = -1;
                  ac::written_elements_overlay* ov = ac::acquire_written_overlay(out, op_k);
                  for (long i = 0; i < R; i++) {
                        ac::written_overlay_set_scalar(*ov, i, compute_row_self(i));
                  }
                  ov->all_written = true;
                  return out;
            }
            ac::var_vector out(R);
            for (long i = 0; i < R; i++) out.coeffRef(i) = compute_row_self(i);
            return out;
      }
      ac::operand sum;
      for (long j = 0; j < C; j++) {
            ac::operand col = ac::matrix_slice(m, j, false);
            if (col.kind == ac::held_operation) {
                  ac::operation_is_shared(static_cast<std::uintptr_t>(col.operation + 1));
                  ac::bind_a_read_of_the_nuisance_block(col);
            }
            ac::operand sq;
            sq.kind = ac::held_operation;
            sq.rows = R;
            sq.operation = ac::connect_two_operands(col, col, R, true);
            if (j == 0) {
                  sum = sq;
            } else {
                  sum.operation = ac::connect_two_operands(sum, sq, R, false);
            }
      }
      ac::var_vector result;
      ac::storage_of(result).nico_hold(static_cast<std::uintptr_t>(sum.operation + 1), R);
      return result;

}

//// ---- columns_dot_self(M) ----
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_columns_dot_self : std::false_type {};
template <typename M>
struct call_is_columns_dot_self<Eigen::Matrix<stan::math::var_value<double>, 1, -1>,
                                ::nico::chunked_var::call::of_columns_dot_self, M>
    : std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix> {};

template <typename M>
inline bool columns_dot_self_is_taken(const M& m) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs() || !ac::chunking_is_on()) {
            return false;
      }
      const long R = m.rows();
      const long C = m.cols();
      if (R <= 0 || C <= 0) return false;
      const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(m);
      if (ac::is_gp_tagged_storage(st)) return false;
      if (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R) * C) && !st.nico_in_columns() && !st.nico_in_rows()) return false;
      if (ac::rows_are_cut(C) && !st.nico_in_columns()) return true;
      if (ac::rows_are_cut(R) && !st.nico_in_rows()) return true;
      return false;

}

template <typename M>
inline Eigen::Matrix<stan::math::var_value<double>, 1, -1> columns_dot_self_taken(const M& m) {

      namespace ac = ::nico::auto_chunking;
      const long R = m.rows();
      const long C = m.cols();
      const auto& st_cds = reinterpret_cast<const ac::var_matrix_storage&>(m);
      if (ac::rows_are_cut(C) && (st_cds.nico_in_rows() || (!st_cds.nico_in_columns() && (C > R || !ac::rows_are_cut(R))))) {
            ac::operand sum;
            for (long i = 0; i < R; i++) {
                  ac::operand row = ac::matrix_slice(m, i, true);
                  if (row.kind == ac::held_operation) {
                        ac::operation_is_shared(static_cast<std::uintptr_t>(row.operation + 1));
                        ac::bind_a_read_of_the_nuisance_block(row);
                  }
                  ac::operand sq;
                  sq.kind = ac::held_operation;
                  sq.rows = C;
                  sq.operation = ac::connect_two_operands(row, row, C, true);
                  if (i == 0) {
                        sum = sq;
                  } else {
                        sum.operation = ac::connect_two_operands(sum, sq, C, false);
                  }
            }
            Eigen::Matrix<stan::math::var_value<double>, 1, -1> res;
            using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
            reinterpret_cast<row_storage&>(res).nico_hold(static_cast<std::uintptr_t>(sum.operation + 1), C);
            return res;
      }
      auto compute_col_self = [&](const long j) -> stan::math::var {
            ac::operand col = ac::matrix_slice(m, j, false);
            if (col.kind == ac::held_operation) {
                  ac::operation_is_shared(static_cast<std::uintptr_t>(col.operation + 1));
                  ac::bind_a_read_of_the_nuisance_block(col);
            }
            return held_dot_self_operand(col, R);
      };
      if (ac::bigger_than_min_of_50_and_chunk_size(C)) {
            Eigen::Matrix<stan::math::var_value<double>, 1, -1> out;
            using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
            reinterpret_cast<row_storage&>(out).nico_wait(C);
            long op_k = -1;
            ac::written_elements_overlay* ov = ac::acquire_written_overlay(out, op_k);
            for (long j = 0; j < C; j++) {
                  ac::written_overlay_set_scalar(*ov, j, compute_col_self(j));
            }
            ov->all_written = true;
            return out;
      }
      Eigen::Matrix<stan::math::var_value<double>, 1, -1> out(1, C);
      for (long j = 0; j < C; j++) out.coeffRef(j) = compute_col_self(j);
      return out;

}

//// ---- columns_dot_product(A, B) ----
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_columns_dot_product : std::false_type {};
template <typename A, typename B>
struct call_is_columns_dot_product<Eigen::Matrix<stan::math::var_value<double>, 1, -1>,
                                   ::nico::chunked_var::call::of_columns_dot_product, A, B>
    : std::integral_constant<bool,
          (std::is_same<std::decay_t<A>, ::nico::auto_chunking::var_matrix>::value
           || held_is_direct_double_matrix<std::decay_t<A>>::value)
          && (std::is_same<std::decay_t<B>, ::nico::auto_chunking::var_matrix>::value
              || held_is_direct_double_matrix<std::decay_t<B>>::value)> {};

template <typename A, typename B>
inline bool columns_dot_product_is_taken(const A& a, const B& b) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs() || !ac::chunking_is_on()) {
            return false;
      }
      const long R = a.rows();
      const long C = a.cols();
      if (R <= 0 || C <= 0 || b.rows() != R || b.cols() != C) return false;
      if (!ac::bigger_than_min_of_50_and_chunk_size(R * C) && !matrix_operand_is_actually_held(a) && !matrix_operand_is_actually_held(b)) {
            return false;
      }
      if constexpr (std::is_same<std::decay_t<A>, ac::var_matrix>::value) {
            if (ac::is_gp_tagged_storage(reinterpret_cast<const ac::var_matrix_storage&>(a))) return false;
      }
      if constexpr (std::is_same<std::decay_t<B>, ac::var_matrix>::value) {
            if (ac::is_gp_tagged_storage(reinterpret_cast<const ac::var_matrix_storage&>(b))) return false;
      }
      const bool any_row_held = held_mat_in_rows(a) || held_mat_in_rows(b);
      const bool any_col_held = held_mat_in_cols(a) || held_mat_in_cols(b);
      if (any_row_held && any_col_held) return false;
      return true;

}

template <typename A, typename B>
inline Eigen::Matrix<stan::math::var_value<double>, 1, -1> columns_dot_product_taken(const A& a,
                                                                                     const B& b) {

      namespace ac = ::nico::auto_chunking;
      stan::math::check_matching_sizes("columns_dot_product", "v1", a, "v2", b);
      const long R = a.rows();
      const long C = a.cols();
      const bool any_row_held = held_mat_in_rows(a) || held_mat_in_rows(b);
      const bool any_col_held = held_mat_in_cols(a) || held_mat_in_cols(b);
      if (ac::rows_are_cut(C) && !any_col_held && (any_row_held || C > R || !ac::rows_are_cut(R))) {
            ac::operand sum;
            for (long i = 0; i < R; i++) {
                  ac::operand ra = held_matrix_slice_any(a, i, true);
                  ac::operand rb = held_matrix_slice_any(b, i, true);
                  if (ra.kind == ac::held_operation) {
                        ac::operation_is_shared(static_cast<std::uintptr_t>(ra.operation + 1));
                        ac::bind_a_read_of_the_nuisance_block(ra);
                  }
                  if (rb.kind == ac::held_operation) {
                        ac::operation_is_shared(static_cast<std::uintptr_t>(rb.operation + 1));
                        ac::bind_a_read_of_the_nuisance_block(rb);
                  }
                  ac::operand prod;
                  prod.kind = ac::held_operation;
                  prod.rows = C;
                  prod.operation = ac::connect_two_operands(ra, rb, C, true);
                  if (i == 0) {
                        sum = prod;
                  } else {
                        sum.operation = ac::connect_two_operands(sum, prod, C, false);
                  }
            }
            Eigen::Matrix<stan::math::var_value<double>, 1, -1> res;
            using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
            reinterpret_cast<row_storage&>(res).nico_hold(static_cast<std::uintptr_t>(sum.operation + 1), C);
            return res;
      }
      auto compute_col_dot = [&](const long j) -> stan::math::var {
            ac::operand ca = held_matrix_slice_any(a, j, false);
            ac::operand cb = held_matrix_slice_any(b, j, false);
            if (ca.kind == ac::held_operation) {
                  ac::operation_is_shared(static_cast<std::uintptr_t>(ca.operation + 1));
                  ac::bind_a_read_of_the_nuisance_block(ca);
            }
            if (cb.kind == ac::held_operation) {
                  ac::operation_is_shared(static_cast<std::uintptr_t>(cb.operation + 1));
                  ac::bind_a_read_of_the_nuisance_block(cb);
            }
            return held_dot_operands(ca, cb, R);
      };
      if (ac::bigger_than_min_of_50_and_chunk_size(C)) {
            Eigen::Matrix<stan::math::var_value<double>, 1, -1> out;
            using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
            reinterpret_cast<row_storage&>(out).nico_wait(C);
            long op_k = -1;
            ac::written_elements_overlay* ov = ac::acquire_written_overlay(out, op_k);
            for (long j = 0; j < C; j++) {
                  ac::written_overlay_set_scalar(*ov, j, compute_col_dot(j));
            }
            ov->all_written = true;
            return out;
      }
      Eigen::Matrix<stan::math::var_value<double>, 1, -1> out(1, C);
      for (long j = 0; j < C; j++) out.coeffRef(j) = compute_col_dot(j);
      return out;

}

//// ---- crossprod(M) (tall) & tcrossprod(M) (wide) ----
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_crossprod_like : std::false_type {};
template <typename M>
struct call_is_crossprod_like<::nico::auto_chunking::var_matrix, ::nico::chunked_var::call::of_crossprod, M>
    : std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix> {};
template <typename M>
struct call_is_crossprod_like<::nico::auto_chunking::var_matrix, ::nico::chunked_var::call::of_tcrossprod, M>
    : std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix> {};

template <::nico::chunked_var::call name, typename M>
inline bool crossprod_like_is_taken(const M& m) {

      //// (cut MR3: no call is taken here. Stock's tcrossprod is one product and one callback, and crossprod is stock's
      ////  tcrossprod of the transpose, so the K(K+1)/2 dot closings of crossprod_like_taken were another chain of the
      ////  same maths; the call goes on to its tree file: tcrossprod to functions/tcrossprod.hpp or that file's stop,
      ////  crossprod to its own file's route or stop. The old test is kept under #if 0)
      (void)m;
      return false;
#if 0
      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs() || !ac::chunking_is_on()) {
            return false;
      }
      const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(m);
      if (ac::is_gp_tagged_storage(st)) return false;
      const long R = m.rows();
      const long C = m.cols();
      const long out_side = (name == ::nico::chunked_var::call::of_crossprod) ? C : R;
      const bool held = st.nico_in_columns() || st.nico_in_rows();
      if (!held && !ac::bigger_than_min_of_50_and_chunk_size(out_side * out_side)) {
            return false;
      }
      if constexpr (name == ::nico::chunked_var::call::of_crossprod) {
            return R > 0 && C > 0 && !st.nico_in_rows();
      } else {
            return R > 0 && C > 0 && !st.nico_in_columns();
      }
#endif

}

template <::nico::chunked_var::call name, typename M>
inline ::nico::auto_chunking::var_matrix crossprod_like_taken(const M& m) {

      namespace ac = ::nico::auto_chunking;
      constexpr bool by_row = (name == ::nico::chunked_var::call::of_tcrossprod);
      const long K = by_row ? m.rows() : m.cols();
      const long L = by_row ? m.cols() : m.rows();
      auto bind_slice = [&](const long idx) -> ac::operand {
            ac::operand sl = ac::matrix_slice(m, idx, by_row);
            if (sl.kind == ac::held_operation) {
                  ac::operation_is_shared(static_cast<std::uintptr_t>(sl.operation + 1));
                  ac::bind_a_read_of_the_nuisance_block(sl);
            }
            return sl;
      };
      if (ac::bigger_than_min_of_50_and_chunk_size(K * K)) {
            ac::var_matrix out;
            auto& sout = reinterpret_cast<ac::var_matrix_storage&>(out);
            sout.nico_wait(K, K);
            ac::written_elements_overlay** col_ovs
                = static_cast<ac::written_elements_overlay**>(ac::bytes_on_the_arena(
                    static_cast<std::size_t>(K) * sizeof(ac::written_elements_overlay*)));
            for (long j = 0; j < K; j++) {
                  ac::var_vector col_v;
                  ac::storage_of(col_v).nico_wait(K);
                  long op_k = -1;
                  col_ovs[j] = ac::acquire_written_overlay(col_v, op_k);
                  const std::uintptr_t op_num = static_cast<std::uintptr_t>(op_k + 1);
                  ac::operation_is_shared(op_num);
                  sout.nico_hold_the_column(j, op_num);
            }
            for (long i = 0; i < K; i++) {
                  const ac::operand si = bind_slice(i);
                  ac::written_overlay_set_scalar(*col_ovs[i], i, held_dot_self_operand(si, L));
                  for (long j = i + 1; j < K; j++) {
                        const ac::operand sj = bind_slice(j);
                        const stan::math::var v = held_dot_operands(si, sj, L);
                        ac::written_overlay_set_scalar(*col_ovs[j], i, v);
                        ac::written_overlay_set_scalar(*col_ovs[i], j, v);
                  }
            }
            for (long j = 0; j < K; j++) {
                  col_ovs[j]->all_written = true;
            }
            return out;
      }
      ac::var_matrix out(K, K);
      for (long i = 0; i < K; i++) {
            const ac::operand si = bind_slice(i);
            out.coeffRef(i, i) = held_dot_self_operand(si, L);
            for (long j = i + 1; j < K; j++) {
                  const ac::operand sj = bind_slice(j);
                  const stan::math::var v = held_dot_operands(si, sj, L);
                  out.coeffRef(i, j) = v;
                  out.coeffRef(j, i) = v;
            }
      }
      return out;

}

//// ---- rep_vector / rep_row_vector / rep_array for scalar var + cut length ----
//// chunked_var helpers placed in second namespace chunked_var block after auto_chunking kernels
}  // namespace chunked_var
namespace auto_chunking {

////
//// ---- A density of Stan that is a sum over the rows of its operands and has no kernel of its own: Stan's own
////      function on the rows of each chunk ------------------------------------------------------------
////
//// (the kinds of argument Stan's own call is given on the rows of a chunk: a number, a var, a vector or an array
////  of numbers, of integers or of vars)
template <typename P, typename = void>
struct argument_of_stans_own_call_is_known : std::false_type {};
template <typename P>
struct argument_of_stans_own_call_is_known<P, std::enable_if_t<std::is_arithmetic<P>::value>> : std::true_type {};
template <>
struct argument_of_stans_own_call_is_known<stan::math::var, void> : std::true_type {};
template <typename P>
struct argument_of_stans_own_call_is_known<P, std::enable_if_t<stan::is_eigen<P>::value>>
    : std::integral_constant<bool, (P::ColsAtCompileTime == 1 || P::RowsAtCompileTime == 1)
                                       && (std::is_same<typename P::Scalar, stan::math::var>::value
                                           || std::is_same<typename P::Scalar, double>::value)> {};
template <typename P>
struct argument_of_stans_own_call_is_known<
    P,
    std::enable_if_t<::nico::chunked_var::every_call_is_a_var_matrix<P>::value>>
    : std::integral_constant<
          bool,
          (P::ColsAtCompileTime == 1 || P::RowsAtCompileTime == 1)
              && std::is_same<typename P::value_type::Scalar, double>::value> {};
template <typename S, typename A>
struct argument_of_stans_own_call_is_known<std::vector<S, A>, void>
    : std::integral_constant<bool, std::is_arithmetic<S>::value || std::is_same<S, stan::math::var>::value> {};
//// (the n new vars of the rows of a chunk, on the nested tape)
using new_vars_of_a_chunk = stan::math::arena_matrix<Eigen::Matrix<stan::math::var, -1, 1>>;
using new_row_vars_of_a_chunk = stan::math::arena_matrix<Eigen::Matrix<stan::math::var, 1, -1>>;
//// (cut R0I e: integers_of_a_chunk, a thread vector of a chunk's integers, deleted: since R0I b, c and d every
////  integral argument of a chunk is in its closing's own scratch column, made once)
//// (argument j of Stan's own call on the n rows of a chunk, of the kind the model gave: one value where the
////  operand is one value given to every row, as Stan takes a scalar; else the chunk's numbers where they are,
////  its integers, or n new vars of its values on the nested tape, placed in room: n slots of the op's own
////  workspace made once before sampling (column 3 + j of op.scratch, the column its adjoints are read back
////  into), never a new container every chunk)
// template <typename P, typename X>
// inline auto argument_of_stans_own_call(const int j,
//                                        const long n,
//                                        const X& x) {
template <typename P, typename X>
inline auto argument_of_stans_own_call(const int j,
                                       const long n,
                                       const X& x,
                                       double* const room) {

      using S = stan::scalar_type_t<P>;
      if constexpr (std::is_same<X, one_t>::value) {
            if constexpr (stan::is_var<S>::value) {
                  return stan::math::var(x.functor()());
            } else {
                  return static_cast<S>(x.functor()());
            }
      } else {
            if constexpr (stan::is_var<S>::value) {
                  static_assert(sizeof(stan::math::var) == sizeof(double),
                                "auto-chunking: each slot of a column of the workspace must hold one autodiff pointer");
                  if (room == nullptr) {
                        throw std::domain_error("auto-chunking: argument_of_stans_own_call was given no slots of the "
                                                "workspace for the new vars of a chunk");
                  }
                  stan::math::var* const vars_in_room = reinterpret_cast<stan::math::var*>(room);
                  for (long i = 0; i < n; i++) new (vars_in_room + i) stan::math::var(x.coeff(i));
                  if constexpr (nico_is_eigen_row<P>::value) {
                        // new_row_vars_of_a_chunk vars(1, n);
                        // for (long i = 0; i < n; i++) new (&vars.coeffRef(i)) stan::math::var(x.coeff(i));
                        // return vars;
                        return Eigen::Map<Eigen::Matrix<stan::math::var, 1, -1>>(vars_in_room,
                                                                                 n);
                  } else {
                        // new_vars_of_a_chunk vars(n);
                        // for (long i = 0; i < n; i++) new (&vars.coeffRef(i)) stan::math::var(x.coeff(i));
                        // return vars;
                        return Eigen::Map<Eigen::Matrix<stan::math::var, -1, 1>>(vars_in_room,
                                                                                 n);
                  }
            } else if constexpr (std::is_integral<S>::value) {
                  //// (cut R0I b: the chunk's integers in this argument's own room, the closing's scratch column 3 + j
                  ////  (n numbers, made once, the chunk's), and a view of them on Stan's arena inside the chunk's nested
                  ////  tape, rewound every chunk: never a std::vector resized during sampling, never a carve that grows
                  ////  with N)
                  // std::vector<int>& integers = integers_of_a_chunk(j);
                  // integers.resize(static_cast<std::size_t>(n));
                  // for (long i = 0; i < n; i++) {
                  //       integers[static_cast<std::size_t>(i)] = static_cast<int>(x.coeff(i));
                  // }
                  // return std::ref(integers);
                  static_assert(sizeof(int) <= sizeof(double), "an int fits in one number");
                  if (room == nullptr) {
                        throw std::domain_error("auto-chunking: argument_of_stans_own_call was given no slots of the "
                                                "workspace for the integers of a chunk");
                  }
                  int* const integers = reinterpret_cast<int*>(room);
                  for (long i = 0; i < n; i++) integers[i] = static_cast<int>(x.coeff(i));
                  void* const view = stan::math::ChainableStack::instance_->memalloc_.alloc(sizeof(range_of_an_array<int>));
                  const std::vector<int>& view_of_the_integers
                      = *new (view) range_of_an_array<int>(integers, static_cast<std::size_t>(n));
                  return std::cref(view_of_the_integers);
            } else {
                  if constexpr (nico_is_eigen_row<P>::value) {
                        return Eigen::Map<const Eigen::Matrix<double, 1, -1>>(x.data(), 1, n);
                  } else {
                        return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(x.data(), n);
                  }
            }
      }

}
//// (the adjoints Stan's own reverse pass left in argument j, into n numbers: of the n new vars; of one var read
////  by every row all in the first, the rows of an operand of one value being summed)
template <typename A>
inline void adjoints_of_stans_own_call(const A& argument,
                                       double* const g,
                                       const long n) {

      if constexpr (std::is_same<A, stan::math::var>::value) {
            g[0] = argument.adj();
            for (long i = 1; i < n; i++) g[i] = 0.0;
      // } else if constexpr (std::is_same<A, new_vars_of_a_chunk>::value
      //                      || std::is_same<A, new_row_vars_of_a_chunk>::value) {
      } else if constexpr (std::is_same<A, new_vars_of_a_chunk>::value
                           || std::is_same<A, new_row_vars_of_a_chunk>::value
                           || std::is_same<A, Eigen::Map<Eigen::Matrix<stan::math::var, -1, 1>>>::value
                           || std::is_same<A, Eigen::Map<Eigen::Matrix<stan::math::var, 1, -1>>>::value) {
            //// (g may be the very slots the vars sit in: slot i is read, then written, once each)
            for (long i = 0; i < n; i++) g[i] = argument.coeff(i).adj();
      }

}
//// (zero-copy unwrap of std::reference_wrapper<T> and stan::math::arena_matrix<M> -> Eigen::Map<M>
////  before forwarding into Stan Math lambdas, so std::vector<int> reaches apply_scalar_binary/ternary/CSR/density
////  templates as const std::vector<int>& and Eigen::CwiseTernaryOp sees full Eigen::internal::traits<Eigen::Map<M>>)
template <typename T>
inline const T& nico_unwrap_ref_arg(const T& x) noexcept { return x; }
template <typename T>
inline T& nico_unwrap_ref_arg(const std::reference_wrapper<T>& x) noexcept { return x.get(); }
template <typename M>
inline const Eigen::Map<M>& nico_unwrap_ref_arg(const stan::math::arena_matrix<M>& x) noexcept {
      return static_cast<const Eigen::Map<M>&>(x);
}
template <typename F, typename Tuple, std::size_t... I>
inline decltype(auto) nico_apply_unwrapped_impl(F&& f, const Tuple& t, std::index_sequence<I...>) {
      return std::forward<F>(f)(nico_unwrap_ref_arg(std::get<I>(t))...);
}
template <typename F, typename Tuple>
inline decltype(auto) nico_apply_unwrapped(F&& f, const Tuple& t) {
      return nico_apply_unwrapped_impl(
          std::forward<F>(f), t,
          std::make_index_sequence<std::tuple_size<std::decay_t<Tuple>>::value>{});
}
//// (the closing: F the model's own call of Stan's function, P the kinds of argument the model gave; the
////  adjoints of operand j of the chunk last run forward are in column 3 + j of the scratch)
template <typename F, typename... P>
struct closing_by_stans_own_body {

      static constexpr int count = static_cast<int>(sizeof...(P));
      template <std::size_t... J, typename... X>
      static double run(operation& op,
                        const long n,
                        const std::index_sequence<J...>&,
                        const X&... x) {

            //// (an argument that is a number or a var is one value, never a column: such a pairing is never run)
            if constexpr (((stan::is_stan_scalar<P>::value && !std::is_same<X, one_t>::value) || ...)) {
                  return 0.0;
            } else {
                  const stan::math::nested_rev_autodiff nested;
                  // const auto arguments
                  //     = std::make_tuple(argument_of_stans_own_call<P>(static_cast<int>(J), n, x)...);
                  if (op.scratch.cols() < 3 + count || op.scratch.rows() < n) {
                        throw std::domain_error("auto-chunking: the workspace of a closing by Stan's own body has too "
                                                "few rows or columns for the new vars of a chunk");
                  }
                  const auto arguments = std::make_tuple(argument_of_stans_own_call<P>(static_cast<int>(J),
                                                                                       n,
                                                                                       x,
                                                                                       op.scratch.col(3 + static_cast<int>(J)).data())...);
                  const F& f = *reinterpret_cast<const F*>(op.call_object);
                  stan::math::var lp = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {

                        return nico_apply_unwrapped(f, arguments);

                  });
                  lp.grad();
                  (adjoints_of_stans_own_call(std::get<J>(arguments),
                                              op.scratch.col(3 + static_cast<int>(J)).data(), n), ...);
                  return lp.val();
            }

      }
      static double forward(operation& op,
                            const long b,
                            const long n) {

            double value = 0.0;
            with_the_operands<count>(op, b, n, true, [&](const auto&... x) {

                  value = run(op, n, std::index_sequence_for<P...>(), x...);

            });
            return value;

      }
      static void reverse(operation& op,
                          const long b,
                          const long n,
                          const double seed) {

            int j = 0;
            ((stan::is_var<stan::scalar_type_t<P>>::value
                  ? give(op, j, b, n, seed, column_t(op.scratch.col(3 + j).data(), n)) : void(),
              ++j), ...);

      }

};
//// (the rows of a chunk of a column of vars given to Stan's own call as one var of a vector, Stan's var_value of
////  a vector, on the nested tape: its values and adjoints two arrays on the arena and one node, in place of a new
////  var of each row, each a node of its own pushed on the tape and chained one by one by the gradient)
using vector_var_of_a_chunk = stan::math::var_value<Eigen::Matrix<double, -1, 1>>;
using row_vector_var_of_a_chunk = stan::math::var_value<Eigen::Matrix<double, 1, -1>>;
template <typename P, typename X>
// inline auto argument_of_stans_own_call_as_a_vector_var(
//     const int j,
//     const long n,
//     const X& x) {
//// (room: n slots of the op's own workspace made once before sampling, column 3 + j of op.scratch, for the
////  adjoints of the one node; its values are the chunk's column where it already is)
inline auto argument_of_stans_own_call_as_a_vector_var(
    const int j,
    const long n,
    const X& x,
    double* const room) {

      using S = stan::scalar_type_t<P>;
      if constexpr (std::is_same<X, one_t>::value || !stan::is_var<S>::value) {
            //// (one value, or numbers or integers: no new vars; integers are filled into room, column 3 + j, R0I b)
            // return argument_of_stans_own_call<P>(
            //     j,
            //     n,
            //     x);
            // return argument_of_stans_own_call<P>(j,
            //                                      n,
            //                                      x,
            //                                      nullptr);
            return argument_of_stans_own_call<P>(j,
                                                 n,
                                                 x,
                                                 room);
      // } else if constexpr (nico_is_eigen_row<P>::value) {
      //       stan::math::arena_matrix<Eigen::Matrix<double, 1, -1>> values(
      //           1,
      //           n);
      //       if (n > 0) {
      //             std::memcpy(
      //                 values.data(),
      //                 x.data(),
      //                 static_cast<std::size_t>(n) * sizeof(double));
      //       }
      //       return stan::math::var_value<Eigen::Matrix<double, 1, -1>>(values);
      // } else {
      //       stan::math::arena_matrix<Eigen::Matrix<double, -1, 1>> values(n);
      //       if (n > 0) {
      //             std::memcpy(
      //                 values.data(),
      //                 x.data(),
      //                 static_cast<std::size_t>(n) * sizeof(double));
      //       }
      //       return stan::math::var_value<Eigen::Matrix<double, -1, 1>>(values);
      // }
      //// (a var_value of a vector is a container made during sampling (its adj_ is n numbers), so the chunk's n
      ////  vars are placed in room, column 3 + j of the op's own scratch, as argument_of_stans_own_call does; their
      ////  adjoints are read back in place by adjoints_of_stans_own_call)
      } else {
            return argument_of_stans_own_call<P>(j,
                                                 n,
                                                 x,
                                                 room);
      }

}
template <typename A>
inline void adjoints_of_stans_own_call_as_a_vector_var(
    const A& argument,
    double* const g,
    const long n) {

      if constexpr (std::is_same<A, stan::math::var_value<Eigen::Matrix<double, -1, 1>>>::value
                    || std::is_same<A, stan::math::var_value<Eigen::Matrix<double, 1, -1>>>::value) {
            const auto& adjoints = argument.adj();
            if (n > 0) {
                  std::memcpy(
                      g,
                      adjoints.data(),
                      static_cast<std::size_t>(n) * sizeof(double));
            }
      } else {
            adjoints_of_stans_own_call(
                argument,
                g,
                n);
      }

}
//// (the closing of a density of Stan that takes a var of a vector, normal_lpdf and std_normal_lpdf: Stan's own
////  function on the same numbers of the chunk's rows, its column operands each given as one var of a vector; its
////  partials of each row are the same numbers, added into the vector's adjoints at once by its one node)
template <typename F, typename... P>
struct closing_by_stans_own_body_on_vector_vars {

      static constexpr int count = static_cast<int>(sizeof...(P));
      template <std::size_t... J, typename... X>
      static double run(operation& op,
                        const long n,
                        const std::index_sequence<J...>&,
                        const X&... x) {

            if constexpr (((stan::is_stan_scalar<P>::value && !std::is_same<X, one_t>::value) || ...)) {
                  return 0.0;
            } else {
                  const stan::math::nested_rev_autodiff nested;
                  // const auto arguments
                  //     = std::make_tuple(argument_of_stans_own_call_as_a_vector_var<P>(static_cast<int>(J), n, x)...);
                  if (op.scratch.cols() < 3 + count || op.scratch.rows() < n) {
                        throw std::domain_error("auto-chunking: the workspace of a closing on vector vars has too few "
                                                "rows or columns for the adjoints of a chunk");
                  }
                  const auto arguments = std::make_tuple(argument_of_stans_own_call_as_a_vector_var<P>(static_cast<int>(J),
                                                                                                       n,
                                                                                                       x,
                                                                                                       op.scratch.col(3 + static_cast<int>(J)).data())...);
                  const F& f = *reinterpret_cast<const F*>(op.call_object);
                  stan::math::var lp = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {

                        return nico_apply_unwrapped(f, arguments);

                  });
                  lp.grad();
                  (adjoints_of_stans_own_call_as_a_vector_var(std::get<J>(arguments),
                                                              op.scratch.col(3 + static_cast<int>(J)).data(), n),
                   ...);
                  return lp.val();
            }

      }
      static double forward(operation& op,
                            const long b,
                            const long n) {

            double value = 0.0;
            with_the_operands<count>(op, b, n, true, [&](const auto&... x) {

                  value = run(op, n, std::index_sequence_for<P...>(), x...);

            });
            return value;

      }
      static void reverse(operation& op,
                          const long b,
                          const long n,
                          const double seed) {

            closing_by_stans_own_body<F, P...>::reverse(op, b, n, seed);

      }

};
//// -------------------------------------------------------------------------------------
//// Vectorized Stan Math densities accepting SoA var_value vectors on each chunk
inline constexpr bool density_takes_vector_vars(
    const ::nico::chunked_var::call name) {

      return name == ::nico::chunked_var::call::of_normal_lpdf
          || name == ::nico::chunked_var::call::of_std_normal_lpdf
          || name == ::nico::chunked_var::call::of_student_t_lpdf
          || name == ::nico::chunked_var::call::of_weibull_lpdf
          || name == ::nico::chunked_var::call::of_weibull_lccdf
          || name == ::nico::chunked_var::call::of_weibull_lcdf
          || name == ::nico::chunked_var::call::of_bernoulli_logit_lpmf
          || name == ::nico::chunked_var::call::of_bernoulli_lpmf
          || name == ::nico::chunked_var::call::of_poisson_log_lpmf
          || name == ::nico::chunked_var::call::of_poisson_lpmf
          || name == ::nico::chunked_var::call::of_gamma_lpdf
          || name == ::nico::chunked_var::call::of_exponential_lpdf
          || name == ::nico::chunked_var::call::of_exponential_lcdf
          || name == ::nico::chunked_var::call::of_exponential_lccdf
          || name == ::nico::chunked_var::call::of_cauchy_lpdf
          || name == ::nico::chunked_var::call::of_lognormal_lpdf
          || name == ::nico::chunked_var::call::of_beta_lpdf
          || name == ::nico::chunked_var::call::of_binomial_logit_lpmf
          || name == ::nico::chunked_var::call::of_neg_binomial_2_log_lpmf
          || name == ::nico::chunked_var::call::of_neg_binomial_2_lpmf
          || name == ::nico::chunked_var::call::of_logistic_lpdf
          || name == ::nico::chunked_var::call::of_double_exponential_lpdf
          || name == ::nico::chunked_var::call::of_inv_gamma_lpdf
          || name == ::nico::chunked_var::call::of_chi_square_lpdf
          || name == ::nico::chunked_var::call::of_pareto_lpdf
          || name == ::nico::chunked_var::call::of_normal_lcdf
          || name == ::nico::chunked_var::call::of_normal_lccdf;

}
struct kernel_of_a_density_by_stans_own_body {

      static constexpr bool exists = true;
      static constexpr bool runs_stans_own_body = true;
      //// (every operand a column with cut rows or one value, one of them at least with cut rows)
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            if (!std::is_same<Plain, stan::math::var>::value) return false;
            bool cut = false;
            for (int j = 0; j < n; j++) {
                  if (is_cut(o[j]) && o[j].cols == 1) {
                        cut = true;
                  } else if (!is_one(o[j])) {
                        return false;
                  }
            }
            return cut;

      }
      //// (the lines of the closing are set where the kinds of the arguments are known; a column of the scratch
      ////  for the adjoints of each operand, after the three every closing has)
      static long choose(operation& op) {

            op.scratch_columns = 3 + op.n_operands;
            return 0;

      }

};
template <::nico::chunked_var::call name, typename = void>
struct kernel_runs_stans_own_body : std::false_type {};
template <::nico::chunked_var::call name>
struct kernel_runs_stans_own_body<name, std::void_t<decltype(kernel_of<name>::runs_stans_own_body)>>
    : std::true_type {};
template <::nico::chunked_var::call name>
struct stan_density_falls_back_to_own_body
    : std::integral_constant<bool, is_stan_density_fallback_call(name)> {};
template <::nico::chunked_var::call name>
struct stan_glm_falls_back_to_own_body
    : std::integral_constant<bool, is_stan_glm_fallback_call(name)> {};
template <::nico::chunked_var::call name>
struct stan_pointwise_falls_back_to_own_body
    : std::integral_constant<bool, is_stan_pointwise_fallback_call(name)> {};

template <typename Plain, ::nico::chunked_var::call name, typename... P>
inline bool closing_glm_by_stans_own_body_takes(const operand* o,
                                                const int n) {

      if constexpr (!std::is_same<Plain, stan::math::var>::value || !is_stan_glm_fallback_call(name)) {
            return false;
      } else {
            constexpr bool ordered = (name == ::nico::chunked_var::call::of_ordered_logistic_glm_lpmf);
            constexpr bool normal_glm = (name == ::nico::chunked_var::call::of_normal_id_glm_lpdf);
            constexpr bool nb2_glm = (name == ::nico::chunked_var::call::of_neg_binomial_2_log_glm_lpmf);
            constexpr bool binom_glm = (name == ::nico::chunked_var::call::of_binomial_logit_glm_lpmf);
            constexpr int x_idx = binom_glm ? 2 : 1;
            constexpr int alpha_idx = binom_glm ? 3 : 2;
            constexpr int beta_idx = ordered ? 2 : (binom_glm ? 4 : 3);
            constexpr int expected_n = (normal_glm || nb2_glm || binom_glm) ? 5 : 4;
            if (n != expected_n) return false;
            using P_x = std::decay_t<std::tuple_element_t<x_idx, std::tuple<P...>>>;
            if constexpr (stan::is_var<stan::scalar_type_t<P_x>>::value || !stan::is_eigen<P_x>::value) {
                  return false;
            }
            const operand& y = o[0];
            const operand& x = o[x_idx];
            const operand& beta = o[beta_idx];
            if constexpr (normal_glm) {
                  for (const int j : {0, 4}) {
                        const bool ok_j = is_one(o[j])
                            || (o[j].cols == 1
                                && (is_cut(o[j]) || o[j].kind == small_vars
                                    || o[j].kind == small_soa_vars
                                    || o[j].kind == small_numbers));
                        if (!ok_j) return false;
                  }
            } else {
                  if (!(y.kind == one_integer || y.kind == cut_integers || y.kind == small_integers)) {
                        return false;
                  }
                  if constexpr (binom_glm) {
                        const operand& trials = o[1];
                        if (!(trials.kind == one_integer || trials.kind == cut_integers
                              || trials.kind == small_integers)) {
                              return false;
                        }
                  }
                  if constexpr (nb2_glm) {
                        const bool ok_phi = is_one(o[4])
                            || (o[4].cols == 1
                                && (is_cut(o[4]) || o[4].kind == small_vars
                                    || o[4].kind == small_soa_vars
                                    || o[4].kind == small_numbers));
                        if (!ok_phi) return false;
                  }
            }
            if (!(x.kind == cut_numbers || x.kind == small_numbers) || x.numbers == nullptr) {
                  return false;
            }
            if (x.leading == 0 && x.rows != 1) return false;
            const long R = x.leading == 0 ? y.rows : x.rows;
            if (!rows_are_cut(R)) return false;
            if (!is_one(y) && y.rows != R) return false;
            if constexpr (binom_glm) {
                  if (!is_one(o[1]) && o[1].rows != R) return false;
            }
            if constexpr (!ordered) {
                  const operand& alpha = o[alpha_idx];
                  const bool ok_a = is_one(alpha)
                      || (alpha.cols == 1
                          && (is_cut(alpha) || alpha.kind == small_vars
                              || alpha.kind == small_soa_vars
                              || alpha.kind == small_numbers));
                  if (!ok_a) return false;
                  if (!is_one(alpha) && alpha.rows != R) return false;
            } else {
                  const operand& cuts = o[3];
                  const bool cuts_ok = cuts.kind == cut_vars || cuts.kind == small_vars
                      || cuts.kind == cut_soa_vars || cuts.kind == small_soa_vars
                      || cuts.kind == cut_numbers || cuts.kind == small_numbers
                      || (cuts.kind == held_operation && cuts.stride == 1
                          && cuts.positions == nullptr);
                  if (!cuts_ok || cuts.cols != 1 || cuts.rows <= 0) return false;
            }
            if constexpr (normal_glm || nb2_glm) {
                  if (!is_one(o[4]) && o[4].rows != R) return false;
            }
            const bool beta_ok = is_one(beta) || beta.kind == small_vars || beta.kind == cut_vars
                || beta.kind == small_soa_vars || beta.kind == cut_soa_vars
                || beta.kind == small_numbers || beta.kind == cut_numbers
                || (beta.kind == held_operation && beta.stride == 1
                    && beta.positions == nullptr);
            if (!beta_ok) return false;
            if (!is_one(beta) && (beta.cols != 1 || beta.rows != x.cols)) return false;
            return true;
      }

}

struct bv_held_bridge {

      double* vals = nullptr;
      double* adjs = nullptr;
      stan::math::vari* close_vari = nullptr;
      long len = 0;

      static double forward(operation& op,
                            const long b,
                            const long n) {
            auto& br = *const_cast<bv_held_bridge*>(
                static_cast<const bv_held_bridge*>(op.operands[1].object));
            const double* const src = column_of(op, 0, b, n, true);
            for (long i = 0; i < n; i++) br.vals[b + i] = src[i];
            return 0.0;
      }

      static void reverse(operation& op,
                          const long b,
                          const long n,
                          const double seed) {
            auto& br = *const_cast<bv_held_bridge*>(
                static_cast<const bv_held_bridge*>(op.operands[1].object));
            give(op, 0, b, n, seed, column_t(br.adjs + b, n));
      }

};

template <::nico::chunked_var::call name, typename F, typename... P>
struct closing_glm_by_stans_own_body {

      static constexpr bool ordered = (name == ::nico::chunked_var::call::of_ordered_logistic_glm_lpmf);
      static constexpr bool normal_glm = (name == ::nico::chunked_var::call::of_normal_id_glm_lpdf);
      static constexpr bool nb2_glm = (name == ::nico::chunked_var::call::of_neg_binomial_2_log_glm_lpmf);
      static constexpr bool binom_glm = (name == ::nico::chunked_var::call::of_binomial_logit_glm_lpmf);
      static constexpr int x_idx = binom_glm ? 2 : 1;
      static constexpr int alpha_idx = binom_glm ? 3 : 2;
      static constexpr int beta_idx = ordered ? 2 : (binom_glm ? 4 : 3);

      template <typename PJ>
      static auto make_vec_or_scalar(
          operation& op,
          const int j,
          const long b,
          const long n,
          const bool gather_row_op) {

            using D = std::decay_t<PJ>;
            const operand& o = op.operands[j];
            if constexpr (stan::is_stan_scalar<D>::value) {
                  const double v = number_of(o);
                  if constexpr (stan::is_var<D>::value) {
                        return stan::math::var_value<double>(v);
                  } else {
                        return static_cast<D>(v);
                  }
            } else {
                  using S = stan::scalar_type_t<D>;
                  const long len = gather_row_op ? n : o.rows;
                  constexpr int R_ct = (D::RowsAtCompileTime == 1 && D::ColsAtCompileTime != 1) ? 1 : -1;
                  constexpr int C_ct = (D::RowsAtCompileTime == 1 && D::ColsAtCompileTime != 1) ? -1 : 1;
                  // stan::math::arena_matrix<Eigen::Matrix<double, R_ct, C_ct>> values(
                  //     R_ct == 1 ? 1 : len,
                  //     R_ct == 1 ? len : 1);
                  // if (gather_row_op) {
                  //       if (is_one(o)) {
                  //             values.setConstant(number_of(o));
                  //       } else {
                  //             const double* const ptr = column_of(
                  //                 op,
                  //                 j,
                  //                 b,
                  //                 n,
                  //                 true);
                  //             if (len > 0) {
                  //                   std::memcpy(
                  //                       values.data(),
                  //                       ptr,
                  //                       static_cast<std::size_t>(len) * sizeof(double));
                  //             }
                  //       }
                  // } else if (o.vars != nullptr) {
                  //       for (long i = 0; i < len; i++) {
                  //             values.coeffRef(i) = o.vars[i * o.stride].vi_->val_;
                  //       }
                  // } else if (o.stride == 1 && len > 0) {
                  //       std::memcpy(
                  //           values.data(),
                  //           o.numbers,
                  //           static_cast<std::size_t>(len) * sizeof(double));
                  // } else {
                  //       for (long i = 0; i < len; i++) {
                  //             values.coeffRef(i) = o.numbers[i * o.stride];
                  //       }
                  // }
                  // if constexpr (stan::is_var<S>::value) {
                  //       return stan::math::var_value<Eigen::Matrix<double, R_ct, C_ct>>(values);
                  // } else {
                  //       return values;
                  // }
                  //// (the slots of argument j in the op's own workspace made once before sampling, where its adjoints
                  ////  are read back: a row argument in column 3 + j of op.scratch (save_row_adj, reverse); beta in
                  ////  op.small_adjoints from 0, the cuts of ordered_logistic_glm from K (save_small_adj, reverse))
                  const long first_small_slot = j == beta_idx ? 0L : op.operands[beta_idx].rows;
                  if (gather_row_op && (op.scratch.cols() < 4 + j || op.scratch.rows() < len)) {
                        throw std::domain_error("auto-chunking: the workspace of a glm closing has too few rows or "
                                                "columns for a row argument of a chunk");
                  }
                  if (!gather_row_op && op.small_adjoints.rows() < first_small_slot + len) {
                        throw std::domain_error("auto-chunking: the small workspace of a glm closing is shorter than "
                                                "its coefficients");
                  }
                  double* const room = gather_row_op ? op.scratch.col(3 + j).data()
                                                     : op.small_adjoints.data() + first_small_slot;
                  if constexpr (stan::is_var<S>::value) {
                        static_assert(sizeof(stan::math::var) == sizeof(double),
                                      "auto-chunking: each slot of the workspace must hold one autodiff pointer");
                        stan::math::var* const vars_in_room = reinterpret_cast<stan::math::var*>(room);
                        if (gather_row_op) {
                              if (is_one(o)) {
                                    const double v = number_of(o);
                                    for (long i = 0; i < len; i++) new (vars_in_room + i) stan::math::var(v);
                              } else {
                                    const double* const ptr = column_of(op,
                                                                        j,
                                                                        b,
                                                                        n,
                                                                        true);
                                    for (long i = 0; i < len; i++) new (vars_in_room + i) stan::math::var(ptr[i]);
                              }
                        } else if (o.vars != nullptr) {
                              for (long i = 0; i < len; i++) {
                                    new (vars_in_room + i) stan::math::var(o.vars[i * o.stride].vi_->val_);
                              }
                        } else {
                              for (long i = 0; i < len; i++) {
                                    new (vars_in_room + i) stan::math::var(o.numbers[i * o.stride]);
                              }
                        }
                        return Eigen::Map<Eigen::Matrix<stan::math::var, R_ct, C_ct>>(vars_in_room,
                                                                                      R_ct == 1 ? 1 : len,
                                                                                      R_ct == 1 ? len : 1);
                  } else {
                        const double* numbers_of_the_argument = room;
                        if (gather_row_op) {
                              if (is_one(o)) {
                                    const double v = number_of(o);
                                    for (long i = 0; i < len; i++) room[i] = v;
                              } else {
                                    numbers_of_the_argument = column_of(op,
                                                                        j,
                                                                        b,
                                                                        n,
                                                                        true);
                              }
                        } else if (o.vars != nullptr) {
                              for (long i = 0; i < len; i++) room[i] = o.vars[i * o.stride].vi_->val_;
                        } else if (o.stride == 1) {
                              numbers_of_the_argument = o.numbers;
                        } else {
                              for (long i = 0; i < len; i++) room[i] = o.numbers[i * o.stride];
                        }
                        return Eigen::Map<const Eigen::Matrix<double, R_ct, C_ct>>(numbers_of_the_argument,
                                                                                   R_ct == 1 ? 1 : len,
                                                                                   R_ct == 1 ? len : 1);
                  }
            }

      }

      template <typename PJ, typename Arg>
      static void save_row_adj(
          const Arg& arg,
          double* const dst,
          const long n) {

            if constexpr (stan::is_var<stan::scalar_type_t<std::decay_t<PJ>>>::value) {
                  if constexpr (stan::is_stan_scalar<std::decay_t<PJ>>::value) {
                        dst[0] = arg.adj();
                        for (long i = 1; i < n; i++) {
                              dst[i] = 0.0;
                        }
                  } else {
                        // } else if (n > 0) {
                        //       const auto& adjoints = arg.adj();
                        //       std::memcpy(
                        //           dst,
                        //           adjoints.data(),
                        //           static_cast<std::size_t>(n) * sizeof(double));
                        //// (dst is the very slots the vars sit in: slot i is read, then written, once each)
                        for (long i = 0; i < n; i++) dst[i] = arg.coeff(i).adj();
                  }
            }

      }

      template <typename PJ, typename Arg>
      static void save_small_adj(
          const Arg& arg,
          double* const dst,
          const long len) {

            if constexpr (stan::is_var<stan::scalar_type_t<std::decay_t<PJ>>>::value) {
                  if constexpr (stan::is_stan_scalar<std::decay_t<PJ>>::value) {
                        dst[0] = arg.adj();
                  } else {
                        // } else if (len > 0) {
                        //       const auto& adjoints = arg.adj();
                        //       std::memcpy(
                        //           dst,
                        //           adjoints.data(),
                        //           static_cast<std::size_t>(len) * sizeof(double));
                        //// (dst is the very slots the vars sit in: slot i is read, then written, once each)
                        for (long i = 0; i < len; i++) dst[i] = arg.coeff(i).adj();
                  }
            }

      }

      static long choose(operation& op) {

            op.scratch_columns = 3 + op.n_operands;
            op.forward_of_the_closing = &forward;
            op.reverse_of_the_closing = &reverse;
            const long k_rows = op.operands[beta_idx].rows;
            const long c_rows = ordered ? op.operands[3].rows : 0L;
            return k_rows + c_rows;

      }

      //// (cut R0I e: fill_int_chunk, never called since R0I, deleted with its std::vector resize; int_chunk_ref takes no
      ////  fallback buffer)
      static const std::vector<int>& int_chunk_ref(operation& op,
                                                   const int j,
                                                   const long b,
                                                   const long n) {

            const operand& y = op.operands[j];
            if ((y.kind == cut_integers || y.kind == small_integers)
                && op.rows == nullptr
                && y.stride == 1
                && y.integers != nullptr) {
                  void* const view = stan::math::ChainableStack::instance_->memalloc_.alloc(
                      sizeof(range_of_an_array<int>));
                  return *new (view) range_of_an_array<int>(
                      y.integers + b,
                      static_cast<std::size_t>(n));
            }
            //// (cut R0I: integers not one plain run: the column's numbers into storage made once and a view of them, the
            ////  tree's own view_of_integers_filled_in, never a std::vector resized to the chunk during sampling)
            // fill_int_chunk(
            //     op,
            //     j,
            //     b,
            //     n,
            //     fallback_buf);
            // return fallback_buf;
            const double* const y_ptr = column_of(op, j, b, n, true);
            //// (cut R0I b: view_of_integers_filled_in carves from storage rewound once an evaluation, so a carve every
            ////  chunk grew with N; every caller is run_with_x inside forward's nested_rev_autodiff, so the chunk's
            ////  integers and their view go on Stan's arena, rewound every chunk)
            // return view_of_integers_filled_in(static_cast<std::size_t>(n), [&](const std::size_t i) {
            //       return static_cast<int>(y_ptr[i]);
            // });
            //// (cut R0I b edit 4 b, cdb946f3's RULE BROKEN 0: n integers of a chunk's length on the arena are still a
            ////  container made during sampling; they go in column 3 + j of the closing's scratch, made once, which an
            ////  integral operand never uses for adjoints, and only the view of them on the arena)
            // stan::math::stack_alloc& arena = stan::math::ChainableStack::instance_->memalloc_;
            // int* const integers = arena.alloc_array<int>(static_cast<std::size_t>(n));
            static_assert(sizeof(int) <= sizeof(double), "an int fits in one number");
            if (op.scratch.cols() < 3 + j + 1 || op.scratch.rows() < n) {
                  throw std::domain_error("auto-chunking: the workspace of a closing by Stan's own GLM has too few rows "
                                          "or columns for the integers of a chunk");
            }
            int* const integers = reinterpret_cast<int*>(op.scratch.col(3 + j).data());
            for (long i = 0; i < n; i++) integers[i] = static_cast<int>(y_ptr[i]);
            void* const view = stan::math::ChainableStack::instance_->memalloc_.alloc(sizeof(range_of_an_array<int>));
            return *new (view) range_of_an_array<int>(integers,
                                                      static_cast<std::size_t>(n));

      }

      template <typename XSlice>
      static double run_with_x(
          operation& op,
          const F& f,
          const XSlice& X_slice,
          const long b,
          const long n,
          const long K) {

            using P0 = std::decay_t<std::tuple_element_t<0, std::tuple<P...>>>;
            using P1 = std::decay_t<std::tuple_element_t<1, std::tuple<P...>>>;
            using P2 = std::decay_t<std::tuple_element_t<2, std::tuple<P...>>>;
            using P3 = std::decay_t<std::tuple_element_t<3, std::tuple<P...>>>;
            if constexpr (normal_glm) {
                  using P4 = std::decay_t<std::tuple_element_t<4, std::tuple<P...>>>;
                  auto y_a = make_vec_or_scalar<P0>(
                      op,
                      0,
                      b,
                      n,
                      true);
                  auto a_a = make_vec_or_scalar<P2>(
                      op,
                      2,
                      b,
                      n,
                      true);
                  auto b_a = make_vec_or_scalar<P3>(
                      op,
                      3,
                      0,
                      K,
                      false);
                  auto s_a = make_vec_or_scalar<P4>(
                      op,
                      4,
                      b,
                      n,
                      true);
                  stan::math::var_value<double> lp = ::nico::chunked_var::stans_own_body(
                      [&]() -> stan::math::var_value<double> {
                            return f(
                                y_a,
                                X_slice,
                                a_a,
                                b_a,
                                s_a);
                      });
                  lp.grad();
                  save_row_adj<P0>(
                      y_a,
                      op.scratch.col(3).data(),
                      n);
                  save_row_adj<P2>(
                      a_a,
                      op.scratch.col(5).data(),
                      n);
                  save_small_adj<P3>(
                      b_a,
                      op.small_adjoints.data(),
                      K);
                  save_row_adj<P4>(
                      s_a,
                      op.scratch.col(7).data(),
                      n);
                  return lp.val();
            } else if constexpr (nb2_glm) {
                  using P4 = std::decay_t<std::tuple_element_t<4, std::tuple<P...>>>;
                  auto a_a = make_vec_or_scalar<P2>(
                      op,
                      2,
                      b,
                      n,
                      true);
                  auto b_a = make_vec_or_scalar<P3>(
                      op,
                      3,
                      0,
                      K,
                      false);
                  auto p_a = make_vec_or_scalar<P4>(
                      op,
                      4,
                      b,
                      n,
                      true);
                  stan::math::var_value<double> lp = ::nico::chunked_var::stans_own_body(
                      [&]() -> stan::math::var_value<double> {
                            if constexpr (stan::is_stan_scalar<P0>::value) {
                                  return f(
                                      static_cast<P0>(number_of(op.operands[0])),
                                      X_slice,
                                      a_a,
                                      b_a,
                                      p_a);
                            } else {
                                  const std::vector<int>& yi = int_chunk_ref(
                                      op,
                                      0,
                                      b,
                                      n);
                                  return f(
                                      yi,
                                      X_slice,
                                      a_a,
                                      b_a,
                                      p_a);
                            }
                      });
                  lp.grad();
                  save_row_adj<P2>(
                      a_a,
                      op.scratch.col(5).data(),
                      n);
                  save_small_adj<P3>(
                      b_a,
                      op.small_adjoints.data(),
                      K);
                  save_row_adj<P4>(
                      p_a,
                      op.scratch.col(7).data(),
                      n);
                  return lp.val();
            } else if constexpr (binom_glm) {
                  using P4 = std::decay_t<std::tuple_element_t<4, std::tuple<P...>>>;
                  auto a_a = make_vec_or_scalar<P3>(
                      op,
                      3,
                      b,
                      n,
                      true);
                  auto b_a = make_vec_or_scalar<P4>(
                      op,
                      4,
                      0,
                      K,
                      false);
                  stan::math::var_value<double> lp = ::nico::chunked_var::stans_own_body(
                      [&]() -> stan::math::var_value<double> {
                            if constexpr (stan::is_stan_scalar<P0>::value && stan::is_stan_scalar<P1>::value) {
                                  return f(
                                      static_cast<P0>(number_of(op.operands[0])),
                                      static_cast<P1>(number_of(op.operands[1])),
                                      X_slice,
                                      a_a,
                                      b_a);
                            } else if constexpr (stan::is_stan_scalar<P0>::value) {
                                  const std::vector<int>& Ni = int_chunk_ref(
                                      op,
                                      1,
                                      b,
                                      n);
                                  return f(
                                      static_cast<P0>(number_of(op.operands[0])),
                                      Ni,
                                      X_slice,
                                      a_a,
                                      b_a);
                            } else if constexpr (stan::is_stan_scalar<P1>::value) {
                                  const std::vector<int>& yi = int_chunk_ref(
                                      op,
                                      0,
                                      b,
                                      n);
                                  return f(
                                      yi,
                                      static_cast<P1>(number_of(op.operands[1])),
                                      X_slice,
                                      a_a,
                                      b_a);
                            } else {
                                  const std::vector<int>& yi = int_chunk_ref(
                                      op,
                                      0,
                                      b,
                                      n);
                                  const std::vector<int>& Ni = int_chunk_ref(
                                      op,
                                      1,
                                      b,
                                      n);
                                  return f(
                                      yi,
                                      Ni,
                                      X_slice,
                                      a_a,
                                      b_a);
                            }
                      });
                  lp.grad();
                  save_row_adj<P3>(
                      a_a,
                      op.scratch.col(6).data(),
                      n);
                  save_small_adj<P4>(
                      b_a,
                      op.small_adjoints.data(),
                      K);
                  return lp.val();
            } else {
                  if constexpr (ordered) {
                        const long C = op.operands[3].rows;
                        auto b_a = make_vec_or_scalar<P2>(
                            op,
                            2,
                            0,
                            K,
                            false);
                        auto c_a = make_vec_or_scalar<P3>(
                            op,
                            3,
                            0,
                            C,
                            false);
                        stan::math::var_value<double> lp = ::nico::chunked_var::stans_own_body(
                            [&]() -> stan::math::var_value<double> {
                                  if constexpr (stan::is_stan_scalar<P0>::value) {
                                        return f(
                                            static_cast<P0>(number_of(op.operands[0])),
                                            X_slice,
                                            b_a,
                                            c_a);
                                  } else {
                                        const std::vector<int>& yi = int_chunk_ref(
                                            op,
                                            0,
                                            b,
                                            n);
                                        return f(
                                            yi,
                                            X_slice,
                                            b_a,
                                            c_a);
                                  }
                            });
                        lp.grad();
                        save_small_adj<P2>(
                            b_a,
                            op.small_adjoints.data(),
                            K);
                        save_small_adj<P3>(
                            c_a,
                            op.small_adjoints.data() + K,
                            C);
                        return lp.val();
                  } else {
                        auto a_a = make_vec_or_scalar<P2>(
                            op,
                            2,
                            b,
                            n,
                            true);
                        auto b_a = make_vec_or_scalar<P3>(
                            op,
                            3,
                            0,
                            K,
                            false);
                        stan::math::var_value<double> lp = ::nico::chunked_var::stans_own_body(
                            [&]() -> stan::math::var_value<double> {
                                  if constexpr (stan::is_stan_scalar<P0>::value) {
                                        return f(
                                            static_cast<P0>(number_of(op.operands[0])),
                                            X_slice,
                                            a_a,
                                            b_a);
                                  } else {
                                        const std::vector<int>& yi = int_chunk_ref(
                                            op,
                                            0,
                                            b,
                                            n);
                                        return f(
                                            yi,
                                            X_slice,
                                            a_a,
                                            b_a);
                                  }
                            });
                        lp.grad();
                        save_row_adj<P2>(
                            a_a,
                            op.scratch.col(5).data(),
                            n);
                        save_small_adj<P3>(
                            b_a,
                            op.small_adjoints.data(),
                            K);
                        return lp.val();
                  }
            }

      }

      static double forward(
          operation& op,
          const long b,
          const long n) {

            const operand& x = op.operands[x_idx];
            const long K = x.cols;
            const stan::math::nested_rev_autodiff nested;
            const F& f = *reinterpret_cast<const F*>(op.call_object);
            using Px = std::decay_t<std::tuple_element_t<x_idx, std::tuple<P...>>>;
            constexpr int x_rows_ct = Px::RowsAtCompileTime;
            const long x_rows = (x.leading == 0 || x_rows_ct == 1) ? 1L : n;
            const long x_ld = x.leading == 0 ? 1L : x.leading;
            if constexpr (x_rows_ct != 1) {
                  if (x.leading > 1 && x_rows > 1) {
                        const double* const rm_x = find_or_make_row_major_layout(
                            x.numbers,
                            x.rows,
                            K,
                            x.leading);
                        if (rm_x != nullptr) {
                              const Eigen::Map<const Eigen::Matrix<double, -1, -1, Eigen::RowMajor>> X_rm(
                                  rm_x + b * K,
                                  x_rows,
                                  K);
                              return run_with_x(
                                  op,
                                  f,
                                  X_rm,
                                  b,
                                  n,
                                  K);
                        }
                  }
            }
            const Eigen::Map<const Eigen::Matrix<double, x_rows_ct, -1>, 0, Eigen::OuterStride<>> X_slice(
                x.numbers + (x.leading == 0 ? 0L : b),
                x_rows,
                K,
                Eigen::OuterStride<>(x_ld));
            return run_with_x(
                op,
                f,
                X_slice,
                b,
                n,
                K);

      }

      static void reverse(operation& op,
                          const long b,
                          const long n,
                          const double seed) {

            if constexpr (normal_glm) {
                  using P0 = std::decay_t<std::tuple_element_t<0, std::tuple<P...>>>;
                  using P2 = std::decay_t<std::tuple_element_t<2, std::tuple<P...>>>;
                  using P4 = std::decay_t<std::tuple_element_t<4, std::tuple<P...>>>;
                  if constexpr (stan::is_var<stan::scalar_type_t<P0>>::value) {
                        //// (cut SD1: each one-number operand's adjoint of the chunk through give_a_one_number, seed-free
                        ////  while its pass waits for the seed)
                        if (op.operands[0].kind == one_var) {
                              // op.operands[0].node->adj_ += seed * op.scratch.coeff(0, 3);
                              give_a_one_number(op, 0, seed, op.scratch.coeff(0, 3));
                        } else if (!is_one(op.operands[0])) {
                              give(op, 0, b, n, seed, column_t(op.scratch.col(3).data(), n));
                        }
                  }
                  if constexpr (stan::is_var<stan::scalar_type_t<P2>>::value) {
                        if (op.operands[2].kind == one_var) {
                              // op.operands[2].node->adj_ += seed * op.scratch.coeff(0, 5);
                              give_a_one_number(op, 2, seed, op.scratch.coeff(0, 5));
                        } else if (!is_one(op.operands[2])) {
                              give(op, 2, b, n, seed, column_t(op.scratch.col(5).data(), n));
                        }
                  }
                  if constexpr (stan::is_var<stan::scalar_type_t<P4>>::value) {
                        if (op.operands[4].kind == one_var) {
                              // op.operands[4].node->adj_ += seed * op.scratch.coeff(0, 7);
                              give_a_one_number(op, 4, seed, op.scratch.coeff(0, 7));
                        } else if (!is_one(op.operands[4])) {
                              give(op, 4, b, n, seed, column_t(op.scratch.col(7).data(), n));
                        }
                  }
            } else if constexpr (nb2_glm) {
                  using P2 = std::decay_t<std::tuple_element_t<2, std::tuple<P...>>>;
                  using P4 = std::decay_t<std::tuple_element_t<4, std::tuple<P...>>>;
                  if constexpr (stan::is_var<stan::scalar_type_t<P2>>::value) {
                        if (op.operands[2].kind == one_var) {
                              // op.operands[2].node->adj_ += seed * op.scratch.coeff(0, 5);
                              give_a_one_number(op, 2, seed, op.scratch.coeff(0, 5));
                        } else if (!is_one(op.operands[2])) {
                              give(op, 2, b, n, seed, column_t(op.scratch.col(5).data(), n));
                        }
                  }
                  if constexpr (stan::is_var<stan::scalar_type_t<P4>>::value) {
                        if (op.operands[4].kind == one_var) {
                              // op.operands[4].node->adj_ += seed * op.scratch.coeff(0, 7);
                              give_a_one_number(op, 4, seed, op.scratch.coeff(0, 7));
                        } else if (!is_one(op.operands[4])) {
                              give(op, 4, b, n, seed, column_t(op.scratch.col(7).data(), n));
                        }
                  }
            } else if constexpr (binom_glm) {
                  using P3 = std::decay_t<std::tuple_element_t<3, std::tuple<P...>>>;
                  if constexpr (stan::is_var<stan::scalar_type_t<P3>>::value) {
                        if (op.operands[3].kind == one_var) {
                              // op.operands[3].node->adj_ += seed * op.scratch.coeff(0, 6);
                              give_a_one_number(op, 3, seed, op.scratch.coeff(0, 6));
                        } else if (!is_one(op.operands[3])) {
                              give(op, 3, b, n, seed, column_t(op.scratch.col(6).data(), n));
                        }
                  }
            } else if constexpr (!ordered) {
                  using P2 = std::decay_t<std::tuple_element_t<2, std::tuple<P...>>>;
                  if constexpr (stan::is_var<stan::scalar_type_t<P2>>::value) {
                        if (op.operands[2].kind == one_var) {
                              // op.operands[2].node->adj_ += seed * op.scratch.coeff(0, 5);
                              give_a_one_number(op, 2, seed, op.scratch.coeff(0, 5));
                        } else if (!is_one(op.operands[2])) {
                              give(op, 2, b, n, seed, column_t(op.scratch.col(5).data(), n));
                        }
                  }
            }
            const operand& beta = op.operands[beta_idx];
            const long K = op.operands[x_idx].cols;
            if (has_adjoints(beta)) {
                  if (beta.kind == one_var) {
                        // beta.node->adj_ += seed * op.small_adjoints.coeff(0);
                        give_a_one_number(op, beta_idx, seed, op.small_adjoints.coeff(0));
                  //// (cut SD1 b: the K weights through give_a_small_operand, seed-free while the pass waits for the seed)
                  // } else if (beta.vars != nullptr) {
                  //       for (long k = 0; k < K; k++) {
                  //             beta.vars[k * beta.stride].vi_->adj_
                  //                 += seed * op.small_adjoints.coeff(k);
                  //       }
                  // } else if (beta.adjoints != nullptr) {
                  //       for (long k = 0; k < K; k++) {
                  //             beta.adjoints[k * beta.stride] += seed * op.small_adjoints.coeff(k);
                  //       }
                  } else if (beta.vars != nullptr || beta.adjoints != nullptr) {
                        give_a_small_operand(op, beta_idx, seed, op.small_adjoints.data(), K, beta.stride);
                        if (beta.vars == nullptr && beta.kind == cut_numbers_with_adjoints && beta.object != nullptr) {
                              const_cast<bv_held_bridge*>(
                                  static_cast<const bv_held_bridge*>(beta.object))
                                  ->close_vari->adj_ = 1.0;
                        }
                  }
            }
            if constexpr (ordered) {
                  const operand& cuts = op.operands[3];
                  const long C = cuts.rows;
                  if (has_adjoints(cuts)) {
                        const double* const cg = op.small_adjoints.data() + K;
                        if (cuts.kind == one_var) {
                              // cuts.node->adj_ += seed * cg[0];
                              give_a_one_number(op, 3, seed, cg[0]);
                        //// (cut SD1 b: the C cut-points through give_a_small_operand)
                        // } else if (cuts.vars != nullptr) {
                        //       for (long k = 0; k < C; k++) {
                        //             cuts.vars[k * cuts.stride].vi_->adj_ += seed * cg[k];
                        //       }
                        // } else if (cuts.adjoints != nullptr) {
                        //       for (long k = 0; k < C; k++) {
                        //             cuts.adjoints[k * cuts.stride] += seed * cg[k];
                        //       }
                        } else if (cuts.vars != nullptr || cuts.adjoints != nullptr) {
                              give_a_small_operand(op, 3, seed, cg, C, cuts.stride);
                              if (cuts.vars == nullptr && cuts.kind == cut_numbers_with_adjoints && cuts.object != nullptr) {
                                    const_cast<bv_held_bridge*>(
                                        static_cast<const bv_held_bridge*>(cuts.object))
                                        ->close_vari->adj_ = 1.0;
                              }
                        }
                  }
            }

      }

};
inline bool unwrap_broadcast_held_vector(operand& bv) {

      if (bv.kind != held_operation || bv.stride != 1 || bv.positions != nullptr) {
            small_vector_unwrap(bv, true);
            return false;
      }
      if (!rows_are_cut(bv.rows) && ph_held_can_be_made_whole(bv)) {
            small_vector_unwrap(bv, true);
            return false;
      }
      const long len = bv.rows;
      operation_is_shared(static_cast<std::uintptr_t>(bv.operation + 1));
      auto* const br = new (bytes_on_the_arena(sizeof(bv_held_bridge))) bv_held_bridge();
      br->len = len;
      br->vals = numbers_kept_for_a_read(len);
      br->adjs = numbers_kept_for_a_read(len);
      std::memset(
          br->adjs,
          0,
          static_cast<std::size_t>(len) * sizeof(double));
      (void)new arena_adjoints_zero_vari(
          br->adjs,
          len);
      const long k_br = next_operation();
      operation& op_br = state_of_this_thread().pool[k_br];
      op_br.name = static_cast<int>(::nico::chunked_var::call::of_sum);
      op_br.propto = false;
      op_br.reads_the_nuisance_block = false;
      op_br.gathers = false;
      op_br.source = 0;
      op_br.source_rows_of = nullptr;
      op_br.folds = false;
      op_br.selects_one_row = false;
      op_br.scans = false;
      op_br.rows = nullptr;
      op_br.n_operands = 2;
      op_br.operands[0] = bv;
      op_br.operands[1] = operand();
      op_br.operands[1].kind = small_integers;
      op_br.operands[1].object = br;
      op_br.R = len;
      op_br.one_piece = !rows_are_cut(len);
      op_br.whole = nullptr;
      op_br.part = nullptr;
      op_br.forward_of_the_closing = &bv_held_bridge::forward;
      op_br.reverse_of_the_closing = &bv_held_bridge::reverse;
      size_the_workspace(op_br, 0, 0);
      const stan::math::var v_close = value_of_a_closing(k_br, 0.0);
      br->close_vari = v_close.vi_;
      bv = operand();
      bv.kind = cut_numbers_with_adjoints;
      bv.vars = nullptr;
      bv.numbers = br->vals;
      bv.adjoints = br->adjs;
      bv.object = br;
      bv.rows = len;
      bv.cols = 1;
      bv.leading = len;
      bv.stride = 1;
      return true;

}

template <int BroadcastIdx>
struct kernel_of_a_density_with_broadcast_vector {

      static constexpr bool exists = true;
      static constexpr bool runs_stans_own_body = true;
      static constexpr int broadcast_idx = BroadcastIdx;
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            if (!std::is_same<Plain, stan::math::var>::value || BroadcastIdx >= n) return false;
            const operand& bv = o[BroadcastIdx];
            const bool bv_ok = bv.cols == 1 && bv.rows >= 1
                && (bv.kind == small_vars || bv.kind == cut_vars
                    || bv.kind == small_soa_vars || bv.kind == cut_soa_vars
                    || bv.kind == small_numbers || bv.kind == cut_numbers
                    || (bv.kind == held_operation && bv.stride == 1 && bv.positions == nullptr));
            if (!bv_ok) return false;
            bool cut = false;
            for (int j = 0; j < n; j++) {
                  if (j == BroadcastIdx) continue;
                  if (is_cut(o[j]) && o[j].cols == 1) {
                        cut = true;
                  } else if (!is_one(o[j])) {
                        return false;
                  }
            }
            return cut;

      }
      static long choose(operation& op) {

            op.scratch_columns = 3 + op.n_operands;
            return op.operands[BroadcastIdx].rows;

      }

};
template <int BroadcastIdx, typename F, typename... P>
struct closing_with_broadcast_vector_by_stans_own_body {

      static constexpr int count = static_cast<int>(sizeof...(P));

      template <int J, typename PJ>
      static auto make_arg(operation& op,
                           const long b,
                           const long n) {

            using D = std::decay_t<PJ>;
            using S = stan::scalar_type_t<D>;
            const operand& o = op.operands[J];
            if constexpr (J == BroadcastIdx) {
                  const long len = o.rows;
                  //// (the broadcast vector in the len slots of op.small_adjoints, the op's workspace made once
                  ////  before sampling (choose gives len as its small rows), where save_arg_adj reads the
                  ////  adjoints back in place; numbers where they are when their stride is 1; never a new
                  ////  container every chunk)
                  if (op.small_adjoints.rows() < len) {
                        throw std::domain_error("auto-chunking: the workspace of a broadcast vector is shorter than "
                                                "the vector");
                  }
                  double* const room = op.small_adjoints.data();
                  if constexpr (stan::is_eigen<D>::value) {
                        constexpr int R_ct = D::RowsAtCompileTime;
                        constexpr int C_ct = D::ColsAtCompileTime;
                        if constexpr (stan::is_var<S>::value) {
                              using mat_v = Eigen::Matrix<stan::math::var, R_ct, C_ct>;
                              static_assert(sizeof(stan::math::var) == sizeof(double),
                                            "auto-chunking: each slot of the workspace must hold one autodiff pointer");
                              // stan::math::arena_matrix<mat_v> v(
                              //     R_ct == 1 ? 1 : len, R_ct == 1 ? len : 1);
                              Eigen::Map<mat_v> v(reinterpret_cast<stan::math::var*>(room),
                                                  R_ct == 1 ? 1 : len,
                                                  R_ct == 1 ? len : 1);
                              if (o.vars != nullptr) {
                                    for (long i = 0; i < len; i++) {
                                          new (&v.coeffRef(i)) stan::math::var(o.vars[i * o.stride].vi_->val_);
                                    }
                              } else {
                                    for (long i = 0; i < len; i++) {
                                          new (&v.coeffRef(i)) stan::math::var(o.numbers[i * o.stride]);
                                    }
                              }
                              return v;
                        } else {
                              using mat_d = Eigen::Matrix<double, R_ct, C_ct>;
                              // stan::math::arena_matrix<mat_d> v(
                              //     R_ct == 1 ? 1 : len, R_ct == 1 ? len : 1);
                              // for (long i = 0; i < len; i++) v.coeffRef(i) = o.numbers[i * o.stride];
                              // return v;
                              const double* numbers_of_the_vector = o.numbers;
                              if (o.stride != 1) {
                                    for (long i = 0; i < len; i++) room[i] = o.numbers[i * o.stride];
                                    numbers_of_the_vector = room;
                              }
                              return Eigen::Map<const mat_d>(numbers_of_the_vector,
                                                             R_ct == 1 ? 1 : len,
                                                             R_ct == 1 ? len : 1);
                        }
                  } else if constexpr (stan::is_var<S>::value) {
                        static_assert(sizeof(stan::math::var) == sizeof(double),
                                      "auto-chunking: each slot of the workspace must hold one autodiff pointer");
                        // new_vars_of_a_chunk v(len);
                        Eigen::Map<Eigen::Matrix<stan::math::var, -1, 1>> v(reinterpret_cast<stan::math::var*>(room),
                                                                            len);
                        for (long i = 0; i < len; i++) {
                              new (&v.coeffRef(i)) stan::math::var(
                                  o.vars != nullptr ? o.vars[i * o.stride].vi_->val_ : o.numbers[i * o.stride]);
                        }
                        return v;
                  } else {
                        // stan::math::arena_matrix<Eigen::Matrix<double, -1, 1>> v(len);
                        // for (long i = 0; i < len; i++) v.coeffRef(i) = o.numbers[i * o.stride];
                        // return v;
                        const double* numbers_of_the_vector = o.numbers;
                        if (o.stride != 1) {
                              for (long i = 0; i < len; i++) room[i] = o.numbers[i * o.stride];
                              numbers_of_the_vector = room;
                        }
                        return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(numbers_of_the_vector,
                                                                              len);
                  }
            } else if constexpr (stan::is_stan_scalar<D>::value) {
                  const double v = number_of(o);
                  if constexpr (stan::is_var<D>::value) return stan::math::var(v);
                  else return static_cast<D>(v);
            } else if constexpr (std::is_integral<S>::value) {
                  //// (cut R0I c: the chunk's integers in column 3 + J of the op's own scratch, chunk rows, made once
                  ////  before sampling (3 + count columns, checked before make_arg), which an integral operand never uses
                  ////  for vars or adjoints, and a view of them on the chunk's nested arena: never a std::vector resized
                  ////  during sampling)
                  // std::vector<int>& integers = integers_of_a_chunk(J);
                  // integers.resize(static_cast<std::size_t>(n));
                  static_assert(sizeof(int) <= sizeof(double), "an int fits in one number");
                  int* const integers = reinterpret_cast<int*>(op.scratch.col(3 + J).data());
                  if (is_one(o)) {
                        const int iv = static_cast<int>(number_of(o));
                        for (long i = 0; i < n; i++) integers[i] = iv;
                  } else if ((o.kind == cut_integers || o.kind == small_integers)
                             && op.rows == nullptr && o.stride == 1) {
                        for (long i = 0; i < n; i++) integers[i] = o.integers[b + i];
                  } else {
                        const double* const ptr = column_of(op, J, b, n, true);
                        for (long i = 0; i < n; i++) integers[i] = static_cast<int>(ptr[i]);
                  }
                  void* const view = stan::math::ChainableStack::instance_->memalloc_.alloc(sizeof(range_of_an_array<int>));
                  const std::vector<int>& view_of_the_integers
                      = *new (view) range_of_an_array<int>(integers, static_cast<std::size_t>(n));
                  return std::cref(view_of_the_integers);
            } else if constexpr (stan::is_var<S>::value) {
                  const double* const ptr = is_one(o) ? nullptr : column_of(op, J, b, n, true);
                  const double scalar_v = is_one(o) ? number_of(o) : 0.0;
                  //// (the chunk's n new vars in column 3 + J of the op's own scratch, chunk rows, made once
                  ////  before sampling (choose asks for 3 + n_operands columns), where save_arg_adj reads their
                  ////  adjoints back in place; never a new arena matrix every chunk)
                  static_assert(sizeof(stan::math::var) == sizeof(double),
                                "auto-chunking: each slot of a column of the workspace must hold one autodiff pointer");
                  stan::math::var* const vars_in_room = reinterpret_cast<stan::math::var*>(op.scratch.col(3 + J).data());
                  for (long i = 0; i < n; i++) {
                        new (vars_in_room + i) stan::math::var(ptr != nullptr ? ptr[i] : scalar_v);
                  }
                  if constexpr (nico_is_eigen_row<D>::value) {
                        // new_row_vars_of_a_chunk vars(1, n);
                        // for (long i = 0; i < n; i++) {
                        //       new (&vars.coeffRef(i)) stan::math::var(ptr != nullptr ? ptr[i] : scalar_v);
                        // }
                        // return vars;
                        return Eigen::Map<Eigen::Matrix<stan::math::var, 1, -1>>(vars_in_room,
                                                                                 n);
                  } else {
                        // new_vars_of_a_chunk vars(n);
                        // for (long i = 0; i < n; i++) {
                        //       new (&vars.coeffRef(i)) stan::math::var(ptr != nullptr ? ptr[i] : scalar_v);
                        // }
                        // return vars;
                        return Eigen::Map<Eigen::Matrix<stan::math::var, -1, 1>>(vars_in_room,
                                                                                 n);
                  }
            } else {
                  const double* const ptr = is_one(o) ? nullptr : column_of(op, J, b, n, true);
                  const double scalar_v = is_one(o) ? number_of(o) : 0.0;
                  //// (the chunk's numbers where column_of has them; one number given to every row written once
                  ////  into column 3 + J of the op's own scratch, made once before sampling and unused by a
                  ////  column of numbers, which has no adjoints)
                  const double* numbers_of_the_chunk = ptr;
                  if (ptr == nullptr) {
                        double* const room = op.scratch.col(3 + J).data();
                        for (long i = 0; i < n; i++) room[i] = scalar_v;
                        numbers_of_the_chunk = room;
                  }
                  if constexpr (nico_is_eigen_row<D>::value) {
                        // stan::math::arena_matrix<Eigen::Matrix<double, 1, -1>> v(1, n);
                        // if (ptr != nullptr) {
                        //       for (long i = 0; i < n; i++) v.coeffRef(i) = ptr[i];
                        // } else {
                        //       v.setConstant(scalar_v);
                        // }
                        // return v;
                        return Eigen::Map<const Eigen::Matrix<double, 1, -1>>(numbers_of_the_chunk,
                                                                              n);
                  } else {
                        // stan::math::arena_matrix<Eigen::Matrix<double, -1, 1>> v(n);
                        // if (ptr != nullptr) {
                        //       for (long i = 0; i < n; i++) v.coeffRef(i) = ptr[i];
                        // } else {
                        //       v.setConstant(scalar_v);
                        // }
                        // return v;
                        return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(numbers_of_the_chunk,
                                                                              n);
                  }
            }

      }

      template <int J, typename PJ, typename Arg>
      static void save_arg_adj(operation& op,
                               const Arg& arg,
                               const long n) {

            using D = std::decay_t<PJ>;
            if constexpr (stan::is_var<stan::scalar_type_t<D>>::value) {
                  if constexpr (J == BroadcastIdx) {
                        const long len = op.operands[J].rows;
                        double* const dst = op.small_adjoints.data();
                        for (long i = 0; i < len; i++) dst[i] = arg.coeff(i).adj();
                  } else if constexpr (stan::is_stan_scalar<D>::value) {
                        double* const dst = op.scratch.col(3 + J).data();
                        dst[0] = arg.adj();
                        for (long i = 1; i < n; i++) dst[i] = 0.0;
                  } else {
                        double* const dst = op.scratch.col(3 + J).data();
                        for (long i = 0; i < n; i++) dst[i] = arg.coeff(i).adj();
                  }
            }

      }

      template <std::size_t... J>
      static double run_forward(operation& op,
                                const long b,
                                const long n,
                                const std::index_sequence<J...>&) {

            const stan::math::nested_rev_autodiff nested;
            if (op.scratch.cols() < 3 + count || op.scratch.rows() < n) {
                  throw std::domain_error("auto-chunking: the workspace of a closing with a broadcast vector has too "
                                          "few rows or columns for the new vars of a chunk");
            }
            auto arguments = std::make_tuple(make_arg<static_cast<int>(J), P>(op, b, n)...);
            const F& f = *reinterpret_cast<const F*>(op.call_object);
            stan::math::var lp = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                  return nico_apply_unwrapped(f, arguments);
            });
            lp.grad();
            (save_arg_adj<static_cast<int>(J), P>(op, std::get<J>(arguments), n), ...);
            return lp.val();

      }

      static double forward(operation& op,
                            const long b,
                            const long n) {

            return run_forward(op, b, n, std::index_sequence_for<P...>());

      }

      template <int J, typename PJ>
      static void give_one(operation& op,
                           const long b,
                           const long n,
                           const double seed) {

            using D = std::decay_t<PJ>;
            if constexpr (stan::is_var<stan::scalar_type_t<D>>::value) {
                  if constexpr (J == BroadcastIdx) {
                        const operand& bv = op.operands[J];
                        const long len = bv.rows;
                        if (has_adjoints(bv)) {
                              //// (cut SD1 b: the broadcast vector through give_a_small_operand, seed-free while the
                              ////  pass waits for the seed)
                              // if (bv.vars != nullptr) {
                              //       for (long k = 0; k < len; k++) {
                              //             bv.vars[k * bv.stride].vi_->adj_
                              //                 += seed * op.small_adjoints.coeff(k);
                              //       }
                              // } else if (bv.adjoints != nullptr) {
                              //       for (long k = 0; k < len; k++) {
                              //             bv.adjoints[k * bv.stride] += seed * op.small_adjoints.coeff(k);
                              //       }
                              if (bv.vars != nullptr || bv.adjoints != nullptr) {
                                    give_a_small_operand(op, J, seed, op.small_adjoints.data(), len, bv.stride);
                              }
                              if (bv.vars == nullptr && bv.adjoints != nullptr) {
                                    if (bv.kind == cut_numbers_with_adjoints && bv.object != nullptr) {
                                          auto* const br = const_cast<bv_held_bridge*>(
                                              static_cast<const bv_held_bridge*>(bv.object));
                                          if (br->close_vari != nullptr) br->close_vari->adj_ = 1.0;
                                    }
                              }
                        }
                  } else if (op.operands[J].kind == one_var) {
                        // op.operands[J].node->adj_ += seed * op.scratch.coeff(0, 3 + J);
                        //// (one autodiff value given to every row: a scalar argument has its adjoint in row 0; a
                        ////  column argument was given n new ones, so the n adjoints save_arg_adj left in column
                        ////  3 + J are summed)
                        //// (cut SD1: through give_a_one_number, seed-free while its pass waits for the seed)
                        if constexpr (stan::is_stan_scalar<D>::value) {
                              // op.operands[J].node->adj_ += seed * op.scratch.coeff(0, 3 + J);
                              give_a_one_number(op, J, seed, op.scratch.coeff(0, 3 + J));
                        } else {
                              double sum_of_the_adjoints = 0.0;
                              for (long i = 0; i < n; i++) sum_of_the_adjoints += op.scratch.coeff(i, 3 + J);
                              // op.operands[J].node->adj_ += seed * sum_of_the_adjoints;
                              give_a_one_number(op, J, seed, sum_of_the_adjoints);
                        }
                  } else if (!is_one(op.operands[J])) {
                        give(op, J, b, n, seed, column_t(op.scratch.col(3 + J).data(), n));
                  }
            }

      }

      template <std::size_t... J>
      static void run_reverse(operation& op,
                              const long b,
                              const long n,
                              const double seed,
                              const std::index_sequence<J...>&) {

            (give_one<static_cast<int>(J), P>(op, b, n, seed), ...);

      }

      static void reverse(operation& op,
                          const long b,
                          const long n,
                          const double seed) {

            run_reverse(op, b, n, seed, std::index_sequence_for<P...>());

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_categorical_lpmf>
    : kernel_of_a_density_with_broadcast_vector<1> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_categorical_logit_lpmf>
    : kernel_of_a_density_with_broadcast_vector<1> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_ordered_logistic_lpmf>
    : kernel_of_a_density_with_broadcast_vector<2> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_ordered_probit_lpmf>
    : kernel_of_a_density_with_broadcast_vector<2> {};
struct kernel_of_a_glm_only_by_stans_own_body {

      static constexpr bool exists = true;
      static constexpr bool runs_stans_own_body = true;
      template <typename Plain>
      static bool takes(const operand*,
                        const int) {

            return false;

      }
      static long choose(operation&) {

            return 0;

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_neg_binomial_2_log_glm_lpmf>
    : kernel_of_a_glm_only_by_stans_own_body {};
template <>
struct kernel_of<::nico::chunked_var::call::of_binomial_logit_glm_lpmf>
    : kernel_of_a_glm_only_by_stans_own_body {};
#define NICO_DENSITY_BY_STANS_OWN_BODY(name)                                                                  \
      template <>                                                                                             \
      struct kernel_of<::nico::chunked_var::call::of_##name> : kernel_of_a_density_by_stans_own_body {};
NICO_DENSITY_BY_STANS_OWN_BODY(bernoulli_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(bernoulli_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(bernoulli_lpmf)
NICO_DENSITY_BY_STANS_OWN_BODY(beta_binomial_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(beta_binomial_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(beta_binomial_lpmf)
NICO_DENSITY_BY_STANS_OWN_BODY(beta_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(beta_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(beta_lpdf)
NICO_DENSITY_BY_STANS_OWN_BODY(beta_neg_binomial_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(beta_neg_binomial_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(beta_neg_binomial_lpmf)
NICO_DENSITY_BY_STANS_OWN_BODY(beta_proportion_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(beta_proportion_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(beta_proportion_lpdf)
NICO_DENSITY_BY_STANS_OWN_BODY(binomial_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(binomial_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(binomial_logit_lpmf)
NICO_DENSITY_BY_STANS_OWN_BODY(cauchy_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(cauchy_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(cauchy_lpdf)
NICO_DENSITY_BY_STANS_OWN_BODY(chi_square_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(chi_square_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(chi_square_lpdf)
NICO_DENSITY_BY_STANS_OWN_BODY(discrete_range_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(discrete_range_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(discrete_range_lpmf)
NICO_DENSITY_BY_STANS_OWN_BODY(double_exponential_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(double_exponential_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(double_exponential_lpdf)
NICO_DENSITY_BY_STANS_OWN_BODY(exp_mod_normal_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(exp_mod_normal_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(exp_mod_normal_lpdf)
NICO_DENSITY_BY_STANS_OWN_BODY(exponential_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(exponential_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(exponential_lpdf)
NICO_DENSITY_BY_STANS_OWN_BODY(frechet_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(frechet_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(frechet_lpdf)
NICO_DENSITY_BY_STANS_OWN_BODY(gamma_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(gamma_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(gamma_lpdf)
NICO_DENSITY_BY_STANS_OWN_BODY(gumbel_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(gumbel_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(gumbel_lpdf)
NICO_DENSITY_BY_STANS_OWN_BODY(inv_chi_square_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(inv_chi_square_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(inv_chi_square_lpdf)
NICO_DENSITY_BY_STANS_OWN_BODY(inv_gamma_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(inv_gamma_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(inv_gamma_lpdf)
NICO_DENSITY_BY_STANS_OWN_BODY(logistic_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(logistic_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(logistic_lpdf)
NICO_DENSITY_BY_STANS_OWN_BODY(loglogistic_lpdf)
NICO_DENSITY_BY_STANS_OWN_BODY(lognormal_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(lognormal_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(lognormal_lpdf)
NICO_DENSITY_BY_STANS_OWN_BODY(neg_binomial_2_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(neg_binomial_2_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(neg_binomial_2_log_lpmf)
NICO_DENSITY_BY_STANS_OWN_BODY(neg_binomial_2_lpmf)
NICO_DENSITY_BY_STANS_OWN_BODY(neg_binomial_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(neg_binomial_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(neg_binomial_lpmf)
NICO_DENSITY_BY_STANS_OWN_BODY(normal_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(normal_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(pareto_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(pareto_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(pareto_lpdf)
NICO_DENSITY_BY_STANS_OWN_BODY(pareto_type_2_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(pareto_type_2_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(pareto_type_2_lpdf)
NICO_DENSITY_BY_STANS_OWN_BODY(poisson_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(poisson_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(poisson_lpmf)
NICO_DENSITY_BY_STANS_OWN_BODY(rayleigh_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(rayleigh_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(rayleigh_lpdf)
NICO_DENSITY_BY_STANS_OWN_BODY(scaled_inv_chi_square_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(scaled_inv_chi_square_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(scaled_inv_chi_square_lpdf)
NICO_DENSITY_BY_STANS_OWN_BODY(skew_double_exponential_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(skew_double_exponential_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(skew_double_exponential_lpdf)
NICO_DENSITY_BY_STANS_OWN_BODY(skew_normal_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(skew_normal_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(skew_normal_lpdf)
NICO_DENSITY_BY_STANS_OWN_BODY(std_normal_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(std_normal_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(student_t_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(student_t_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(uniform_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(uniform_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(uniform_lpdf)
NICO_DENSITY_BY_STANS_OWN_BODY(von_mises_lccdf)
NICO_DENSITY_BY_STANS_OWN_BODY(von_mises_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(von_mises_lpdf)
NICO_DENSITY_BY_STANS_OWN_BODY(weibull_lcdf)
NICO_DENSITY_BY_STANS_OWN_BODY(wiener_lpdf)
#undef NICO_DENSITY_BY_STANS_OWN_BODY
inline bool operand_has_upstream_scan(const operand& o) {

      if (o.kind != held_operation && o.kind != held_clone) return false;
      bool found = false;
      walk_the_operations_under(o.operation, [&](const operation& x, const long) {
            if (x.scans) found = true;
      });
      return found;

}
struct kernel_of_a_cdf_by_stans_own_body : kernel_of_a_density_by_stans_own_body {

      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            if (!kernel_of_a_density_by_stans_own_body::takes<Plain>(o, n)) return false;
            for (int j = 0; j < n; j++) {
                  if (operand_has_upstream_scan(o[j])) return false;
            }
            return true;

      }
      static long choose(operation& op) {

            op.multiplies_chunks = true;
            op.scratch_columns = 3 + op.n_operands;
            return std::max<long>(64L, op.one_piece ? 1L : count_of_the_chunks(op.R));

      }

};
#define NICO_CDF_BY_STANS_OWN_BODY(name)                                                                      \
      template <>                                                                                             \
      struct kernel_of<::nico::chunked_var::call::of_##name> : kernel_of_a_cdf_by_stans_own_body {};
NICO_CDF_BY_STANS_OWN_BODY(bernoulli_cdf)
NICO_CDF_BY_STANS_OWN_BODY(beta_binomial_cdf)
NICO_CDF_BY_STANS_OWN_BODY(beta_cdf)
NICO_CDF_BY_STANS_OWN_BODY(beta_neg_binomial_cdf)
NICO_CDF_BY_STANS_OWN_BODY(binomial_cdf)
NICO_CDF_BY_STANS_OWN_BODY(cauchy_cdf)
NICO_CDF_BY_STANS_OWN_BODY(chi_square_cdf)
NICO_CDF_BY_STANS_OWN_BODY(discrete_range_cdf)
NICO_CDF_BY_STANS_OWN_BODY(double_exponential_cdf)
NICO_CDF_BY_STANS_OWN_BODY(exp_mod_normal_cdf)
NICO_CDF_BY_STANS_OWN_BODY(exponential_cdf)
NICO_CDF_BY_STANS_OWN_BODY(frechet_cdf)
NICO_CDF_BY_STANS_OWN_BODY(gamma_cdf)
NICO_CDF_BY_STANS_OWN_BODY(gumbel_cdf)
NICO_CDF_BY_STANS_OWN_BODY(inv_chi_square_cdf)
NICO_CDF_BY_STANS_OWN_BODY(inv_gamma_cdf)
NICO_CDF_BY_STANS_OWN_BODY(logistic_cdf)
NICO_CDF_BY_STANS_OWN_BODY(loglogistic_cdf)
NICO_CDF_BY_STANS_OWN_BODY(lognormal_cdf)
NICO_CDF_BY_STANS_OWN_BODY(neg_binomial_2_cdf)
NICO_CDF_BY_STANS_OWN_BODY(neg_binomial_cdf)
NICO_CDF_BY_STANS_OWN_BODY(normal_cdf)
NICO_CDF_BY_STANS_OWN_BODY(pareto_cdf)
NICO_CDF_BY_STANS_OWN_BODY(pareto_type_2_cdf)
NICO_CDF_BY_STANS_OWN_BODY(poisson_cdf)
NICO_CDF_BY_STANS_OWN_BODY(rayleigh_cdf)
NICO_CDF_BY_STANS_OWN_BODY(scaled_inv_chi_square_cdf)
NICO_CDF_BY_STANS_OWN_BODY(skew_double_exponential_cdf)
NICO_CDF_BY_STANS_OWN_BODY(skew_normal_cdf)
NICO_CDF_BY_STANS_OWN_BODY(std_normal_cdf)
NICO_CDF_BY_STANS_OWN_BODY(student_t_cdf)
NICO_CDF_BY_STANS_OWN_BODY(uniform_cdf)
NICO_CDF_BY_STANS_OWN_BODY(von_mises_cdf)
NICO_CDF_BY_STANS_OWN_BODY(weibull_cdf)
#undef NICO_CDF_BY_STANS_OWN_BODY


////

