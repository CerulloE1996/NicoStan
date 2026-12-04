#pragma once
//// ---- An elementwise function of Stan with no kernel of its own: Stan's own function on each chunk ------
////
//// (the kinds of argument of such a call: a number, a var, a vector/row_vector/std::vector of numbers, integers, or vars)
template <typename P>
struct argument_of_a_pointwise_call_is_known
    : std::integral_constant<bool, argument_of_stans_own_call_is_known<P>::value> {};
//// (argument j as numbers only: one number where the operand is one value, else the chunk's numbers as a vector
////  of Stan's own kind, on the nested arena: the call inside Stan's function finds Stan's function of numbers by
////  the namespace of its argument)
template <typename P, typename X>
inline auto numbers_of_stans_own_call(const int j,
                                      const long n,
                                      const X& x,
                                      double* const room) {

      using S = stan::scalar_type_t<P>;
      if constexpr (std::is_same<X, one_t>::value) {
            if constexpr (std::is_integral<S>::value) {
                  return static_cast<S>(x.functor()());
            } else {
                  return static_cast<double>(x.functor()());
            }
      } else {
            if constexpr (std::is_integral<S>::value) {
                  //// (cut R0I d: the chunk's integers in the room given, column 3 + j of the op's own scratch (n numbers,
                  ////  made once), and a view of them on the nested arena of values(), rewound every chunk: never a
                  ////  std::vector resized during sampling)
                  // std::vector<int>& integers = integers_of_a_chunk(j);
                  // integers.resize(static_cast<std::size_t>(n));
                  (void)j;
                  static_assert(sizeof(int) <= sizeof(double), "an int fits in one number");
                  if (room == nullptr) {
                        throw std::domain_error("auto-chunking: numbers_of_stans_own_call was given no slots of the "
                                                "workspace for the integers of a chunk");
                  }
                  int* const integers = reinterpret_cast<int*>(room);
                  for (long i = 0; i < n; i++) integers[i] = static_cast<int>(x.coeff(i));
                  void* const view = stan::math::ChainableStack::instance_->memalloc_.alloc(sizeof(range_of_an_array<int>));
                  const std::vector<int>& view_of_the_integers
                      = *new (view) range_of_an_array<int>(integers, static_cast<std::size_t>(n));
                  return std::cref(view_of_the_integers);
            } else if constexpr (nico_is_eigen_row<P>::value) {
                  // stan::math::arena_matrix<Eigen::Matrix<double, 1, -1>> numbers(1, n);
                  // Eigen::Map<Eigen::Array<double, -1, 1>>(numbers.data(), n) = x;
                  // return numbers;
                  //// (the chunk's numbers where they are, as argument_of_stans_own_call reads them: no copy every chunk)
                  return Eigen::Map<const Eigen::Matrix<double, 1, -1>>(x.data(), 1, n);
            } else {
                  // stan::math::arena_matrix<Eigen::Matrix<double, -1, 1>> numbers(n);
                  // Eigen::Map<Eigen::Array<double, -1, 1>>(numbers.data(), n) = x;
                  // return numbers;
                  return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(x.data(), n);
            }
      }

}
//// (the values of the result of Stan's own call on numbers, into the chunk's values)
template <typename R, typename Y>
inline void values_of_stans_own_result(const R& result,
                                       Y& y) {

      using DR = std::decay_t<R>;
      if constexpr (std::is_arithmetic<DR>::value) {
            //// (every operand one value: never run, an operation has a column with cut rows)
            y.setConstant(result);
      } else if constexpr (stan::is_std_vector<DR>::value) {
            if (static_cast<long>(result.size()) != static_cast<long>(y.size())) {
                  throw std::domain_error(
                      "auto-chunking: Stan's own body on a chunk gave a std::vector result of "
                      "another length than the chunk");
            }
            y = Eigen::Map<const Eigen::Array<double, -1, 1>>(
                result.data(), static_cast<Eigen::Index>(result.size()));
      } else if constexpr (nico_is_eigen_row<DR>::value) {
            y = result.transpose().array();
      } else {
            y = result.array();
      }

}
template <typename F, typename... P>
struct pointwise_by_stans_own_body {

      static constexpr int count = static_cast<int>(sizeof...(P));
      static void forward(operation& op,
                          const long b,
                          const long n) {

            with_the_operands<count>(op, b, n, true, [&](const auto&... x) {

                  values(op, n, std::index_sequence_for<P...>(), x...);

            });

      }
      template <std::size_t... J, typename... X>
      static void values(operation& op,
                         const long n,
                         const std::index_sequence<J...>&,
                         const X&... x) {

            //// (an argument that is a number or a var is one value, never a column: such a pairing is never run)
            if constexpr (((stan::is_stan_scalar<P>::value && !std::is_same<X, one_t>::value) || ...)) {
                  return;
            } else {
                  const stan::math::nested_rev_autodiff nested;
                  const F& f = *reinterpret_cast<const F*>(op.call_object);
                  values_t y(op.values.data(), n);
                  //// (the result read while the arguments it may still read are alive: one statement)
                  values_of_stans_own_result(
                      f(nico_unwrap_ref_arg(numbers_of_stans_own_call<P>(static_cast<int>(J),
                                                                         n,
                                                                         x,
                                                                         op.scratch.col(3 + static_cast<int>(J)).data()))...),
                      y);
            }

      }
      template <std::size_t... J, typename... X>
      static void adjoints(operation& op,
                           const long n,
                           const std::index_sequence<J...>&,
                           const X&... x) {

            //// (an argument that is a number or a var is one value, never a column: such a pairing is never run)
            if constexpr (((stan::is_stan_scalar<P>::value && !std::is_same<X, one_t>::value) || ...)) {
                  return;
            } else {
                  const stan::math::nested_rev_autodiff nested;
                  // const auto arguments
                  //     = std::make_tuple(argument_of_stans_own_call<P>(static_cast<int>(J), n, x)...);
                  //// (argument J's new vars in column 3 + J of the op's own scratch, made once before sampling
                  ////  (choose asks for 4 + n_operands columns), the column its adjoints are read back into)
                  const auto arguments = std::make_tuple(argument_of_stans_own_call<P>(static_cast<int>(J),
                                                                                       n,
                                                                                       x,
                                                                                       op.scratch.col(3 + static_cast<int>(J)).data())...);
                  const F& f = *reinterpret_cast<const F*>(op.call_object);
                  //// (every operand one value: never run, an operation has a column with cut rows)
                  if constexpr (stan::is_var<std::decay_t<decltype(nico_apply_unwrapped(f, arguments))>>::value) {
                        return;
                  } else {
                        // new_vars_of_a_chunk y(n);
                        //// (the chunk's n result vars in column 3 + count of the op's own scratch, chunk rows, made
                        ////  once before sampling (kernel_of_a_pointwise_function_by_stans_own_body::choose asks for
                        ////  4 + n_operands columns), never a new arena matrix every chunk)
                        Eigen::Map<Eigen::Matrix<stan::math::var, -1, 1>> y(reinterpret_cast<stan::math::var*>(op.scratch.col(3 + count).data()),
                                                                             n);
                        {
                              const inside_stans_own_body scope;
                              //// (a call whose result is a std::vector, row_vector, or column of vars: written
                              ////  into the chunk's column through a map or transpose; wrong length throws)
                              auto&& result = nico_apply_unwrapped(f, arguments);
                              using Res = std::decay_t<decltype(result)>;
                              if constexpr (stan::is_std_vector<Res>::value) {
                                    if (static_cast<long>(result.size()) != n) {
                                          throw std::domain_error(
                                              "auto-chunking: Stan's own body on a chunk gave a std::vector result of "
                                              "another length than the chunk");
                                    }
                                    y = Eigen::Map<const Eigen::Matrix<stan::math::var, -1, 1>>(
                                        result.data(), static_cast<Eigen::Index>(result.size()));
                              } else if constexpr (nico_is_eigen_row<Res>::value) {
                                    y = result.transpose();
                              } else {
                                    y = result;
                              }
                        }
                        const column_t a(op.adjoints.data(), n);
                        for (long i = 0; i < n; i++) y.coeffRef(i).adj() = a.coeff(i);
                        stan::math::grad();
                        (adjoints_of_stans_own_call(std::get<J>(arguments),
                                                    op.scratch.col(3 + static_cast<int>(J)).data(), n), ...);
                  }
            }

      }
      static void reverse(operation& op,
                          const long b,
                          const long n) {

            bool any = false;
            for (int j = 0; j < count; j++) any = any || adjoints_go_to(op, j);
            if (!any) return;
            with_the_operands<count>(op, b, n, false, [&](const auto&... x) {

                  adjoints(op, n, std::index_sequence_for<P...>(), x...);

            });
            int j = 0;
            ((stan::is_var<stan::scalar_type_t<P>>::value && adjoints_go_to(op, j)
                  ? add_into_the_operand(op, j, b, n, column_t(op.scratch.col(3 + j).data(), n)) : void(),
              ++j), ...);

      }

};
template <typename Plain>
struct is_a_1d_var_container
    : std::integral_constant<bool, is_a_column_of_var<Plain>::value
                                       || std::is_same<Plain, Eigen::Matrix<stan::math::var, 1, -1>>::value
                                       || std::is_same<Plain, std::vector<stan::math::var>>::value> {};
struct kernel_of_a_pointwise_function_by_stans_own_body {

      static constexpr bool exists = true;
      static constexpr bool runs_stans_own_body = true;
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            if (!is_a_1d_var_container<Plain>::value) return false;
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
      static long choose(operation& op) {

            // op.scratch_columns = 3 + op.n_operands;
            //// (one more column: the chunk's result vars of Stan's own call, pointwise_by_stans_own_body::adjoints)
            op.scratch_columns = 4 + op.n_operands;
            op.forward_is_pointwise_of_one = op.n_operands == 1;
            return 0;

      }

};

//// ---- C08 two-pass scan checkpoint kernel for cumulative_sum (inclusive & exclusive) ----
template <bool Exclusive>
struct kernel_of_cumulative_sum {

      static constexpr bool exists = true;

      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            return n == 1 && is_a_1d_var_container<Plain>::value
                   && is_cut(o[0]) && o[0].cols == 1;

      }

      static void forward(operation& op,
                          const long b,
                          const long n) {

            if (n <= 0) return;
            const double* const x = column_of(op, 0, b, n, true);
            double acc = op.running;
            if constexpr (Exclusive) {
                  for (long i = 0; i < n; i++) {
                        op.values.coeffRef(i) = acc;
                        acc += x[i];
                  }
            } else {
                  for (long i = 0; i < n; i++) {
                        acc += x[i];
                        op.values.coeffRef(i) = acc;
                  }
            }
            op.running = acc;

      }

      static void reverse(operation& op,
                          const long b,
                          const long n) {

            if (n <= 0) return;
            const bool has_direct = op.written;
            double carry = op.running;
            if constexpr (Exclusive) {
                  for (long i = n - 1; i >= 0; i--) {
                        op.scratch.coeffRef(i, 0) = carry;
                        carry += has_direct ? op.adjoints.coeff(i) : 0.0;
                  }
            } else {
                  for (long i = n - 1; i >= 0; i--) {
                        carry += has_direct ? op.adjoints.coeff(i) : 0.0;
                        op.scratch.coeffRef(i, 0) = carry;
                  }
            }
            op.running = carry;
            if (adjoints_go_to(op, 0)) {
                  add_into_the_operand(op, 0, b, n, column_t(op.scratch.col(0).data(), n));
            }

      }

      static const stan::math::var* replay_at_rows(operation& op,
                                                   const long* rows,
                                                   const long n) {

            inside_the_engine inside;
            const long R = op.R;
            const stan::math::var* const src = vars_at_rows(op.operands[0], nullptr, R);
            stan::math::var* const full = vars_kept_for_a_read(R);
            stan::math::var acc(0.0);
            for (long i = 0; i < R; i++) {
                  if constexpr (Exclusive) {
                        new (&full[i]) stan::math::var(acc);
                        acc = acc + src[i];
                  } else {
                        acc = acc + src[i];
                        new (&full[i]) stan::math::var(acc);
                  }
            }
            if (rows == nullptr) return full;
            stan::math::var* const out = vars_kept_for_a_read(n);
            for (long i = 0; i < n; i++) new (&out[i]) stan::math::var(full[rows[i]]);
            return out;

      }

      static const stan::math::var* replay(operation& op) {

            return replay_at_rows(op, nullptr, op.R);

      }

      static long choose(operation& op) {

            op.scans = true;
            op.scratch_columns = 4;
            op.forward = &forward;
            op.reverse = &reverse;
            op.replay = &replay;
            op.replay_at_rows = &replay_at_rows;
            op.replay_at_rows_of = &replay;
            return 0;

      }

};
// (kernel_of<::nico::chunked_var::call::of_cumulative_sum> already defined in kernels_on_numbers.hpp:2360)

inline var_vector exclusive_cumulative_sum_of(const var_vector& x) {

      operand src;
      if (!bind(src, x) || !is_cut(src) || src.cols != 1) {
            var_vector out(x.rows());
            stan::math::var acc(0.0);
            for (Eigen::Index i = 0; i < x.rows(); i++) {
                  out.coeffRef(i) = acc;
                  acc = acc + x.coeff(i);
            }
            return out;
      }
      const long k = next_operation();
      operation& op = state_of_this_thread().pool[k];
      op.name = static_cast<int>(::nico::chunked_var::call::of_cumulative_sum);
      op.propto = false;
      op.reads_the_nuisance_block = false;
      op.gathers = false;
      op.source = 0;
      op.source_rows_of = nullptr;
      op.folds = false;
      op.selects_one_row = false;
      op.scans = true;
      op.rows = nullptr;
      op.n_operands = 1;
      op.operands[0] = src;
      op.R = src.rows;
      op.one_piece = !rows_are_cut(op.R);
      op.whole = nullptr;
      op.part = nullptr;
      const long small_rows = kernel_of_cumulative_sum<true>::choose(op);
      size_the_workspace(op, small_rows, 0);
      var_vector out;
      storage_of(out).nico_hold(static_cast<std::uintptr_t>(k + 1), op.R);
      return out;

}

struct kernel_of_simplex_shift_subtract {

      static void forward(operation& op,
                          const long b,
                          const long n) {

            if (n <= 0) return;
            const double* const y = column_of(op, 0, b, n, true);
            const long R = op.R;
            for (long i = 0; i < n; i++) {
                  const long row = (op.rows != nullptr) ? op.rows[i] : (b + i);
                  op.values.coeffRef(i) = y[i] - std::log(static_cast<double>(R - row));
            }

      }

      static void reverse(operation& op,
                          const long b,
                          const long n) {

            if (n <= 0 || !adjoints_go_to(op, 0)) return;
            add_into_the_operand(op, 0, b, n, column_t(op.adjoints.data(), n));

      }

      static const stan::math::var* replay_at_rows(operation& op,
                                                   const long* rows,
                                                   const long n) {

            inside_the_engine inside;
            const long R = op.R;
            const stan::math::var* const src = vars_at_rows(op.operands[0], rows, n);
            stan::math::var* const out = vars_kept_for_a_read(n);
            for (long i = 0; i < n; i++) {
                  const long row = (rows != nullptr) ? rows[i] : i;
                  new (&out[i]) stan::math::var(src[i] - std::log(static_cast<double>(R - row)));
            }
            return out;

      }

      static const stan::math::var* replay(operation& op) {

            return replay_at_rows(op, nullptr, op.R);

      }

};

//// Deferred reverse gather helpers
inline void rows_of_a_reverse(operation& op,
                              const long b,
                              const long n) {

      long* __restrict__ source = op.list_of_the_source;
      op.rows_of_the_source = source;
      const long* __restrict__ rows = op.rows;
      const long R = op.R;
      if (rows == nullptr) {
            for (long i = 0; i < n; i++) source[i] = R - 1 - (b + i);
      } else {
            for (long i = 0; i < n; i++) source[i] = R - 1 - rows[i];
      }

}

inline const stan::math::var* replay_of_a_reverse_at_rows(operation& op,
                                                          const long* rows,
                                                          const long n) {

      inside_the_engine inside;
      const operand& o = op.operands[0];
      const long R = op.R;
      long* source = rows_kept_for_a_read(n);
      for (long i = 0; i < n; i++) source[i] = R - 1 - (rows == nullptr ? i : rows[i]);
      if (o.kind == held_operation || o.kind == cut_numbers_with_adjoints) {
            return vars_at_rows(o, source, n);
      }
      stan::math::var* x = vars_kept_for_a_read(n);
      for (long i = 0; i < n; i++) x[i] = o.vars[source[i] * o.stride];
      return x;

}

inline const stan::math::var* replay_of_a_reverse(operation& op) {

      return replay_of_a_reverse_at_rows(op, nullptr, op.R);

}


inline var_vector simplex_shift_subtract_of(const var_vector& y) {

      operand src;
      if (!bind(src, y) || !is_cut(src) || src.cols != 1) {
            var_vector out(y.rows());
            const Eigen::Index R = y.rows();
            for (Eigen::Index i = 0; i < R; i++) {
                  out.coeffRef(i) = y.coeff(i) - std::log(static_cast<double>(R - i));
            }
            return out;
      }
      const long k = next_operation();
      operation& op = state_of_this_thread().pool[k];
      op.name = static_cast<int>(::nico::chunked_var::call::of_subtract);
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
      op.operands[0] = src;
      op.R = src.rows;
      op.one_piece = !rows_are_cut(op.R);
      op.whole = nullptr;
      op.part = nullptr;
      op.scratch_columns = 4;
      op.forward = &kernel_of_simplex_shift_subtract::forward;
      op.reverse = &kernel_of_simplex_shift_subtract::reverse;
      op.replay = &kernel_of_simplex_shift_subtract::replay;
      op.replay_at_rows = &kernel_of_simplex_shift_subtract::replay_at_rows;
      op.replay_at_rows_of = &kernel_of_simplex_shift_subtract::replay;
      size_the_workspace(op, 0, 0);
      var_vector out;
      storage_of(out).nico_hold(static_cast<std::uintptr_t>(k + 1), op.R);
      return out;

}

template <bool NegIdx>
struct kernel_of_sum_to_zero_scale {

      static inline double factor_at(const long row) noexcept {
            const double d = static_cast<double>(row + 1);
            if constexpr (NegIdx) {
                  return -d;
            } else {
                  return 1.0 / std::sqrt(d * (d + 1.0));
            }
      }

      static void forward(operation& op,
                          const long b,
                          const long n) {

            if (n <= 0) return;
            const double* const y = column_of(op, 0, b, n, true);
            for (long i = 0; i < n; i++) {
                  const long row = (op.rows != nullptr) ? op.rows[i] : (b + i);
                  op.values.coeffRef(i) = y[i] * factor_at(row);
            }

      }

      static void reverse(operation& op,
                          const long b,
                          const long n) {

            if (n <= 0 || !adjoints_go_to(op, 0)) return;
            for (long i = 0; i < n; i++) {
                  const long row = (op.rows != nullptr) ? op.rows[i] : (b + i);
                  op.scratch.coeffRef(i, 0) = op.adjoints.coeff(i) * factor_at(row);
            }
            add_into_the_operand(op, 0, b, n, column_t(op.scratch.col(0).data(), n));

      }

      static const stan::math::var* replay_at_rows(operation& op,
                                                   const long* rows,
                                                   const long n) {

            inside_the_engine inside;
            const stan::math::var* const src = vars_at_rows(op.operands[0], rows, n);
            stan::math::var* const out = vars_kept_for_a_read(n);
            for (long i = 0; i < n; i++) {
                  const long row = (rows != nullptr) ? rows[i] : i;
                  new (&out[i]) stan::math::var(src[i] * factor_at(row));
            }
            return out;

      }

      static const stan::math::var* replay(operation& op) {

            return replay_at_rows(op, nullptr, op.R);

      }

};

inline var_vector sum_to_zero_scale_of(const var_vector& y,
                                       const bool neg_idx) {

      operand src;
      if (!bind(src, y) || !is_cut(src) || src.cols != 1) {
            var_vector out(y.rows());
            for (Eigen::Index i = 0; i < y.rows(); i++) {
                  const double f = neg_idx
                      ? kernel_of_sum_to_zero_scale<true>::factor_at(static_cast<long>(i))
                      : kernel_of_sum_to_zero_scale<false>::factor_at(static_cast<long>(i));
                  out.coeffRef(i) = y.coeff(i) * f;
            }
            return out;
      }
      const long k = next_operation();
      operation& op = state_of_this_thread().pool[k];
      op.name = static_cast<int>(::nico::chunked_var::call::of_elt_multiply);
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
      op.operands[0] = src;
      op.R = src.rows;
      op.one_piece = !rows_are_cut(op.R);
      op.whole = nullptr;
      op.part = nullptr;
      op.scratch_columns = 4;
      if (neg_idx) {
            op.forward = &kernel_of_sum_to_zero_scale<true>::forward;
            op.reverse = &kernel_of_sum_to_zero_scale<true>::reverse;
            op.replay = &kernel_of_sum_to_zero_scale<true>::replay;
            op.replay_at_rows = &kernel_of_sum_to_zero_scale<true>::replay_at_rows;
            op.replay_at_rows_of = &kernel_of_sum_to_zero_scale<true>::replay;
      } else {
            op.forward = &kernel_of_sum_to_zero_scale<false>::forward;
            op.reverse = &kernel_of_sum_to_zero_scale<false>::reverse;
            op.replay = &kernel_of_sum_to_zero_scale<false>::replay;
            op.replay_at_rows = &kernel_of_sum_to_zero_scale<false>::replay_at_rows;
            op.replay_at_rows_of = &kernel_of_sum_to_zero_scale<false>::replay;
      }
      size_the_workspace(op, 0, 0);
      var_vector out;
      storage_of(out).nico_hold(static_cast<std::uintptr_t>(k + 1), op.R);
      return out;

}
#define NICO_POINTWISE_BY_STANS_OWN_BODY(name)                                                                \
      template <>                                                                                             \
      struct kernel_of<::nico::chunked_var::call::of_##name>                                                  \
          : kernel_of_a_pointwise_function_by_stans_own_body {};
//// (cut PW1: exp2, inv_cloglog and log2, and cut PW2: cbrt, digamma, erf, log10 and tgamma, take kernel_of_one_operand,
////  kernels_on_numbers.hpp, stock's own value and partial on the chunk's numbers)
//// (cut PW7: inv_erfc, lambert_w0 and lambert_wm1 take kernel_of_one_operand, kernels_on_numbers.hpp)
NICO_POINTWISE_BY_STANS_OWN_BODY(std_normal_qf)
NICO_POINTWISE_BY_STANS_OWN_BODY(trigamma)
//// (cut FM2: binomial_coefficient_log and lchoose take kernel_of_two_operands_by_stocks_partials,
////  kernels_on_numbers.hpp — Stock 2.6.2 prim/fun/binomial_coefficient_log.hpp:105-150 own ops_partials)
//// (cut PW4: atan2 and lbeta take kernel_of_two_operands, kernels_on_numbers.hpp)
//// (cut PW8: beta takes kernel_of_beta_of_two, kernels_on_numbers.hpp)
//// (cut FM1: fdim, fmod, binary_log_loss and lmgamma take kernel_of_two_operands_by_stocks_partials,
////  kernels_on_numbers.hpp)
// NICO_POINTWISE_BY_STANS_OWN_BODY(fdim)
// NICO_POINTWISE_BY_STANS_OWN_BODY(fmod)
//// (cut GP1: gamma_p and gamma_q take kernel_of_gamma_p_of_two / kernel_of_gamma_q_of_two, kernels_on_numbers.hpp,
////  stock's own value and partials on the chunk's numbers)
//// (cut PW3: hypot, log_inv_logit_diff and multiply_log take kernel_of_two_operands, kernels_on_numbers.hpp)
// NICO_POINTWISE_BY_STANS_OWN_BODY(lchoose)
//// (cut MB2: lmultiply, modified_bessel_second_kind and rising_factorial take kernel_of_two_operands_by_stocks_partials,
////  kernels_on_numbers.hpp)
//// (cut PW5: log_diff_exp takes kernel_of_log_diff_exp_of_two, kernels_on_numbers.hpp)
//// (cut BF1: log_falling_factorial takes GP1's kernel_of_an_incomplete_gamma_of_two, and bessel_first_kind,
////  bessel_second_kind, modified_bessel_first_kind and falling_factorial take
////  kernel_of_two_operands_with_one_real_by_stocks_partials, kernels_on_numbers.hpp)
NICO_POINTWISE_BY_STANS_OWN_BODY(log_modified_bessel_first_kind)
//// (cut PW6: log_rising_factorial and owens_t take kernel_of_two_operands, kernels_on_numbers.hpp)
//// (cut FM3: pow and ldexp take kernel_of_two_operands_by_stocks_partials, kernels_on_numbers.hpp —
////  Stock 2.6.2 rev/fun/pow.hpp & rev/fun/ldexp.hpp own analytic partials)
// NICO_POINTWISE_BY_STANS_OWN_BODY(pow)
// NICO_POINTWISE_BY_STANS_OWN_BODY(binomial_coefficient_log)
//// (cut BF1: bessel_first_kind and bessel_second_kind, above)
//// (cut FM1: binary_log_loss and lmgamma, above)
// NICO_POINTWISE_BY_STANS_OWN_BODY(binary_log_loss)
//// (cut BF1: falling_factorial, above)
// NICO_POINTWISE_BY_STANS_OWN_BODY(ldexp)
// NICO_POINTWISE_BY_STANS_OWN_BODY(lmgamma)
//// (cut BF1: modified_bessel_first_kind, above)
//// (cut MB2: modified_bessel_second_kind and rising_factorial, above)
NICO_POINTWISE_BY_STANS_OWN_BODY(choose)
//// (cut IB1: inc_beta and inv_inc_beta take kernel_of_three_operands_by_stocks_partials, kernels_on_numbers.hpp)
NICO_POINTWISE_BY_STANS_OWN_BODY(step)
#undef NICO_POINTWISE_BY_STANS_OWN_BODY

//// 1D closing kernels: mean, norm1, squared_distance
struct closing_mean {

      template <typename X>
      static double value(operation& op,
                          const long,
                          const X& x) {

            //// (cut ME1: stock's mean of a matrix of vars is Eigen's a.mean() on vars, prim/fun/mean.hpp :15-16: a
            ////  sum of vars, which is sequential, then one division by the size; so the chunk's value is its
            ////  sequential sum and the closing's driver divides the whole by R once, piece_03)
            (void)op;
            double sum = 0.0;
            for (long i = 0; i < x.size(); i++) sum += x.coeff(i);
            return sum;

      }
      template <typename X>
      static void adjoints(operation& op,
                           const long b,
                           const long n,
                           const double seed,
                           const X&) {

            //// (cut ME1: each element's adjoint adj / n, operator/'s dividend line; the add nodes pass it unchanged)
            give(op, 0, b, n, seed / static_cast<double>(op.R), X::Constant(n, 1.0));

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_mean> : kernel_of_a_closing<closing_mean, 1> {};

struct closing_norm1 {

      template <typename X>
      static double value(operation&,
                          const long,
                          const X& x) {

            return x.abs().sum();

      }
      template <typename X>
      static void adjoints(operation& op,
                           const long b,
                           const long n,
                           const double seed,
                           const X& x) {

            give(op, 0, b, n, seed,
                 (x > 0.0).template cast<double>() - (x < 0.0).template cast<double>());

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_norm1> : kernel_of_a_closing<closing_norm1, 1> {};

struct closing_squared_distance {

      template <typename X, typename Z>
      static double value(operation&,
                          const long,
                          const X& x,
                          const Z& z) {

            return (x - z).square().sum();

      }
      template <typename X, typename Z>
      static void adjoints(operation& op,
                           const long b,
                           const long n,
                           const double seed,
                           const X& x,
                           const Z& z) {

            const auto d = 2.0 * (x - z);
            give(op, 0, b, n, seed, d);
            give(op, 1, b, n, -seed, d);

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_squared_distance>
    : kernel_of_a_closing<closing_squared_distance, 2> {};
//// (cut VR1: variance and sd of a column of vars, stock's own lines: variance by internal::calc_variance,
////  rev/fun/variance.hpp :17-31, sd by rev/fun/sd.hpp :18-59. The two-pass closing (piece_03) fills W with the
////  column in its first pass and makes the value and the diff there; the reverse gives each row seed times stock's
////  partial from W: variance (2 diff) / size_m1, sd diff / (sd size_m1), or inv_sqrt(N) every one below 1e-20)
template <bool of_sd>
struct closing_variance_or_sd {

      template <typename X>
      static double value(operation&,
                          const long,
                          const X&) {

            return 0.0;

      }
      template <typename X>
      static void adjoints(operation& op,
                           const long b,
                           const long n,
                           const double seed,
                           const X&) {

            //// (stock's size 1 is the constant var{0.0}: no edge to the operand, so no partial)
            if (op.R == 1) return;
            const column_t diff(op.whole_column_of_the_closing + b, n);
            const double size_m1 = static_cast<double>(op.R - 1);
            if constexpr (of_sd) {
                  if (op.sum_of_squares_of_the_closing < 1e-20) {
                        give(op, 0, b, n, seed, X::Constant(n, stan::math::inv_sqrt(static_cast<double>(op.R))));
                  } else {
                        give(op, 0, b, n, seed, diff / (op.whole_value_of_the_closing * size_m1));
                  }
            } else {
                  give(op, 0, b, n, seed, 2.0 * diff / size_m1);
            }

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_variance> : kernel_of_a_closing<closing_variance_or_sd<false>, 1> {

      static long choose(operation& op) {

            op.multiplies_chunks = true;
            return kernel_of_a_closing<closing_variance_or_sd<false>, 1>::choose(op);

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_sd> : kernel_of_a_closing<closing_variance_or_sd<true>, 1> {

      static long choose(operation& op) {

            op.multiplies_chunks = true;
            return kernel_of_a_closing<closing_variance_or_sd<true>, 1>::choose(op);

      }

};
//// (cut NM1: stock's rev/fun/norm2.hpp :22-29, res = norm2(arena_v.val()), prim's lpNorm<2> = sqrt(cwiseAbs2().sum())
////  on a val_Op view with no packet op, so a SEQUENTIAL sum; then one callback, arena_v.adj() += res.adj() (v / res).
////  One closing of the two-pass form: each chunk's value is the sequential sum of v_i v_i from its first row; piece_03
////  joins the chunks in their fixed order and takes std::sqrt; the reverse gives each row seed (v_i / res))
struct closing_norm2 {

      template <typename X>
      static double value(operation&,
                          const long n,
                          const X& x) {

            double sum_of_squares = 0.0;
            for (long i = 0; i < n; i++) sum_of_squares += x.coeff(i) * x.coeff(i);
            return sum_of_squares;

      }
      template <typename X>
      static void adjoints(operation& op,
                           const long b,
                           const long n,
                           const double seed,
                           const X& x) {

            give(op, 0, b, n, seed, x / op.whole_value_of_the_closing);

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_norm2> : kernel_of_a_closing<closing_norm2, 1> {

      static long choose(operation& op) {

            op.multiplies_chunks = true;
            return kernel_of_a_closing<closing_norm2, 1>::choose(op);

      }

};

//// Exact 2-pass prefix/suffix product closing: prod(v) (zero division, 0/0-safe)
struct closing_prod {

      template <typename X>
      static double value(operation&,
                          const long n,
                          const X& x) {

            double p = 1.0;
            for (long i = 0; i < n; i++) p *= x.coeff(i);
            return p;

      }
      template <typename X>
      static void adjoints(operation& op,
                           const long b,
                           const long n,
                           const double seed,
                           const X& x) {

            if (n <= 0) return;
#if 0
            //// (the old route, out of the build by cut ZS1: a count of zeros, a division by each row, and a return
            ////  at seed 0, none of which stock's tape makes)
            if (seed == 0.0) return;
            long z_cnt = 0;
            long z_idx = -1;
            double nz_prod = 1.0;
            for (long i = 0; i < n; i++) {
                  const double xi = x.coeff(i);
                  if (xi == 0.0) {
                        ++z_cnt;
                        z_idx = i;
                        if (z_cnt >= 2) return;
                  } else {
                        nz_prod *= xi;
                  }
            }
            if (z_cnt == 1) {
                  const Eigen::Array<double, 1, 1> one = Eigen::Array<double, 1, 1>::Ones();
                  give(op, 0, b + z_idx, 1, seed * nz_prod, one);
                  return;
            }
            if (std::isfinite(nz_prod) && nz_prod != 0.0) {
                  give(op, 0, b, n, seed * nz_prod, x.inverse());
                  return;
            }
#endif
            //// (cut ZS1: stock's own reverse of prod, prim/fun/prod.hpp's Eigen chain of multiplies ((x0 x1) x2) ...:
            ////  the product before each row first, then the seed carried from the last row to the first, times each
            ////  row as it passes, so row i takes (seed x the rows after it) x the rows before it, the multiplies
            ////  stock's tape makes, every row its add; no division and no count of zeros)
            double* const buf = numbers_of_the_evaluation(n);
            double pref = 1.0;
            for (long i = 0; i < n; i++) {
                  buf[i] = pref;
                  pref *= x.coeff(i);
            }
            double carried = seed;
            for (long i = n - 1; i >= 0; i--) {
                  buf[i] = carried * buf[i];
                  carried *= x.coeff(i);
            }
            give(op, 0, b, n, 1.0, column_t(buf, n));

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_prod> : kernel_of_a_closing<closing_prod, 1> {
      template <typename Plain>
      static bool takes(const operand* o, const int n) {
            if (!kernel_of_a_closing<closing_prod, 1>::template takes<Plain>(o, n)) return false;
            return !operand_has_upstream_scan(o[0]);
      }
      static long choose(operation& op) {
            op.multiplies_chunks = true;
            return kernel_of_a_closing<closing_prod, 1>::choose(op);
      }
};

//// Deferred constant-scalar repeat kernel: rep_vector / rep_row_vector / rep_array
struct kernel_of_rep_scalar {

      static void forward(operation& op,
                          const long,
                          const long n) {

            if (n <= 0) return;
            Eigen::Map<Eigen::Array<double, -1, 1>>(op.values.data(), n).setConstant(number_of(op.operands[0]));

      }
      static void reverse(operation& op,
                          const long b,
                          const long n) {

            if (n <= 0 || !adjoints_go_to(op, 0)) return;
            add_into_the_operand(op, 0, b, n, column_t(op.adjoints.data(), n));

      }
      static const stan::math::var* replay_at_rows(operation& op,
                                                   const long*,
                                                   const long n) {

            inside_the_engine inside;
            const stan::math::var x = var_of_the_replay(op.operands[0], nullptr, 0);
            stan::math::var* const out = vars_kept_for_a_read(n);
            for (long i = 0; i < n; i++) new (&out[i]) stan::math::var(x);
            return out;

      }
      static const stan::math::var* replay(operation& op) {

            return replay_at_rows(op, nullptr, op.R);

      }

};

inline void clear_glm_operand_plan_fields(operand& o) {

      o.positions = nullptr;
      o.column_in_the_plan = nullptr;
      o.held_in_the_plan = nullptr;

}
inline bool is_direct_matvec_op(const operand& eta,
                                const long rows,
                                operand& x_out,
                                operand& beta_out) {

      if (eta.kind != held_operation || eta.stride != 1 || eta.positions != nullptr
          || eta.operation < 0) {
            return false;
      }
      const state_of_the_thread& st = state_of_this_thread();
      if (eta.operation >= static_cast<long>(st.pool.size())) return false;
      const operation& m = st.pool[eta.operation];
      if (m.forward != &::nico::auto_chunking::rows_of_a_matrix_times_a_vector::forward
          || m.rows != nullptr || m.one_piece || m.R != rows || m.n_operands != 2
          || m.whole != nullptr || m.part != nullptr
          || m.run_in_evaluation == st.evaluations) {
            return false;
      }
      const operand& xm = m.operands[0];
      const operand& bm = m.operands[1];
      if (xm.kind != cut_numbers || xm.numbers == nullptr || xm.leading == 0
          || xm.rows != rows || xm.cols < 1) {
            return false;
      }
      if (is_one(bm) || (bm.kind != small_vars && bm.kind != small_soa_vars && bm.kind != small_numbers)
          || bm.cols != 1 || bm.stride != 1 || bm.rows != xm.cols) {
            return false;
      }
      x_out = xm;
      beta_out = bm;
      clear_glm_operand_plan_fields(x_out);
      clear_glm_operand_plan_fields(beta_out);
      return true;

}
inline bool is_valid_glm_alpha_operand(const operand& other,
                                       const long rows) {

      if (is_one(other)) return true;
      if (other.cols != 1 || other.kind == held_clone) return false;
      if (other.kind == held_operation) {
            if (other.stride != 1 || other.positions != nullptr || other.operation < 0) return false;
            const state_of_the_thread& st = state_of_this_thread();
            return other.operation < static_cast<long>(st.pool.size())
                   && st.pool[other.operation].R == rows;
      }
      return other.rows == rows && (is_cut(other) || other.kind == small_vars
                                    || other.kind == small_soa_vars
                                    || other.kind == small_numbers);

}
inline bool combine_glm_alpha_pair(const operand& a,
                                   const operand& b,
                                   const long rows,
                                   operand& out,
                                   const bool allow_connect) {

      if (a.kind == one_number && b.kind == one_number) {
            out = operand();
            out.number = a.number + b.number;
            return true;
      }
      if (a.kind == one_number && a.number == 0.0 && is_valid_glm_alpha_operand(b, rows)) {
            out = b;
            clear_glm_operand_plan_fields(out);
            return true;
      }
      if (b.kind == one_number && b.number == 0.0 && is_valid_glm_alpha_operand(a, rows)) {
            out = a;
            clear_glm_operand_plan_fields(out);
            return true;
      }
      if (is_one(a) && is_one(b)) {
            out = operand();
            out.kind = one_var;
            if (allow_connect) {
                  const stan::math::var sa = (a.kind == one_var) ? stan::math::var(a.node)
                                                                 : stan::math::var(number_of(a));
                  const stan::math::var sb = (b.kind == one_var) ? stan::math::var(b.node)
                                                                 : stan::math::var(number_of(b));
                  const stan::math::var sum_s = sa + sb;
                  out.node = sum_s.vi_;
            }
            return true;
      }
      if (!allow_connect) return false;
      if (is_valid_glm_alpha_operand(a, rows) && is_valid_glm_alpha_operand(b, rows)
          && (is_cut(a) || is_cut(b))) {
            operand ao = a;
            operand bo = b;
            clear_glm_operand_plan_fields(ao);
            clear_glm_operand_plan_fields(bo);
            out = operand();
            out.kind = held_operation;
            out.rows = rows;
            out.operation = connect_two_operands(ao, bo, rows, false);
            return true;
      }
      return false;

}
#ifdef NICOSTAN_A4_FUSED
inline bool unpack_glm_add_terms(const operand* ops,
                                 const int n_ops,
                                 const long rows,
                                 operand& x_out,
                                 operand& alpha_out,
                                 operand& beta_out,
                                 const bool allow_connect) {

      int mv_idx = -1;
      for (int j = 0; j < n_ops; j++) {
            if (is_direct_matvec_op(ops[j], rows, x_out, beta_out)) {
                  mv_idx = j;
                  break;
            }
      }
      if (mv_idx < 0) return false;
      operand acc;
      acc.number = 0.0;
      bool have_acc = false;
      for (int j = 0; j < n_ops; j++) {
            if (j == mv_idx) continue;
            const operand& cur = ops[j];
            if (!is_valid_glm_alpha_operand(cur, rows)) return false;
            if (!have_acc) {
                  acc = cur;
                  clear_glm_operand_plan_fields(acc);
                  have_acc = true;
            } else {
                  operand next;
                  if (!combine_glm_alpha_pair(acc, cur, rows, next, allow_connect)) return false;
                  acc = next;
            }
      }
      if (!have_acc) {
            alpha_out = operand();
            alpha_out.number = 0.0;
            return true;
      }
      alpha_out = acc;
      return true;

}
inline bool is_pure_add_chain_op(const operation& m) {

      if (m.forward != &kernel_of_a_chain_of_arithmetic::forward
          || m.chain == nullptr || m.chain->values_of_the_function != nullptr
          || m.chain->steps < 1 || m.n_operands != m.chain->steps + 1) {
            return false;
      }
      for (int t = 0; t < m.chain->steps; t++) {
            if (m.chain->step[t].kind != chain_add) return false;
      }
      return true;

}
inline bool unpack_glm_chain_op(const operation& m,
                                 const long rows,
                                 operand& x_out,
                                 operand& alpha_out,
                                 operand& beta_out,
                                 const bool allow_connect,
                                 const bool is_exp) {

      if (m.forward != &kernel_of_a_chain_of_arithmetic::forward || m.chain == nullptr) {
            return false;
      }
      int lin_steps = m.chain->steps;
      if (is_exp) {
            if (m.chain->values_of_the_function
                != &values_of_a_function_of_a_chain<values_of_exp>
                || m.chain->steps < 2) {
                  return false;
            }
            lin_steps = m.chain->steps - 1;
            const step_of_a_chain& f_st = m.chain->step[lin_steps];
            if (f_st.kind != chain_function
                || f_st.in[0] != first_step_of_a_chain + lin_steps - 1) {
                  return false;
            }
      } else if (m.chain->values_of_the_function != nullptr || lin_steps < 1) {
            return false;
      }
      for (int mv_idx = 0; mv_idx < m.n_operands; mv_idx++) {
            if (!is_direct_matvec_op(m.operands[mv_idx], rows, x_out, beta_out)) continue;
            bool ok = true;
            for (int j = 0; j < m.n_operands; j++) {
                  if (j == mv_idx) continue;
                  const operand& oj = m.operands[j];
                  if (!is_valid_glm_alpha_operand(oj, rows)
                      && !(oj.cols == 1 && (oj.kind == small_vars || oj.kind == small_soa_vars
                                            || oj.kind == small_numbers))) {
                        ok = false;
                        break;
                  }
            }
            if (!ok) continue;
            bool is_mv[max_operands + most_steps_of_a_chain]{};
            int mv_uses[max_operands + most_steps_of_a_chain]{};
            is_mv[mv_idx] = true;
            for (int t = 0; t < lin_steps && ok; t++) {
                  const step_of_a_chain& st = m.chain->step[t];
                  const int out_node = first_step_of_a_chain + t;
                  if (st.kind == chain_add) {
                        const bool m0 = is_mv[st.in[0]];
                        const bool m1 = is_mv[st.in[1]];
                        if (m0 && m1) ok = false;
                        else if (m0 || m1) {
                              is_mv[out_node] = true;
                              ++mv_uses[m0 ? st.in[0] : st.in[1]];
                        }
                  } else if (st.kind == chain_fma) {
                        if (is_mv[st.in[0]] || is_mv[st.in[1]]) ok = false;
                        else if (is_mv[st.in[2]]) {
                              is_mv[out_node] = true;
                              ++mv_uses[st.in[2]];
                        }
                  } else if (st.kind == chain_subtract) {
                        if (is_mv[st.in[1]]) ok = false;
                        else if (is_mv[st.in[0]]) {
                              is_mv[out_node] = true;
                              ++mv_uses[st.in[0]];
                        }
                  } else if (st.kind == chain_minus || st.kind == chain_square) {
                        if (is_mv[st.in[0]]) ok = false;
                  } else if (st.kind == chain_gather) {
                        if (is_mv[st.in[0]] || is_mv[st.in[1]]) ok = false;
                  } else {
                        if (is_mv[st.in[0]] || is_mv[st.in[1]]) ok = false;
                  }
            }
            if (!ok || !is_mv[first_step_of_a_chain + lin_steps - 1]
                || mv_uses[mv_idx] != 1) {
                  continue;
            }
            for (int t = 0; t < lin_steps - 1; t++) {
                  const int node = first_step_of_a_chain + t;
                  if (is_mv[node] && mv_uses[node] != 1) {
                        ok = false;
                        break;
                  }
            }
            if (!ok || !allow_connect) return false;
            const long clone_k = next_operation();
            operation& clone = state_of_this_thread().pool[clone_k];
            clone.name = m.name;
            clone.propto = false;
            clone.reads_the_nuisance_block = false;
            clone.gathers = m.gathers;
            clone.source = 0;
            clone.source_rows_of = nullptr;
            clone.folds = false;
            clone.selects_one_row = false;
            clone.scans = false;
            clone.rows = nullptr;
            clone.n_operands = m.n_operands;
            for (int j = 0; j < m.n_operands; j++) {
                  clone.operands[j] = m.operands[j];
                  clear_glm_operand_plan_fields(clone.operands[j]);
            }
            clone.operands[mv_idx] = operand();
            clone.operands[mv_idx].number = 0.0;
            clone.R = rows;
            clone.one_piece = false;
            clone.whole = nullptr;
            clone.part = nullptr;
            if (is_exp) {
                  chain_of_arithmetic* const cp = new (
                      bytes_on_the_arena(sizeof(chain_of_arithmetic))) chain_of_arithmetic(*m.chain);
                  cp->steps = lin_steps;
                  cp->values_of_the_function = nullptr;
                  cp->adjoint_of_the_function = nullptr;
                  cp->function_of_a_var = nullptr;
                  clone.chain = cp;
            } else {
                  clone.chain = m.chain;
            }
            clone.forward = &kernel_of_a_chain_of_arithmetic::forward;
            clone.reverse = &kernel_of_a_chain_of_arithmetic::reverse;
            clone.replay = &replay_of_a_chain;
            clone.replay_at_rows = &replay_of_a_chain_at_rows;
            clone.replay_at_rows_of = clone.replay;
            size_the_workspace(clone, 0, 0);
            alpha_out = operand();
            alpha_out.kind = held_operation;
            alpha_out.rows = rows;
            alpha_out.operation = clone_k;
            return true;
      }
      return false;

}
inline bool unpack_glm_predictor_depth(const operand& eta,
                                       const long rows,
                                       operand& x_out,
                                       operand& alpha_out,
                                       operand& beta_out,
                                       const bool allow_connect,
                                       const int depth) {

      if (is_direct_matvec_op(eta, rows, x_out, beta_out)) {
            alpha_out = operand();
            alpha_out.number = 0.0;
            return true;
      }
      if (depth <= 0 || eta.kind != held_operation || eta.stride != 1
          || eta.positions != nullptr || eta.operation < 0) {
            return false;
      }
      const state_of_the_thread& st = state_of_this_thread();
      if (eta.operation >= static_cast<long>(st.pool.size())) return false;
      const operation& m = st.pool[eta.operation];
      if (m.rows != nullptr || m.one_piece || m.R != rows
          || m.whole != nullptr || m.part != nullptr
          || m.run_in_evaluation == st.evaluations) {
            return false;
      }
      if (m.forward == &kernel_of_two_operands<values_of_sum_of_two>::forward
          && m.n_operands == 2) {
            if (unpack_glm_add_terms(m.operands, 2, rows, x_out, alpha_out, beta_out,
                                     allow_connect)) {
                  return true;
            }
            for (int q = 0; q < 2; q++) {
                  const operand& other = m.operands[1 - q];
                  if (!is_valid_glm_alpha_operand(other, rows)) continue;
                  operand inner_a;
                  if (unpack_glm_predictor_depth(m.operands[q], rows, x_out, inner_a, beta_out,
                                                 allow_connect, depth - 1)) {
                        if (combine_glm_alpha_pair(inner_a, other, rows, alpha_out,
                                                   allow_connect)) {
                              return true;
                        }
                  }
            }
      }
      if (m.forward == &kernel_of_two_operands<values_of_difference_of_two>::forward
          && m.n_operands == 2) {
            if (is_direct_matvec_op(m.operands[0], rows, x_out, beta_out)
                && m.operands[1].kind == one_number) {
                  alpha_out = operand();
                  alpha_out.number = -m.operands[1].number;
                  return true;
            }
            if (is_one(m.operands[1])) {
                  operand inner_a;
                  if (unpack_glm_predictor_depth(m.operands[0], rows, x_out, inner_a, beta_out,
                                                 allow_connect, depth - 1)) {
                        operand neg_other;
                        if (m.operands[1].kind == one_var) {
                              neg_other.kind = one_var;
                              if (allow_connect) {
                                    const stan::math::var nv = -stan::math::var(m.operands[1].node);
                                    neg_other.node = nv.vi_;
                              }
                        } else {
                              neg_other.number = -number_of(m.operands[1]);
                        }
                        if (combine_glm_alpha_pair(inner_a, neg_other, rows, alpha_out,
                                                   allow_connect)) {
                              return true;
                        }
                  }
            }
      }
      if (allow_connect && m.forward == &kernel_of_fma::forward && m.n_operands == 3
          && is_valid_glm_alpha_operand(m.operands[0], rows)
          && is_valid_glm_alpha_operand(m.operands[1], rows)) {
            operand inner_a;
            if (unpack_glm_predictor_depth(m.operands[2], rows, x_out, inner_a, beta_out,
                                           true, depth - 1)) {
                  operand p0 = m.operands[0];
                  operand p1 = m.operands[1];
                  clear_glm_operand_plan_fields(p0);
                  clear_glm_operand_plan_fields(p1);
                  operand prod_op;
                  prod_op.kind = held_operation;
                  prod_op.rows = rows;
                  prod_op.operation = connect_two_operands(p0, p1, rows, true);
                  if (combine_glm_alpha_pair(prod_op, inner_a, rows, alpha_out, true)) {
                        return true;
                  }
            }
      }
      if (is_pure_add_chain_op(m)) {
            return unpack_glm_add_terms(m.operands, m.n_operands, rows, x_out, alpha_out,
                                        beta_out, allow_connect);
      }
      if (unpack_glm_chain_op(m, rows, x_out, alpha_out, beta_out, allow_connect, false)) {
            return true;
      }
      return false;

}
inline bool unpack_glm_predictor(const operand& eta,
                                 const long rows,
                                 operand& x_out,
                                 operand& alpha_out,
                                 operand& beta_out,
                                 const bool allow_connect) {

      return unpack_glm_predictor_depth(eta, rows, x_out, alpha_out, beta_out, allow_connect, 3);

}
inline bool unpack_exp_glm_predictor(const operand& scale,
                                     const long rows,
                                     operand& x_out,
                                     operand& alpha_out,
                                     operand& beta_out) {

      if (scale.kind != held_operation || scale.stride != 1 || scale.positions != nullptr
          || scale.operation < 0) {
            return false;
      }
      const state_of_the_thread& st = state_of_this_thread();
      if (scale.operation >= static_cast<long>(st.pool.size())) return false;
      const operation& m = st.pool[scale.operation];
      if (m.rows != nullptr || m.one_piece || m.R != rows
          || m.whole != nullptr || m.part != nullptr
          || m.run_in_evaluation == st.evaluations) {
            return false;
      }
      if (m.forward == &kernel_of_one_operand<values_of_exp>::forward && m.n_operands == 1) {
            return unpack_glm_predictor(m.operands[0], rows, x_out, alpha_out, beta_out, true);
      }
      if (m.forward == &kernel_of_a_chain_of_arithmetic::forward && m.chain != nullptr
          && m.chain->values_of_the_function == &values_of_a_function_of_a_chain<values_of_exp>
          && m.chain->steps >= 2 && m.n_operands == m.chain->steps
          && m.chain->step[m.chain->steps - 1].kind == chain_function) {
            if (m.chain->steps == 2 && m.chain->step[1].in[0] == first_step_of_a_chain
                && m.chain->step[0].kind == chain_subtract) {
                  if (is_direct_matvec_op(m.operands[0], rows, x_out, beta_out)
                      && m.operands[1].kind == one_number) {
                        alpha_out = operand();
                        alpha_out.number = -m.operands[1].number;
                        return true;
                  }
                  return false;
            }
            bool all_add = true;
            for (int t = 0; t < m.chain->steps - 1; t++) {
                  if (m.chain->step[t].kind != chain_add) {
                        all_add = false;
                        break;
                  }
            }
            if (all_add) {
                  return unpack_glm_add_terms(m.operands, m.n_operands, rows, x_out, alpha_out,
                                              beta_out, true);
            }
      }
      if (unpack_glm_chain_op(m, rows, x_out, alpha_out, beta_out, true, true)) {
            return true;
      }
      return false;

}
#endif

}  // namespace auto_chunking
namespace chunked_var {

template <::nico::chunked_var::call name, typename... P>
struct matrix_call_is_pointwise_of_one : std::false_type {};
template <::nico::chunked_var::call name, typename A>
struct matrix_call_is_pointwise_of_one<name, A>
    : std::integral_constant<bool,
          matrix_operand_is_a_matrix<A>::value
          && (kernel_is_pointwise_of_one<name>::value
              || std::is_base_of<::nico::auto_chunking::kernel_of_a_pointwise_function_by_stans_own_body,
                                 ::nico::auto_chunking::kernel_of<name>>::value)> {};

template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_rep_scalar : std::false_type {};
template <typename T, typename N>
struct call_is_rep_scalar<::nico::auto_chunking::var_vector, ::nico::chunked_var::call::of_rep_vector, T, N>
    : std::integral_constant<bool, std::is_same<std::decay_t<T>, stan::math::var>::value
                                       && std::is_integral<std::decay_t<N>>::value> {};
template <typename T, typename N>
struct call_is_rep_scalar<Eigen::Matrix<stan::math::var_value<double>, 1, -1>,
                          ::nico::chunked_var::call::of_rep_row_vector, T, N>
    : std::integral_constant<bool, std::is_same<std::decay_t<T>, stan::math::var>::value
                                       && std::is_integral<std::decay_t<N>>::value> {};
template <typename T, typename N>
struct call_is_rep_scalar<std::vector<stan::math::var>, ::nico::chunked_var::call::of_rep_array, T, N>
    : std::integral_constant<bool, std::is_same<std::decay_t<T>, stan::math::var>::value
                                       && std::is_integral<std::decay_t<N>>::value> {};

template <typename T, typename N>
inline bool rep_scalar_is_taken(const T&, const N n) {

      namespace ac = ::nico::auto_chunking;
      const long R = static_cast<long>(n);
      return ac::state_of_this_thread().inside == 0 && ac::evaluation_runs()
             && ac::chunking_is_on() && ac::rows_are_cut(R)
             && ac::buffer_can_wait(static_cast<Eigen::Index>(R));

}

template <typename Plain, ::nico::chunked_var::call name, typename T, typename N>
inline Plain rep_scalar_taken(const T& x, const N n) {

      namespace ac = ::nico::auto_chunking;
      const long R = static_cast<long>(n);
      const long k = ac::next_operation();
      ac::operation& op = ac::state_of_this_thread().pool[k];
      op.name = static_cast<int>(name);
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
      (void)ac::bind(op.operands[0], x);
      op.R = R;
      op.one_piece = false;
      op.whole = nullptr;
      op.part = nullptr;
      op.scratch_columns = 0;
      op.forward = &ac::kernel_of_rep_scalar::forward;
      op.reverse = &ac::kernel_of_rep_scalar::reverse;
      op.replay = &ac::kernel_of_rep_scalar::replay;
      op.replay_at_rows = &ac::kernel_of_rep_scalar::replay_at_rows;
      op.replay_at_rows_of = op.replay;
      ac::size_the_workspace(op, 0, 0);
      if constexpr (std::is_same<Plain, std::vector<stan::math::var>>::value) {
            return ac::held_array(static_cast<std::uintptr_t>(k + 1), R);
      } else if constexpr (std::is_same<Plain, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            Plain res;
            using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
            reinterpret_cast<row_storage&>(res).nico_hold(static_cast<std::uintptr_t>(k + 1), R);
            return res;
      } else {
            Plain res;
            ac::storage_of(res).nico_hold(static_cast<std::uintptr_t>(k + 1), R);
            return res;
      }

}

//// -------------------------------------------------------------------------------------
//// Deferred 2D column-array rep_array(scalar, M, N) and rep_array(small_vec_or_rvec, N)
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_rep_scalar_2d : std::false_type {};
template <typename T, typename M, typename N>
struct call_is_rep_scalar_2d<std::vector<std::vector<stan::math::var_value<double>>>,
                             ::nico::chunked_var::call::of_rep_array,
                             T,
                             M,
                             N>
    : std::integral_constant<bool,
                             std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value
                                 && std::is_integral<std::decay_t<M>>::value
                                 && std::is_integral<std::decay_t<N>>::value> {};

template <typename T, typename M, typename N>
inline bool rep_scalar_2d_is_taken(
    const T&,
    const M m_rows,
    const N n_cols) {

      const long num_rows = static_cast<long>(m_rows);
      const long num_cols = static_cast<long>(n_cols);
      return ::nico::auto_chunking::state_of_this_thread().inside == 0
             && ::nico::auto_chunking::evaluation_runs()
             && ::nico::auto_chunking::chunking_is_on()
             && num_rows >= 1
             && num_cols >= 1
             && ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(num_rows * num_cols)
             && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(num_rows));

}

template <typename T, typename M, typename N>
inline std::vector<std::vector<stan::math::var_value<double>>> rep_scalar_2d_taken(
    const T& scalar_val,
    const M m_rows,
    const N n_cols) {

      const long num_rows = static_cast<long>(m_rows);
      const long num_cols = static_cast<long>(n_cols);
      //// (stopped by name before anything is made: the 2-D array of held rows is not held itself yet)
      ::nico::auto_chunking::never_run_unchunked("rep_array of a scalar (a 2-D array of held rows)",
                                                 static_cast<long>(num_rows));
      const long op_idx = ::nico::auto_chunking::next_operation();
      ::nico::auto_chunking::operation& op = ::nico::auto_chunking::state_of_this_thread().pool[op_idx];
      op.name = static_cast<int>(::nico::chunked_var::call::of_rep_array);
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
      (void)::nico::auto_chunking::bind(
          op.operands[0],
          scalar_val);
      op.R = num_rows;
      op.one_piece = false;
      op.whole = nullptr;
      op.part = nullptr;
      op.scratch_columns = 0;
      op.forward = &::nico::auto_chunking::kernel_of_rep_scalar::forward;
      op.reverse = &::nico::auto_chunking::kernel_of_rep_scalar::reverse;
      op.replay = &::nico::auto_chunking::kernel_of_rep_scalar::replay;
      op.replay_at_rows = &::nico::auto_chunking::kernel_of_rep_scalar::replay_at_rows;
      op.replay_at_rows_of = op.replay;
      ::nico::auto_chunking::size_the_workspace(
          op,
          0,
          0);
      const std::uintptr_t op_handle = static_cast<std::uintptr_t>(op_idx + 1);
      ::nico::auto_chunking::operation_is_shared(op_handle);
      ::nico::auto_chunking::a_vector_holds_the_operation(op_handle);
      std::uintptr_t* const col_ops = static_cast<std::uintptr_t*>(
          ::nico::auto_chunking::bytes_on_the_arena(
              static_cast<std::size_t>(num_cols) * sizeof(std::uintptr_t)));
      for (long col_idx = 0; col_idx < num_cols; col_idx++) {
            col_ops[col_idx] = op_handle;
      }
      //// (the model's own 2-D array of num_rows held rows is a container made during sampling, whatever its size: stopped
      ////  by name whenever this route runs, until the outer array is held itself)
      ::nico::auto_chunking::never_run_unchunked("rep_array of a scalar (a 2-D array of held rows)",
                                                 static_cast<long>(num_rows));
      // std::vector<std::vector<stan::math::var_value<double>>> out(static_cast<std::size_t>(num_rows));
      // ::nico::auto_chunking::hold_column_array_fast(out, static_cast<Eigen::Index>(num_rows), static_cast<Eigen::Index>(num_cols), col_ops);
      // return out;
      return {};

}

template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_rep_small_vec : std::false_type {};
template <typename V, typename N>
struct call_is_rep_small_vec<std::vector<V>,
                             ::nico::chunked_var::call::of_rep_array,
                             V,
                             N>
    : std::integral_constant<bool,
                             (std::is_same<std::decay_t<V>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                              || std::is_same<std::decay_t<V>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value)
                                 && std::is_integral<std::decay_t<N>>::value> {};

template <typename V, typename N>
inline bool rep_small_vec_is_taken(
    const V& vec_val,
    const N n_rows) {

      const long num_rows = static_cast<long>(n_rows);
      const long num_cols = static_cast<long>(vec_val.size());
      return ::nico::auto_chunking::state_of_this_thread().inside == 0
             && ::nico::auto_chunking::evaluation_runs()
             && ::nico::auto_chunking::chunking_is_on()
             && num_rows >= 1
             && num_cols >= 1
             && ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(num_rows * num_cols)
             && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(num_rows));

}

template <typename V, typename N>
inline std::vector<V> rep_small_vec_taken(
    const V& vec_val,
    const N n_rows) {

      const long num_rows = static_cast<long>(n_rows);
      const long num_cols = static_cast<long>(vec_val.size());
      //// (stopped by name before anything is made: the array of held vectors is not held itself yet)
      ::nico::auto_chunking::never_run_unchunked("rep_array of a vector (an array of held vectors)",
                                                 static_cast<long>(num_rows));
      std::uintptr_t* const col_ops = static_cast<std::uintptr_t*>(
          ::nico::auto_chunking::bytes_on_the_arena(
              static_cast<std::size_t>(num_cols) * sizeof(std::uintptr_t)));
      for (long col_idx = 0; col_idx < num_cols; col_idx++) {
            stan::math::var_value<double> elem_var;
            if constexpr (std::is_same<std::decay_t<V>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
                  const auto& st = ::nico::auto_chunking::storage_of(vec_val);
                  if (st.nico_holds_an_operation()) {
                        elem_var = ::nico::auto_chunking::row_of_an_operation(
                            static_cast<long>(st.nico_operation()) - 1,
                            col_idx);
                  } else if (st.nico_is_a_nuisance()) {
                        const std::size_t nuis_pos = st.nico_nuisance_position();
                        elem_var = ::nico::auto_chunking::is_col_array_row_pos(nuis_pos)
                                       ? ::nico::auto_chunking::col_array_element_at(
                                             nuis_pos,
                                             col_idx)
                                       : ::nico::auto_chunking::nuisance_value(
                                             nuis_pos + static_cast<std::size_t>(col_idx));
                  } else {
                        elem_var = vec_val.coeff(col_idx);
                  }
            } else {
                  const auto& st = reinterpret_cast<
                      const Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>&>(vec_val);
                  if (st.nico_holds_an_operation()) {
                        elem_var = ::nico::auto_chunking::row_of_an_operation(
                            static_cast<long>(st.nico_operation()) - 1,
                            col_idx);
                  } else if (st.nico_is_a_nuisance_row()) {
                        const std::size_t nuis_pos = st.nico_nuisance_position();
                        elem_var = ::nico::auto_chunking::is_col_array_row_pos(nuis_pos)
                                       ? ::nico::auto_chunking::col_array_element_at(
                                             nuis_pos,
                                             col_idx)
                                       : ::nico::auto_chunking::nuisance_value(
                                             nuis_pos + static_cast<std::size_t>(col_idx));
                  } else {
                        elem_var = vec_val.coeff(col_idx);
                  }
            }
            const long op_idx = ::nico::auto_chunking::next_operation();
            ::nico::auto_chunking::operation& op = ::nico::auto_chunking::state_of_this_thread().pool[op_idx];
            op.name = static_cast<int>(::nico::chunked_var::call::of_rep_array);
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
            (void)::nico::auto_chunking::bind(
                op.operands[0],
                elem_var);
            op.R = num_rows;
            op.one_piece = false;
            op.whole = nullptr;
            op.part = nullptr;
            op.scratch_columns = 0;
            op.forward = &::nico::auto_chunking::kernel_of_rep_scalar::forward;
            op.reverse = &::nico::auto_chunking::kernel_of_rep_scalar::reverse;
            op.replay = &::nico::auto_chunking::kernel_of_rep_scalar::replay;
            op.replay_at_rows = &::nico::auto_chunking::kernel_of_rep_scalar::replay_at_rows;
            op.replay_at_rows_of = op.replay;
            ::nico::auto_chunking::size_the_workspace(
                op,
                0,
                0);
            const std::uintptr_t op_handle = static_cast<std::uintptr_t>(op_idx + 1);
            ::nico::auto_chunking::a_vector_holds_the_operation(op_handle);
            col_ops[col_idx] = op_handle;
      }
      //// (the model's own array of num_rows held vectors is a container made during sampling, whatever its size:
      ////  stopped by name whenever this route runs, until the outer array is held itself)
      ::nico::auto_chunking::never_run_unchunked("rep_array of a vector (an array of held vectors)",
                                                 static_cast<long>(num_rows));
      // std::vector<V> out(static_cast<std::size_t>(num_rows));
      // ::nico::auto_chunking::hold_column_array_fast(out.data(), static_cast<Eigen::Index>(num_rows), static_cast<Eigen::Index>(num_cols), col_ops);
      // return out;
      return {};

}

//// ---- Composed 1D chunked reductions: norm2, distance, variance, sd ----
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_held_composed_1d : std::false_type {};
template <typename X>
struct call_is_held_composed_1d<stan::math::var, ::nico::chunked_var::call::of_norm2, X>
    : ::nico::auto_chunking::is_a_1d_var_container<X> {};
template <typename X>
struct call_is_held_composed_1d<stan::math::var, ::nico::chunked_var::call::of_variance, X>
    : ::nico::auto_chunking::is_a_1d_var_container<X> {};
template <typename X>
struct call_is_held_composed_1d<stan::math::var, ::nico::chunked_var::call::of_sd, X>
    : ::nico::auto_chunking::is_a_1d_var_container<X> {};
template <typename X, typename Y>
struct call_is_held_composed_1d<stan::math::var, ::nico::chunked_var::call::of_distance, X, Y>
    : std::integral_constant<bool,
                             ::nico::auto_chunking::is_a_1d_var_container<X>::value
                                 || ::nico::auto_chunking::is_a_1d_var_container<Y>::value> {};
template <typename X, typename Y>
struct call_is_held_composed_1d<stan::math::var, ::nico::chunked_var::call::of_squared_distance, X, Y>
    : std::integral_constant<bool,
                             ::nico::auto_chunking::is_a_1d_var_container<X>::value
                                 || ::nico::auto_chunking::is_a_1d_var_container<Y>::value> {};

template <::nico::chunked_var::call name, typename... P>
inline bool held_composed_1d_is_taken(const P&... p) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs() || !ac::chunking_is_on()) {
            return false;
      }
      ac::operand o[sizeof...(P)];
      int j = 0;
      bool bound = true;
      ((bound = ac::bind_the_call_operand_with_mode<name>(
            o[j],
            p,
            j,
            true) && bound, j++), ...);
      if (!bound) return false;
      long R = 0;
      bool any_held = false;
      for (int i = 0; i < static_cast<int>(sizeof...(P)); i++) {
            if (!ac::is_cut(o[i]) || o[i].cols != 1) return false;
            if (R != 0 && o[i].rows != R) return false;
            R = o[i].rows;
            if (o[i].kind == ac::held_operation) any_held = true;
      }
      if (!ac::bigger_than_min_of_50_and_chunk_size(R) && !any_held) return false;
      if constexpr (name == ::nico::chunked_var::call::of_variance || name == ::nico::chunked_var::call::of_sd) {
            return R >= 2;
      }
      return R > 0;

}

template <::nico::chunked_var::call name, typename... P>
inline stan::math::var held_composed_1d_taken(const P&... p) {

      namespace ac = ::nico::auto_chunking;
      ac::operand o[sizeof...(P)];
      int j = 0;
      (((void)ac::bind_the_call_operand<name>(o[j], p, j), ++j), ...);
      const long R = o[0].rows;
      //// (cut NM1: norm2 is no longer sqrt(dot_self), two nodes; it is the one closing of the arm below, stock's one callback)
      // if constexpr (name == ::nico::chunked_var::call::of_norm2) {
      //       return stan::math::sqrt(held_dot_self_operand(o[0], R));
      // } else
      if constexpr (name == ::nico::chunked_var::call::of_distance || name == ::nico::chunked_var::call::of_squared_distance) {
            const long k = ac::next_operation();
            ac::operation& op = ac::state_of_this_thread().pool[k];
            op.name = static_cast<int>(::nico::chunked_var::call::of_squared_distance);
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
            op.operands[0] = o[0];
            op.operands[1] = o[1];
            op.R = R;
            op.one_piece = false;
            op.whole = nullptr;
            op.part = nullptr;
            const long small_rows = ac::kernel_of<::nico::chunked_var::call::of_squared_distance>::choose(op);
            ac::size_the_workspace(op, small_rows, 0);
            const double seed = ac::seed_of_the_last_gradient(op);
            if constexpr (name == ::nico::chunked_var::call::of_distance) {
                  return stan::math::sqrt(ac::value_of_a_closing(k, seed));
            } else {
                  return ac::value_of_a_closing(k, seed);
            }
      } else {
            //// (cut VR1: variance or sd as ONE closing, stock's one stored_gradient_vari: calc_variance's lines, or
            ////  rev/fun/sd.hpp :18-59's; its value and diff made by the two-pass closing on W, piece_03)
            if (o[0].kind == ac::held_operation) {
                  ac::operation_is_shared(static_cast<std::uintptr_t>(o[0].operation + 1));
            }
            const long k = ac::next_operation();
            ac::operation& op = ac::state_of_this_thread().pool[k];
            op.name = static_cast<int>(name);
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
            op.operands[0] = o[0];
            op.R = R;
            op.one_piece = false;
            op.whole = nullptr;
            op.part = nullptr;
            op.whole_column_of_the_closing = nullptr;
            const long small_rows = ac::kernel_of<name>::choose(op);
            ac::size_the_workspace(op, small_rows, 0);
            const double seed = ac::seed_of_the_last_gradient(op);
            return ac::value_of_a_closing(k, seed);
      }

}

//// Deferred structural operations: reverse(v), sort_asc(v), sort_desc(v), sub_col, sub_row, to_array_2d
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_held_reverse : std::false_type {};
template <typename Plain, typename V>
struct call_is_held_reverse<Plain, ::nico::chunked_var::call::of_reverse, V>
    : std::integral_constant<bool, ::nico::auto_chunking::is_a_1d_var_container<Plain>::value> {};

template <typename V>
inline bool held_reverse_is_taken(const V& v) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs() || !ac::chunking_is_on()) {
            return false;
      }
      ac::operand o;
      if (!ac::bind(o, v)) return false;
      return ac::is_cut(o) && o.cols == 1 && o.rows > 0
             && (o.kind == ac::held_operation || ac::bigger_than_min_of_50_and_chunk_size(o.rows));

}

template <typename Plain, typename V>
inline Plain held_reverse_taken(const V& v) {

      namespace ac = ::nico::auto_chunking;
      ac::operand src;
      (void)ac::bind(src, v);
      if (src.kind == ac::held_operation) {
            ac::operation_is_shared(static_cast<std::uintptr_t>(src.operation + 1));
            ac::bind_a_read_of_the_nuisance_block(src);
      }
      const long R = src.rows;
      const long k = ac::next_operation();
      ac::operation& op = ac::state_of_this_thread().pool[k];
      op.name = static_cast<int>(::nico::chunked_var::call::of_reverse);
      op.propto = false;
      op.reads_the_nuisance_block = false;
      op.gathers = true;
      op.source = 0;
      op.source_rows_of = &ac::rows_of_a_reverse;
      op.folds = false;
      op.selects_one_row = false;
      op.scans = false;
      op.rows = nullptr;
      op.n_operands = 1;
      op.operands[0] = src;
      op.R = R;
      op.one_piece = false;
      op.whole = nullptr;
      op.part = nullptr;
      op.forward = &ac::kernel_of_one_operand<ac::values_of_an_index>::forward;
      op.reverse = &ac::kernel_of_one_operand<ac::values_of_an_index>::reverse;
      op.replay = &ac::replay_of_a_reverse;
      op.replay_at_rows = &ac::replay_of_a_reverse_at_rows;
      op.replay_at_rows_of = op.replay;
      ac::size_the_workspace(op, 0, 0);
      if constexpr (std::is_same<Plain, std::vector<stan::math::var_value<double>>>::value) {
            return ac::held_array(static_cast<std::uintptr_t>(k + 1), R);
      } else if constexpr (std::is_same<Plain, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
            Plain res;
            using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
            reinterpret_cast<row_storage&>(res).nico_hold(static_cast<std::uintptr_t>(k + 1), R);
            return res;
      } else {
            Plain res;
            ac::storage_of(res).nico_hold(static_cast<std::uintptr_t>(k + 1), R);
            return res;
      }

}

//// ---- G03 sort_asc / sort_desc on cut 1D var containers (workspace sort + deferred gather) ----
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_held_sort : std::false_type {};
template <typename Plain, typename V>
struct call_is_held_sort<Plain, ::nico::chunked_var::call::of_sort_asc, V>
    : std::integral_constant<bool, ::nico::auto_chunking::is_a_1d_var_container<Plain>::value> {};
template <typename Plain, typename V>
struct call_is_held_sort<Plain, ::nico::chunked_var::call::of_sort_desc, V>
    : std::integral_constant<bool, ::nico::auto_chunking::is_a_1d_var_container<Plain>::value> {};

template <typename V>
inline bool held_sort_is_taken(const V& v) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs() || !ac::chunking_is_on()) {
            return false;
      }
      ac::operand o;
      if (!ac::bind(o, v)) return false;
      return ac::is_cut(o) && o.cols == 1 && o.rows > 0
             && (o.kind == ac::held_operation || ac::bigger_than_min_of_50_and_chunk_size(o.rows));

}

template <typename Plain, ::nico::chunked_var::call name, typename V>
inline Plain held_sort_taken(const V& v) {

      namespace ac = ::nico::auto_chunking;
      ac::operand o0;
      (void)ac::bind(o0, v);
      const long R = o0.rows;
      auto& cws = ac::workspace_of_the_chunks();
      const long cur_eval = ac::state_of_this_thread().evaluations;
      const bool is_plain_held = o0.kind == ac::held_operation && o0.stride == 1
          && o0.positions == nullptr;
#ifdef NICOSTAN_A4_FUSED
      const bool cached = is_plain_held && cws.last_evaluated_vec_eval == cur_eval
          && cws.last_evaluated_vec_rows == R && cws.last_evaluated_vec_op == o0.operation;
#else
      const bool cached = false;
#endif
      if (!cached) {
            if (o0.kind == ac::held_operation) {
                  ac::operation_is_shared(static_cast<std::uintptr_t>(o0.operation + 1));
            }
            const long k_eval = ac::next_operation();
            ac::operation& op = ac::state_of_this_thread().pool[k_eval];
            op.name = static_cast<int>(::nico::chunked_var::call::of_sort_indices_asc);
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
            op.operands[0] = o0;
            op.R = R;
            op.one_piece = false;
            op.whole = nullptr;
            op.part = nullptr;
            const long small_rows = ac::kernel_of<::nico::chunked_var::call::of_sort_indices_asc>::choose(op);
            ac::size_the_workspace(op, small_rows, 0);
            if (cws.values_of_every_row_of_a_held_vector.size() < R) cws.values_of_every_row_of_a_held_vector.resize(R);
            op.values_of_every_row = cws.values_of_every_row_of_a_held_vector.data();
            ac::run_the_closing(k_eval, 0.0, -1);
#ifdef NICOSTAN_A4_FUSED
            if (is_plain_held) {
                  cws.last_evaluated_vec_eval = cur_eval;
                  cws.last_evaluated_vec_rows = R;
                  cws.last_evaluated_vec_op = o0.operation;
            } else {
                  cws.last_evaluated_vec_eval = -1;
            }
#endif
      }
      const double* vals = cws.values_of_every_row_of_a_held_vector.data();
      for (long ii = 0; ii < R; ii++) {
            if (std::isnan(vals[ii])) {
                  stan::math::check_not_nan(
                      "sort",
                      "v",
                      vals[ii]);
            }
      }
      double* const numbers = ac::numbers_of_the_evaluation(4 + (R + 1) / 2);
      int* const idxs = reinterpret_cast<int*>(numbers + 4);
      const int r_int = static_cast<int>(R);
      //// (each value beside its index, in a block of the storage made once, so a comparison reads no index)
      static_assert(sizeof(std::pair<double, int>) == 2 * sizeof(double), "a pair is two numbers");
      std::pair<double, int>* const pairs
          = reinterpret_cast<std::pair<double, int>*>(ac::numbers_of_the_evaluation(2 * static_cast<long>(R)));
      for (int ii = 0; ii < r_int; ii++) {
            new (&pairs[ii]) std::pair<double, int>(vals[ii], ii + 1);
      }
      std::sort(pairs, pairs + r_int, [](const std::pair<double, int>& a, const std::pair<double, int>& b) {
            if constexpr (name != ::nico::chunked_var::call::of_sort_desc) {
                  return a.first < b.first;
            } else {
                  return a.first > b.first;
            }
      });
      for (int ii = 0; ii < r_int; ii++) {
            idxs[ii] = pairs[ii].second;
      }
      const std::vector<int>& view
          = *new (numbers) ac::range_of_an_array<int>(idxs, static_cast<std::size_t>(R));
      if constexpr (std::is_same<Plain, std::vector<stan::math::var_value<double>>>::value) {
            return ac::array_by_an_index(v, view, "sort");
      } else if constexpr (std::is_same<Plain, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
            ac::var_vector col_in;
            using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
            const auto& rst = reinterpret_cast<const row_storage&>(v);
            if (rst.nico_holds_an_operation()) {
                  const std::uintptr_t op_in = rst.nico_operation();
                  ac::operation_is_shared(op_in);
                  ac::storage_of(col_in).nico_hold(op_in, R);
            } else if (rst.nico_is_a_nuisance_row()) {
                  ac::storage_of(col_in).nico_hold_nuisance(rst.nico_nuisance_position(), R);
            } else {
                  ac::storage_of(col_in).nico_view(v.data(), R);
            }
            const ac::var_vector gathered = ac::gather_by_an_index(col_in, view);
            Plain res;
            const auto& gst = ac::storage_of(gathered);
            if (gst.nico_holds_an_operation()) {
                  const std::uintptr_t op_out = gst.nico_operation();
                  ac::operation_is_shared(op_out);
                  reinterpret_cast<row_storage&>(res).nico_hold(op_out, R);
                  return res;
            }
            //// (cut R0S b, read again: while an evaluation runs, the row storage's make_the_buffer takes res's R slots from
            ////  vars_of_a_storage, the pool made once (operations_piece_00 :3432), never the heap; it has no view of its
            ////  own (its three tag bits are taken), so the R handles are copied there)
            res.resize(1, R);
            for (long q = 0; q < R; q++) res.coeffRef(q) = gathered.coeff(q);
            return res;
      } else {
            return ac::gather_by_an_index(v, view);
      }

}

//// ---- sub_col(M, i, j, n) & sub_row(M, i, j, n) on var_matrix ----
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_held_sub_col_row : std::false_type {};
template <typename M, typename I, typename J, typename N>
struct call_is_held_sub_col_row<::nico::auto_chunking::var_vector, ::nico::chunked_var::call::of_sub_col, M, I, J, N>
    : std::integral_constant<bool, std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix>::value
                                       && std::is_integral<std::decay_t<I>>::value
                                       && std::is_integral<std::decay_t<J>>::value
                                       && std::is_integral<std::decay_t<N>>::value> {};
template <typename M, typename I, typename J, typename N>
struct call_is_held_sub_col_row<Eigen::Matrix<stan::math::var_value<double>, 1, -1>,
                                 ::nico::chunked_var::call::of_sub_row, M, I, J, N>
    : std::integral_constant<bool, std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix>::value
                                       && std::is_integral<std::decay_t<I>>::value
                                       && std::is_integral<std::decay_t<J>>::value
                                       && std::is_integral<std::decay_t<N>>::value> {};

template <::nico::chunked_var::call name, typename M, typename I, typename J, typename N>
inline bool held_sub_col_row_is_taken(const M& m, const I, const J, const N n) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs() || !ac::chunking_is_on()) {
            return false;
      }
      const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(m);
      if (ac::is_gp_tagged_storage(st)) return false;
      return st.nico_in_columns() || st.nico_in_rows()
             || ac::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n));

}

template <typename Plain, ::nico::chunked_var::call name, typename M, typename I, typename J, typename N>
inline Plain held_sub_col_row_taken(const M& m, const I i_in, const J j_in, const N n_in) {

      namespace ac = ::nico::auto_chunking;
      const Eigen::Index i = static_cast<Eigen::Index>(i_in);
      const Eigen::Index j = static_cast<Eigen::Index>(j_in);
      const Eigen::Index n = static_cast<Eigen::Index>(n_in);
      if constexpr (name == ::nico::chunked_var::call::of_sub_col) {
            stan::math::check_row_index("sub_col", "i", m, i);
            stan::math::check_column_index("sub_col", "j", m, j);
            if (n > 0) stan::math::check_row_index("sub_col", "i+n-1", m, i + n - 1);
            if (n == 0) return ac::var_vector(0);
            const ac::var_vector col = ac::column_of_a_matrix(m, j - 1);
            return ac::range_of_a_vector(col, i - 1, n, 1);
      } else {
            stan::math::check_row_index("sub_row", "i", m, i);
            stan::math::check_column_index("sub_row", "j", m, j);
            if (n > 0) stan::math::check_column_index("sub_row", "j+n-1", m, j + n - 1);
            return ac::row_of_a_matrix_slice(m, i - 1, j - 1, n);
      }

}

//// ---- to_array_2d(M) on tall column-held var_matrix (K<=50) ----
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_held_to_array_2d : std::false_type {};
template <typename M>
struct call_is_held_to_array_2d<std::vector<std::vector<stan::math::var_value<double>>>,
                                 ::nico::chunked_var::call::of_to_array_2d, M>
    : std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix> {};

template <typename M>
inline bool held_to_array_2d_is_taken(const M& m) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs() || !ac::chunking_is_on()) {
            return false;
      }
      const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(m);
      if (ac::is_gp_tagged_storage(st) || !st.nico_in_columns()) return false;
      const long R = m.rows();
      const long C = m.cols();
      if (R <= 0 || C < 1 || !ac::rows_are_cut(R)) return false;
      for (long j = 0; j < C; j++) {
            if (st.nico_operation_of_the_column(j) == 0) return false;
      }
      return true;

}

template <typename M>
inline std::vector<std::vector<stan::math::var_value<double>>> held_to_array_2d_taken(const M& m) {

      namespace ac = ::nico::auto_chunking;
      const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(m);
      const Eigen::Index R = m.rows();
      const Eigen::Index C = m.cols();
      //// (stopped by name before anything is made: the 2-D array of held rows is not held itself yet)
      ac::never_run_unchunked("to_array_2d of a held matrix (a 2-D array of held rows)",
                              static_cast<long>(R));
      std::uintptr_t* const col_ops = static_cast<std::uintptr_t*>(
          ac::bytes_on_the_arena(static_cast<std::size_t>(C) * sizeof(std::uintptr_t)));
      for (Eigen::Index j = 0; j < C; j++) {
            const std::uintptr_t op_num = st.nico_operation_of_the_column(j);
            ac::operation_is_shared(op_num);
            col_ops[j] = op_num;
      }
      //// (the model's own 2-D array of R held rows is a container made during sampling, whatever its size: stopped by
      ////  name whenever this route runs, until the outer array is held itself)
      ac::never_run_unchunked("to_array_2d of a held matrix (a 2-D array of held rows)",
                              static_cast<long>(R));
      // std::vector<std::vector<stan::math::var_value<double>>> out(static_cast<std::size_t>(R));
      // ac::hold_column_array_fast(out, R, C, col_ops);
      // return out;
      return {};

}

//// Deferred to_vector / to_row_vector / to_array_1d on tall column-held var_matrix
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_held_flatten_matrix : std::false_type {};
template <typename M>
struct call_is_held_flatten_matrix<::nico::auto_chunking::var_vector, ::nico::chunked_var::call::of_to_vector, M>
    : std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix> {};
template <typename M>
struct call_is_held_flatten_matrix<Eigen::Matrix<stan::math::var_value<double>, 1, -1>,
                                    ::nico::chunked_var::call::of_to_row_vector, M>
    : std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix> {};
template <typename M>
struct call_is_held_flatten_matrix<std::vector<stan::math::var_value<double>>,
                                    ::nico::chunked_var::call::of_to_array_1d, M>
    : std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix> {};

template <typename M>
inline bool held_flatten_matrix_is_taken(const M& m) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs() || !ac::chunking_is_on()) {
            return false;
      }
      const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(m);
      if (ac::is_gp_tagged_storage(st)) return false;
      const long R = m.rows();
      const long C = m.cols();
      if (R <= 0 || C < 1) return false;
      //// (cut E1: a matrix held whole is already one operation of R x C, column-major: its flattening is that operation)
      if (st.nico_holds_the_whole()) return true;
      if (st.nico_in_columns() && ac::rows_are_cut(R)) return true;
      if (st.nico_in_rows() && ac::rows_are_cut(C)) return true;
      return false;

}

template <typename Plain, typename M>
inline Plain held_flatten_matrix_taken(const M& m) {

      namespace ac = ::nico::auto_chunking;
      const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(m);
      const long R = m.rows();
      const long C = m.cols();
      const long total = R * C;
      std::uintptr_t handle = 0;
      //// (cut E1: a matrix held whole: its one operation, column-major, read again, so shared)
      if (st.nico_holds_the_whole()) {
            handle = st.nico_operation_of_the_whole();
            ac::operation_is_shared(handle);
      } else if (st.nico_in_columns() && C == 1) {
            handle = st.nico_operation_of_the_column(0);
            if (handle == 0) {
                  const ac::operand unw = ac::unwritten_values(R);
                  handle = ac::held_operation_handle_of(
                      unw,
                      R);
            } else {
                  ac::operation_is_shared(handle);
            }
      } else if (st.nico_in_rows() && R == 1) {
            handle = st.nico_operation_of_the_row(0);
            if (handle == 0) {
                  const ac::operand unw = ac::unwritten_values(C);
                  handle = ac::held_operation_handle_of(
                      unw,
                      C);
            } else {
                  ac::operation_is_shared(handle);
            }
      } else {
            const ac::operand acc = st.nico_in_rows()
                ? ac::connect_rows_of_a_vector(
                    st,
                    C,
                    0,
                    R)
                : ac::connect_columns_of_a_vector(
                    st,
                    R,
                    0,
                    C);
            handle = ac::held_operation_handle_of(
                acc,
                total);
      }
      if constexpr (std::is_same<Plain, std::vector<stan::math::var_value<double>>>::value) {
            return ac::held_array(
                handle,
                total);
      } else if constexpr (ac::is_a_column_of_var<Plain>::value) {
            Plain out;
            ac::storage_of(out).nico_hold(
                handle,
                total);
            return out;
      } else {
            Plain out;
            using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
            reinterpret_cast<row_storage&>(out).nico_hold(
                handle,
                total);
            return out;
      }

}

//// Matrix reductions (sum, mean, log_sum_exp, max, min, variance, sd) on tall/wide var_matrix
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_held_matrix_reduction : std::false_type {};
template <typename M>
struct call_is_held_matrix_reduction<stan::math::var, ::nico::chunked_var::call::of_sum, M>
    : std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix> {};
template <typename M>
struct call_is_held_matrix_reduction<stan::math::var, ::nico::chunked_var::call::of_mean, M>
    : std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix> {};
template <typename M>
struct call_is_held_matrix_reduction<stan::math::var, ::nico::chunked_var::call::of_log_sum_exp, M>
    : std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix> {};
template <typename M>
struct call_is_held_matrix_reduction<stan::math::var, ::nico::chunked_var::call::of_max, M>
    : std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix> {};
template <typename M>
struct call_is_held_matrix_reduction<stan::math::var, ::nico::chunked_var::call::of_min, M>
    : std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix> {};
template <typename M>
struct call_is_held_matrix_reduction<stan::math::var, ::nico::chunked_var::call::of_variance, M>
    : std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix> {};
template <typename M>
struct call_is_held_matrix_reduction<stan::math::var, ::nico::chunked_var::call::of_sd, M>
    : std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix> {};

template <::nico::chunked_var::call name, typename M>
inline bool held_matrix_reduction_is_taken(const M& m) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs() || !ac::chunking_is_on()) {
            return false;
      }
      const ::nico::auto_chunking::var_matrix_storage& st
          = reinterpret_cast<const ::nico::auto_chunking::var_matrix_storage&>(m);
      const long R = m.rows();
      const long C = m.cols();
      if (R <= 0 || C <= 0) {
            return false;
      }
      if (::nico::auto_chunking::is_gp_tagged_storage(st)) {
            const long gp_idx = ::nico::auto_chunking::gp_matrix_slot_index(
                st,
                R,
                C);
            if (gp_idx < 0) {
                  return false;
            }
            const ::nico::auto_chunking::gp_slot_kind gp_k
                = ::nico::auto_chunking::gp_chol_state()
                      .slots[static_cast<std::size_t>(gp_idx)]
                      .kind;
            if (gp_k != ::nico::auto_chunking::gp_slot_cov
                && gp_k != ::nico::auto_chunking::gp_slot_chol) {
                  return false;
            }
            if constexpr (name == ::nico::chunked_var::call::of_variance
                          || name == ::nico::chunked_var::call::of_sd) {
                  if (R * C < 2) {
                        return false;
                  }
            }
            return ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(R * C);
      }
      if constexpr (name == ::nico::chunked_var::call::of_variance || name == ::nico::chunked_var::call::of_sd) {
            if (R * C < 2) return false;
      }
      if (!ac::bigger_than_min_of_50_and_chunk_size(R * C)) {
            return false;
      }
      //// (cut E1: a matrix held whole is one operation of R x C, the one slice every name's body below takes)
      if (st.nico_holds_the_whole()) {
            return true;
      }
      if (st.nico_in_columns() || st.nico_in_rows()) {
            return true;
      }
      return name != ::nico::chunked_var::call::of_mean
             && name != ::nico::chunked_var::call::of_variance
             && name != ::nico::chunked_var::call::of_sd;

}

inline stan::math::var held_sum_operand(const ::nico::auto_chunking::operand& a, const long L) {

      namespace ac = ::nico::auto_chunking;
      const long k = ac::next_operation();
      ac::operation& op = ac::state_of_this_thread().pool[k];
      op.name = static_cast<int>(::nico::chunked_var::call::of_sum);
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
      op.R = L;
      op.one_piece = !ac::rows_are_cut(L);
      op.whole = nullptr;
      op.part = nullptr;
      const long small_rows = ac::kernel_of<::nico::chunked_var::call::of_sum>::choose(op);
      ac::size_the_workspace(op, small_rows, 0);
      const double seed = ac::seed_of_the_last_gradient(op);
      return ac::value_of_a_closing(k, seed);

}

inline stan::math::var held_sqdist_scalar_operand(const ::nico::auto_chunking::operand& a,
                                                   const stan::math::var& mu,
                                                   const long L) {

      namespace ac = ::nico::auto_chunking;
      const long k = ac::next_operation();
      ac::operation& op = ac::state_of_this_thread().pool[k];
      op.name = static_cast<int>(::nico::chunked_var::call::of_squared_distance);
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
      (void)ac::bind(op.operands[1], mu);
      op.R = L;
      op.one_piece = !ac::rows_are_cut(L);
      op.whole = nullptr;
      op.part = nullptr;
      const long small_rows = ac::kernel_of<::nico::chunked_var::call::of_squared_distance>::choose(op);
      ac::size_the_workspace(op, small_rows, 0);
      const double seed = ac::seed_of_the_last_gradient(op);
      return ac::value_of_a_closing(k, seed);

}

//// (the one node of the sum of the slices of a held matrix that are arena columns with adjoints, hold_an_arena_column_
////  with_adjoints: its value the sum of their values, summed in place; its reverse adds its adjoint into every element's
////  adjoint, as reverse_of_a_nuisance_column adds a seed of 1 times it. The slices' operation numbers sit in the store
////  of the evaluation; one node, however many slices)
class node_of_the_sum_of_held_arena_columns final : public stan::math::vari {

      const long* operations_;
      const long n_;
      const long L_;
      const long evaluation_;

 public:
      node_of_the_sum_of_held_arena_columns(const double value,
                                            const long* operations,
                                            const long n,
                                            const long L)
          : stan::math::vari(value),
            operations_(operations),
            n_(n),
            L_(L),
            evaluation_(::nico::auto_chunking::state_of_this_thread().evaluations) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            ac::state_of_the_thread& st = ac::state_of_this_thread();
            if (evaluation_ != st.evaluations || L_ <= 0) return;
            //// (cut SA1, as NL2: in a loop chunk's seeded pass the add would land in the nuisance gradient, which the pass
            ////  never takes back: it is not made, and a non-zero adjoint is noted for the slot the pass seeds)
            ac::off_tls_aux_tables& aux = ac::off_tls_aux();
            if (__builtin_expect(aux.c09_seeded_pass_of_the_evaluation == st.evaluations, 0)) {
                  if (adj_ != 0.0) aux.c09_seeded_pass_reached_an_array = true;
                  return;
            }
            for (long j = 0; j < n_; j++) {
                  const ac::operation& op = st.pool[operations_[j]];
                  ac::zero_the_nuisance_gradient_first_written(op.nuisance_gradient, (L_ - 1) * op.nuisance_stride + 1);
                  for (long r = 0; r < L_; r++) op.nuisance_gradient[r * op.nuisance_stride] += adj_;
            }

      }

};

//// (the column's variance and sd by chunks, functions/variance.hpp, declared here for the held matrix's arm below)
}  // namespace chunked_var
namespace chunked_functions {
template <typename T_m>
stan::math::var variance_by_chunks(const T_m& m);
template <typename T_m>
stan::math::var sd_by_chunks(const T_m& m);
//// (cut VS1 (iii): the column's log_sum_exp, max and min by chunks, functions/log_sum_exp.hpp, max.hpp, min.hpp)
template <typename T_v>
stan::math::var log_sum_exp_by_chunks(const T_v& v);
template <typename T_m>
stan::math::var max_by_chunks(const T_m& m);
template <typename T_m>
stan::math::var min_by_chunks(const T_m& m);
}  // namespace chunked_functions
namespace chunked_var {
template <::nico::chunked_var::call name, typename M>
inline stan::math::var held_matrix_reduction_taken(const M& m) {

      namespace ac = ::nico::auto_chunking;
      const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(m);
      const long R = m.rows();
      const long C = m.cols();
      const bool by_row = st.nico_in_rows()
          ? true
          : (!st.nico_in_columns()
             && ((ac::rows_are_cut(C) && C > R)
                 || (!ac::rows_are_cut(R) && ac::rows_are_cut(C))));
      //// (cut E1: a matrix held whole is ONE slice of R x C, its one operation; every name below then runs its own body,
      ////  as for a held matrix, with K = 1 and L = R x C; the loops share and bind each held slice as they do today)
      const bool whole = st.nico_holds_the_whole();
      const long K = whole ? 1 : (by_row ? R : C);
      const long L = whole ? R * C : (by_row ? C : R);
      const auto slice_at = [&](const long i) -> ac::operand {
            if (whole) {
                  ac::operand the_whole;
                  the_whole.kind = ac::held_operation;
                  the_whole.operation = static_cast<long>(st.nico_operation_of_the_whole()) - 1;
                  the_whole.rows = R * C;
                  return the_whole;
            }
            return ac::matrix_slice(m, i, by_row);
      };
      if constexpr (name == ::nico::chunked_var::call::of_sum || name == ::nico::chunked_var::call::of_mean) {
            //// (one closing and one += node a slice put K nodes on Stan's arena, so a matrix of thousands of columns
            ////  asked the arena for a new block during sampling, the container rule. Now: a slice that is an arena column
            ////  with adjoints is summed in place, and one node gives all of them the adjoint; any other slice its
            ////  closing, as before. Cut SM1: a slice that holds the same operation as the slice before it is summed
            ////  by its own closing too, every add made as Stan makes it; the old route took one closing times the count
            ////  of such slices, which skipped all but one of their sums (a rewrite of Stan's maths), and is kept below
            ////  under #if 0)
            stan::math::var total(0.0);
            long* const plain_slices = reinterpret_cast<long*>(ac::numbers_of_the_evaluation(K));
            long n_plain_slices = 0;
            double sum_of_the_plain_slices = 0.0;
            for (long i = 0; i < K; i++) {
                  ac::operand s = slice_at(i);
                  if (s.kind == ac::held_operation) {
                        const ac::operation& op = ac::state_of_this_thread().pool[s.operation];
                        if (op.n_operands == 0 && op.reads_the_nuisance_block && op.rows == nullptr
                            && op.nuisance_values != nullptr && op.nuisance_gradient != nullptr
                            && op.forward == &ac::forward_of_a_nuisance_column && op.R == L) {
                              for (long r = 0; r < L; r++) sum_of_the_plain_slices += op.nuisance_values[r * op.nuisance_stride];
                              plain_slices[n_plain_slices++] = s.operation;
                              continue;
                        }
#if 0
                        //// (the old route of repeated slices, out of the build by cut SM1: one closing times the count)
                        if (s.operation == operation_of_the_run) {
                              length_of_the_run++;
                              continue;
                        }
                        if (length_of_the_run > 0) {
                              total += held_sum_operand(slice_of_the_run, L) * static_cast<double>(length_of_the_run);
                              length_of_the_run = 0;
                        }
                        operation_of_the_run = s.operation;
                        length_of_the_run = 1;
                        slice_of_the_run = s;
                        continue;
#endif
                        //// (cut SM1: every held slice its own closing, summed as Stan sums it, its reverse its own adds)
                        ac::operation_is_shared(static_cast<std::uintptr_t>(s.operation + 1));
                        ac::bind_a_read_of_the_nuisance_block(s);
                        total += held_sum_operand(s, L);
                        continue;
                  }
                  total += held_sum_operand(s, L);
            }
            if (n_plain_slices > 0) {
                  total += stan::math::var(new node_of_the_sum_of_held_arena_columns(sum_of_the_plain_slices, plain_slices,
                                                                                    n_plain_slices, L));
            }
            if constexpr (name == ::nico::chunked_var::call::of_mean) {
                  return total / static_cast<double>(R * C);
            } else {
                  return total;
            }
      } else if constexpr (name == ::nico::chunked_var::call::of_variance || name == ::nico::chunked_var::call::of_sd) {
            //// (cut VS1 (ii): the route below took the mean as a node of the tape, so the reverse also ran through it, a
            ////  chain of sum, divide and squared-distance reverses in place of stock's one callback, rev/fun/variance.hpp's
            ////  x.adj() += (2 adj / (n - 1)) * diff with the mean a number. Until that form is written for a held matrix
            ////  (VS1 (i), functions/variance.hpp's form over the slices), it stops by name, as the rule asks)
            //// (cut VS1 (i): stock's variance and sd of a matrix of vars take it as one array, mat.data() column by
            ////  column (rev/fun/variance.hpp calc_variance(mat.size(), mat.data())), so the held matrix is flattened as
            ////  to_vector flattens it and the column's own route runs, functions/variance.hpp, stock's body by chunks)
            if (held_flatten_matrix_is_taken(m)) {
                  const ac::var_vector flat = held_flatten_matrix_taken<ac::var_vector>(m);
                  if constexpr (name == ::nico::chunked_var::call::of_sd) {
                        return ::nico::chunked_functions::sd_by_chunks(flat);
                  } else {
                        return ::nico::chunked_functions::variance_by_chunks(flat);
                  }
            }
            ::nico::auto_chunking::never_run_unchunked(name == ::nico::chunked_var::call::of_sd
                                                           ? "sd of a held matrix (cut VS1: its own body is not yet written)"
                                                           : "variance of a held matrix (cut VS1: its own body is not yet written)",
                                                       R * C);
#if 0
            stan::math::var total(0.0);
            for (long i = 0; i < K; i++) {
                  ac::operand s = slice_at(i);
                  if (s.kind == ac::held_operation) {
                        ac::operation_is_shared(static_cast<std::uintptr_t>(s.operation + 1));
                        ac::bind_a_read_of_the_nuisance_block(s);
                  }
                  total += held_sum_operand(s, L);
            }
            const stan::math::var mu = total / static_cast<double>(R * C);
            stan::math::var ss(0.0);
            for (long i = 0; i < K; i++) {
                  ac::operand s = slice_at(i);
                  if (s.kind == ac::held_operation) {
                        ac::operation_is_shared(static_cast<std::uintptr_t>(s.operation + 1));
                        ac::bind_a_read_of_the_nuisance_block(s);
                  }
                  ss += held_sqdist_scalar_operand(s, mu, L);
            }
            const stan::math::var var_val = ss / static_cast<double>(R * C - 1);
            if constexpr (name == ::nico::chunked_var::call::of_sd) return stan::math::sqrt(var_val);
            else return var_val;
#endif
      } else {
            //// (cut VS1 (iii), an A1 fix: stock's log_sum_exp of a matrix of vars is one callback over
            ////  every value (rev/fun/log_sum_exp.hpp, v.adj() += res.adj() * exp(v.val() - res.val())), and max / min
            ////  are Eigen's one redux over mat.data() (prim/fun/max.hpp, min.hpp: maxCoeff / minCoeff, the row's own node
            ////  returned). The fold below chained binary log_sum_exp reverses over the slices, and its NaN test let a
            ////  later slice's NaN win where Eigen's redux keeps the value before it. So the held matrix is flattened as
            ////  to_vector flattens it (column order, mat.data()'s) and the column's own route runs, functions/
            ////  log_sum_exp.hpp, max.hpp, min.hpp, stock's bodies by chunks; a matrix the flatten does not take stops
            ////  by name; the old fold is kept under #if 0)
            if (held_flatten_matrix_is_taken(m)) {
                  const ac::var_vector flat = held_flatten_matrix_taken<ac::var_vector>(m);
                  if constexpr (name == ::nico::chunked_var::call::of_log_sum_exp) {
                        return ::nico::chunked_functions::log_sum_exp_by_chunks(flat);
                  } else if constexpr (name == ::nico::chunked_var::call::of_max) {
                        return ::nico::chunked_functions::max_by_chunks(flat);
                  } else {
                        return ::nico::chunked_functions::min_by_chunks(flat);
                  }
            }
            ::nico::auto_chunking::never_run_unchunked(name == ::nico::chunked_var::call::of_log_sum_exp
                                                           ? "log_sum_exp of a held matrix the flatten does not take (cut VS1 (iii))"
                                                           : "max or min of a held matrix the flatten does not take (cut VS1 (iii))",
                                                       R * C);
#if 0
            // log_sum_exp / max / min: reduce each cut slice to 1 scalar var, folding incrementally (zero >50 containers)
            stan::math::var acc(0.0);
            for (long i = 0; i < K; i++) {
                  ac::operand s = slice_at(i);
                  ac::var_vector sv;
                  if (s.kind == ac::held_operation) {
                        ac::operation_is_shared(static_cast<std::uintptr_t>(s.operation + 1));
                        ac::bind_a_read_of_the_nuisance_block(s);
                        ac::storage_of(sv).nico_hold(static_cast<std::uintptr_t>(s.operation + 1), L);
                  } else {
                        const long kop = ac::connect_two_operands(s, ac::operand(), L, false);
                        ac::storage_of(sv).nico_hold(static_cast<std::uintptr_t>(kop + 1), L);
                  }
                  stan::math::var cur(0.0);
                  if constexpr (name == ::nico::chunked_var::call::of_log_sum_exp) {
                        cur = stan::math::log_sum_exp(sv);
                  } else if constexpr (name == ::nico::chunked_var::call::of_max) {
                        cur = stan::math::max(sv);
                  } else {
                        cur = stan::math::min(sv);
                  }
                  if (i == 0) {
                        acc = cur;
                  } else if constexpr (name == ::nico::chunked_var::call::of_log_sum_exp) {
                        acc = stan::math::log_sum_exp(acc, cur);
                  } else if constexpr (name == ::nico::chunked_var::call::of_max) {
                        if (std::isnan(cur.val()) || cur.val() > acc.val()) acc = cur;
                  } else {
                        if (std::isnan(cur.val()) || cur.val() < acc.val()) acc = cur;
                  }
            }
            return acc;
#endif
      }

}

//// Deferred softmax and log_softmax on cut 1D var containers
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_held_softmax : std::false_type {};
template <typename Plain, typename V>
struct call_is_held_softmax<Plain, ::nico::chunked_var::call::of_softmax, V>
    : std::integral_constant<bool, ::nico::auto_chunking::is_a_column_of_var<Plain>::value
                                       && ::nico::auto_chunking::is_a_column_of_var<std::decay_t<V>>::value> {};
template <typename Plain, typename V>
struct call_is_held_softmax<Plain, ::nico::chunked_var::call::of_log_softmax, V>
    : std::integral_constant<bool,
          (::nico::auto_chunking::is_a_column_of_var<Plain>::value
           || std::is_same<Plain, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
           || std::is_same<Plain, std::vector<stan::math::var_value<double>>>::value)
          && (::nico::auto_chunking::is_a_column_of_var<std::decay_t<V>>::value
              || std::is_same<std::decay_t<V>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
              || std::is_same<std::decay_t<V>, std::vector<stan::math::var_value<double>>>::value)> {};

template <typename V>
inline bool held_softmax_is_taken(const V& v) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs() || !ac::chunking_is_on()) {
            return false;
      }
      ac::operand o;
      if (!ac::bind(o, v)) return false;
      return ac::is_cut(o) && o.cols == 1 && o.rows > 0
             && (o.kind == ac::held_operation || ac::bigger_than_min_of_50_and_chunk_size(o.rows));

}

//// (the result held over two stores of the evaluation, functions/rearrangement_run_by_chunks.hpp, declared here as
////  operations_piece_12 declares it, for the softmax below)
}  // namespace chunked_var
namespace chunked_functions {
template <typename R>
inline R result_held_over_the_two_stores(double* values,
                                         double* adjoints,
                                         const long rows,
                                         const long cols);
}  // namespace chunked_functions
namespace chunked_var {
template <typename Plain, ::nico::chunked_var::call name, typename V>
inline Plain held_softmax_taken(const V& v) {

      namespace ac = ::nico::auto_chunking;
      ac::operand src;
      (void)ac::bind(src, v);
      const long R = src.rows;
      //// (cut SF1 (ii): the route below made softmax as exp(v - log_sum_exp(v)) and log_softmax as v - log_sum_exp(v)
      ////  through other functions' reverses, not Stan's own bodies (stock's softmax is one callback, theta .* (adj -
      ////  adj . theta); stock's log_softmax of a column of vars is one log_softmax_elt_vari a row, n^2 adds). Neither
      ////  can be chunked as Stan's body yet: both need a reverse that first reduces the operation's own adjoints over all
      ////  its rows (SF1 (i), a two-pass reverse, to be designed once in the engine). So it stops by name, as the rule asks)
      //// (cut SF1 (i): softmax of a held column as Stan's own body, rev/fun/softmax.hpp, by chunks. v's rows are read
      ////  into a bridge (unwrap_broadcast_held_vector: its values br->vals and adjoints br->adjs, its closing gives
      ////  br->adjs back into v). theta = exp(v - max(v)) / sum, prim softmax's lines on each chunk's Eigen array, into
      ////  two stores of the evaluation; Stan's own reverse_pass_callback, put on the tape after the bridge and before
      ////  theta's readers, runs stock's one line, alpha.adj += -theta * (adj . theta) + theta .* adj, into br->adjs and
      ////  then sets the bridge's node to 1, so the bridge gives them to v. Every add is stock's, chunk by chunk)
      if constexpr (name == ::nico::chunked_var::call::of_softmax) {
            ac::operand bridged = src;
            if (src.kind == ac::held_operation && R > 0 && ac::unwrap_broadcast_held_vector(bridged)) {
                  ac::bv_held_bridge* const br = const_cast<ac::bv_held_bridge*>(static_cast<const ac::bv_held_bridge*>(bridged.object));
                  double* const theta_values = ac::numbers_kept_for_a_read(R);
                  double* const theta_adjoints = ac::numbers_kept_for_a_read(R);
                  std::memset(theta_adjoints, 0, static_cast<std::size_t>(R) * sizeof(double));
                  (void)new ac::arena_adjoints_zero_vari(theta_adjoints, R);
                  const long rows_of_a_chunk = std::max(1L, ac::chunk_size_of(R));
                  //// (v.maxCoeff(), by chunks)
                  double most = br->vals[0];
                  for (long s = 0; s < R; s += rows_of_a_chunk) {
                        const long n = std::min(R - s, rows_of_a_chunk);
                        const double m = Eigen::Map<const Eigen::Array<double, -1, 1>>(br->vals + s, n).maxCoeff();
                        if (m > most) most = m;
                  }
                  //// (theta = (v - max).exp(), then theta / theta.sum(), by chunks)
                  double total = 0.0;
                  for (long s = 0; s < R; s += rows_of_a_chunk) {
                        const long n = std::min(R - s, rows_of_a_chunk);
                        Eigen::Map<Eigen::Array<double, -1, 1>> e(theta_values + s, n);
                        e = (Eigen::Map<const Eigen::Array<double, -1, 1>>(br->vals + s, n) - most).exp();
                        total += e.sum();
                  }
                  for (long s = 0; s < R; s += rows_of_a_chunk) {
                        const long n = std::min(R - s, rows_of_a_chunk);
                        Eigen::Map<Eigen::Array<double, -1, 1>> e(theta_values + s, n);
                        e = e / total;
                  }
                  stan::math::reverse_pass_callback([theta_values, theta_adjoints, br, R, rows_of_a_chunk]() {
                        //// (res_adj.dot(res_val), by chunks)
                        double d = 0.0;
                        for (long s = 0; s < R; s += rows_of_a_chunk) {
                              const long n = std::min(R - s, rows_of_a_chunk);
                              d += Eigen::Map<const Eigen::Matrix<double, -1, 1>>(theta_adjoints + s, n)
                                       .dot(Eigen::Map<const Eigen::Matrix<double, -1, 1>>(theta_values + s, n));
                        }
                        //// (alpha.adj() += -res_val * d + res_val.cwiseProduct(res_adj), by chunks)
                        for (long s = 0; s < R; s += rows_of_a_chunk) {
                              const long n = std::min(R - s, rows_of_a_chunk);
                              const Eigen::Map<const Eigen::Matrix<double, -1, 1>> res_val(theta_values + s, n);
                              const Eigen::Map<const Eigen::Matrix<double, -1, 1>> res_adj(theta_adjoints + s, n);
                              Eigen::Map<Eigen::Matrix<double, -1, 1>>(br->adjs + s, n) += -res_val * d + res_val.cwiseProduct(res_adj);
                        }
                        br->close_vari->adj_ = 1.0;
                  });
                  return ::nico::chunked_functions::result_held_over_the_two_stores<Plain>(theta_values, theta_adjoints, R, 1);
            }
      }
      //// (cut LS1: log_softmax of a held column as stock's Overload 2, rev/fun/log_softmax.hpp :97-108, chosen 11:29Z, by
      ////  chunks on softmax's bridge and two stores: theta = (x - max(x)) made first, then res = theta - log(sum(exp(theta)));
      ////  one reverse_pass_callback in softmax's place, stock's one line x.adj += res.adj - res.adj.sum() exp(res.val),
      ////  into br->adjs, then the bridge's node set to 1 so the bridge gives them to x)
      if constexpr (name == ::nico::chunked_var::call::of_log_softmax) {
            ac::operand bridged = src;
            if (src.kind == ac::held_operation && R > 0 && ac::unwrap_broadcast_held_vector(bridged)) {
                  ac::bv_held_bridge* const br = const_cast<ac::bv_held_bridge*>(static_cast<const ac::bv_held_bridge*>(bridged.object));
                  double* const res_values = ac::numbers_kept_for_a_read(R);
                  double* const res_adjoints = ac::numbers_kept_for_a_read(R);
                  std::memset(res_adjoints, 0, static_cast<std::size_t>(R) * sizeof(double));
                  (void)new ac::arena_adjoints_zero_vari(res_adjoints, R);
                  const long rows_of_a_chunk = std::max(1L, ac::chunk_size_of(R));
                  //// (x.val().maxCoeff(), by chunks)
                  double most = br->vals[0];
                  for (long s = 0; s < R; s += rows_of_a_chunk) {
                        const long n = std::min(R - s, rows_of_a_chunk);
                        const double m = Eigen::Map<const Eigen::Array<double, -1, 1>>(br->vals + s, n).maxCoeff();
                        if (m > most) most = m;
                  }
                  //// (theta = x.val() - max, kept, and theta.exp().sum(), by chunks)
                  double total = 0.0;
                  for (long s = 0; s < R; s += rows_of_a_chunk) {
                        const long n = std::min(R - s, rows_of_a_chunk);
                        Eigen::Map<Eigen::Array<double, -1, 1>> theta(res_values + s, n);
                        theta = Eigen::Map<const Eigen::Array<double, -1, 1>>(br->vals + s, n) - most;
                        total += theta.exp().sum();
                  }
                  //// (res = theta - log(the sum), stock's grouping (x - max) - log(sum), by chunks)
                  const double log_of_the_sum = std::log(total);
                  for (long s = 0; s < R; s += rows_of_a_chunk) {
                        const long n = std::min(R - s, rows_of_a_chunk);
                        Eigen::Map<Eigen::Array<double, -1, 1>> res(res_values + s, n);
                        res = res - log_of_the_sum;
                  }
                  stan::math::reverse_pass_callback([res_values, res_adjoints, br, R, rows_of_a_chunk]() {
                        //// (res.adj().sum(), by chunks)
                        double sum_of_the_adjoints = 0.0;
                        for (long s = 0; s < R; s += rows_of_a_chunk) {
                              const long n = std::min(R - s, rows_of_a_chunk);
                              sum_of_the_adjoints += Eigen::Map<const Eigen::Matrix<double, -1, 1>>(res_adjoints + s, n).sum();
                        }
                        //// (x.adj() += res.adj() - (res.adj().sum() * res.val().array().exp()), by chunks)
                        for (long s = 0; s < R; s += rows_of_a_chunk) {
                              const long n = std::min(R - s, rows_of_a_chunk);
                              const Eigen::Map<const Eigen::Array<double, -1, 1>> res_val(res_values + s, n);
                              const Eigen::Map<const Eigen::Array<double, -1, 1>> res_adj(res_adjoints + s, n);
                              Eigen::Map<Eigen::Matrix<double, -1, 1>>(br->adjs + s, n)
                                  += (res_adj - sum_of_the_adjoints * res_val.exp()).matrix();
                        }
                        br->close_vari->adj_ = 1.0;
                  });
                  return ::nico::chunked_functions::result_held_over_the_two_stores<Plain>(res_values, res_adjoints, R, 1);
            }
      }
      //// (cut SF1 (iii): softmax and log_softmax of a parameter's own column of vars (cut_vars), no bridge: its values
      ////  read by chunks into the first store, then softmax's or LS1's lines unchanged on the store; the reverse into each
      ////  var's own adjoint by chunks, its callback made after the parameter's varis so it runs before them. softmax's
      ////  bracket an element at a time, as stock's alpha_arena.adj() += on a column of vars makes it; log_softmax's,
      ////  Overload 2's plain matrix, in packets into a third store of one chunk, then added row by row)
      //// (cut SF2: also a column read from the nuisance block (cut_numbers_with_adjoints), its values in numbers and its
      ////  adjoints in adjoints at the same stride; the block's span zeroed where first written, as
      ////  operand_of_a_rearrangement_of does, before the callback adds into it)
      const bool nico_reads_the_block
          = src.kind == ac::cut_numbers_with_adjoints && src.numbers != nullptr && src.adjoints != nullptr;
      if (((src.kind == ac::cut_vars && src.vars != nullptr) || nico_reads_the_block) && R > 0) {
            const stan::math::var* const xs = nico_reads_the_block ? nullptr : src.vars;
            const double* const block_values = nico_reads_the_block ? src.numbers : nullptr;
            double* const block_adjoints = nico_reads_the_block ? src.adjoints : nullptr;
            const long stride = src.stride;
            if (nico_reads_the_block) ac::zero_the_nuisance_gradient_first_written(block_adjoints, (R - 1) * stride + 1);
            double* const res_values = ac::numbers_kept_for_a_read(R);
            double* const res_adjoints = ac::numbers_kept_for_a_read(R);
            std::memset(res_adjoints, 0, static_cast<std::size_t>(R) * sizeof(double));
            (void)new ac::arena_adjoints_zero_vari(res_adjoints, R);
            const long rows_of_a_chunk = std::max(1L, ac::chunk_size_of(R));
            //// (the values of the column, by chunks, into the first store)
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long n = std::min(R - s, rows_of_a_chunk);
                  if (xs != nullptr) {
                        for (long i = 0; i < n; i++) res_values[s + i] = xs[(s + i) * stride].vi_->val_;
                  } else {
                        for (long i = 0; i < n; i++) res_values[s + i] = block_values[(s + i) * stride];
                  }
            }
            //// (x.val().maxCoeff(), by chunks)
            double most = res_values[0];
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long n = std::min(R - s, rows_of_a_chunk);
                  const double m = Eigen::Map<const Eigen::Array<double, -1, 1>>(res_values + s, n).maxCoeff();
                  if (m > most) most = m;
            }
            if constexpr (name == ::nico::chunked_var::call::of_softmax) {
                  //// (prim softmax: theta = (v - max).exp(), then theta / theta.sum(), by chunks)
                  double total = 0.0;
                  for (long s = 0; s < R; s += rows_of_a_chunk) {
                        const long n = std::min(R - s, rows_of_a_chunk);
                        Eigen::Map<Eigen::Array<double, -1, 1>> e(res_values + s, n);
                        e = (e - most).exp();
                        total += e.sum();
                  }
                  for (long s = 0; s < R; s += rows_of_a_chunk) {
                        const long n = std::min(R - s, rows_of_a_chunk);
                        Eigen::Map<Eigen::Array<double, -1, 1>> e(res_values + s, n);
                        e = e / total;
                  }
                  stan::math::reverse_pass_callback([res_values, res_adjoints, xs, block_adjoints, stride, R, rows_of_a_chunk]() {
                        //// (res_adj.dot(res_val), by chunks)
                        double d = 0.0;
                        for (long s = 0; s < R; s += rows_of_a_chunk) {
                              const long n = std::min(R - s, rows_of_a_chunk);
                              d += Eigen::Map<const Eigen::Matrix<double, -1, 1>>(res_adjoints + s, n)
                                       .dot(Eigen::Map<const Eigen::Matrix<double, -1, 1>>(res_values + s, n));
                        }
                        //// (alpha_arena.adj() += -res_val * d + res_val.cwiseProduct(res_adj), an element at a time, by
                        ////  chunks; cut SF2: into the block's adjoints when the column is read from the block)
                        for (long s = 0; s < R; s += rows_of_a_chunk) {
                              const long n = std::min(R - s, rows_of_a_chunk);
                              for (long i = 0; i < n; i++) {
                                    const double v = res_values[s + i];
                                    if (xs != nullptr) {
                                          xs[(s + i) * stride].vi_->adj_ += -v * d + v * res_adjoints[s + i];
                                    } else {
                                          block_adjoints[(s + i) * stride] += -v * d + v * res_adjoints[s + i];
                                    }
                              }
                        }
                  });
                  return ::nico::chunked_functions::result_held_over_the_two_stores<Plain>(res_values, res_adjoints, R, 1);
            } else {
                  //// (LS1's lines: theta = x.val() - max, kept, and theta.exp().sum(), by chunks)
                  double total = 0.0;
                  for (long s = 0; s < R; s += rows_of_a_chunk) {
                        const long n = std::min(R - s, rows_of_a_chunk);
                        Eigen::Map<Eigen::Array<double, -1, 1>> theta(res_values + s, n);
                        theta = theta - most;
                        total += theta.exp().sum();
                  }
                  //// (res = theta - log(the sum), stock's grouping (x - max) - log(sum), by chunks)
                  const double log_of_the_sum = std::log(total);
                  for (long s = 0; s < R; s += rows_of_a_chunk) {
                        const long n = std::min(R - s, rows_of_a_chunk);
                        Eigen::Map<Eigen::Array<double, -1, 1>> res(res_values + s, n);
                        res = res - log_of_the_sum;
                  }
                  double* const bracket = ac::numbers_kept_for_a_read(rows_of_a_chunk);
                  stan::math::reverse_pass_callback([res_values, res_adjoints, bracket, xs, block_adjoints, stride, R, rows_of_a_chunk]() {
                        //// (res.adj().sum(), by chunks)
                        double sum_of_the_adjoints = 0.0;
                        for (long s = 0; s < R; s += rows_of_a_chunk) {
                              const long n = std::min(R - s, rows_of_a_chunk);
                              sum_of_the_adjoints += Eigen::Map<const Eigen::Matrix<double, -1, 1>>(res_adjoints + s, n).sum();
                        }
                        //// (x.adj() += res.adj() - (res.adj().sum() * res.val().array().exp()): the bracket of each chunk
                        ////  in packets into the third store, then added into each var's adjoint; cut SF2: into the block's
                        ////  adjoints when the column is read from the block)
                        for (long s = 0; s < R; s += rows_of_a_chunk) {
                              const long n = std::min(R - s, rows_of_a_chunk);
                              Eigen::Map<Eigen::Array<double, -1, 1>>(bracket, n)
                                  = Eigen::Map<const Eigen::Array<double, -1, 1>>(res_adjoints + s, n)
                                    - sum_of_the_adjoints * Eigen::Map<const Eigen::Array<double, -1, 1>>(res_values + s, n).exp();
                              if (xs != nullptr) {
                                    for (long i = 0; i < n; i++) xs[(s + i) * stride].vi_->adj_ += bracket[i];
                              } else {
                                    for (long i = 0; i < n; i++) block_adjoints[(s + i) * stride] += bracket[i];
                              }
                        }
                  });
                  return ::nico::chunked_functions::result_held_over_the_two_stores<Plain>(res_values, res_adjoints, R, 1);
            }
      }
      ::nico::auto_chunking::never_run_unchunked(name == ::nico::chunked_var::call::of_softmax
                                                     ? "softmax of a held column (cut SF1: its own body needs a two-pass reverse)"
                                                     : "log_softmax of a held column (cut SF1: its own body needs a two-pass reverse)",
                                                 R);
#if 0
      ac::var_vector col_v;
      if (src.kind == ac::held_operation) {
            const std::uintptr_t op_num = static_cast<std::uintptr_t>(src.operation + 1);
            ac::operation_is_shared(op_num);
            ac::storage_of(col_v).nico_hold(op_num, R);
      } else {
            const long kop = ac::connect_two_operands(src, ac::operand(), R, false);
            const std::uintptr_t op_num = static_cast<std::uintptr_t>(kop + 1);
            ac::operation_is_shared(op_num);
            ac::storage_of(col_v).nico_hold(op_num, R);
      }
      const stan::math::var lse = stan::math::log_sum_exp(col_v);
      const ac::var_vector log_sm = stan::math::subtract(col_v, lse);
      if constexpr (name == ::nico::chunked_var::call::of_softmax) {
            return stan::math::exp(log_sm);
      } else if constexpr (std::is_same<Plain, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
            return stan::math::transpose(log_sm);
      } else if constexpr (std::is_same<Plain, std::vector<stan::math::var_value<double>>>::value) {
            const auto& st = ac::storage_of(log_sm);
            if (st.nico_holds_an_operation()) {
                  return ac::held_array(st.nico_operation(), R);
            }
            return stan::math::to_array_1d(log_sm);
      } else {
            return log_sm;
      }
#endif

}

//// Matrix prod(M) on tall/wide var_matrix (K <= 50)
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_held_matrix_prod : std::false_type {};
template <typename M>
struct call_is_held_matrix_prod<stan::math::var, ::nico::chunked_var::call::of_prod, M>
    : std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix> {};

template <typename M>
inline bool held_matrix_prod_is_taken(const M& m) {

      return held_matrix_reduction_is_taken<::nico::chunked_var::call::of_sum>(m);

}

template <typename M>
inline stan::math::var held_matrix_prod_taken(const M& m) {

      namespace ac = ::nico::auto_chunking;
      const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(m);
      const long R = m.rows();
      const long C = m.cols();
      const bool by_row = st.nico_in_rows()
          ? ac::rows_are_cut(C)
          : (!st.nico_in_columns()
             && ((ac::rows_are_cut(C) && C > R)
                 || (!ac::rows_are_cut(R) && ac::rows_are_cut(C))));
      const long K = by_row ? R : C;
      const long L = by_row ? C : R;
      stan::math::var total(1.0);
      for (long i = 0; i < K; i++) {
            ac::operand s = ac::matrix_slice(m, i, by_row);
            if (s.kind == ac::held_operation) {
                  ac::operation_is_shared(static_cast<std::uintptr_t>(s.operation + 1));
                  ac::bind_a_read_of_the_nuisance_block(s);
            }
            const long k = ac::next_operation();
            ac::operation& op = ac::state_of_this_thread().pool[k];
            op.name = static_cast<int>(::nico::chunked_var::call::of_prod);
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
            op.operands[0] = s;
            op.R = L;
            op.one_piece = !ac::rows_are_cut(L);
            op.whole = nullptr;
            op.part = nullptr;
            const long sm = ac::kernel_of<::nico::chunked_var::call::of_prod>::choose(op);
            ac::size_the_workspace(op, sm, 0);
            const double seed = ac::seed_of_the_last_gradient(op);
            total *= ac::value_of_a_closing(k, seed);
      }
      return total;

}

//// Matrix dot_product(A, B), squared_distance(A, B), distance(A, B) (K <= 50)
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_held_matrix_pair_reduction : std::false_type {};
template <typename A, typename B>
struct call_is_held_matrix_pair_reduction<stan::math::var, ::nico::chunked_var::call::of_dot_product, A, B>
    : std::integral_constant<bool, matrix_operand_is_any_matrix<A>::value
                                       && matrix_operand_is_any_matrix<B>::value
                                       && (matrix_operand_is_a_matrix<A>::value
                                           || matrix_operand_is_a_matrix<B>::value)> {};
template <typename A, typename B>
struct call_is_held_matrix_pair_reduction<stan::math::var, ::nico::chunked_var::call::of_squared_distance, A, B>
    : std::integral_constant<bool, matrix_operand_is_any_matrix<A>::value
                                       && matrix_operand_is_any_matrix<B>::value
                                       && (matrix_operand_is_a_matrix<A>::value
                                           || matrix_operand_is_a_matrix<B>::value)> {};
template <typename A, typename B>
struct call_is_held_matrix_pair_reduction<stan::math::var, ::nico::chunked_var::call::of_distance, A, B>
    : std::integral_constant<bool, matrix_operand_is_any_matrix<A>::value
                                       && matrix_operand_is_any_matrix<B>::value
                                       && (matrix_operand_is_a_matrix<A>::value
                                           || matrix_operand_is_a_matrix<B>::value)> {};

template <typename A, typename B>
inline bool held_matrix_pair_reduction_is_taken(const A& a, const B& b) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs() || !ac::chunking_is_on()) {
            return false;
      }
      if (!matrix_operand_is_not_gp(a) || !matrix_operand_is_not_gp(b)) return false;
      const long R = a.rows();
      const long C = a.cols();
      if (R <= 0 || C <= 0 || b.rows() != R || b.cols() != C) return false;
      if (!ac::bigger_than_min_of_50_and_chunk_size(R * C) && !matrix_operand_is_actually_held(a) && !matrix_operand_is_actually_held(b)) {
            return false;
      }
      const bool any_row_held = held_mat_in_rows(a) || held_mat_in_rows(b);
      const bool any_col_held = held_mat_in_cols(a) || held_mat_in_cols(b);
      if (any_row_held && any_col_held) return false;
      return true;

}

template <::nico::chunked_var::call name, typename A, typename B>
inline stan::math::var held_matrix_pair_reduction_taken(const A& a, const B& b) {

      namespace ac = ::nico::auto_chunking;
      const long R = a.rows();
      const long C = a.cols();
      const bool any_row_held = held_mat_in_rows(a) || held_mat_in_rows(b);
      const bool any_col_held = held_mat_in_cols(a) || held_mat_in_cols(b);
      const bool by_row = any_row_held
          ? ac::rows_are_cut(C)
          : (!any_col_held
             && ((ac::rows_are_cut(C) && C > R)
                 || (!ac::rows_are_cut(R) && ac::rows_are_cut(C))));
      const long K = by_row ? R : C;
      const long L = by_row ? C : R;
      stan::math::var total(0.0);
      for (long i = 0; i < K; i++) {
            ac::operand sa = held_matrix_slice_any(a, i, by_row);
            ac::operand sb = held_matrix_slice_any(b, i, by_row);
            if (sa.kind == ac::held_operation) {
                  ac::operation_is_shared(static_cast<std::uintptr_t>(sa.operation + 1));
                  ac::bind_a_read_of_the_nuisance_block(sa);
            }
            if (sb.kind == ac::held_operation) {
                  ac::operation_is_shared(static_cast<std::uintptr_t>(sb.operation + 1));
                  ac::bind_a_read_of_the_nuisance_block(sb);
            }
            if constexpr (name == ::nico::chunked_var::call::of_dot_product) {
                  total += held_dot_operands(sa, sb, L);
            } else {
                  const long k = ac::next_operation();
                  ac::operation& op = ac::state_of_this_thread().pool[k];
                  op.name = static_cast<int>(::nico::chunked_var::call::of_squared_distance);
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
                  op.operands[0] = sa;
                  op.operands[1] = sb;
                  op.R = L;
                  op.one_piece = !ac::rows_are_cut(L);
                  op.whole = nullptr;
                  op.part = nullptr;
                  const long sm = ac::kernel_of<::nico::chunked_var::call::of_squared_distance>::choose(op);
                  ac::size_the_workspace(op, sm, 0);
                  const double seed = ac::seed_of_the_last_gradient(op);
                  total += ac::value_of_a_closing(k, seed);
            }
      }
      if constexpr (name == ::nico::chunked_var::call::of_distance) return stan::math::sqrt(total);
      else return total;

}

//// Deferred 3-arg rep_matrix(var_scalar, R, C)
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_held_rep_matrix_scalar : std::false_type {};
template <typename T, typename R_t, typename C_t>
struct call_is_held_rep_matrix_scalar<::nico::auto_chunking::var_matrix, ::nico::chunked_var::call::of_rep_matrix, T, R_t, C_t>
    : std::integral_constant<bool, std::is_same<std::decay_t<T>, stan::math::var>::value
                                       && std::is_integral<std::decay_t<R_t>>::value
                                       && std::is_integral<std::decay_t<C_t>>::value> {};

template <typename T, typename R_t, typename C_t>
inline bool held_rep_matrix_scalar_is_taken(const T&, const R_t r_in, const C_t c_in) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs() || !ac::chunking_is_on()) {
            return false;
      }
      const long R = static_cast<long>(r_in);
      const long C = static_cast<long>(c_in);
      if (R <= 0 || C <= 0) return false;
      return ac::bigger_than_min_of_50_and_chunk_size(R * C);

}

template <typename T, typename R_t, typename C_t>
inline ::nico::auto_chunking::var_matrix held_rep_matrix_scalar_taken(const T& x,
                                                                        const R_t r_in,
                                                                        const C_t c_in) {

      namespace ac = ::nico::auto_chunking;
      stan::math::check_nonnegative("rep_matrix", "rows", r_in);
      stan::math::check_nonnegative("rep_matrix", "cols", c_in);
      const long R = static_cast<long>(r_in);
      const long C = static_cast<long>(c_in);
      const bool by_row = ac::rows_are_cut(C) && C > R;
      const long L = by_row ? C : R;
      const long K = by_row ? R : C;
      const long k = ac::next_operation();
      ac::operation& op = ac::state_of_this_thread().pool[k];
      op.name = static_cast<int>(::nico::chunked_var::call::of_rep_matrix);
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
      (void)ac::bind(op.operands[0], x);
      op.R = L;
      op.one_piece = false;
      op.whole = nullptr;
      op.part = nullptr;
      op.scratch_columns = 0;
      op.forward = &ac::kernel_of_rep_scalar::forward;
      op.reverse = &ac::kernel_of_rep_scalar::reverse;
      op.replay = &ac::kernel_of_rep_scalar::replay;
      op.replay_at_rows = &ac::kernel_of_rep_scalar::replay_at_rows;
      op.replay_at_rows_of = op.replay;
      ac::size_the_workspace(op, 0, 0);
      const std::uintptr_t op_num = static_cast<std::uintptr_t>(k + 1);
      if (K > 1) ac::operation_is_shared(op_num);
      ac::var_matrix out;
      auto& storage = reinterpret_cast<ac::var_matrix_storage&>(out);
      if (by_row) {
            storage.nico_wait_in_rows(R, C);
            for (long i = 0; i < R; i++) storage.nico_hold_the_row(i, op_num);
      } else {
            storage.nico_wait(R, C);
            for (long j = 0; j < C; j++) storage.nico_hold_the_column(j, op_num);
      }
      return out;

}

//// Non-GP diagonal(M) and add_diag(M, d) on tall/wide held var_matrix (min(R, C) <= 50)
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_held_diagonal : std::false_type {};
template <typename M>
struct call_is_held_diagonal<::nico::auto_chunking::var_vector, ::nico::chunked_var::call::of_diagonal, M>
    : std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix> {};

template <typename M>
inline bool held_diagonal_is_taken(const M& m) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs() || !ac::chunking_is_on()) {
            return false;
      }
      const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(m);
      if (ac::is_gp_tagged_storage(st) || (!st.nico_in_columns() && !st.nico_in_rows())) return false;
      const long D = std::min<long>(m.rows(), m.cols());
      return D > 0;

}

template <typename M>
inline ::nico::auto_chunking::var_vector held_diagonal_taken(const M& m) {

      namespace ac = ::nico::auto_chunking;
      const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(m);
      const long D = std::min<long>(m.rows(), m.cols());
      const bool in_rows = st.nico_in_rows();
      if (ac::bigger_than_min_of_50_and_chunk_size(D)) {
            ac::var_vector out;
            ac::storage_of(out).nico_wait(D);
            long k_ov = -1;
            if (ac::written_elements_overlay* const ov = ac::acquire_written_overlay(out, k_ov)) {
                  for (long i = 0; i < D; i++) {
                        const ac::operand slice_op = ac::matrix_slice(m, i, in_rows);
                        const ac::operand e = ac::select_a_feature(slice_op, i);
                        if (e.kind == ac::one_number) {
                              ac::written_overlay_set_scalar(*ov, i, e.number);
                        } else if (e.kind == ac::one_var && e.node != nullptr) {
                              ac::written_overlay_set_scalar(*ov, i, stan::math::var(e.node));
                        } else if (in_rows) {
                              stan::math::var_value<double> el;
                              if (ac::element_of_a_matrix_held_in_rows(m, i, i, el)) {
                                    ac::written_overlay_set_scalar(*ov, i, el);
                              } else {
                                    ac::written_overlay_set_scalar(*ov, i, m.coeff(i, i));
                              }
                        } else {
                              const ac::var_vector col = ac::column_of_a_matrix(m, i);
                              ac::written_overlay_set_scalar(*ov, i, ac::element_of_a_held_vector(col, i));
                        }
                  }
                  ov->all_written = true;
                  return out;
            }
      }
      ac::var_vector out(D);
      for (long i = 0; i < D; i++) {
            const ac::operand slice_op = ac::matrix_slice(m, i, in_rows);
            const ac::operand e = ac::select_a_feature(slice_op, i);
            if (e.kind == ac::one_number) {
                  out.coeffRef(i) = stan::math::var(e.number);
            } else if (e.kind == ac::one_var && e.node != nullptr) {
                  out.coeffRef(i) = stan::math::var(e.node);
            } else if (in_rows) {
                  stan::math::var_value<double> el;
                  if (ac::element_of_a_matrix_held_in_rows(m, i, i, el)) {
                        out.coeffRef(i) = el;
                  } else {
                        out.coeffRef(i) = m.coeff(i, i);
                  }
            } else {
                  const ac::var_vector col = ac::column_of_a_matrix(m, i);
                  out.coeffRef(i) = ac::element_of_a_held_vector(col, i);
            }
      }
      return out;

}

template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_held_add_diag : std::false_type {};
template <typename M, typename D_t>
struct call_is_held_add_diag<::nico::auto_chunking::var_matrix, ::nico::chunked_var::call::of_add_diag, M, D_t>
    : std::integral_constant<bool,
          std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix>::value
          && (stan::is_stan_scalar<std::decay_t<D_t>>::value
              || stan::is_eigen_vector<std::decay_t<D_t>>::value)> {};

template <typename M, typename D_t>
inline bool held_add_diag_is_taken(const M& m, const D_t& d) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs() || !ac::chunking_is_on()) {
            return false;
      }
      const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(m);
      if (ac::is_gp_tagged_storage(st) || (!st.nico_in_columns() && !st.nico_in_rows())) return false;
      const long R = m.rows();
      const long C = m.cols();
      const long D = std::min<long>(R, C);
      if (D <= 0) return false;
      if constexpr (stan::is_eigen_vector<std::decay_t<D_t>>::value) {
            if (static_cast<long>(d.size()) != D) return false;
            using Dd = std::decay_t<D_t>;
            if constexpr (std::is_same<Dd, ac::var_vector>::value) {
                  if (ac::storage_of(d).nico_holds_an_operation()) return false;
            } else if constexpr (std::is_same<Dd, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
                  using row_st = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
                  if (reinterpret_cast<const row_st&>(d).nico_holds_an_operation()) return false;
            }
      }
      if (::nico::auto_chunking::is_gp_tagged_storage(st)) {
            const long gp_idx = ::nico::auto_chunking::gp_matrix_slot_index(
                st,
                R,
                C);
            if (gp_idx < 0) {
                  return false;
            }
            const ::nico::auto_chunking::gp_slot_kind gp_k
                = ::nico::auto_chunking::gp_chol_state()
                      .slots[static_cast<std::size_t>(gp_idx)]
                      .kind;
            return (gp_k == ::nico::auto_chunking::gp_slot_cov
                    || gp_k == ::nico::auto_chunking::gp_slot_chol)
                   && ::nico::auto_chunking::rows_are_cut(R);
      }
      if (st.nico_in_columns()) {
            return ::nico::auto_chunking::rows_are_cut(R);
      }
      return ::nico::auto_chunking::rows_are_cut(C);

}

template <typename M, typename D_t>
inline ::nico::auto_chunking::var_matrix held_add_diag_taken(const M& m, const D_t& d) {

      namespace ac = ::nico::auto_chunking;
      const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(m);
      const long R = m.rows();
      const long C = m.cols();
      const long D = std::min<long>(R, C);
      ac::var_matrix out;
      auto& sout = reinterpret_cast<ac::var_matrix_storage&>(out);
      auto diag_val = [&](const long i) {
            if constexpr (stan::is_stan_scalar<std::decay_t<D_t>>::value) {
                  return d;
            } else {
                  return d.coeff(i);
            }
      };
      if (st.nico_in_columns()) {
            sout.nico_wait(R, C);
            for (long j = 0; j < C; j++) {
                  ac::var_vector col = ac::column_of_a_matrix(m, j);
                  if (j < D) {
                        const ac::operand col_op = ac::matrix_slice(m, j, false);
                        const ac::operand cur_op = ac::select_a_feature(col_op, j);
                        if (cur_op.kind == ac::one_number) {
                              ac::write_an_element(col, cur_op.number + diag_val(j), j);
                        } else if (cur_op.kind == ac::one_var && cur_op.node != nullptr) {
                              const stan::math::var updated = stan::math::var(cur_op.node) + diag_val(j);
                              ac::write_an_element(col, updated, j);
                        } else {
                              const stan::math::var cur = ac::element_of_a_held_vector(col, j);
                              const stan::math::var updated = cur + diag_val(j);
                              ac::write_an_element(col, updated, j);
                        }
                  }
                  const std::uintptr_t op_out = ac::storage_of(col).nico_operation();
                  ac::operation_is_shared(op_out);
                  sout.nico_hold_the_column(j, op_out);
            }
            return out;
      }
      sout.nico_wait_in_rows(R, C);
      using row_storage = Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>;
      for (long i = 0; i < R; i++) {
            Eigen::Matrix<stan::math::var, 1, -1> row = ac::row_of_a_matrix(m, i);
            if (i < D) {
                  const ac::operand row_op = ac::matrix_slice(m, i, true);
                  const ac::operand cur_op = ac::select_a_feature(row_op, i);
                  if (cur_op.kind == ac::one_number) {
                        ac::write_an_element(row, cur_op.number + diag_val(i), i);
                  } else if (cur_op.kind == ac::one_var && cur_op.node != nullptr) {
                        const stan::math::var updated = stan::math::var(cur_op.node) + diag_val(i);
                        ac::write_an_element(row, updated, i);
                  } else {
                        stan::math::var_value<double> cur;
                        if (!ac::element_of_a_matrix_held_in_rows(m, i, i, cur)) cur = m.coeff(i, i);
                        const stan::math::var updated = cur + diag_val(i);
                        ac::write_an_element(row, updated, i);
                  }
            }
            const std::uintptr_t op_out = reinterpret_cast<const row_storage&>(row).nico_operation();
            ac::operation_is_shared(op_out);
            sout.nico_hold_the_row(i, op_out);
      }
      return out;

}

//// Deferred unary plus (+x), matrix trace(M), and chunked quantile(v, p)
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_held_unary_plus : std::false_type {};
template <typename Plain, typename X>
struct call_is_held_unary_plus<Plain, ::nico::chunked_var::call::of_plus, X>
    : std::integral_constant<bool,
                             std::is_same<Plain, std::decay_t<X>>::value
                                 && (::nico::auto_chunking::is_a_1d_var_container<X>::value
                                     || std::is_same<std::decay_t<X>, ::nico::auto_chunking::var_matrix>::value)> {};

template <typename X>
inline bool held_unary_plus_is_taken(const X& x) {

      namespace ac = ::nico::auto_chunking;
      if (!ac::more_than_one_chunk() || ac::state_of_this_thread().inside != 0
          || !ac::evaluation_runs()) {
            return false;
      }
      if constexpr (std::is_same<std::decay_t<X>, ac::var_matrix>::value) {
            const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(x);
            return !ac::is_gp_tagged_storage(st) && (st.nico_in_columns() || st.nico_in_rows());
      } else if constexpr (std::is_same<std::decay_t<X>, std::vector<stan::math::var>>::value) {
            return ac::is_a_held_array(x);
      } else {
            return ac::vector_has_a_connection(x);
      }

}

template <typename Plain, typename X>
inline Plain held_unary_plus_taken(const X& x) {

      return x;

}

template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_held_trace : std::false_type {};
template <typename M>
struct call_is_held_trace<stan::math::var, ::nico::chunked_var::call::of_trace, M>
    : std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix> {};

template <typename M>
inline bool held_trace_is_taken(const M& m) {

      namespace ac = ::nico::auto_chunking;
      if (!ac::more_than_one_chunk() || ac::state_of_this_thread().inside != 0
          || !ac::evaluation_runs()) {
            return false;
      }
      const ::nico::auto_chunking::var_matrix_storage& st
          = reinterpret_cast<const ::nico::auto_chunking::var_matrix_storage&>(m);
      if (::nico::auto_chunking::is_gp_tagged_storage(st)) {
            const long slot_idx = ::nico::auto_chunking::gp_matrix_slot_index(
                st,
                m.rows(),
                m.cols());
            if (slot_idx < 0) {
                  return false;
            }
            const ::nico::auto_chunking::gp_slot_kind slot_kind
                = ::nico::auto_chunking::gp_chol_state()
                      .slots[static_cast<std::size_t>(slot_idx)]
                      .kind;
            return slot_kind == ::nico::auto_chunking::gp_slot_cov
                   || slot_kind == ::nico::auto_chunking::gp_slot_chol;
      }
      const long R = m.rows();
      const long C = m.cols();
      const long D = std::min<long>(
          R,
          C);
      if (D < 1) {
            return false;
      }
      return (st.nico_in_columns() && ::nico::auto_chunking::rows_are_cut(R))
             || (st.nico_in_rows() && ::nico::auto_chunking::rows_are_cut(C));

}

template <typename M>
inline stan::math::var_value<double> held_trace_taken(const M& m) {

      const ::nico::auto_chunking::var_matrix_storage& st
          = reinterpret_cast<const ::nico::auto_chunking::var_matrix_storage&>(m);
      if (::nico::auto_chunking::is_gp_tagged_storage(st)) {
            const long slot_idx = ::nico::auto_chunking::gp_matrix_slot_index(
                st,
                m.rows(),
                m.cols());
            if (slot_idx >= 0) {
                  ::nico::auto_chunking::gp_matrix_slot& slot
                      = ::nico::auto_chunking::gp_chol_state()
                            .slots[static_cast<std::size_t>(slot_idx)];
                  const long N = slot.N;
                  double sum_diag = 0.0;
                  if (slot.kind == ::nico::auto_chunking::gp_slot_cov) {
                        slot.readers_of_the_covariance += 1;
                        if (slot.has_diag_vec) {
                              for (long j = 0; j < N; j++) {
                                    sum_diag += slot.diag_vec.coeff(j);
                              }
                        } else {
                              sum_diag = static_cast<double>(N) * slot.diag_val;
                        }
                        return stan::math::var_value<double>(
                            new ::nico::auto_chunking::gp_slot_trace_vari(
                                slot_idx,
                                sum_diag));
                  } else if (slot.kind == ::nico::auto_chunking::gp_slot_chol) {
                        if (slot.lr_rank > 0 && slot.lr_d != nullptr) {
                              for (long j = 0; j < N; j++) {
                                    sum_diag += slot.lr_d[j];
                              }
                        } else if (slot.tiled_L_ready) {
                              const long B = slot.tile_B;
                              const long T = slot.tile_T;
                              const long B2 = B * B;
                              const double* const lbase = slot.L_tiles.data();
                              for (long tk = 0; tk < T; tk++) {
                                    const long k0 = tk * B;
                                    const long bk = (B < (N - k0)) ? B : (N - k0);
                                    const double* const tptr = lbase + ::nico::auto_chunking::gp_tile_index(tk, tk) * B2;
                                    for (long c = 0; c < bk; c++) sum_diag += tptr[c + c * bk];
                              }
                        } else {
                              for (long j = 0; j < N; j++) {
                                    sum_diag += slot.mat.coeff(j, j);
                              }
                        }
                        return stan::math::var_value<double>(
                            new ::nico::auto_chunking::gp_slot_trace_vari(
                                slot_idx,
                                sum_diag));
                  }
            }
      }
      const long D = std::min<long>(
          m.rows(),
          m.cols());
      stan::math::var_value<double> total(0.0);
      if (st.nico_in_columns()) {
            for (long i = 0; i < D; i++) {
                  const Eigen::Matrix<stan::math::var_value<double>, -1, 1> col
                      = ::nico::auto_chunking::column_of_a_matrix(
                          m,
                          i);
                  total += ::nico::auto_chunking::element_of_a_held_vector(
                      col,
                      i);
            }
            return total;
      }
      for (long i = 0; i < D; i++) {
            stan::math::var_value<double> elem;
            if (!::nico::auto_chunking::element_of_a_matrix_held_in_rows(
                    m,
                    i,
                    i,
                    elem)) {
                  elem = m.coeff(
                      i,
                      i);
            }
            total += elem;
      }
      return total;

}

template <typename T>
struct held_is_double_1d_probs
    : std::integral_constant<bool,
                             std::is_same<std::decay_t<T>, std::vector<double>>::value
                                 || std::is_same<std::decay_t<T>, Eigen::Matrix<double, -1, 1>>::value
                                 || std::is_same<std::decay_t<T>, Eigen::Matrix<double, 1, -1>>::value> {};

template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_held_quantile : std::false_type {};
template <typename V, typename P_t>
struct call_is_held_quantile<stan::math::var, ::nico::chunked_var::call::of_quantile, V, P_t>
    : std::integral_constant<bool,
                             ::nico::auto_chunking::is_a_1d_var_container<V>::value
                                 && std::is_arithmetic<std::decay_t<P_t>>::value> {};
template <typename V, typename P_t>
struct call_is_held_quantile<std::vector<stan::math::var>, ::nico::chunked_var::call::of_quantile, V, P_t>
    : std::integral_constant<bool,
                             ::nico::auto_chunking::is_a_1d_var_container<V>::value
                                 && held_is_double_1d_probs<P_t>::value> {};

template <typename V, typename P_t>
inline bool held_quantile_is_taken(const V& v, const P_t& p) {

      namespace ac = ::nico::auto_chunking;
      if (!ac::more_than_one_chunk() || ac::state_of_this_thread().inside != 0
          || !ac::evaluation_runs()) {
            return false;
      }
      (void)p;
      return held_sort_is_taken(v);

}

inline stan::math::var held_quantile_at_sorted(const ::nico::auto_chunking::var_vector& sorted,
                                                 const double prob) {

      namespace ac = ::nico::auto_chunking;
      stan::math::check_bounded("quantile", "p", prob, 0.0, 1.0);
      const long N = static_cast<long>(sorted.size());
      if (N == 1) return ac::element_of_a_held_vector(sorted, 0);
      const double M = static_cast<double>(N - 1) * prob;
      const long lo = static_cast<long>(std::floor(M));
      const long hi = static_cast<long>(std::ceil(M));
      if (lo == hi) return ac::element_of_a_held_vector(sorted, lo);
      const double alpha = M - static_cast<double>(lo);
      const stan::math::var vlo = ac::element_of_a_held_vector(sorted, lo);
      const stan::math::var vhi = ac::element_of_a_held_vector(sorted, hi);
      return vlo + alpha * (vhi - vlo);

}

template <typename Plain, typename V, typename P_t>
inline Plain held_quantile_taken(const V& v, const P_t& p) {

      namespace ac = ::nico::auto_chunking;
      stan::math::check_nonzero_size("quantile", "v", v);
      const ac::var_vector sorted = held_sort_taken<ac::var_vector, ::nico::chunked_var::call::of_sort_asc>(v);
      if constexpr (std::is_arithmetic<std::decay_t<P_t>>::value) {
            return held_quantile_at_sorted(sorted, static_cast<double>(p));
      } else {
            const std::size_t K = static_cast<std::size_t>(p.size());
            if (ac::bigger_than_min_of_50_and_chunk_size(static_cast<long>(K))) {
                  ac::var_vector tmp;
                  ac::storage_of(tmp).nico_wait(static_cast<Eigen::Index>(K));
                  long k_ov = -1;
                  if (ac::written_elements_overlay* const ov = ac::acquire_written_overlay(tmp, k_ov)) {
                        for (std::size_t i = 0; i < K; i++) {
                              double pi = 0.0;
                              if constexpr (std::is_same<std::decay_t<P_t>, std::vector<double>>::value) {
                                    pi = p[i];
                              } else {
                                    pi = p.coeff(static_cast<Eigen::Index>(i));
                              }
                              ac::written_overlay_set_scalar(
                                  *ov, static_cast<long>(i), held_quantile_at_sorted(sorted, pi));
                        }
                        ov->all_written = true;
                        ac::operation_is_shared(static_cast<std::uintptr_t>(k_ov + 1));
                        return ac::make_a_held_op_array(
                            static_cast<std::uintptr_t>(k_ov + 1), static_cast<long>(K));
                  }
            }
            //// (K quantiles as a std::vector of their own vars is a container made during sampling, whatever its size:
            ////  stopped by name whenever the route gets past its held overlay)
            ac::never_run_unchunked("quantile of a held vector (K quantiles made as their own vars)",
                                    static_cast<long>(K));
            // std::vector<stan::math::var> out(K);
            // for (std::size_t i = 0; i < K; i++) {
            //       double pi = 0.0;
            //       if constexpr (std::is_same<std::decay_t<P_t>, std::vector<double>>::value) {
            //             pi = p[i];
            //       } else {
            //             pi = p.coeff(static_cast<Eigen::Index>(i));
            //       }
            //       out[i] = held_quantile_at_sorted(sorted, pi);
            // }
            // return out;
            return {};
      }

}

//// Deferred chunked triangular solves (mdivide_right_tri_low and non-GP mdivide_left_tri_low)
inline long held_connect_sub_or_div(const ::nico::auto_chunking::operand& lhs,
                                      const ::nico::auto_chunking::operand& rhs,
                                      const long rows,
                                      const bool is_div) {

      namespace ac = ::nico::auto_chunking;
      const long k = ac::connect_two_operands(lhs, rhs, rows, false);
      ac::operation& op = ac::state_of_this_thread().pool[k];
      if (is_div) {
            op.name = static_cast<int>(::nico::chunked_var::call::of_divide);
            ac::kernel_of_two_operands<ac::values_of_quotient_of_two>::choose(op);
            op.replay = &ac::replay_of_two_operands<::nico::chunked_var::call::of_divide>;
      } else {
            op.name = static_cast<int>(::nico::chunked_var::call::of_subtract);
            ac::kernel_of_two_operands<ac::values_of_difference_of_two>::choose(op);
            op.replay = &ac::replay_of_two_operands<::nico::chunked_var::call::of_subtract>;
      }
      return k;

}

template <typename LMat>
inline void held_bind_tri_entry(::nico::auto_chunking::operand& out,
                                  const LMat& L,
                                  const long r,
                                  const long c) {

      namespace ac = ::nico::auto_chunking;
      out = ac::operand();
      if constexpr (held_is_double_eigen<LMat>::value) {
            out.kind = ac::one_number;
            out.number = L.coeff(r, c);
            out.rows = 1;
      } else {
            const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(L);
            stan::math::var val;
            if (st.nico_in_columns()) {
                  const ac::var_vector col = ac::column_of_a_matrix(L, c);
                  val = ac::element_of_a_held_vector(col, r);
            } else if (st.nico_in_rows()) {
                  if (!ac::element_of_a_matrix_held_in_rows(L, r, c, val)) val = L.coeff(r, c);
            } else {
                  val = L.coeff(r, c);
            }
            (void)ac::bind(out, val);
            out.object = nullptr;
      }

}

template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_held_mdivide_right_tri_low : std::false_type {};
template <typename B, typename L>
struct call_is_held_mdivide_right_tri_low<
    ::nico::auto_chunking::var_matrix, ::nico::chunked_var::call::of_mdivide_right_tri_low, B, L>
    : std::integral_constant<bool,
                             (std::is_same<std::decay_t<B>, ::nico::auto_chunking::var_matrix>::value
                              || held_is_double_eigen<B>::value)
                                 && (std::is_same<std::decay_t<L>, ::nico::auto_chunking::var_matrix>::value
                                     || held_is_double_eigen<L>::value)
                                 && (std::is_same<std::decay_t<B>, ::nico::auto_chunking::var_matrix>::value
                                     || std::is_same<std::decay_t<L>, ::nico::auto_chunking::var_matrix>::value)> {};

template <typename B, typename L>
inline bool held_mdivide_right_tri_low_is_taken(const B& b,
                                                  const L& L_mat) {

      namespace ac = ::nico::auto_chunking;
      if (!ac::more_than_one_chunk() || ac::state_of_this_thread().inside != 0
          || !ac::evaluation_runs()) {
            return false;
      }
      const long R = static_cast<long>(b.rows());
      const long K = static_cast<long>(b.cols());
      if (L_mat.rows() != K || L_mat.cols() != K || !ac::rows_are_cut(R)
          || K < 1 || K >= R) {
            return false;
      }
      if (!ac::bigger_than_min_of_50_and_chunk_size(R * K) && !product_operand_is_held_storage(b) && !product_operand_is_held_storage(L_mat)) {
            return false;
      }
      if constexpr (std::is_same<std::decay_t<B>, ac::var_matrix>::value) {
            const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(b);
            if (ac::is_gp_tagged_storage(st) || st.nico_in_rows()) return false;
      }
      if constexpr (std::is_same<std::decay_t<L>, ac::var_matrix>::value) {
            const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(L_mat);
            if (ac::is_gp_tagged_storage(st)) return false;
      }
      return true;

}

template <typename B, typename L>
inline ::nico::auto_chunking::var_matrix held_mdivide_right_tri_low_taken(const B& b,
                                                                           const L& L_mat) {

      namespace ac = ::nico::auto_chunking;
      stan::math::check_square("mdivide_right_tri_low", "A", L_mat);
      stan::math::check_multiplicable("mdivide_right_tri_low", "b", b, "A", L_mat);
      const long R = static_cast<long>(b.rows());
      const long K = static_cast<long>(b.cols());
      ac::var_matrix result;
      auto& rst = reinterpret_cast<ac::var_matrix_storage&>(result);
      rst.nico_wait(R, K);
      long* const solved_ops = static_cast<long*>(
          ac::bytes_on_the_arena(static_cast<std::size_t>(K) * sizeof(long)));
      for (long j = K - 1; j >= 0; j--) {
            ac::operand rhs;
            (void)held_bind_tall_col(rhs, b, j);
            ac::operand numer = rhs;
            const long cnt = (K - 1) - j;
            if (cnt > 0) {
                  auto get_col = [&](const long idx) -> ac::operand {
                        const long h = j + 1 + idx;
                        ac::operand c;
                        c.kind = ac::held_operation;
                        c.rows = R;
                        c.operation = solved_ops[h];
                        ac::operation_is_shared(static_cast<std::uintptr_t>(solved_ops[h] + 1));
                        return c;
                  };
                  auto get_val = [&](const long idx) -> ac::operand {
                        const long h = j + 1 + idx;
                        ac::operand v;
                        held_bind_tri_entry(v, L_mat, h, j);
                        return v;
                  };
                  const long dot_op = held_connect_linear_comb_blocked(get_col, get_val, cnt, R);
                  ac::operand dot_operand;
                  dot_operand.kind = ac::held_operation;
                  dot_operand.rows = R;
                  dot_operand.operation = dot_op;
                  const long sub_op = held_connect_sub_or_div(rhs, dot_operand, R, false);
                  numer = ac::operand();
                  numer.kind = ac::held_operation;
                  numer.rows = R;
                  numer.operation = sub_op;
            }
            ac::operand diag_entry;
            held_bind_tri_entry(diag_entry, L_mat, j, j);
            const long xj_op = held_connect_sub_or_div(numer, diag_entry, R, true);
            solved_ops[j] = xj_op;
            rst.nico_hold_the_column(j, static_cast<std::uintptr_t>(xj_op + 1));
      }
      return result;

}

template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_held_mdivide_left_tri_low_wide : std::false_type {};
template <typename L, typename B>
struct call_is_held_mdivide_left_tri_low_wide<
    ::nico::auto_chunking::var_matrix, ::nico::chunked_var::call::of_mdivide_left_tri_low, L, B>
    : std::integral_constant<bool,
                             (std::is_same<std::decay_t<L>, ::nico::auto_chunking::var_matrix>::value
                              || held_is_double_eigen<L>::value)
                                 && (std::is_same<std::decay_t<B>, ::nico::auto_chunking::var_matrix>::value
                                     || held_is_double_eigen<B>::value)
                                 && (std::is_same<std::decay_t<L>, ::nico::auto_chunking::var_matrix>::value
                                     || std::is_same<std::decay_t<B>, ::nico::auto_chunking::var_matrix>::value)> {};

template <typename L, typename B>
inline bool held_mdivide_left_tri_low_wide_is_taken(const L& L_mat,
                                                      const B& b) {

      namespace ac = ::nico::auto_chunking;
      if (!ac::more_than_one_chunk() || ac::state_of_this_thread().inside != 0
          || !ac::evaluation_runs()) {
            return false;
      }
      const long K = static_cast<long>(L_mat.rows());
      const long N = static_cast<long>(b.cols());
      if (L_mat.cols() != K || b.rows() != K || !ac::rows_are_cut(N)
          || K < 1 || K >= N) {
            return false;
      }
      if (!ac::bigger_than_min_of_50_and_chunk_size(N * K) && !product_operand_is_held_storage(L_mat) && !product_operand_is_held_storage(b)) {
            return false;
      }
      if constexpr (std::is_same<std::decay_t<L>, ac::var_matrix>::value) {
            const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(L_mat);
            if (ac::is_gp_tagged_storage(st)) return false;
      }
      if constexpr (std::is_same<std::decay_t<B>, ac::var_matrix>::value) {
            const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(b);
            if (ac::is_gp_tagged_storage(st) || st.nico_in_columns()) return false;
      }
      return true;

}

template <typename L, typename B>
inline ::nico::auto_chunking::var_matrix held_mdivide_left_tri_low_wide_taken(const L& L_mat,
                                                                               const B& b) {

      namespace ac = ::nico::auto_chunking;
      stan::math::check_square("mdivide_left_tri_low", "A", L_mat);
      stan::math::check_multiplicable("mdivide_left_tri_low", "A", L_mat, "b", b);
      const long K = static_cast<long>(L_mat.rows());
      const long N = static_cast<long>(b.cols());
      ac::var_matrix result;
      auto& rst = reinterpret_cast<ac::var_matrix_storage&>(result);
      rst.nico_wait_in_rows(K, N);
      long* const solved_ops = static_cast<long*>(
          ac::bytes_on_the_arena(static_cast<std::size_t>(K) * sizeof(long)));
      for (long i = 0; i < K; i++) {
            ac::operand rhs;
            (void)held_bind_wide_row(rhs, b, i);
            ac::operand numer = rhs;
            if (i > 0) {
                  auto get_row = [&](const long h) -> ac::operand {
                        ac::operand r;
                        r.kind = ac::held_operation;
                        r.rows = N;
                        r.operation = solved_ops[h];
                        ac::operation_is_shared(static_cast<std::uintptr_t>(solved_ops[h] + 1));
                        return r;
                  };
                  auto get_val = [&](const long h) -> ac::operand {
                        ac::operand v;
                        held_bind_tri_entry(v, L_mat, i, h);
                        return v;
                  };
                  const long dot_op = held_connect_linear_comb_blocked(get_row, get_val, i, N);
                  ac::operand dot_operand;
                  dot_operand.kind = ac::held_operation;
                  dot_operand.rows = N;
                  dot_operand.operation = dot_op;
                  const long sub_op = held_connect_sub_or_div(rhs, dot_operand, N, false);
                  numer = ac::operand();
                  numer.kind = ac::held_operation;
                  numer.rows = N;
                  numer.operation = sub_op;
            }
            ac::operand diag_entry;
            held_bind_tri_entry(diag_entry, L_mat, i, i);
            const long xi_op = held_connect_sub_or_div(numer, diag_entry, N, true);
            solved_ops[i] = xi_op;
            rst.nico_hold_the_row(i, static_cast<std::uintptr_t>(xi_op + 1));
      }
      return result;

}




template <typename A, typename B>
inline void check_binary_dimensions(const A& a,
                                      const B& b) {

      if constexpr ((every_call_is_an_eigen<std::decay_t<A>>::value
                     || every_call_is_a_var_matrix<std::decay_t<A>>::value)
                    && (every_call_is_an_eigen<std::decay_t<B>>::value
                        || every_call_is_a_var_matrix<std::decay_t<B>>::value)) {
            stan::math::check_matching_dims(
                "Binary function",
                "x",
                a,
                "y",
                b);
      } else if constexpr (!matrix_operand_is_a_scalar<A>::value && !matrix_operand_is_a_scalar<B>::value) {
            stan::math::check_matching_sizes(
                "Binary function",
                "x",
                a,
                "y",
                b);
      }

}

template <typename S, typename N, typename T>
inline void check_binomial_sizes(const S& successes,
                                  const N& trials,
                                  const T& theta) {

      stan::math::check_consistent_sizes("binomial_lpmf", "Successes variable", successes,
                                        "Population size parameter", trials, "Probability parameter", theta);

}

//// (a var operand that holds a handle made a var before any operation of the call is made)
template <typename T>
inline void made_a_var_if_a_handle(const T& p) {

      if constexpr (every_call_is_a_var<T>::value) (void)p.vi_.get();

}
//// (with the report on: a product of numbers of cut rows and vars that is left to Stan, with its sizes)
template <typename A, typename B>
inline void report_a_product_not_taken(const A& a,
                                       const B& b) {

      namespace ac = ::nico::auto_chunking;
      if (!ac::reports() || ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()
          || !ac::rows_are_cut(static_cast<long>(a.rows()))) return;
      std::fprintf(stderr, "PRODUCT NOT TAKEN: numbers %ld x %ld times vars %ld x %ld\n",
                   static_cast<long>(a.rows()), static_cast<long>(a.cols()), static_cast<long>(b.rows()),
                   static_cast<long>(b.cols()));

}


//// (with the report on: a call left to Stan although one of its operands has cut rows; each operand's kind and
////  size)
template <::nico::chunked_var::call name>
inline void report_a_call_not_taken(const ::nico::auto_chunking::operand* o,
                                    const int n) {

      namespace ac = ::nico::auto_chunking;
      if (!ac::reports()) return;
      bool cut_rows = false;
      for (int q = 0; q < n; q++) {
            const long rows = o[q].kind == ac::held_operation && o[q].operation >= 0
                ? ac::state_of_this_thread().pool[o[q].operation].R : o[q].rows;
            cut_rows = cut_rows || (ac::is_cut(o[q]) && ac::rows_are_cut(rows));
      }
      if (!cut_rows) return;
      std::fprintf(stderr, "CALL NOT TAKEN %s:", ::nico::chunked_var::names_of_the_calls[static_cast<int>(name)]);
      for (int q = 0; q < n; q++) {
            const long rows = o[q].kind == ac::held_operation && o[q].operation >= 0
                ? ac::state_of_this_thread().pool[o[q].operation].R : o[q].rows;
            std::fprintf(stderr, " [kind %d, %ld x %ld]", o[q].kind, rows, o[q].cols);
      }
      std::fprintf(stderr, "\n");

}
template <typename T>
struct is_gp_scalar_arg
    : std::integral_constant<bool, std::is_arithmetic<std::decay_t<T>>::value
                                       || std::is_same<std::decay_t<T>, stan::math::var>::value> {};
template <typename T>
inline double gp_scalar_val(const T& x) {

      if constexpr (std::is_same<std::decay_t<T>, stan::math::var>::value) return x.val();
      else return static_cast<double>(x);

}
template <typename T>
inline stan::math::vari* gp_scalar_vari(const T& x) {

      if constexpr (std::is_same<std::decay_t<T>, stan::math::var>::value) return x.vi_;
      else return nullptr;

}
template <typename X>
struct is_gp_coord_vec : std::false_type {};
template <>
struct is_gp_coord_vec<std::vector<double>> : std::true_type {};
template <int R, int C, int Opts, int MR, int MC>
struct is_gp_coord_vec<std::vector<Eigen::Matrix<double, R, C, Opts, MR, MC>>>
    : std::integral_constant<bool, R == 1 || C == 1> {};

template <typename L>
struct is_gp_ard_ls : std::false_type {};
template <>
struct is_gp_ard_ls<std::vector<double>> : std::true_type {};
template <>
struct is_gp_ard_ls<std::vector<stan::math::var>> : std::true_type {};
template <typename S, int R, int C, int Opts, int MR, int MC>
struct is_gp_ard_ls<Eigen::Matrix<S, R, C, Opts, MR, MC>>
    : std::integral_constant<bool, (R == 1 || C == 1)
                                       && (std::is_same<S, double>::value
                                           || std::is_same<S, stan::math::var>::value)> {};

template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_gp_exp_quad_cov : std::false_type {};
template <typename X, typename S, typename L>
struct call_is_gp_exp_quad_cov<::nico::auto_chunking::var_matrix, ::nico::chunked_var::call::of_gp_exp_quad_cov, X, S, L>
    : std::integral_constant<bool, is_gp_coord_vec<std::decay_t<X>>::value
                                       && is_gp_scalar_arg<S>::value
                                       && (is_gp_scalar_arg<L>::value
                                           || is_gp_ard_ls<std::decay_t<L>>::value)> {};
template <typename X, typename S, typename L>
struct call_is_gp_exp_quad_cov<::nico::auto_chunking::var_matrix, ::nico::chunked_var::call::of_nico_gp_exp_quad_cov, X, S, L>
    : call_is_gp_exp_quad_cov<::nico::auto_chunking::var_matrix, ::nico::chunked_var::call::of_gp_exp_quad_cov, X, S, L> {};

template <typename X, typename S, typename L>
inline bool gp_cov_call_is_taken(
    const X& x,
    const S&,
    const L&) {

      namespace ac = ::nico::auto_chunking;
      return ac::state_of_this_thread().inside == 0 && ac::evaluation_runs() && !x.empty();

}
template <typename X>
inline bool gp_coords_match_cache(const ::nico::auto_chunking::gp_dist_cache& c,
                                  const X& x,
                                  const long N,
                                  const int D) {

      if (c.N != N || c.D != D) return false;
      if constexpr (std::is_same<std::decay_t<X>, std::vector<double>>::value) {
            for (long i = 0; i < N; i++) {
                  if (c.coords.coeff(i, 0) != x[static_cast<std::size_t>(i)]) return false;
            }
      } else {
            for (long i = 0; i < N; i++) {
                  for (int d = 0; d < D; d++) {
                        if (c.coords.coeff(i, d)
                            != x[static_cast<std::size_t>(i)].coeff(d)) {
                              return false;
                        }
                  }
            }
      }
      return true;

}
template <typename X>
inline const double* find_or_make_gp_dist_sq_low(const X& x,
                                                 const long N,
                                                 const int D) {

      namespace ac = ::nico::auto_chunking;
      ac::gp_chol_thread_state& st = ac::gp_chol_state();
      for (std::size_t idx = 0; idx < st.dist_refs.size(); idx++) {
            const ac::gp_dist_cache* const ref = st.dist_refs[idx];
            if (gp_coords_match_cache(*ref, x, N, D)) return ref->dist_sq_low.data();
      }
      //// (stays, and the 32 below with it: A1 never reaches the kept distances; their one caller, gp_cov_call_taken<true>
      ////  at operations_piece_12.hpp, is taken only for a nico:: call or a build that is not A1; an A1 build makes the
      ////  distances again in every evaluation, as Stan does)
      if (st.dist_refs.size() >= 32) return nullptr;
      ac::gp_shared_dist_registry& reg = ac::gp_shared_dists();
      std::lock_guard<std::mutex> lk(reg.mtx);
      for (std::size_t idx = 0; idx < reg.entries.size(); idx++) {
            const ac::gp_dist_cache& c = reg.entries[idx];
            if (gp_coords_match_cache(c, x, N, D)) {
                  st.dist_refs.push_back(&c);
                  return c.dist_sq_low.data();
            }
      }
      if (reg.entries.size() >= 32) return nullptr;
      //// (cut R0S: an entry is made by the sizing gradients before the seal; a new one after it, N D numbers, stops by
      ////  name)
      if (::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
            throw std::runtime_error("auto-chunking: a GP distance cache asked for a new entry of N D numbers during"
                                     " sampling, outside the workspace of the chain made once before sampling");
      }
      reg.entries.emplace_back();
      ac::gp_dist_cache& c = reg.entries.back();
      c.N = N;
      c.D = D;
      c.coords.resize(N, D);
      if constexpr (std::is_same<std::decay_t<X>, std::vector<double>>::value) {
            for (long i = 0; i < N; i++) c.coords.coeffRef(i, 0) = x[static_cast<std::size_t>(i)];
      } else {
            for (long i = 0; i < N; i++) {
                  for (int d = 0; d < D; d++) {
                        c.coords.coeffRef(i, d) = x[static_cast<std::size_t>(i)].coeff(d);
                  }
            }
      }
      const long M = N * (N - 1) / 2;
      ac::gp_resize_persistent_vec(c.dist_sq_low, M);
      double* const out_dsq = c.dist_sq_low.data();
      long pos = 0;
      for (long j = 0; j < N - 1; j++) {
            for (long i = j + 1; i < N; i++) {
                  double s = 0.0;
                  for (int d = 0; d < D; d++) {
                        const double diff = c.coords.coeff(i, d) - c.coords.coeff(j, d);
                        s += diff * diff;
                  }
                  out_dsq[pos++] = s;
            }
      }
      st.dist_refs.push_back(&c);
      return c.dist_sq_low.data();

}
//// (keeps_the_distances: a nico:: call, or a build with the shortcuts, keeps the squared distances of the points
////  from one evaluation to the next; a Stan call of an A1 build makes them again in every evaluation, as Stan
////  does, and takes each exp by std::exp an element at a time)
template <bool keeps_the_distances, typename X, typename S, typename L>
inline ::nico::auto_chunking::var_matrix gp_cov_call_taken(const X& x,
                                                           const S& sigma,
                                                           const L& length_scale) {

      namespace ac = ::nico::auto_chunking;
      const long N = static_cast<long>(x.size());
      const double sigma_v = gp_scalar_val(sigma);
      stan::math::check_positive_finite("gp_exp_quad_cov", "magnitude", sigma_v);
      int D = 1;
      if constexpr (std::is_same<std::decay_t<X>, std::vector<double>>::value) {
            for (long i = 0; i < N; i++) {
                  stan::math::check_not_nan(
                      "gp_exp_quad_cov", "x", x[static_cast<std::size_t>(i)]);
            }
      } else {
            D = static_cast<int>(x[0].size());
            for (long i = 0; i < N; i++) {
                  stan::math::check_size_match(
                      "gp_exp_quad_cov", "x dimension",
                      x[static_cast<std::size_t>(i)].size(), "x[0] dimension", D);
                  stan::math::check_not_nan(
                      "gp_exp_quad_cov", "x", x[static_cast<std::size_t>(i)]);
            }
      }
      const long slot_idx = ac::alloc_gp_matrix_slot(N);
      ac::gp_matrix_slot& slot = ac::gp_chol_state().slots[static_cast<std::size_t>(slot_idx)];
      slot.kind = ac::gp_slot_cov;
      slot.D = D;
      slot.sigma_val = sigma_v;
      slot.sigma_vari = gp_scalar_vari(sigma);
      const double sigma_sq = sigma_v * sigma_v;
      slot.diag_val = sigma_sq;
      slot.has_diag_vec = false;
      const long M = N * (N - 1) / 2;
      if constexpr (is_gp_scalar_arg<L>::value) {
            const double ls_v = gp_scalar_val(length_scale);
            stan::math::check_positive_finite("gp_exp_quad_cov", "length scale", ls_v);
            slot.ard_length_scale = false;
            slot.ls_scalar_val = ls_v;
            slot.ls_scalar_vari = gp_scalar_vari(length_scale);
            const double* dsq = nullptr;
            if constexpr (keeps_the_distances == false) {
                  const long nd = N * static_cast<long>(D);
                  ac::gp_resize_persistent_vec(slot.work_low_coords, nd);
                  double* const wc = slot.work_low_coords.data();
                  if constexpr (std::is_same<std::decay_t<X>, std::vector<double>>::value) {
                        for (long i = 0; i < N; i++) {
                              wc[i] = x[static_cast<std::size_t>(i)];
                        }
                  } else {
                        for (long i = 0; i < N; i++) {
                              for (int d = 0; d < D; d++) {
                                    wc[i * D + d] = x[static_cast<std::size_t>(i)].coeff(d);
                              }
                        }
                  }
                  slot.work_low_N = N;
                  slot.work_low_D = D;
                  dsq = nullptr;
            } else {
                  dsq = find_or_make_gp_dist_sq_low(x, N, D);
                  if (dsq == nullptr) {
                        const long nd = N * static_cast<long>(D);
                        bool same_coords = slot.work_low_N == N && slot.work_low_D == D
                            && slot.work_low.size() == M && slot.work_low_coords.size() == nd;
                        if (same_coords) {
                              const double* const wc = slot.work_low_coords.data();
                              if constexpr (std::is_same<std::decay_t<X>, std::vector<double>>::value) {
                                    for (long i = 0; i < N; i++) {
                                          if (wc[i] != x[static_cast<std::size_t>(i)]) {
                                                same_coords = false;
                                                break;
                                          }
                                    }
                              } else {
                                    for (long i = 0; i < N && same_coords; i++) {
                                          for (int d = 0; d < D; d++) {
                                                if (wc[i * D + d] != x[static_cast<std::size_t>(i)].coeff(d)) {
                                                      same_coords = false;
                                                      break;
                                                }
                                          }
                                    }
                              }
                        }
                        if (same_coords == false) {
                              ac::gp_resize_persistent_vec(slot.work_low_coords, nd);
                              double* const wc = slot.work_low_coords.data();
                              if constexpr (std::is_same<std::decay_t<X>, std::vector<double>>::value) {
                                    for (long i = 0; i < N; i++) {
                                          wc[i] = x[static_cast<std::size_t>(i)];
                                    }
                              } else {
                                    for (long i = 0; i < N; i++) {
                                          for (int d = 0; d < D; d++) {
                                                wc[i * D + d] = x[static_cast<std::size_t>(i)].coeff(d);
                                          }
                                    }
                              }
                              ac::gp_resize_persistent_vec(slot.work_low, M);
                              double* const wl = slot.work_low.data();
                              long pos = 0;
                              for (long j = 0; j < N - 1; j++) {
                                    for (long i = j + 1; i < N; i++) {
                                          double s = 0.0;
                                          for (int d = 0; d < D; d++) {
                                                const double diff = wc[i * D + d] - wc[j * D + d];
                                                s += diff * diff;
                                          }
                                          wl[pos] = s;
                                          pos += 1;
                                    }
                              }
                              slot.work_low_N = N;
                              slot.work_low_D = D;
                        }
                        dsq = slot.work_low.data();
                  }
            }
            slot.cached_dist_sq_low = dsq;
            if (ac::bigger_than_min_of_50_and_chunk_size(static_cast<long>(N)) == false) {
                  if (slot.offdiag_k.size() != M) {
                        ac::gp_resize_persistent_vec(slot.offdiag_k, M);
                  }
                  if (M > 0) {
                        const double neg_half_inv_l2 = -0.5 / (ls_v * ls_v);
                        if (dsq != nullptr) {
                              ac::gp_scaled_exp_0ulp(slot.offdiag_k.data(), dsq, M, neg_half_inv_l2, sigma_sq);
                        } else {
                              double* const dst = slot.offdiag_k.data();
                              long pos = 0;
                              for (long j = 0; j < N - 1; j++) {
                                    for (long i = j + 1; i < N; i++) {
                                          dst[pos] = sigma_sq * std::exp(ac::gp_sq_dist_of_pair(slot, i, j) * neg_half_inv_l2);
                                          pos += 1;
                                    }
                              }
                        }
                  }
                  slot.offdiag_ready = true;
            } else {
                  slot.offdiag_ready = false;
            }
      } else {
            ac::gp_resize_persistent_vec(slot.offdiag_k, M);
            double* const ok = slot.offdiag_k.data();
            slot.offdiag_ready = true;
            stan::math::check_size_match(
                "gp_exp_quad_cov", "length scale size", length_scale.size(), "x dimension", D);
            slot.ard_length_scale = true;
            ac::gp_resize_persistent_vec(slot.ls_vec_val, D);
            //// (cut R0S: sized by the sizing gradients before the seal; a new size after it stops by name)
            if ((slot.coords.rows() != N || slot.coords.cols() != D)
                && ::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
                  throw std::runtime_error("auto-chunking: the coordinates of a GP slot asked for a new size during"
                                           " sampling, outside the workspace of the chain made once before sampling");
            }
            if (slot.coords.rows() != N || slot.coords.cols() != D) slot.coords.resize(N, D);
            if constexpr (std::is_same<std::decay_t<X>, std::vector<double>>::value) {
                  for (long i = 0; i < N; i++) {
                        slot.coords.coeffRef(i, 0) = x[static_cast<std::size_t>(i)];
                  }
            } else {
                  for (long i = 0; i < N; i++) {
                        for (int d = 0; d < D; d++) {
                              slot.coords.coeffRef(i, d)
                                  = x[static_cast<std::size_t>(i)].coeff(d);
                        }
                  }
            }
            constexpr bool ls_is_var
                = std::is_same<stan::scalar_type_t<std::decay_t<L>>, stan::math::var>::value;
            if constexpr (ls_is_var) {
                  slot.ls_vec_varis = static_cast<stan::math::vari**>(
                      ac::bytes_on_the_arena(
                          static_cast<std::size_t>(D) * sizeof(stan::math::vari*)));
            }
            for (int d = 0; d < D; d++) {
                  double lv = 0.0;
                  if constexpr (stan::is_eigen<std::decay_t<L>>::value) {
                        lv = gp_scalar_val(length_scale.coeff(d));
                        if constexpr (ls_is_var) {
                              slot.ls_vec_varis[d] = gp_scalar_vari(length_scale.coeff(d));
                        }
                  } else {
                        lv = gp_scalar_val(length_scale[static_cast<std::size_t>(d)]);
                        if constexpr (ls_is_var) {
                              slot.ls_vec_varis[d]
                                  = gp_scalar_vari(length_scale[static_cast<std::size_t>(d)]);
                        }
                  }
                  stan::math::check_positive_finite("gp_exp_quad_cov", "length scale", lv);
                  slot.ls_vec_val.coeffRef(d) = lv;
            }
            double* const inv_ls = ac::numbers_kept_for_a_read(D > 0 ? D : 1);
            for (int d = 0; d < D; d++) inv_ls[d] = 1.0 / slot.ls_vec_val.coeff(d);
            long pos = 0;
            for (long j = 0; j < N - 1; j++) {
                  for (long i = j + 1; i < N; i++) {
                        double s = 0.0;
                        for (int d = 0; d < D; d++) {
                              const double u = (slot.coords.coeff(i, d) - slot.coords.coeff(j, d))
                                  * inv_ls[d];
                              s += u * u;
                        }
                        ok[pos++] = -0.5 * s;
                  }
            }
            if (M > 0) {
#ifdef NICO_HAND_WRITTEN_SIMD
                  if constexpr (keeps_the_distances) {
                        Eigen::Map<Eigen::Array<double, -1, 1>> ok_arr(ok, M);
                        ok_arr = sigma_sq * ok_arr.exp();
                  } else {
                        for (long p = 0; p < M; p++) ok[p] = sigma_sq * std::exp(ok[p]);
                  }
#else
                  for (long p = 0; p < M; p++) ok[p] = sigma_sq * std::exp(ok[p]);
#endif
            }
      }
#ifdef NICOSTAN_A4_FUSED
      if (ac::bigger_than_min_of_50_and_chunk_size(static_cast<long>(N))) (void)(new ac::gp_cov_vari(slot_idx));
#else
      (void)(new ac::gp_cov_vari(slot_idx));
#endif
      ac::var_matrix out;
      ac::tag_var_matrix_with_gp_slot(out, N, slot_idx);
      return out;

}

template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_gp_add_diag : std::false_type {};
template <typename M, typename J>
struct call_is_gp_add_diag<::nico::auto_chunking::var_matrix, ::nico::chunked_var::call::of_add_diag, M, J>
    : std::integral_constant<
          bool, std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix>::value
                    && (is_gp_scalar_arg<J>::value
                        || (stan::is_eigen_vector<std::decay_t<J>>::value
                            && (std::is_same<stan::scalar_type_t<std::decay_t<J>>, double>::value
                                || std::is_same<stan::scalar_type_t<std::decay_t<J>>,
                                                stan::math::var>::value)))> {};
template <typename M, typename J>
inline bool gp_add_diag_is_taken(const M& m,
                                 const J&) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()) return false;
      const auto& storage = reinterpret_cast<const ac::var_matrix_storage&>(m);
      const long idx = ac::gp_matrix_slot_index(storage, m.rows(), m.cols());
      return idx >= 0
             && ac::gp_chol_state().slots[static_cast<std::size_t>(idx)].kind == ac::gp_slot_cov;

}
template <typename M, typename J>
inline ::nico::auto_chunking::var_matrix gp_add_diag_taken(const M& m,
                                                           const J& jitter) {

      namespace ac = ::nico::auto_chunking;
      const auto& src_storage = reinterpret_cast<const ac::var_matrix_storage&>(m);
      const long src_idx = ac::gp_matrix_slot_index(src_storage, m.rows(), m.cols());
      const long N = static_cast<long>(m.rows());
      const long dst_idx = ac::alloc_gp_matrix_slot(N);
      ac::gp_chol_thread_state& st = ac::gp_chol_state();
      const ac::gp_matrix_slot& src = st.slots[static_cast<std::size_t>(src_idx)];
      ac::gp_matrix_slot& dst = st.slots[static_cast<std::size_t>(dst_idx)];
      dst.kind = ac::gp_slot_cov;
      dst.D = src.D;
      dst.offdiag_owner_slot = src.offdiag_owner_slot >= 0 ? src.offdiag_owner_slot : src_idx;
      dst.sigma_val = src.sigma_val;
      dst.sigma_vari = src.sigma_vari;
      dst.ard_length_scale = src.ard_length_scale;
      dst.ls_scalar_val = src.ls_scalar_val;
      dst.ls_scalar_vari = src.ls_scalar_vari;
      if (src.ard_length_scale) {
            dst.ls_vec_val = src.ls_vec_val;
            dst.ls_vec_varis = src.ls_vec_varis;
      }
      dst.jitter_head = src.jitter_head;
      dst.has_diag_vec = src.has_diag_vec;
      dst.diag_val = src.diag_val;
      if (src.has_diag_vec) {
            ac::gp_resize_persistent_vec(dst.diag_vec, N);
            dst.diag_vec = src.diag_vec;
      }
      if (src.diag_varis != nullptr) {
            dst.diag_varis = ac::pointers_kept_for_a_read<stan::math::vari*>(N);
            std::memcpy(dst.diag_varis, src.diag_varis,
                        static_cast<std::size_t>(N) * sizeof(stan::math::vari*));
      }
      if constexpr (is_gp_scalar_arg<J>::value) {
            const double jv = gp_scalar_val(jitter);
            if (dst.has_diag_vec) dst.diag_vec.array() += jv;
            else dst.diag_val += jv;
            stan::math::vari* const jvi = gp_scalar_vari(jitter);
            if (jvi != nullptr) {
                  ac::gp_jitter_node* const jn = static_cast<ac::gp_jitter_node*>(
                      ac::bytes_on_the_arena(sizeof(ac::gp_jitter_node)));
                  jn->mode = 1;
                  jn->scalar_vari = jvi;
                  jn->vec_varis = nullptr;
                  jn->next = dst.jitter_head;
                  dst.jitter_head = jn;
                  if (dst.diag_varis != nullptr) {
                        for (long i = 0; i < N; i++) {
                              if (dst.diag_varis[i] == nullptr) continue;
                              if (reinterpret_cast<std::uintptr_t>(dst.diag_varis[i]) > 1) {
                                    dst.diag_varis[i] = (stan::math::var(dst.diag_varis[i])
                                        + stan::math::var(jvi)).vi_;
                              } else {
                                    dst.diag_varis[i] = jvi;
                              }
                        }
                  }
            }
      } else {
            stan::math::check_size_match(
                "add_diag", "number of diagonal elements", N, "jitter size", jitter.size());
            if (!dst.has_diag_vec) {
                  ac::gp_resize_persistent_vec(dst.diag_vec, N);
                  dst.diag_vec.setConstant(dst.diag_val);
                  dst.has_diag_vec = true;
            }
            constexpr bool j_is_var
                = std::is_same<stan::scalar_type_t<std::decay_t<J>>, stan::math::var>::value;
            stan::math::vari** j_varis = nullptr;
            if constexpr (j_is_var) {
                  j_varis = static_cast<stan::math::vari**>(
                      ac::bytes_on_the_arena(
                          static_cast<std::size_t>(N) * sizeof(stan::math::vari*)));
                  ac::gp_jitter_node* const jn = static_cast<ac::gp_jitter_node*>(
                      ac::bytes_on_the_arena(sizeof(ac::gp_jitter_node)));
                  jn->mode = 2;
                  jn->scalar_vari = nullptr;
                  jn->vec_varis = j_varis;
                  jn->next = dst.jitter_head;
                  dst.jitter_head = jn;
            }
            for (long i = 0; i < N; i++) {
                  dst.diag_vec.coeffRef(i) += gp_scalar_val(jitter.coeff(i));
                  if constexpr (j_is_var) {
                        stan::math::vari* const jvi = gp_scalar_vari(jitter.coeff(i));
                        j_varis[i] = jvi;
                        if (dst.diag_varis != nullptr && dst.diag_varis[i] != nullptr
                            && jvi != nullptr) {
                              if (reinterpret_cast<std::uintptr_t>(dst.diag_varis[i]) > 1) {
                                    dst.diag_varis[i] = (stan::math::var(dst.diag_varis[i])
                                        + stan::math::var(jvi)).vi_;
                              } else {
                                    dst.diag_varis[i] = jvi;
                              }
                        }
                  }
            }
      }
#ifdef NICOSTAN_A4_FUSED
      if (ac::bigger_than_min_of_50_and_chunk_size(static_cast<long>(N))) (void)(new ac::gp_cov_vari(dst_idx));
#else
      (void)(new ac::gp_cov_vari(dst_idx));
#endif
      ac::var_matrix out;
      ac::tag_var_matrix_with_gp_slot(out, N, dst_idx);
      return out;

}

template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_gp_cholesky : std::false_type {};
template <typename M>
struct call_is_gp_cholesky<::nico::auto_chunking::var_matrix, ::nico::chunked_var::call::of_cholesky_decompose, M>
    : std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix> {};
template <typename M>
struct call_is_gp_cholesky<::nico::auto_chunking::var_matrix, ::nico::chunked_var::call::of_nico_cholesky_decompose, M>
    : std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix> {};

template <typename M>
inline bool gp_chol_call_is_taken(const M& m) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()) return false;
      const auto& s = reinterpret_cast<const ac::var_matrix_storage&>(m);
      const long gp_idx = ac::gp_matrix_slot_index(s, m.rows(), m.cols());
      if (gp_idx >= 0
          && ac::gp_chol_state().slots[static_cast<std::size_t>(gp_idx)].kind == ac::gp_slot_cov) {
            return true;
      }
      return !s.nico_in_columns() && !s.nico_in_rows() && m.rows() == m.cols()
             && ac::bigger_than_min_of_50_and_chunk_size(static_cast<long>(m.rows()) * static_cast<long>(m.cols()));

}
//// (cut MN1: the lower of a GP covariance's values, column by column into dst_base (N x N, column-major): its
////  diagonal, then the kernel's values below it, from the points' squared distances (std::exp an element) or the
////  owner's kept offdiag_k; the one fill of cholesky_decompose's and multi_normal_lpdf's routes)
inline void gp_fill_the_lower_of_a_covariance(const ::nico::auto_chunking::gp_matrix_slot& cov_slot,
                                              const ::nico::auto_chunking::gp_matrix_slot& owner,
                                              double* const dst_base,
                                              const long N,
                                              const bool save_upper_k) {

      namespace ac = ::nico::auto_chunking;
      if ((owner.offdiag_ready == false) && (cov_slot.ard_length_scale == false) && ac::gp_has_sq_dist_source(owner)) {
            const double* const dsq = owner.cached_dist_sq_low;
            const double sigma_sq = cov_slot.sigma_val * cov_slot.sigma_val;
            const double neg_half_inv_l2 = -0.5 / (cov_slot.ls_scalar_val * cov_slot.ls_scalar_val);
            if (dsq != nullptr) {
                  long pos = 0;
                  for (long j = 0; j < N; j++) {
                        dst_base[j + j * N] = cov_slot.has_diag_vec ? cov_slot.diag_vec.coeff(j) : cov_slot.diag_val;
                        const long len = N - 1 - j;
                        if (len > 0) {
                              ac::gp_scaled_exp_0ulp(dst_base + (j + 1) + j * N, dsq + pos, len, neg_half_inv_l2, sigma_sq);
                              pos += len;
                        }
                  }
            } else {
                  for (long j = 0; j < N; j++) {
                        dst_base[j + j * N] = cov_slot.has_diag_vec ? cov_slot.diag_vec.coeff(j) : cov_slot.diag_val;
                        for (long i = j + 1; i < N; i++) {
                              dst_base[i + j * N] = sigma_sq * std::exp(ac::gp_sq_dist_of_pair(owner, i, j) * neg_half_inv_l2);
                        }
                  }
            }
            if (save_upper_k) {
                  constexpr long tile = 32L;
                  for (long jb = 0; jb < N; jb += tile) {
                        const long j_end = std::min(N, jb + tile);
                        for (long ib = jb; ib < N; ib += tile) {
                              const long i_end = std::min(N, ib + tile);
                              for (long i = ib; i < i_end; i++) {
                                    const long j_lim = std::min(j_end, i);
                                    double* const dst_col = dst_base + i * N;
                                    for (long j = jb; j < j_lim; j++) {
                                          dst_col[j] = dst_base[i + j * N];
                                    }
                              }
                        }
                  }
            }
      } else {
            const double* const ok = owner.offdiag_k.data();
            long pos = 0;
            for (long j = 0; j < N; j++) {
                  dst_base[j + j * N] = cov_slot.has_diag_vec ? cov_slot.diag_vec.coeff(j) : cov_slot.diag_val;
                  const long len = N - 1 - j;
                  if (len > 0) {
                        std::memcpy(dst_base + (j + 1) + j * N, ok + pos, static_cast<std::size_t>(len) * sizeof(double));
                        pos += len;
                  }
            }
      }

}
template <bool allow_expansion, typename M>
inline ::nico::auto_chunking::var_matrix gp_chol_call_taken(const M& m) {

      namespace ac = ::nico::auto_chunking;
      stan::math::check_square("cholesky_decompose", "m", m);
      const long N = static_cast<long>(m.rows());
      const auto& s = reinterpret_cast<const ac::var_matrix_storage&>(m);
      const long cov_idx = ac::gp_matrix_slot_index(s, m.rows(), m.cols());
      const long chol_idx = ac::alloc_gp_matrix_slot(N);
      ac::gp_chol_thread_state& st = ac::gp_chol_state();
      ac::gp_matrix_slot& chol_slot = st.slots[static_cast<std::size_t>(chol_idx)];
      chol_slot.kind = ac::gp_slot_chol;
      chol_slot.L_adj_initialized = false;
      chol_slot.held_diagonal_of_L_adj = nullptr;
      chol_slot.mnc_adj = 0.0;
      chol_slot.mnc_u = nullptr;
      chol_slot.mnc_g = nullptr;
      chol_slot.rank1_head = nullptr;
      chol_slot.lr_mat_initialized = false;
      bool made_from_the_expansion = false;
      bool chol_ok = false;
      if (cov_idx >= 0) {
            const ac::gp_matrix_slot& cov_slot = st.slots[static_cast<std::size_t>(cov_idx)];
            chol_slot.source_cov_slot = cov_idx;
            //// (cut CV1 (e): this factor reads the covariance, counted only; the covariance's node sums every reader's
            ////  adds and runs its reverse once, CV1)
            st.slots[static_cast<std::size_t>(cov_idx)].readers_of_the_covariance += 1;
            const ac::gp_matrix_slot& owner = ac::gp_offdiag_owner(st, cov_slot);
            if (cov_slot.has_diag_vec) {
                  for (long j = 0; j < N; j++) {
                        stan::math::check_not_nan("cholesky_decompose", "m", cov_slot.diag_vec.coeff(j));
                  }
            } else {
                  stan::math::check_not_nan("cholesky_decompose", "m", cov_slot.diag_val);
            }
#if defined(NICOSTAN_A4_FUSED) || defined(NICO_HAND_WRITTEN_SIMD)
            if constexpr (allow_expansion) {
                  made_from_the_expansion = ac::gp_factor_from_the_expansion(st, cov_slot, chol_slot, N);
            }
#endif
            if (made_from_the_expansion) {
                  chol_ok = true;
            } else {
                  chol_slot.upper_holds_cov_k = false;
                  chol_ok = ac::gp_chol_forward_tiled(chol_slot, &cov_slot, &owner, nullptr, N);
            }
      } else {
            const stan::math::var* const raw = m.data();
            chol_slot.plain_A_varis = static_cast<stan::math::vari**>(ac::bytes_on_the_arena(static_cast<std::size_t>(N * N) * sizeof(stan::math::vari*)));
            for (long j = 0; j < N; j++) {
                  const double d_v = raw[j + j * N].val();
                  stan::math::check_not_nan("cholesky_decompose", "m", d_v);
                  chol_slot.plain_A_varis[j + j * N] = raw[j + j * N].vi_;
                  for (long i = j + 1; i < N; i++) {
                        const double lo_v = raw[i + j * N].val();
                        const double up_v = raw[j + i * N].val();
                        stan::math::check_not_nan("cholesky_decompose", "m", lo_v);
                        stan::math::check_not_nan("cholesky_decompose", "m", up_v);
                        if (std::fabs(lo_v - up_v) > stan::math::CONSTRAINT_TOLERANCE) {
                              throw std::domain_error("cholesky_decompose: m is not symmetric");
                        }
                        chol_slot.plain_A_varis[i + j * N] = raw[i + j * N].vi_;
                        chol_slot.plain_A_varis[j + i * N] = raw[j + i * N].vi_;
                  }
            }
            chol_slot.upper_holds_cov_k = false;
            chol_ok = ac::gp_chol_forward_tiled(chol_slot, nullptr, nullptr, raw, N);
      }
      if (chol_ok == false) {
            throw std::domain_error("cholesky_decompose: Matrix m is not positive definite");
      }
      (void)(new ac::gp_cholesky_vari(chol_idx));
      ac::var_matrix out;
      ac::tag_var_matrix_with_gp_slot(out, N, chol_idx);
      return out;

}

template <typename V, typename Enable = void>
struct is_gp_eigen_col_or_row_vec : std::false_type {};
template <typename V>
struct is_gp_eigen_col_or_row_vec<
    V, std::enable_if_t<stan::is_eigen_vector<std::decay_t<V>>::value>>
    : std::integral_constant<
          bool, std::is_same<stan::scalar_type_t<std::decay_t<V>>, double>::value
                    || std::is_same<stan::scalar_type_t<std::decay_t<V>>,
                                    stan::math::var>::value> {};

template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_gp_multiply_vec : std::false_type {};
template <typename M, typename V>
struct call_is_gp_multiply_vec<::nico::auto_chunking::var_vector, ::nico::chunked_var::call::of_multiply, M, V>
    : std::integral_constant<bool,
          std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix>::value
              && stan::is_eigen_vector<std::decay_t<V>>::value
              && (std::is_same<stan::scalar_type_t<std::decay_t<V>>, double>::value
                  || std::is_same<stan::scalar_type_t<std::decay_t<V>>, stan::math::var>::value)> {};

template <typename M, typename V>
inline bool gp_multiply_vec_is_taken(const M& m,
                                     const V& v) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()) return false;
      const auto& s = reinterpret_cast<const ac::var_matrix_storage&>(m);
      const long idx = ac::gp_matrix_slot_index(s, m.rows(), m.cols());
      return idx >= 0
             && ac::gp_chol_state().slots[static_cast<std::size_t>(idx)].kind == ac::gp_slot_chol
             && m.cols() == v.size() && v.size() > 0;

}
template <typename M, typename V>
inline ::nico::auto_chunking::var_vector gp_multiply_vec_taken(const M& m,
                                                               const V& v) {

      namespace ac = ::nico::auto_chunking;
      stan::math::check_multiplicable("multiply", "m", m, "v", v);
      const auto& s = reinterpret_cast<const ac::var_matrix_storage&>(m);
      const long chol_idx = ac::gp_matrix_slot_index(s, m.rows(), m.cols());
      const long N = static_cast<long>(m.rows());
      const long mv_idx = ac::alloc_gp_mv_slot(N, chol_idx);
      ac::gp_chol_thread_state& st = ac::gp_chol_state();
      ac::gp_lt_mv_slot& mv = st.mv_slots[static_cast<std::size_t>(mv_idx)];
      const ac::gp_matrix_slot& chol = st.slots[static_cast<std::size_t>(chol_idx)];
      constexpr bool v_is_var
          = std::is_same<stan::scalar_type_t<std::decay_t<V>>, stan::math::var>::value;
      bool got_nuisance = false;
      if constexpr (std::is_same<std::decay_t<V>, ac::var_vector>::value) {
            const auto& vst = ac::storage_of(v);
            if (vst.nico_holds_an_operation()) {
                  const long op_k = static_cast<long>(vst.nico_operation()) - 1;
                  const ac::operation& vop = ac::state_of_this_thread().pool[op_k];
                  if (vop.reads_the_nuisance_block && vop.nuisance_values != nullptr
                      && vop.nuisance_gradient != nullptr && vop.nuisance_stride == 1) {
                        mv.z_val = Eigen::Map<const Eigen::Matrix<double, -1, 1>>(
                            vop.nuisance_values, N);
                        ::nico::auto_chunking::zero_the_nuisance_gradient_first_written(vop.nuisance_gradient,
                                                                                        static_cast<long>(N));
                        mv.z_adjoints = vop.nuisance_gradient;
                        got_nuisance = true;
                  }
            }
      }
      if constexpr (v_is_var) {
            if (!got_nuisance) {
                  mv.z_varis = static_cast<stan::math::vari**>(
                      ac::bytes_on_the_arena(
                          static_cast<std::size_t>(N) * sizeof(stan::math::vari*)));
                  if constexpr (std::is_same<std::decay_t<V>, ac::var_vector>::value) {
                        const stan::math::var* const vp = v.data();
                        for (long i = 0; i < N; i++) {
                              mv.z_val.coeffRef(i) = vp[i].val();
                              mv.z_varis[i] = vp[i].vi_;
                        }
                  } else {
                        for (long i = 0; i < N; i++) {
                              const stan::math::var vi = v.coeff(i);
                              mv.z_val.coeffRef(i) = vi.val();
                              mv.z_varis[i] = vi.vi_;
                        }
                  }
            }
      } else if (!got_nuisance) {
            for (long i = 0; i < N; i++) mv.z_val.coeffRef(i) = v.coeff(i);
      }
      if (chol.tiled_L_ready) {
            ac::gp_tiled_tril_mul_vec(chol, mv.z_val.data(), mv.f_vals.data());
      } else if (chol.lr_rank > 0 && (chol.lr_mat_initialized == false)) {
            ac::gp_lr_tril_mul_vec(chol, mv.z_val.data(), mv.f_vals.data());
      } else {
            mv.f_vals.noalias() = chol.mat.triangularView<Eigen::Lower>() * mv.z_val;
      }
      (void)(new ac::gp_lt_mv_vari(mv_idx));
      ac::var_vector out;
      if (ac::rows_are_cut(N) && ac::chunking_is_on()) {
            ac::storage_of(out).nico_hold(ac::hold_gp_lt_mv_operation(mv_idx, N), N);
      } else {
            out.resize(N);
            for (long i = 0; i < N; i++) out.coeffRef(i) = ac::ensure_gp_mv_replay_var(mv, i);
      }
      return out;

}

template <typename B, bool = stan::is_eigen<std::decay_t<B>>::value>
struct gp_rhs_is_eigen_mat : std::false_type {};
template <typename B>
struct gp_rhs_is_eigen_mat<B, true>
    : std::integral_constant<bool,
          std::decay_t<B>::ColsAtCompileTime != 1
              && (std::is_same<stan::scalar_type_t<std::decay_t<B>>, double>::value
                  || std::is_same<stan::scalar_type_t<std::decay_t<B>>, stan::math::var>::value)> {};

template <typename V, bool = stan::is_eigen<std::decay_t<V>>::value>
struct gp_rhs_is_eigen_col : std::false_type {};
template <typename V>
struct gp_rhs_is_eigen_col<V, true>
    : std::integral_constant<bool,
          std::decay_t<V>::ColsAtCompileTime == 1
              && (std::is_same<stan::scalar_type_t<std::decay_t<V>>, double>::value
                  || std::is_same<stan::scalar_type_t<std::decay_t<V>>, stan::math::var>::value)> {};

template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_gp_multiply_mat : std::false_type {};
template <typename M, typename B>
struct call_is_gp_multiply_mat<::nico::auto_chunking::var_matrix, ::nico::chunked_var::call::of_multiply, M, B>
    : std::integral_constant<bool,
          std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix>::value
              && gp_rhs_is_eigen_mat<B>::value> {};

template <typename M, typename B>
inline bool gp_multiply_mat_is_taken(const M& m,
                                     const B& b) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()) return false;
      const auto& s = reinterpret_cast<const ac::var_matrix_storage&>(m);
      const long idx = ac::gp_matrix_slot_index(s, m.rows(), m.cols());
      return idx >= 0
             && ac::gp_chol_state().slots[static_cast<std::size_t>(idx)].kind == ac::gp_slot_chol
             && m.cols() == b.rows() && b.rows() > 0 && b.cols() > 0
             && !ac::bigger_than_min_of_50_and_chunk_size(static_cast<long>(b.cols()));

}
template <typename M, typename B>
inline ::nico::auto_chunking::var_matrix gp_multiply_mat_taken(const M& m,
                                                               const B& b) {

      namespace ac = ::nico::auto_chunking;
      stan::math::check_multiplicable("multiply", "m", m, "b", b);
      const long N = static_cast<long>(m.rows());
      const long D = static_cast<long>(b.cols());
      ac::var_matrix out;
      const auto col_of_b = [&](const long d) -> ac::var_vector {
            if constexpr (std::is_same<std::decay_t<B>, ac::var_matrix>::value) {
                  if (ac::element_is_the_engines(b)) return ac::column_of_a_matrix(b, d);
            }
            return b.col(d);
      };
      if (ac::rows_are_cut(N) && ac::chunking_is_on()) {
            auto& out_st = reinterpret_cast<ac::var_matrix_storage&>(out);
            out_st.nico_wait(N, D);
            for (long d = 0; d < D; d++) {
                  ac::var_vector col_v = [&]() -> ac::var_vector {
                        if constexpr (std::is_same<stan::scalar_type_t<std::decay_t<B>>,
                                                   double>::value) {
                              return gp_multiply_vec_taken(m, b.col(d));
                        } else {
                              return gp_multiply_vec_taken(m, col_of_b(d));
                        }
                  }();
                  const std::uintptr_t op_num = ac::storage_of(col_v).nico_operation();
                  ac::operation_is_shared(op_num);
                  out_st.nico_hold_the_column(d, op_num);
            }
      } else {
            //// (cut R0A: N below the bound does not make the result small: its total N D is the rule's count; one of
            ////  min(49, chunk_size) elements or more stops by name, never made whole)
            if (ac::bigger_than_min_of_50_and_chunk_size(N * D)) {
                  ac::never_run_unchunked("a GP product whose rows are below the chunk but whose total N D is not", N * D);
            }
            out.resize(N, D);
            for (long d = 0; d < D; d++) {
                  if constexpr (std::is_same<stan::scalar_type_t<std::decay_t<B>>,
                                             double>::value) {
                        out.col(d) = gp_multiply_vec_taken(m, b.col(d));
                  } else {
                        out.col(d) = gp_multiply_vec_taken(m, col_of_b(d));
                  }
            }
      }
      return out;

}

template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_gp_mnc : std::false_type {};
template <typename Y, typename Mu, typename M>
struct call_is_gp_mnc<stan::math::var, ::nico::chunked_var::call::of_multi_normal_cholesky_lpdf, Y, Mu, M>
    : std::integral_constant<bool,
          std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix>::value
              && is_gp_eigen_col_or_row_vec<std::decay_t<Y>>::value
              && is_gp_eigen_col_or_row_vec<std::decay_t<Mu>>::value> {};

template <typename Y, typename Mu, typename M>
inline bool gp_mnc_is_taken(const Y&,
                            const Mu&,
                            const M& m) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()) return false;
      const auto& s = reinterpret_cast<const ac::var_matrix_storage&>(m);
      const long idx = ac::gp_matrix_slot_index(s, m.rows(), m.cols());
      return idx >= 0
             && ac::gp_chol_state().slots[static_cast<std::size_t>(idx)].kind == ac::gp_slot_chol;

}
//// (cut MC1 b: stock's var-L arm of the one-vector overload, prim/prob/multi_normal_cholesky_lpdf.hpp :203-297. The
////  forward keeps half (1 x N), scaled_diff (N x 1) and inv_L (N x N), each in the workspace made once; the reverse adds
////  adj times stock's partials: y's 0 - scaled_diff, mu's 0 + scaled_diff, and L's 0 + (scaled_diff half - inv_L^T) on
////  the lower part, where L's parameters are; then Stan's own reverse of the factor, as before)
class gp_mnc_vari final : public stan::math::vari {

      const long chol_idx_;
      const long N_;
      const double* const half_ptr_;
      const double* const scaled_diff_ptr_;
      const double* const inv_L_ptr_;
      stan::math::vari** const y_varis_;
      stan::math::vari** const mu_varis_;
      const long evaluation_;

 public:
      gp_mnc_vari(const double lp_val,
                  const long chol_idx,
                  const long N,
                  const double* const half_ptr,
                  const double* const scaled_diff_ptr,
                  const double* const inv_L_ptr,
                  stan::math::vari** const y_varis,
                  stan::math::vari** const mu_varis)
          : stan::math::vari(lp_val),
            chol_idx_(chol_idx),
            N_(N),
            half_ptr_(half_ptr),
            scaled_diff_ptr_(scaled_diff_ptr),
            inv_L_ptr_(inv_L_ptr),
            y_varis_(y_varis),
            mu_varis_(mu_varis),
            evaluation_(::nico::auto_chunking::state_of_this_thread().evaluations) {}
      void chain() final {

            if (adj_ == 0.0
                || evaluation_ != ::nico::auto_chunking::state_of_this_thread().evaluations) {
                  return;
            }
            ::nico::auto_chunking::gp_chol_thread_state& st = ::nico::auto_chunking::gp_chol_state();
            if (chol_idx_ < 0 || chol_idx_ >= st.used_slots) {
                  return;
            }
            ::nico::auto_chunking::gp_matrix_slot& chol = st.slots[static_cast<std::size_t>(chol_idx_)];
            if (chol.eval != evaluation_) {
                  return;
            }
            //// (cut PR1: in a loop chunk's probe pass the GP slot's change is no add, so the undo cannot mirror it)
            if (__builtin_expect(::nico::auto_chunking::off_tls_aux().c09_probe_pass_of_the_evaluation
                                     == ::nico::auto_chunking::state_of_this_thread().evaluations, 0)) {
                  ::nico::auto_chunking::off_tls_aux().c09_probe_reached_an_unmirrored_site = true;
            }
            //// (cut SA1: a loop chunk's seeded pass would change the GP slot, which the pass never sets back)
            if (__builtin_expect(::nico::auto_chunking::off_tls_aux().c09_seeded_pass_of_the_evaluation
                                     == ::nico::auto_chunking::state_of_this_thread().evaluations, 0)) {
                  ::nico::auto_chunking::never_run_unchunked("a loop chunk's seeded pass runs gp_mnc_vari (its adds change the GP slot)", N_);
            }
            const double* const half = half_ptr_;
            const double* const scaled_diff = scaled_diff_ptr_;
            //// (stock: partials<0> is 0 - scaled_diff, partials<1> is 0 + scaled_diff; each edge adds adj times its partial)
            if (y_varis_ != nullptr) {
                  for (long i = 0; i < N_; i++) {
                        if (y_varis_[i] != nullptr) {
                              y_varis_[i]->adj_ += adj_ * (0.0 - scaled_diff[i]);
                        }
                  }
            }
            if (mu_varis_ != nullptr) {
                  for (long i = 0; i < N_; i++) {
                        if (mu_varis_[i] != nullptr) {
                              mu_varis_[i]->adj_ += adj_ * (0.0 + scaled_diff[i]);
                        }
                  }
            }
            //// (cut ZS1: the deferred adjoint, mnc_adj, that sends the reverse to the closed form G = a/2 (g g' - (L L')^-1)
            ////  of piece_06, is an algebraic rewrite of Stan's reverse of cholesky_decompose, so it is built only with
            ////  NICOSTAN_A4_FUSED; A1 always builds Stan's L_adj below and goes through Stan's own reverse of the factor)
#ifdef NICOSTAN_A4_FUSED
            if ((::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(N_)) || chol.lr_rank > 0)
                && !chol.L_adj_initialized && chol.mnc_adj == 0.0) {
                  chol.mnc_adj = adj_;
                  chol.mnc_u = half_ptr_;
                  chol.mnc_g = scaled_diff_ptr_;
            } else
#endif
            {
                  if (chol.L_adj.rows() != N_ || chol.L_adj.cols() != N_ || chol.mnc_adj != 0.0) {
                        ::nico::auto_chunking::ensure_gp_chol_L_adj(chol);
                  }
                  //// (cut MC1 b: stock's second overload, edge<2>.partials_ (0) += scaled_diff * half - inv_L_val^T: the
                  ////  outer product's element half_j scaled_diff_i (Eigen's column of rhs(j) * lhs), less inv_L^T(i, j) =
                  ////  inv_L(j, i) at j + i N, added to 0; each L_ij adding adj times it, on the lower part only, where L's
                  ////  parameters are (above inv_L's diagonal its solve leaves exact 0, so x - 0 is x))
                  const bool first_add = !chol.L_adj_initialized;
                  for (long j = 0; j < N_; j++) {
                        for (long i = j; i < N_; i++) {
                              const double partial = 0.0 + (half[j] * scaled_diff[i] - inv_L_ptr_[j + i * N_]);
                              if (first_add) {
                                    chol.L_adj.coeffRef(i, j) = adj_ * partial;
                              } else {
                                    chol.L_adj.coeffRef(i, j) += adj_ * partial;
                              }
                        }
                  }
                  chol.L_adj_initialized = true;
            }

      }

};
template <bool propto, typename Y, typename Mu, typename M>
inline stan::math::var gp_mnc_taken(const Y& y,
                                    const Mu& mu,
                                    const M& m) {

      namespace ac = ::nico::auto_chunking;
      const auto& s = reinterpret_cast<const ac::var_matrix_storage&>(m);
      const long chol_idx = ac::gp_matrix_slot_index(s, m.rows(), m.cols());
      const long N = static_cast<long>(m.rows());
      //// (cut MC1 b: a vector y and mu take stock's SECOND overload, prim/prob/multi_normal_cholesky_lpdf.hpp :203-297,
      ////  which has no check_cholesky_factor. Its checks in its order: size_y with mu, with rows, with cols; then
      ////  check_finite(mu) and check_not_nan(y), each on the whole vector, so mu's first failing element is thrown
      ////  before any of y's, with its [index])
      static constexpr const char* function = "multi_normal_cholesky_lpdf";
      stan::math::check_size_match(function, "Size of random variable", y.size(), "size of location parameter", mu.size());
      stan::math::check_size_match(function, "Size of random variable", y.size(), "rows of covariance parameter", m.rows());
      stan::math::check_size_match(function, "Size of random variable", y.size(), "columns of covariance parameter", m.cols());
      const ac::gp_matrix_slot& chol = ac::gp_chol_state().slots[static_cast<std::size_t>(chol_idx)];
      //// (stock's y_val_minus_mu_val, a vector_partials_t: N x 1 at compile time)
      double* const diff_ptr = ac::numbers_kept_for_a_read(N);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> y_val_minus_mu_val(diff_ptr, N);
      constexpr bool y_is_var
          = std::is_same<stan::scalar_type_t<std::decay_t<Y>>, stan::math::var>::value;
      constexpr bool mu_is_var
          = std::is_same<stan::scalar_type_t<std::decay_t<Mu>>, stan::math::var>::value;
      stan::math::vari** y_varis = nullptr;
      stan::math::vari** mu_varis = nullptr;
      //// (cut MC1 b: the N vari pointers from numbers_of_the_evaluation, never a whole N on the arena)
      static_assert(sizeof(stan::math::vari*) == sizeof(double), "a vari pointer fits in one number");
      if constexpr (y_is_var) {
            y_varis = reinterpret_cast<stan::math::vari**>(ac::numbers_of_the_evaluation(N));
      }
      if constexpr (mu_is_var) {
            mu_varis = reinterpret_cast<stan::math::vari**>(ac::numbers_of_the_evaluation(N));
      }
      const auto read_vec_y = [&](const long i) -> double {
            if constexpr (std::is_same<std::decay_t<Y>, ac::var_vector>::value) {
                  const stan::math::var* const yp = y.data();
                  y_varis[i] = yp[i].vi_;
                  return yp[i].val();
            } else if constexpr (y_is_var) {
                  const stan::math::var yi = y.coeff(i);
                  y_varis[i] = yi.vi_;
                  return yi.val();
            } else {
                  return y.coeff(i);
            }
      };
      const auto read_vec_mu = [&](const long i) -> double {
            if constexpr (std::is_same<std::decay_t<Mu>, ac::var_vector>::value) {
                  const stan::math::var* const mp = mu.data();
                  mu_varis[i] = mp[i].vi_;
                  return mp[i].val();
            } else if constexpr (mu_is_var) {
                  const stan::math::var mi = mu.coeff(i);
                  mu_varis[i] = mi.vi_;
                  return mi.val();
            } else {
                  return mu.coeff(i);
            }
      };
      long first_mu_not_finite = -1;
      double that_mu = 0.0;
      long first_y_nan = -1;
      double that_y = 0.0;
      for (long i = 0; i < N; i++) {
            const double yv = read_vec_y(i);
            const double mv = read_vec_mu(i);
            if (first_mu_not_finite < 0 && !std::isfinite(mv)) {
                  first_mu_not_finite = i;
                  that_mu = mv;
            }
            if (first_y_nan < 0 && std::isnan(yv)) {
                  first_y_nan = i;
                  that_y = yv;
            }
            y_val_minus_mu_val.coeffRef(i) = yv - mv;
      }
      //// (stock's whole-vector checks throw through throw_domain_error_vec, name[i + 1]; the scalar check on that one
      ////  element with that name is the same text. mu first, as stock)
      if (first_mu_not_finite >= 0) {
            const std::string name = "Location parameter[" + std::to_string(first_mu_not_finite + 1) + "]";
            stan::math::check_finite(function, name.c_str(), that_mu);
      }
      if (first_y_nan >= 0) {
            const std::string name = "Random variable[" + std::to_string(first_y_nan + 1) + "]";
            stan::math::check_not_nan(function, name.c_str(), that_y);
      }
      //// (stock: size_y 0 returns T_return(0))
      if (N == 0) {
            return stan::math::var(0.0);
      }
      ac::ensure_gp_chol_mat(const_cast<ac::gp_matrix_slot&>(chol));
      //// (cut MC1: stock's var-L arm. inv_L_val = mdivide_left_tri<Lower>(value_of(L)), prim's one-argument form:
      ////  Identity(n, n), then L's triangularView<Lower>().solveInPlace on it)
      double* const inv_L_ptr = ac::numbers_of_the_evaluation(N * N);
      Eigen::Map<Eigen::Matrix<double, -1, -1>> inv_L_val(inv_L_ptr, N, N);
      inv_L_val.setIdentity();
      chol.mat.triangularView<Eigen::Lower>().solveInPlace(inv_L_val);
      //// (half = (inv_L_val.triangularView<Lower>() * y_val_minus_mu_val)^T, a row_vector_partials_t: a triangular
      ////  matrix-VECTOR product (Eigen's trmv), by noalias into its numbers seen as a column (evalTo: setZero, then
      ////  scaleAndAddTo, as stock's temporary); scaled_diff = (half * inv_L_val.triangularView<Lower>())^T, the row
      ////  vector times the triangle (trmv again), into its numbers seen as a row; each transpose the same numbers)
      double* const half_ptr = ac::numbers_kept_for_a_read(N);
      double* const scaled_diff_ptr = ac::numbers_kept_for_a_read(N);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> half_as_a_column(half_ptr, N);
      half_as_a_column.noalias() = inv_L_val.triangularView<Eigen::Lower>() * y_val_minus_mu_val;
      const Eigen::Map<const Eigen::Matrix<double, 1, -1>> half(half_ptr, N);
      Eigen::Map<Eigen::Matrix<double, 1, -1>> scaled_diff_as_a_row(scaled_diff_ptr, N);
      scaled_diff_as_a_row.noalias() = half * inv_L_val.triangularView<Eigen::Lower>();
      //// (logp in stock's order: += NEG_LOG_SQRT_TWO_PI size_y; += sum(log(inv_L_val.diagonal())); -= 0.5
      ////  sum(dot_self(half)), dot_self of the row vector its squaredNorm, the sum of one number itself)
      double logp = 0.0;
      if constexpr (!propto) {
            logp += stan::math::NEG_LOG_SQRT_TWO_PI * static_cast<double>(N);
      }
      logp += stan::math::sum(stan::math::log(inv_L_val.diagonal()));
      logp -= 0.5 * stan::math::sum(stan::math::dot_self(half));
      return stan::math::var(new gp_mnc_vari(logp, chol_idx, N, half_ptr, scaled_diff_ptr, inv_L_ptr, y_varis, mu_varis));

}
//// (cut MN1: multi_normal_lpdf of a vector y and mu with a Sigma of parameters, stock's one-vector overload,
////  prim/prob/multi_normal_lpdf.hpp :160-249: no Cholesky; the forward keeps half and inv_Sigma; the reverse adds, in
////  the edges' order, y's adj (0 + -half_i), mu's adj (0 + half_i), then Sigma's adj (0 + 0.5 (half_j half_i -
////  inv_Sigma(i, j))) for every element in column-major order. A GP covariance shares one vari for (i, j) and (j, i),
////  so its adjoint is (0 + adj P(i, j)) + adj P(j, i), written to the slot's L_adj's lower and given to the
////  covariance's own reverse; a plain Sigma adds into each element's vari)
}  // namespace chunked_var
namespace chunked_functions {
//// (cut MN1: the tree's one copy of Eigen's ldlt_inplace<Lower>::unblocked on the store and of LDLT's two transposition
////  products, defined in functions/inverse_spd.hpp, later in operations.hpp's unit)
inline bool ldlt_steps_in_the_store(double* factor,
                                    double* before_the_division,
                                    double* temp_store,
                                    int* transpositions,
                                    const long K,
                                    Eigen::internal::SignMatrix& sign);
inline void transpositions_of_the_ldlt_on_rows(Eigen::Map<Eigen::Matrix<double, -1, -1>>& dst,
                                               const int* transpositions,
                                               const bool in_order);
}  // namespace chunked_functions
namespace chunked_var {
class gp_mn_vari final : public stan::math::vari {

      const long cov_idx_;
      const long N_;
      const double* const half_ptr_;
      const double* const inv_Sigma_ptr_;
      stan::math::vari** const y_varis_;
      stan::math::vari** const mu_varis_;
      stan::math::vari** const Sigma_varis_;
      const long evaluation_;

 public:
      gp_mn_vari(const double logp,
                 const long cov_idx,
                 const long N,
                 const double* const half_ptr,
                 const double* const inv_Sigma_ptr,
                 stan::math::vari** const y_varis,
                 stan::math::vari** const mu_varis,
                 stan::math::vari** const Sigma_varis)
          : stan::math::vari(logp),
            cov_idx_(cov_idx),
            N_(N),
            half_ptr_(half_ptr),
            inv_Sigma_ptr_(inv_Sigma_ptr),
            y_varis_(y_varis),
            mu_varis_(mu_varis),
            Sigma_varis_(Sigma_varis),
            evaluation_(::nico::auto_chunking::state_of_this_thread().evaluations) {}
      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (evaluation_ != ac::state_of_this_thread().evaluations) return;
            //// (cut PR1 / SA1, as gp_mnc_vari: a loop chunk's probe or seeded pass cannot mirror the covariance's adds)
            if (__builtin_expect(ac::off_tls_aux().c09_probe_pass_of_the_evaluation == ac::state_of_this_thread().evaluations, 0)) {
                  ac::off_tls_aux().c09_probe_reached_an_unmirrored_site = true;
            }
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == ac::state_of_this_thread().evaluations, 0)) {
                  ac::never_run_unchunked("a loop chunk's seeded pass runs gp_mn_vari (its adds change the GP slot)", N_);
            }
            const double* const half = half_ptr_;
            const double* const inv_Sigma = inv_Sigma_ptr_;
            const long N = N_;
            if (y_varis_ != nullptr) {
                  for (long i = 0; i < N; i++) {
                        if (y_varis_[i] != nullptr) y_varis_[i]->adj_ += adj_ * (0.0 + (-half[i]));
                  }
            }
            if (mu_varis_ != nullptr) {
                  for (long i = 0; i < N; i++) {
                        if (mu_varis_[i] != nullptr) mu_varis_[i]->adj_ += adj_ * (0.0 + half[i]);
                  }
            }
            //// (stock's edge<2>.partials_ (0) += 0.5 * (half * half^T - inv_Sigma): the outer product's element
            ////  rhs(j) lhs(i) = half_j half_i, less inv_Sigma(i, j), times 0.5, added to 0)
            const auto partial = [&](const long i, const long j) -> double {
                  return 0.0 + 0.5 * (half[j] * half[i] - inv_Sigma[i + j * N]);
            };
            if (Sigma_varis_ != nullptr) {
                  for (long j = 0; j < N; j++) {
                        for (long i = 0; i < N; i++) {
                              stan::math::vari* const s = Sigma_varis_[i + j * N];
                              if (s != nullptr) s->adj_ += adj_ * partial(i, j);
                        }
                  }
                  return;
            }
            ac::gp_chol_thread_state& st = ac::gp_chol_state();
            if (cov_idx_ < 0 || cov_idx_ >= st.used_slots) return;
            ac::gp_matrix_slot& cov_slot = st.slots[static_cast<std::size_t>(cov_idx_)];
            if (cov_slot.eval != evaluation_) return;
            //// (cut CV1 (b), the checker's condition (1): stock's column-major adds into the ONE shared vari of (i, j)
            ////  and (j, i), adj P(i, j) then adj P(j, i), here into the covariance slot's L_adj element by element onto
            ////  what a later reader left (the first reader's from 0); the covariance's own node, gp_cov_vari, runs its
            ////  reverse once on the sum)
            ac::ensure_gp_chol_L_adj(cov_slot);
            const bool the_first_reader = !cov_slot.L_adj_initialized;
            for (long j = 0; j < N; j++) {
                  const double before_the_diagonal = the_first_reader ? 0.0 : cov_slot.L_adj.coeff(j, j);
                  cov_slot.L_adj.coeffRef(j, j) = before_the_diagonal + adj_ * partial(j, j);
                  for (long i = j + 1; i < N; i++) {
                        const double before = the_first_reader ? 0.0 : cov_slot.L_adj.coeff(i, j);
                        cov_slot.L_adj.coeffRef(i, j) = (before + adj_ * partial(i, j)) + adj_ * partial(j, i);
                  }
            }
            cov_slot.L_adj_initialized = true;

      }

};
template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_gp_mn : std::false_type {};
template <typename Y, typename Mu, typename M>
struct call_is_gp_mn<stan::math::var, ::nico::chunked_var::call::of_multi_normal_lpdf, Y, Mu, M>
    : std::integral_constant<bool,
          std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix>::value
              && is_gp_eigen_col_or_row_vec<std::decay_t<Y>>::value
              && is_gp_eigen_col_or_row_vec<std::decay_t<Mu>>::value> {};

template <typename Y, typename Mu, typename M>
inline bool gp_mn_is_taken(const Y& y,
                           const Mu& mu,
                           const M& m) {

      return y.size() > 0 && mu.size() > 0 && gp_chol_call_is_taken(m);

}
template <bool propto, typename Y, typename Mu, typename M>
inline stan::math::var gp_mn_taken(const Y& y,
                                   const Mu& mu,
                                   const M& m) {

#if defined(NICOSTAN_A4_FUSED)
      stan::math::check_positive("multi_normal_lpdf", "Covariance matrix rows", m.rows());
      stan::math::check_size_match("multi_normal_lpdf", "Size of random variable", y.size(),
                                   "size of location parameter", mu.size());
      stan::math::check_size_match("multi_normal_lpdf", "Size of random variable", y.size(),
                                   "rows of covariance parameter", m.rows());
      stan::math::check_size_match("multi_normal_lpdf", "Size of random variable", y.size(),
                                   "columns of covariance parameter", m.cols());
      const ::nico::auto_chunking::var_matrix L_K = gp_chol_call_taken<false>(m);
      return gp_mnc_taken<propto>(y, mu, L_K);
#else
      //// (cut MN1: stock's one-vector overload, prim/prob/multi_normal_lpdf.hpp :160-249, line for line. Its checks
      ////  in its order: check_positive(rows); check_finite(mu) and check_not_nan(y), each on the whole vector (the
      ////  first failing element thrown by the scalar check under "name[i + 1]", throw_domain_error_vec's own text);
      ////  the three size matches; check_symmetric; the LDLT and check_ldlt_factor)
      namespace ac = ::nico::auto_chunking;
      static constexpr const char* function = "multi_normal_lpdf";
      stan::math::check_positive(function, "Covariance matrix rows", m.rows());
      const long N = static_cast<long>(m.rows());
      const long size_y = static_cast<long>(y.size());
      const long size_mu = static_cast<long>(mu.size());
      static_assert(sizeof(stan::math::vari*) == sizeof(double), "a vari pointer fits in one number");
      const auto value_and_vari = [](const auto& v, const long i, stan::math::vari** const varis) -> double {
            if constexpr (std::is_same<std::decay_t<decltype(v)>, ::nico::auto_chunking::var_vector>::value) {
                  const stan::math::var* const p = v.data();
                  varis[i] = p[i].vi_;
                  return p[i].val();
            } else if constexpr (std::is_same<stan::scalar_type_t<std::decay_t<decltype(v)>>, stan::math::var>::value) {
                  const stan::math::var vi = v.coeff(i);
                  varis[i] = vi.vi_;
                  return vi.val();
            } else {
                  return v.coeff(i);
            }
      };
      constexpr bool y_is_var = std::is_same<stan::scalar_type_t<std::decay_t<Y>>, stan::math::var>::value;
      constexpr bool mu_is_var = std::is_same<stan::scalar_type_t<std::decay_t<Mu>>, stan::math::var>::value;
      double* const y_val = ac::numbers_kept_for_a_read(std::max(1L, size_y));
      double* const mu_val = ac::numbers_of_the_evaluation(std::max(1L, size_mu));
      stan::math::vari** const y_varis
          = y_is_var ? reinterpret_cast<stan::math::vari**>(ac::numbers_of_the_evaluation(std::max(1L, size_y))) : nullptr;
      stan::math::vari** const mu_varis
          = mu_is_var ? reinterpret_cast<stan::math::vari**>(ac::numbers_of_the_evaluation(std::max(1L, size_mu))) : nullptr;
      for (long i = 0; i < size_mu; i++) mu_val[i] = value_and_vari(mu, i, mu_varis);
      for (long i = 0; i < size_y; i++) y_val[i] = value_and_vari(y, i, y_varis);
      for (long i = 0; i < size_mu; i++) {
            if (!std::isfinite(mu_val[i])) {
                  const std::string name = "Location parameter[" + std::to_string(i + 1) + "]";
                  stan::math::check_finite(function, name.c_str(), mu_val[i]);
            }
      }
      for (long i = 0; i < size_y; i++) {
            if (std::isnan(y_val[i])) {
                  const std::string name = "Random variable[" + std::to_string(i + 1) + "]";
                  stan::math::check_not_nan(function, name.c_str(), y_val[i]);
            }
      }
      stan::math::check_size_match(function, "Size of random variable", size_y, "size of location parameter", size_mu);
      stan::math::check_size_match(function, "Size of random variable", size_y, "rows of covariance parameter", m.rows());
      stan::math::check_size_match(function, "Size of random variable", size_y, "columns of covariance parameter", m.cols());
      //// (Sigma's lower into the LDLT's own matrix: a GP covariance from its slot; any other Sigma from its values)
      const auto& s = reinterpret_cast<const ac::var_matrix_storage&>(m);
      const long cov_idx = ac::gp_matrix_slot_index(s, m.rows(), m.cols());
      ac::gp_chol_thread_state& st = ac::gp_chol_state();
      const bool of_a_gp_covariance = cov_idx >= 0 && st.slots[static_cast<std::size_t>(cov_idx)].kind == ac::gp_slot_cov;
      double* const ldlt_ptr = ac::numbers_of_the_evaluation(N * N);
      Eigen::Map<Eigen::Matrix<double, -1, -1>> ldlt_matrix(ldlt_ptr, N, N);
      stan::math::vari** Sigma_varis = nullptr;
      if (of_a_gp_covariance) {
            //// (check_symmetric left out: a GP covariance is one vari for (i, j) and (j, i), so stock's check passes
            ////  bit for bit on it; any other Sigma takes the check below)
            ac::gp_matrix_slot& cov_slot = st.slots[static_cast<std::size_t>(cov_idx)];
            //// (cut CV1 (e): a reader is counted only; the covariance's node sums every reader's adds, CV1)
            cov_slot.readers_of_the_covariance += 1;
            gp_fill_the_lower_of_a_covariance(cov_slot, ac::gp_offdiag_owner(st, cov_slot), ldlt_ptr, N, false);
      } else {
            const stan::math::var* const raw = m.data();
            Sigma_varis = reinterpret_cast<stan::math::vari**>(ac::numbers_of_the_evaluation(N * N));
            for (long q = 0; q < N * N; q++) Sigma_varis[q] = raw[q].vi_;
            //// (stock's check_symmetric: its loops, its tolerance and its text)
            for (long a = 0; a < N; a++) {
                  for (long c = a + 1; c < N; c++) {
                        const double y_ac = raw[a + c * N].val();
                        const double y_ca = raw[c + a * N].val();
                        if (!(std::fabs(y_ac - y_ca) <= stan::math::CONSTRAINT_TOLERANCE)) {
                              std::ostringstream msg1;
                              msg1 << "is not symmetric. " << "Covariance matrix" << "[" << stan::error_index::value + a << ","
                                   << stan::error_index::value + c << "] = ";
                              std::string msg1_str(msg1.str());
                              std::ostringstream msg2;
                              msg2 << ", but " << "Covariance matrix" << "[" << stan::error_index::value + c << ","
                                   << stan::error_index::value + a << "] = " << y_ca;
                              std::string msg2_str(msg2.str());
                              stan::math::throw_domain_error(function, "Covariance matrix", y_ac, msg1_str.c_str(), msg2_str.c_str());
                        }
                  }
            }
            for (long j = 0; j < N; j++) {
                  for (long i = j; i < N; i++) ldlt_matrix.coeffRef(i, j) = raw[i + j * N].val();
            }
      }
      //// (stock's make_ldlt_factor: Eigen's LDLT::compute, Eigen 3.4 Cholesky/LDLT.h :499-529, on the workspace: its
      ////  ldlt_inplace<Lower>::unblocked line for line, by the tree's one copy, ldlt_steps_in_the_store (functions/
      ////  inverse_spd.hpp), its transpositions N ints in the store; compute's L1 norm feeds only rcond(), which
      ////  nothing here reads. Then check_ldlt_factor's lines and text)
      static_assert(sizeof(int) <= sizeof(double), "an int fits in one number");
      int* const transpositions = reinterpret_cast<int*>(ac::numbers_of_the_evaluation(N));
      //// (cut MN1 c: no store of each step's A21 before its division: only lkj_corr's reverse reads it, LS1's nullptr)
      double* const temp_store = ac::numbers_of_the_evaluation(N);
      Eigen::internal::SignMatrix sign = Eigen::internal::ZeroSign;
      const bool ldlt_success
          = ::nico::chunked_functions::ldlt_steps_in_the_store(ldlt_ptr, nullptr, temp_store, transpositions, N, sign);
      const bool is_positive = sign == Eigen::internal::PositiveSemiDef || sign == Eigen::internal::ZeroSign;
      if (!(ldlt_success && is_positive && (ldlt_matrix.diagonal().array() > 0).all())) {
            std::ostringstream msg;
            msg << "is not positive definite.  last conditional variance is ";
            std::string msg_str(msg.str());
            const double too_small = ldlt_matrix.diagonal().tail(1)(0);
            stan::math::throw_domain_error(function, "LDLT_Factor of covariance parameter", too_small, msg_str.c_str(), ".");
      }
      double logp = 0.0;
      if constexpr (!propto) {
            logp += stan::math::NEG_LOG_SQRT_TWO_PI * static_cast<double>(size_y);
      }
      //// (y_val_minus_mu_val = eval(y_val - mu_val), in y_val's numbers)
      for (long i = 0; i < N; i++) y_val[i] = y_val[i] - mu_val[i];
      const Eigen::Map<const Eigen::Matrix<double, -1, 1>> y_val_minus_mu_val(y_val, N);
      //// (inv_Sigma = mdivide_left_ldlt(ldlt, Identity): LDLT::_solve_impl, Eigen 3.4 LDLT.h :574-610, in place)
      double* const inv_Sigma_ptr = ac::numbers_of_the_evaluation(N * N);
      Eigen::Map<Eigen::Matrix<double, -1, -1>> inv_Sigma(inv_Sigma_ptr, N, N);
      inv_Sigma.setIdentity();
      //// (dst = m_transpositions * rhs: the swaps in order, in place)
      ::nico::chunked_functions::transpositions_of_the_ldlt_on_rows(inv_Sigma, transpositions, true);
      ldlt_matrix.triangularView<Eigen::UnitLower>().solveInPlace(inv_Sigma);
      const double tolerance = (std::numeric_limits<double>::min)();
      for (long i = 0; i < N; i++) {
            const double d_i = ldlt_matrix.coeff(i, i);
            if (std::abs(d_i) > tolerance) {
                  inv_Sigma.row(i) /= d_i;
            } else {
                  inv_Sigma.row(i).setZero();
            }
      }
      ldlt_matrix.transpose().triangularView<Eigen::UnitUpper>().solveInPlace(inv_Sigma);
      //// (dst = m_transpositions.transpose() * dst: the swaps from the last, in place)
      ::nico::chunked_functions::transpositions_of_the_ldlt_on_rows(inv_Sigma, transpositions, false);
      double* const half_ptr = ac::numbers_kept_for_a_read(N);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> half(half_ptr, N);
      half.noalias() = inv_Sigma * y_val_minus_mu_val;
      logp += -0.5 * stan::math::sum(stan::math::log(ldlt_matrix.diagonal().array()));
      logp += -0.5 * stan::math::dot_product(y_val_minus_mu_val, half);
      return stan::math::var(new gp_mn_vari(logp, of_a_gp_covariance ? cov_idx : -1, N, half_ptr, inv_Sigma_ptr, y_varis,
                                            mu_varis, Sigma_varis));
#endif

}

template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_gp_mdivide_vec : std::false_type {};
template <typename M, typename V>
struct call_is_gp_mdivide_vec<
    ::nico::auto_chunking::var_vector, ::nico::chunked_var::call::of_mdivide_left_tri_low, M, V>
    : std::integral_constant<bool,
          std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix>::value
              && gp_rhs_is_eigen_col<V>::value> {};
template <typename M, typename V>
struct call_is_gp_mdivide_vec<
    ::nico::auto_chunking::var_vector, ::nico::chunked_var::call::of_nico_mdivide_left_tri_low, M, V>
    : call_is_gp_mdivide_vec<::nico::auto_chunking::var_vector, ::nico::chunked_var::call::of_mdivide_left_tri_low, M, V> {};

template <typename M, typename V>
inline bool gp_mdivide_vec_is_taken(const M& m,
                                    const V& v) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()) return false;
      const auto& s = reinterpret_cast<const ac::var_matrix_storage&>(m);
      const long idx = ac::gp_matrix_slot_index(s, m.rows(), m.cols());
      return idx >= 0
             && ac::gp_chol_state().slots[static_cast<std::size_t>(idx)].kind
                    == ac::gp_slot_chol
             && m.rows() == m.cols() && m.cols() == v.size() && v.size() > 0;

}
template <typename M, typename V>
inline ::nico::auto_chunking::var_vector gp_mdivide_vec_taken(const M& m,
                                                              const V& v) {

      namespace ac = ::nico::auto_chunking;
      stan::math::check_square("mdivide_left_tri_low", "A", m);
      stan::math::check_multiplicable("mdivide_left_tri_low", "A", m, "b", v);
      const auto& s = reinterpret_cast<const ac::var_matrix_storage&>(m);
      const long chol_idx = ac::gp_matrix_slot_index(s, m.rows(), m.cols());
      const long N = static_cast<long>(m.rows());
      const long mv_idx = ac::alloc_gp_mv_slot(N, chol_idx);
      ac::gp_chol_thread_state& st = ac::gp_chol_state();
      ac::gp_lt_mv_slot& mv = st.mv_slots[static_cast<std::size_t>(mv_idx)];
      mv.mode = 1;
      const ac::gp_matrix_slot& chol = st.slots[static_cast<std::size_t>(chol_idx)];
      constexpr bool v_is_var
          = std::is_same<stan::scalar_type_t<std::decay_t<V>>, stan::math::var>::value;
      bool got_nuisance = false;
      if constexpr (std::is_same<std::decay_t<V>, ac::var_vector>::value) {
            const auto& vst = ac::storage_of(v);
            if (vst.nico_holds_an_operation()) {
                  const long op_k = static_cast<long>(vst.nico_operation()) - 1;
                  const ac::operation& vop = ac::state_of_this_thread().pool[op_k];
                  if (vop.reads_the_nuisance_block && vop.nuisance_values != nullptr
                      && vop.nuisance_gradient != nullptr && vop.nuisance_stride == 1) {
                        mv.z_val = Eigen::Map<const Eigen::Matrix<double, -1, 1>>(
                            vop.nuisance_values, N);
                        ::nico::auto_chunking::zero_the_nuisance_gradient_first_written(vop.nuisance_gradient,
                                                                                        static_cast<long>(N));
                        mv.z_adjoints = vop.nuisance_gradient;
                        got_nuisance = true;
                  }
            }
      }
      if constexpr (v_is_var) {
            if (!got_nuisance) {
                  mv.z_varis = static_cast<stan::math::vari**>(
                      ac::bytes_on_the_arena(
                          static_cast<std::size_t>(N) * sizeof(stan::math::vari*)));
                  if constexpr (std::is_same<std::decay_t<V>, ac::var_vector>::value) {
                        const stan::math::var* const vp = v.data();
                        for (long i = 0; i < N; i++) {
                              mv.z_val.coeffRef(i) = vp[i].val();
                              mv.z_varis[i] = vp[i].vi_;
                        }
                  } else {
                        for (long i = 0; i < N; i++) {
                              const stan::math::var vi = v.coeff(i);
                              mv.z_val.coeffRef(i) = vi.val();
                              mv.z_varis[i] = vi.vi_;
                        }
                  }
            }
      } else if (!got_nuisance) {
            for (long i = 0; i < N; i++) mv.z_val.coeffRef(i) = v.coeff(i);
      }
      mv.f_vals = mv.z_val;
      if (chol.tiled_L_ready) {
            ac::gp_tiled_tril_solve_vec(chol, mv.f_vals.data());
      } else {
            ac::ensure_gp_chol_mat(const_cast<ac::gp_matrix_slot&>(chol));
            chol.mat.triangularView<Eigen::Lower>().solveInPlace(mv.f_vals);
      }
      (void)(new ac::gp_lt_mv_vari(mv_idx));
      ac::var_vector out;
      if (ac::rows_are_cut(N) && ac::chunking_is_on()) {
            ac::storage_of(out).nico_hold(ac::hold_gp_lt_mv_operation(mv_idx, N), N);
      } else {
            out.resize(N);
            for (long i = 0; i < N; i++) out.coeffRef(i) = ac::ensure_gp_mv_replay_var(mv, i);
      }
      return out;

}

template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_gp_mdivide_mat : std::false_type {};
template <typename M, typename B>
struct call_is_gp_mdivide_mat<
    ::nico::auto_chunking::var_matrix, ::nico::chunked_var::call::of_mdivide_left_tri_low, M, B>
    : std::integral_constant<bool,
          std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix>::value
              && gp_rhs_is_eigen_mat<B>::value> {};
template <typename M, typename B>
struct call_is_gp_mdivide_mat<
    ::nico::auto_chunking::var_matrix, ::nico::chunked_var::call::of_nico_mdivide_left_tri_low, M, B>
    : call_is_gp_mdivide_mat<::nico::auto_chunking::var_matrix, ::nico::chunked_var::call::of_mdivide_left_tri_low, M, B> {};

template <typename M, typename B>
inline bool gp_mdivide_mat_is_taken(const M& m,
                                    const B& b) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()) return false;
      const auto& s = reinterpret_cast<const ac::var_matrix_storage&>(m);
      const long idx = ac::gp_matrix_slot_index(s, m.rows(), m.cols());
      return idx >= 0
             && ac::gp_chol_state().slots[static_cast<std::size_t>(idx)].kind
                    == ac::gp_slot_chol
             && m.rows() == m.cols() && m.cols() == b.rows()
             && b.rows() > 0 && b.cols() > 0
             && !ac::bigger_than_min_of_50_and_chunk_size(static_cast<long>(b.cols()));

}
template <typename M, typename B>
inline ::nico::auto_chunking::var_matrix gp_mdivide_mat_taken(const M& m,
                                                              const B& b) {

      namespace ac = ::nico::auto_chunking;
      stan::math::check_square("mdivide_left_tri_low", "A", m);
      stan::math::check_multiplicable("mdivide_left_tri_low", "A", m, "b", b);
      const long N = static_cast<long>(m.rows());
      const long D = static_cast<long>(b.cols());
      ac::var_matrix out;
      const auto col_of_b = [&](const long d) -> ac::var_vector {
            if constexpr (std::is_same<std::decay_t<B>, ac::var_matrix>::value) {
                  if (ac::element_is_the_engines(b)) return ac::column_of_a_matrix(b, d);
            }
            return b.col(d);
      };
      if (ac::rows_are_cut(N) && ac::chunking_is_on()) {
            auto& out_st = reinterpret_cast<ac::var_matrix_storage&>(out);
            out_st.nico_wait(N, D);
            for (long d = 0; d < D; d++) {
                  ac::var_vector col_v = [&]() {
                        if constexpr (
                            std::is_same<stan::scalar_type_t<std::decay_t<B>>, double>::value) {
                              return gp_mdivide_vec_taken(m, b.col(d));
                        } else {
                              return gp_mdivide_vec_taken(m, col_of_b(d));
                        }
                  }();
                  const std::uintptr_t op_num = ac::storage_of(col_v).nico_operation();
                  ac::operation_is_shared(op_num);
                  out_st.nico_hold_the_column(d, op_num);
            }
      } else {
            //// (cut R0A: N below the bound does not make the result small: its total N D is the rule's count; one of
            ////  min(49, chunk_size) elements or more stops by name, never made whole)
            if (ac::bigger_than_min_of_50_and_chunk_size(N * D)) {
                  ac::never_run_unchunked("a GP product whose rows are below the chunk but whose total N D is not", N * D);
            }
            out.resize(N, D);
            for (long d = 0; d < D; d++) {
                  if constexpr (
                      std::is_same<stan::scalar_type_t<std::decay_t<B>>, double>::value) {
                        out.col(d) = gp_mdivide_vec_taken(m, b.col(d));
                  } else {
                        out.col(d) = gp_mdivide_vec_taken(m, col_of_b(d));
                  }
            }
      }
      return out;

}

template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_gp_diagonal : std::false_type {};
template <typename M>
struct call_is_gp_diagonal<::nico::auto_chunking::var_vector, ::nico::chunked_var::call::of_diagonal, M>
    : std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix> {};

template <typename M>
inline bool gp_diagonal_is_taken(const M& m) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()) return false;
      const auto& s = reinterpret_cast<const ac::var_matrix_storage&>(m);
      return ac::gp_matrix_slot_index(s, m.rows(), m.cols()) >= 0 && m.rows() > 0;

}
template <typename M>
inline ::nico::auto_chunking::var_vector gp_diagonal_taken(const M& m) {

      namespace ac = ::nico::auto_chunking;
      const auto& s = reinterpret_cast<const ac::var_matrix_storage&>(m);
      const long slot_idx = ac::gp_matrix_slot_index(s, m.rows(), m.cols());
      const long N = static_cast<long>(m.rows());
      const long mv_idx = ac::alloc_gp_mv_slot(N, slot_idx);
      ac::gp_chol_thread_state& st = ac::gp_chol_state();
      ac::gp_lt_mv_slot& mv = st.mv_slots[static_cast<std::size_t>(mv_idx)];
      mv.mode = 2;
      const ac::gp_matrix_slot& slot = st.slots[static_cast<std::size_t>(slot_idx)];
      if (slot.kind == ac::gp_slot_chol) {
            if (slot.tiled_L_ready) {
                  const long B = slot.tile_B;
                  const long T = slot.tile_T;
                  const long B2 = B * B;
                  const double* const lbase = slot.L_tiles.data();
                  for (long tk = 0; tk < T; tk++) {
                        const long k0 = tk * B;
                        const long bk = (B < (N - k0)) ? B : (N - k0);
                        const double* const tptr = lbase + ac::gp_tile_index(tk, tk) * B2;
                        for (long c = 0; c < bk; c++) mv.f_vals.coeffRef(k0 + c) = tptr[c + c * bk];
                  }
            } else if (slot.lr_rank > 0 && (slot.lr_mat_initialized == false)) {
                  mv.f_vals = Eigen::Map<const Eigen::Matrix<double, -1, 1>>(slot.lr_d, N);
            } else {
                  mv.f_vals = slot.mat.diagonal();
            }
      } else if (slot.has_diag_vec) {
            mv.f_vals = slot.diag_vec;
      } else {
            mv.f_vals.setConstant(N, slot.diag_val);
      }
      (void)(new ac::gp_lt_mv_vari(mv_idx));
      ac::var_vector out;
      if (ac::rows_are_cut(N) && ac::chunking_is_on()) {
            ac::storage_of(out).nico_hold(ac::hold_gp_lt_mv_operation(mv_idx, N), N);
      } else {
            out.resize(N);
            for (long i = 0; i < N; i++) out.coeffRef(i) = ac::ensure_gp_mv_replay_var(mv, i);
      }
      return out;

}

template <typename Plain, ::nico::chunked_var::call name, typename... P>
struct call_is_gp_glm : std::false_type {};
template <typename Y, typename M, typename A, typename B>
struct call_is_gp_glm<stan::math::var, ::nico::chunked_var::call::of_bernoulli_logit_glm_lpmf, Y, M, A, B>
    : std::integral_constant<bool,
          std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix>::value
              && is_gp_eigen_col_or_row_vec<std::decay_t<B>>::value> {};
template <typename Y, typename M, typename A, typename B>
struct call_is_gp_glm<stan::math::var, ::nico::chunked_var::call::of_poisson_log_glm_lpmf, Y, M, A, B>
    : std::integral_constant<bool,
          std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix>::value
              && is_gp_eigen_col_or_row_vec<std::decay_t<B>>::value> {};
template <typename Y, typename M, typename A, typename B>
struct call_is_gp_glm<stan::math::var, ::nico::chunked_var::call::of_nico_bernoulli_logit_glm_lpmf, Y, M, A, B>
    : call_is_gp_glm<stan::math::var, ::nico::chunked_var::call::of_bernoulli_logit_glm_lpmf, Y, M, A, B> {};
template <typename Y, typename M, typename A, typename B>
struct call_is_gp_glm<stan::math::var, ::nico::chunked_var::call::of_nico_poisson_log_glm_lpmf, Y, M, A, B>
    : call_is_gp_glm<stan::math::var, ::nico::chunked_var::call::of_poisson_log_glm_lpmf, Y, M, A, B> {};
template <typename Y, typename M, typename A, typename B, typename S>
struct call_is_gp_glm<stan::math::var, ::nico::chunked_var::call::of_normal_id_glm_lpdf, Y, M, A, B, S>
    : std::integral_constant<bool,
          std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix>::value
              && is_gp_eigen_col_or_row_vec<std::decay_t<B>>::value> {};
template <typename Y, typename M, typename B, typename C>
struct call_is_gp_glm<stan::math::var, ::nico::chunked_var::call::of_ordered_logistic_glm_lpmf, Y, M, B, C>
    : std::integral_constant<bool,
          std::is_same<std::decay_t<M>, ::nico::auto_chunking::var_matrix>::value
              && is_gp_eigen_col_or_row_vec<std::decay_t<B>>::value> {};

template <typename... P>
inline bool gp_glm_is_taken(const P&... p) {

      namespace ac = ::nico::auto_chunking;
      if (ac::state_of_this_thread().inside != 0 || !ac::evaluation_runs()) return false;
      auto tup = std::forward_as_tuple(p...);
      const auto& m = std::get<1>(tup);
      const auto& s = reinterpret_cast<const ac::var_matrix_storage&>(m);
      const long idx = ac::gp_matrix_slot_index(s, m.rows(), m.cols());
      return idx >= 0
             && ac::gp_chol_state().slots[static_cast<std::size_t>(idx)].kind == ac::gp_slot_chol
             && m.rows() > 0;

}
template <typename Y, typename M, typename B>
inline bool gp_glm_beta_matches(const Y&,
                                const M& m,
                                const B& beta) {

      return m.cols() == beta.size() && beta.size() > 0;

}
template <::nico::chunked_var::call name, typename Y, typename M, typename A, typename B>
inline bool gp_glm_args_ok(const Y&,
                           const M& m,
                           const A& alpha,
                           const B& beta) {

      if constexpr (name == ::nico::chunked_var::call::of_ordered_logistic_glm_lpmf) {
            return gp_glm_beta_matches(m, m, alpha);
      } else {
            if (!gp_glm_beta_matches(m, m, beta)) return false;
            if constexpr (!is_gp_scalar_arg<A>::value) return alpha.size() == m.rows();
            else return true;
      }

}
template <::nico::chunked_var::call name, typename Y, typename M, typename A, typename B, typename S>
inline bool gp_glm_args_ok(const Y&,
                           const M& m,
                           const A& alpha,
                           const B& beta,
                           const S&) {

      if (!gp_glm_beta_matches(m, m, beta)) return false;
      if constexpr (!is_gp_scalar_arg<A>::value) return alpha.size() == m.rows();
      else return true;

}
class gp_bernoulli_glm_vari final : public stan::math::vari {

      const long chol_idx_;
      const long N_;
      const double* const z_ptr_;
      const double* const deriv_ptr_;
      double* const z_adj_;
      stan::math::vari** const z_varis_;
      stan::math::vari* const alpha_scalar_vari_;
      stan::math::vari** const alpha_vec_varis_;
      const long evaluation_;

 public:
      gp_bernoulli_glm_vari(
          const double lp_val,
          const long chol_idx,
          const long N,
          const double* const z_ptr,
          const double* const deriv_ptr,
          double* const z_adj,
          stan::math::vari** const z_varis,
          stan::math::vari* const alpha_scalar_vari,
          stan::math::vari** const alpha_vec_varis)
          : stan::math::vari(lp_val),
            chol_idx_(chol_idx),
            N_(N),
            z_ptr_(z_ptr),
            deriv_ptr_(deriv_ptr),
            z_adj_(z_adj),
            z_varis_(z_varis),
            alpha_scalar_vari_(alpha_scalar_vari),
            alpha_vec_varis_(alpha_vec_varis),
            evaluation_(::nico::auto_chunking::state_of_this_thread().evaluations) {}
      void chain() final {

            if (adj_ == 0.0
                || evaluation_ != ::nico::auto_chunking::state_of_this_thread().evaluations) {
                  return;
            }
            ::nico::auto_chunking::gp_chol_thread_state& st = ::nico::auto_chunking::gp_chol_state();
            if (chol_idx_ < 0 || chol_idx_ >= st.used_slots) {
                  return;
            }
            ::nico::auto_chunking::gp_matrix_slot& chol = st.slots[static_cast<std::size_t>(chol_idx_)];
            if (chol.eval != evaluation_) {
                  return;
            }
            namespace ac = ::nico::auto_chunking;
            //// (cut PR1: in a loop chunk's probe pass the GP slot's change is no add, so the undo cannot mirror it)
            if (__builtin_expect(::nico::auto_chunking::off_tls_aux().c09_probe_pass_of_the_evaluation
                                     == ::nico::auto_chunking::state_of_this_thread().evaluations, 0)) {
                  ::nico::auto_chunking::off_tls_aux().c09_probe_reached_an_unmirrored_site = true;
            }
            //// (cut SA1: a loop chunk's seeded pass would change the GP slot, which the pass never sets back)
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == ac::state_of_this_thread().evaluations, 0)) {
                  ac::never_run_unchunked("a loop chunk's seeded pass runs gp_bernoulli_glm_vari (its adds change the GP slot)", N_);
            }
            const Eigen::Map<const Eigen::Matrix<double, -1, 1>> z(z_ptr_, N_);
            const Eigen::Map<const Eigen::Matrix<double, -1, 1>> d_raw(deriv_ptr_, N_);
            double* const d_ptr = ac::numbers_kept_for_a_read(N_);
            Eigen::Map<Eigen::Matrix<double, -1, 1>> d(d_ptr, N_);
            d.noalias() = adj_ * d_raw;
            if (alpha_scalar_vari_ != nullptr) {
                  alpha_scalar_vari_->adj_ += d.sum();
            } else if (alpha_vec_varis_ != nullptr) {
                  for (long i = 0; i < N_; i++) {
                        if (alpha_vec_varis_[i] != nullptr) {
                              alpha_vec_varis_[i]->adj_ += d.coeff(i);
                        }
                  }
            }
            if (z_adj_ != nullptr) {
                  if (chol.tiled_L_ready) {
                        ac::gp_tiled_tril_T_mul_add(chol, d_ptr, z_adj_, false);
                  } else if (chol.lr_rank > 0 && (chol.lr_mat_initialized == false)) {
                        ac::gp_lr_tril_T_mul_add(chol, d_ptr, z_adj_, false);
                  } else {
                        Eigen::Map<Eigen::Matrix<double, -1, 1>>(z_adj_, N_).noalias()
                            += chol.mat.triangularView<Eigen::Lower>().transpose() * d;
                  }
            } else if (z_varis_ != nullptr) {
                  double* const gz_ptr = ac::numbers_kept_for_a_read(N_);
                  if (chol.tiled_L_ready) {
                        ac::gp_tiled_tril_T_mul_add(chol, d_ptr, gz_ptr, true);
                  } else if (chol.lr_rank > 0 && (chol.lr_mat_initialized == false)) {
                        ac::gp_lr_tril_T_mul_add(chol, d_ptr, gz_ptr, true);
                  } else {
                        Eigen::Map<Eigen::Matrix<double, -1, 1>> gz(gz_ptr, N_);
                        gz.noalias() = chol.mat.triangularView<Eigen::Lower>().transpose() * d;
                  }
                  for (long j = 0; j < N_; j++) {
                        if (z_varis_[j] != nullptr) z_varis_[j]->adj_ += gz_ptr[j];
                  }
            }
            ac::accumulate_gp_chol_rank1(chol, 1.0, d_ptr, z_ptr_, nullptr);

      }

};
template <bool propto, bool nico = false, typename Y, typename M, typename A, typename B>
inline stan::math::var gp_bernoulli_glm_direct(const Y& y,
                                               const M& m,
                                               const A& alpha,
                                               const B& beta,
                                               const double* const nuis_vals,
                                               double* const nuis_grad) {

      namespace ac = ::nico::auto_chunking;
      static constexpr const char* fn = "bernoulli_logit_glm_lpmf";
      const long N = static_cast<long>(m.rows());
      if constexpr (std::is_same<std::decay_t<Y>, std::vector<int>>::value) {
            if (y.size() != 1U) {
                  stan::math::check_consistent_size(
                      fn, "Vector of dependent variables", y, static_cast<std::size_t>(N));
            }
            if (y.empty()) return stan::math::var(0.0);
      }
      stan::math::check_size_match(
          fn, "Columns of matrix of independent variables", m.cols(),
          "Weight vector", beta.size());
      if constexpr (!is_gp_scalar_arg<A>::value) {
            stan::math::check_size_match(
                fn, "Rows of matrix of independent variables", N,
                "Size of intercept", alpha.size());
      }
      stan::math::check_bounded(fn, "Vector of dependent variables", y, 0, 1);
      const auto& s = reinterpret_cast<const ac::var_matrix_storage&>(m);
      const long chol_idx = ac::gp_matrix_slot_index(s, m.rows(), m.cols());
      const ac::gp_matrix_slot& chol = ac::gp_chol_state().slots[static_cast<std::size_t>(chol_idx)];
      double* const z_ptr = ac::numbers_kept_for_a_read(N);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> z_vec(z_ptr, N);
      constexpr bool b_is_var
          = std::is_same<stan::scalar_type_t<std::decay_t<B>>, stan::math::var>::value;
      stan::math::vari** z_varis = nullptr;
      if (nuis_vals != nullptr) {
            std::memcpy(z_ptr, nuis_vals, static_cast<std::size_t>(N) * sizeof(double));
      } else if constexpr (b_is_var) {
            z_varis = static_cast<stan::math::vari**>(
                ac::bytes_on_the_arena(static_cast<std::size_t>(N) * sizeof(stan::math::vari*)));
            if constexpr (std::is_same<std::decay_t<B>, ac::var_vector>::value) {
                  const stan::math::var* const bp = beta.data();
                  for (long i = 0; i < N; i++) {
                        z_ptr[i] = bp[i].val();
                        z_varis[i] = bp[i].vi_;
                  }
            } else {
                  for (long i = 0; i < N; i++) {
                        const stan::math::var bi = beta.coeff(i);
                        z_ptr[i] = bi.val();
                        z_varis[i] = bi.vi_;
                  }
            }
      } else {
            for (long i = 0; i < N; i++) z_ptr[i] = beta.coeff(i);
      }
      stan::math::vari* alpha_scalar_vari = nullptr;
      stan::math::vari** alpha_vec_varis = nullptr;
      double alpha_scalar_val = 0.0;
      double* alpha_vec_ptr = nullptr;
      if constexpr (is_gp_scalar_arg<A>::value) {
            alpha_scalar_val = gp_scalar_val(alpha);
            alpha_scalar_vari = gp_scalar_vari(alpha);
      } else {
            alpha_vec_ptr = ac::numbers_kept_for_a_read(N);
            constexpr bool a_is_var
                = std::is_same<stan::scalar_type_t<std::decay_t<A>>, stan::math::var>::value;
            if constexpr (a_is_var) {
                  alpha_vec_varis = static_cast<stan::math::vari**>(
                      ac::bytes_on_the_arena(
                          static_cast<std::size_t>(N) * sizeof(stan::math::vari*)));
                  if constexpr (std::is_same<std::decay_t<A>, ac::var_vector>::value) {
                        const stan::math::var* const ap = alpha.data();
                        for (long i = 0; i < N; i++) {
                              alpha_vec_ptr[i] = ap[i].val();
                              alpha_vec_varis[i] = ap[i].vi_;
                        }
                  } else {
                        for (long i = 0; i < N; i++) {
                              const stan::math::var ai = alpha.coeff(i);
                              alpha_vec_ptr[i] = ai.val();
                              alpha_vec_varis[i] = ai.vi_;
                        }
                  }
            } else {
                  for (long i = 0; i < N; i++) alpha_vec_ptr[i] = alpha.coeff(i);
            }
      }
      double* const work_arena = ac::numbers_kept_for_a_read(4 * N);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> ytheta_m(work_arena, N);
      Eigen::Map<Eigen::Array<double, -1, 1>> ytheta(work_arena, N);
      Eigen::Map<Eigen::Array<double, -1, 1>> signs(work_arena + N, N);
      double* const deriv_ptr = work_arena + 2 * N;
      Eigen::Map<Eigen::Array<double, -1, 1>> deriv_arr(deriv_ptr, N);
      Eigen::Map<Eigen::Array<double, -1, 1>> exp_m_yt(work_arena + 3 * N, N);
      if (chol.tiled_L_ready) {
            ac::gp_tiled_tril_mul_vec(chol, z_ptr, work_arena);
      } else if (chol.lr_rank > 0 && (chol.lr_mat_initialized == false)) {
            ac::gp_lr_tril_mul_vec(chol, z_ptr, work_arena);
      } else {
            ytheta_m.noalias() = chol.mat.triangularView<Eigen::Lower>() * z_vec;
      }
      if constexpr (is_gp_scalar_arg<A>::value) {
            ytheta += alpha_scalar_val;
      } else {
            ytheta += Eigen::Map<const Eigen::Array<double, -1, 1>>(alpha_vec_ptr, N);
      }
      //// (nico_bernoulli_logit_glm_lpmf: on the predictor L z + alpha, the call's own NicoSIMD pass,
      ////  d log p / d f in the derivative's column; an outcome out of range or a predictor not finite: Stan's
      ////  formulas below, whose checks throw)
      if constexpr (nico && std::is_same<std::decay_t<Y>, std::vector<int>>::value) {
            if (static_cast<long>(y.size()) == N) {
                  bool bad = false;
                  const double logp = ::nico::chunked_var::kernel_nico_log_glm_of_a_chunk::bernoulli_logit(
                      y.data(), static_cast<int>(N), 0, nullptr, 0, nullptr, work_arena, 0.0, deriv_ptr, nullptr,
                      nullptr, bad);
                  if (!bad && std::isfinite(logp)) {
                        return stan::math::var(new gp_bernoulli_glm_vari(
                            logp, chol_idx, N, z_ptr, deriv_ptr, nuis_grad, z_varis,
                            alpha_scalar_vari, alpha_vec_varis));
                  }
            }
      }
      if constexpr (std::is_integral<std::decay_t<Y>>::value) {
            signs.setConstant(static_cast<double>(2 * static_cast<int>(y) - 1));
      } else {
            if (y.size() == 1U) {
                  signs.setConstant(static_cast<double>(2 * y[0] - 1));
            } else {
                  for (long i = 0; i < N; i++) {
                        signs.coeffRef(i) = static_cast<double>(2 * y[static_cast<std::size_t>(i)] - 1);
                  }
            }
      }
      ytheta *= signs;
      static constexpr double cutoff = 20.0;
      exp_m_yt = (-ytheta).exp();
      const double logp = (ytheta > cutoff)
                              .select(-exp_m_yt,
                                      (ytheta < -cutoff).select(ytheta, -exp_m_yt.log1p()))
                              .sum();
      if (!std::isfinite(logp)) {
            stan::math::check_finite(fn, "Weight vector", z_vec);
            if constexpr (is_gp_scalar_arg<A>::value) {
                  stan::math::check_finite(fn, "Intercept", alpha_scalar_val);
            } else {
                  stan::math::check_finite(
                      fn, "Intercept", Eigen::Map<const Eigen::Matrix<double, -1, 1>>(alpha_vec_ptr, N));
            }
            stan::math::check_finite(fn, "Matrix of independent variables", ytheta);
      }
      deriv_arr = (ytheta > cutoff)
                      .select(-exp_m_yt,
                              (ytheta < -cutoff)
                                  .select(signs, signs * exp_m_yt / (exp_m_yt + 1.0)));
      return stan::math::var(new gp_bernoulli_glm_vari(
          logp, chol_idx, N, z_ptr, deriv_ptr, nuis_grad, z_varis,
          alpha_scalar_vari, alpha_vec_varis));

}
#ifdef NICOSTAN_A4_FUSED
template <::nico::chunked_var::call name, bool propto, typename Y, typename M, typename A, typename B>
inline stan::math::var gp_glm_taken(const Y& y,
                                    const M& m,
                                    const A& alpha,
                                    const B& beta) {

      namespace ac = ::nico::auto_chunking;
      const long N = static_cast<long>(m.rows());
      if constexpr (name == ::nico::chunked_var::call::of_bernoulli_logit_glm_lpmf || name == ::nico::chunked_var::call::of_nico_bernoulli_logit_glm_lpmf) {
            if constexpr ((std::is_integral<std::decay_t<Y>>::value
                           || std::is_same<std::decay_t<Y>, std::vector<int>>::value)
                          && (is_gp_scalar_arg<A>::value
                              || is_gp_eigen_col_or_row_vec<std::decay_t<A>>::value)) {
                  bool alpha_plain = true;
                  if constexpr (std::is_same<std::decay_t<A>, ac::var_vector>::value) {
                        alpha_plain = !ac::element_is_the_engines(alpha);
                  }
                  bool beta_nuisance = false;
                  bool beta_plain = true;
                  const double* nuis_vals = nullptr;
                  double* nuis_grad = nullptr;
                  if constexpr (std::is_same<std::decay_t<B>, ac::var_vector>::value) {
                        const auto& vst = ac::storage_of(beta);
                        if (vst.nico_holds_an_operation()) {
                              beta_plain = false;
                              const long op_k = static_cast<long>(vst.nico_operation()) - 1;
                              const ac::operation& vop = ac::state_of_this_thread().pool[op_k];
                              if (vop.reads_the_nuisance_block && vop.nuisance_values != nullptr
                                  && vop.nuisance_gradient != nullptr
                                  && vop.nuisance_stride == 1) {
                                    beta_nuisance = true;
                                    nuis_vals = vop.nuisance_values;
                                    ::nico::auto_chunking::zero_the_nuisance_gradient_first_written(
                                        vop.nuisance_gradient,
                                        (vop.R - 1) * vop.nuisance_stride + 1);
                                    nuis_grad = vop.nuisance_gradient;
                              }
                        } else if (ac::element_is_the_engines(beta)) {
                              beta_plain = false;
                        }
                  }
                  if (alpha_plain && (beta_nuisance || beta_plain)) {
                        return gp_bernoulli_glm_direct<propto, name == ::nico::chunked_var::call::of_nico_bernoulli_logit_glm_lpmf>(
                            y, m, alpha, beta, nuis_vals, nuis_grad);
                  }
            }
            stan::math::check_size_match(
                "bernoulli_logit_glm_lpmf", "Columns of matrix of independent variables", m.cols(),
                "Weight vector", beta.size());
            if constexpr (!is_gp_scalar_arg<A>::value) {
                  stan::math::check_size_match(
                      "bernoulli_logit_glm_lpmf", "Rows of matrix of independent variables", N,
                      "Size of intercept", alpha.size());
            }
            const ac::var_vector f = gp_multiply_vec_taken(m, beta);
            const auto eta = stan::math::add(alpha, f);
            if constexpr (std::is_same<std::decay_t<Y>, std::vector<int>>::value) {
                  if (y.size() == 1 && N > 1) {
                        return stan::math::bernoulli_logit_lpmf<propto>(y[0], eta);
                  }
            }
            return stan::math::bernoulli_logit_lpmf<propto>(y, eta);
      } else if constexpr (name == ::nico::chunked_var::call::of_poisson_log_glm_lpmf || name == ::nico::chunked_var::call::of_nico_poisson_log_glm_lpmf) {
            stan::math::check_size_match(
                "poisson_log_glm_lpmf", "Columns of matrix of independent variables", m.cols(),
                "Weight vector", beta.size());
            if constexpr (!is_gp_scalar_arg<A>::value) {
                  stan::math::check_size_match(
                      "poisson_log_glm_lpmf", "Rows of matrix of independent variables", N,
                      "Size of intercept", alpha.size());
            }
            const ac::var_vector f = gp_multiply_vec_taken(m, beta);
            const auto eta = stan::math::add(alpha, f);
            if constexpr (std::is_same<std::decay_t<Y>, std::vector<int>>::value) {
                  if (y.size() == 1 && N > 1) {
                        return stan::math::poisson_log_lpmf<propto>(y[0], eta);
                  }
            }
            return stan::math::poisson_log_lpmf<propto>(y, eta);
      } else {
            stan::math::check_size_match(
                "ordered_logistic_glm_lpmf", "Columns of matrix of independent variables", m.cols(),
                "Weight vector", alpha.size());
            const ac::var_vector f = gp_multiply_vec_taken(m, alpha);
            if constexpr (std::is_same<std::decay_t<Y>, std::vector<int>>::value) {
                  if (y.size() == 1 && N > 1) {
                        return stan::math::ordered_logistic_lpmf<propto>(y[0], f, beta);
                  }
            }
            return stan::math::ordered_logistic_lpmf<propto>(y, f, beta);
      }

}
#endif
#ifdef NICOSTAN_A4_FUSED
template <::nico::chunked_var::call name, bool propto, typename Y, typename M, typename A, typename B, typename S>
inline stan::math::var gp_glm_taken(const Y& y,
                                    const M& m,
                                    const A& alpha,
                                    const B& beta,
                                    const S& sigma) {

      namespace ac = ::nico::auto_chunking;
      const long N = static_cast<long>(m.rows());
      stan::math::check_size_match(
          "normal_id_glm_lpdf", "Columns of matrix of independent variables", m.cols(),
          "Weight vector", beta.size());
      if constexpr (!is_gp_scalar_arg<A>::value) {
            stan::math::check_size_match(
                "normal_id_glm_lpdf", "Rows of matrix of independent variables", N,
                "Size of intercept", alpha.size());
      }
      const ac::var_vector f = gp_multiply_vec_taken(m, beta);
      return stan::math::normal_lpdf<propto>(y, stan::math::add(alpha, f), sigma);

}
#endif
template <typename T>
struct is_plain_var_eigen : std::false_type {};
template <int Rows, int Cols, int Options>
struct is_plain_var_eigen<Eigen::Matrix<stan::math::var_value<double>, Rows, Cols, Options, Rows, Cols>>
    : std::integral_constant<bool, (Rows == -1 && Cols == 1) || (Rows == 1 && Cols == -1)
                                       || (Rows == -1 && Cols == -1)> {};

template <typename... P>
inline constexpr bool any_plain_var_eigen() noexcept {

      return (is_plain_var_eigen<std::decay_t<P>>::value || ...);

}

template <typename P>
inline decltype(auto) as_stan_map_if_c1(const P& p) noexcept {

      using T = std::decay_t<P>;
      if constexpr (is_plain_var_eigen<T>::value) {
            if constexpr (T::ColsAtCompileTime == 1) {
                  return Eigen::Map<const T>(p.data(), p.rows());
            } else if constexpr (T::RowsAtCompileTime == 1) {
                  return Eigen::Map<const T>(p.data(), p.cols());
            } else {
                  return Eigen::Map<const T>(p.data(), p.rows(), p.cols());
            }
      } else {
            return (p);
      }

}



