#pragma once
//// dot_product of two columns, either or both of vars, chunk by chunk (the one design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/rev/fun/dot_product.hpp (the sizes checked as
//// stock checks them, the value the sum of v1_i * v2_i in row order, the partial of v1_i is v2_i and of v2_i is v1_i),
//// here one node. The forward runs chunk by chunk over the rows (the calculator's chunk length), adding each row's
//// product to the value and writing each column of vars' partial in the store of the evaluation made once; a column
//// of numbers is read in place and has no partials. The one node's reverse adds the adjoint times the partials chunk
//// by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/err/check_matching_sizes.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD18: streaming vari node for dot_product(v_held, y_const) or dot_product(y_const, v_held) over a pure-numbers
////  held column DAG, Task 20b: 4 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_dot_product final : public stan::math::vari {

public:
      const long held_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const other_ptr_;

      node_of_streamed_dot_product(const double value,
                                   const long held_place,
                                   const long R,
                                   const long rows_of_a_chunk,
                                   const double* const other_ptr)
          : stan::math::vari(value),
            held_place_(held_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            other_ptr_(other_ptr) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            stream_pure_numbers_held_reverse(held_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         adjs[k] = seed * other_ptr_[b + k];
                                                   }
                                             });

      }

};

//// (cut SD33: TH2 streaming vari node for dot_product(v1_held, v2_held) over two pure-numbers held column DAGs,
////  4 scalar fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_dot_product_two_held final : public stan::math::vari {

public:
      const long v1_place_;
      const long v2_place_;
      const long R_;
      const long rows_of_a_chunk_;

      node_of_streamed_dot_product_two_held(const double value,
                                            const long v1_place,
                                            const long v2_place,
                                            const long R,
                                            const long rows_of_a_chunk)
          : stan::math::vari(value),
            v1_place_(v1_place),
            v2_place_(v2_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const auto on_chunk = [seed](const long,
                                         const long m,
                                         const double* const v1_vals,
                                         double* const v1_adjs,
                                         const double* const v2_vals,
                                         double* const v2_adjs) {
                  for (long k = 0; k < m; k++) {
                        v1_adjs[k] = seed * v2_vals[k];
                        v2_adjs[k] = seed * v1_vals[k];
                  }
            };
            stream_pure_numbers_two_held_reverse(v1_place_, v2_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

template <typename T_v1, typename T_v2>
stan::math::var dot_product_by_chunks(const T_v1& v1,
                                      const T_v2& v2) {

      stan::math::check_matching_sizes("dot_product", "v1", v1, "v2", v2);
      const long R = static_cast<long>(stan::math::size(v1));
      //// (cut SD18: Task 20b O(chunk_size) streaming path for dot_product(v_held, y_const) or dot_product(y_const, v_held))
      constexpr bool sd18_v1_contig_double
          = std::is_same<std::decay_t<T_v1>, std::vector<double>>::value
            || std::is_same<std::decay_t<T_v1>, Eigen::Matrix<double, -1, 1>>::value
            || std::is_same<std::decay_t<T_v1>, Eigen::Matrix<double, 1, -1>>::value
            || std::is_same<std::decay_t<T_v1>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_v1>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_v1>, Eigen::Map<const Eigen::Matrix<double, 1, -1>>>::value
            || std::is_same<std::decay_t<T_v1>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value;
      constexpr bool sd18_v2_contig_double
          = std::is_same<std::decay_t<T_v2>, std::vector<double>>::value
            || std::is_same<std::decay_t<T_v2>, Eigen::Matrix<double, -1, 1>>::value
            || std::is_same<std::decay_t<T_v2>, Eigen::Matrix<double, 1, -1>>::value
            || std::is_same<std::decay_t<T_v2>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_v2>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_v2>, Eigen::Map<const Eigen::Matrix<double, 1, -1>>>::value
            || std::is_same<std::decay_t<T_v2>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value;
      if constexpr (!stan::is_constant_all<T_v1>::value && sd18_v2_contig_double) {
            const bool v2_persists = static_cast<long>(v2.size()) == R
                                     && !::nico::auto_chunking::is_on_the_stack(&v2)
                                     && !::nico::auto_chunking::is_on_the_stack(v2.data());
            long held_place = -1;
            if (R > 0 && v2_persists && can_stream_pure_numbers_held_operand(v1, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const other_ptr = v2.data();
                  double value = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             value += Eigen::Map<const Eigen::Matrix<double, -1, 1>>(vals, m).dot(Eigen::Map<const Eigen::Matrix<double, -1, 1>>(other_ptr + b, m));
                                                       })) {
                        return stan::math::var(new node_of_streamed_dot_product(value, held_place, R, stream_chunk, other_ptr));
                  }
            }
      } else if constexpr (sd18_v1_contig_double && !stan::is_constant_all<T_v2>::value) {
            const bool v1_persists = static_cast<long>(v1.size()) == R
                                     && !::nico::auto_chunking::is_on_the_stack(&v1)
                                     && !::nico::auto_chunking::is_on_the_stack(v1.data());
            long held_place = -1;
            if (R > 0 && v1_persists && can_stream_pure_numbers_held_operand(v2, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const other_ptr = v1.data();
                  double value = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             value += Eigen::Map<const Eigen::Matrix<double, -1, 1>>(other_ptr + b, m).dot(Eigen::Map<const Eigen::Matrix<double, -1, 1>>(vals, m));
                                                       })) {
                        return stan::math::var(new node_of_streamed_dot_product(value, held_place, R, stream_chunk, other_ptr));
                  }
            }
      } else if constexpr (!stan::is_constant_all<T_v1>::value && !stan::is_constant_all<T_v2>::value) {
            //// (cut SD33: TH2 O(chunk_size) zero-scratch streaming path for dot_product(v1_held, v2_held))
            long v1_place = -1;
            long v2_place = -1;
            if (R > 0
                && can_stream_pure_numbers_held_operand(v1, R, v1_place)
                && can_stream_pure_numbers_held_operand(v2, R, v2_place)
                && v1_place != v2_place) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  double value = 0.0;
                  const auto on_chunk = [&](const long,
                                            const long m,
                                            const double* const v1_vals,
                                            const double* const v2_vals) {
                        value += Eigen::Map<const Eigen::Matrix<double, -1, 1>>(v1_vals, m).dot(Eigen::Map<const Eigen::Matrix<double, -1, 1>>(v2_vals, m));
                  };
                  if (stream_pure_numbers_two_held_forward(v1_place, v2_place, R, stream_chunk, on_chunk)) {
                        return stan::math::var(new node_of_streamed_dot_product_two_held(value, v1_place, v2_place, R, stream_chunk));
                  }
            }
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_v1>() + bytes_of_a_row_of<T_v2>());
      //// (cut DP2: kind 3 for the columns of vars when they outnumber the number columns kind 3 copies (KD1's count) and
      ////  their partials of R would take more bytes than a chunk of the calculator, the densities' own test: the reverse
      ////  then reads the other column's values, as stock's reverse does, and no partials of R are stored)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_v1>() + bytes_of_a_row_of<T_v2>();
      constexpr int columns_of_vars = static_cast<int>(!stan::is_constant_all<T_v1>::value)
                                      + static_cast<int>(!stan::is_constant_all<T_v2>::value);
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_v1>() + number_column_copied_under_kind_3<T_v2>();
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operand 0: v1, operand 1: v2; each a column of numbers or of vars)
      operand_run_by_chunks o[2] = {operand_of(v1, R, kind_of_the_partials), operand_of(v2, R, kind_of_the_partials)};
      operand_run_by_chunks& v1_o = o[0];
      operand_run_by_chunks& v2_o = o[1];
      //// (cut DP-FW, normal_lpdf.hpp's FWP1-FW form: exactly one column of vars that can take its partials in the forward
      ////  (the operand's own test) has them, Stan's other column's values, put into the block's gradient chunk by chunk,
      ////  assigned where first written, else added; its multiple 1, so at adjoint 1 the reverse adds nothing. Not with
      ////  two columns of vars, which may be one block, dot_product(x, x))
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      if constexpr (columns_of_vars == 1) {
            operand_run_by_chunks& the_column = !stan::is_constant_all<T_v1>::value ? v1_o : v2_o;
            if (the_column.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &the_column;
                  the_column.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      double value = 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(v1_o, v1, s, c);
            fill_the_rows_of(v2_o, v2, s, c);
            //// (Stan's own body on the chunk: v1_val.dot(v2_val), the partial of v1 is v2's values and of v2 is v1's)
            const auto x1 = values_of_the_chunk(v1_o, v1, s, c);
            const auto x2 = values_of_the_chunk(v2_o, v2, s, c);
            value += x1.matrix().dot(x2.matrix());
            if (kind_of_the_partials != 3) {
                  if (v1_o.has_vars) take_the_partials_of_the_chunk(v1_o, s, c, x2);
                  if (v2_o.has_vars) take_the_partials_of_the_chunk(v2_o, s, c, x1);
            }
            //// (cut DP-FW: the one column's own partials of the chunk, the other column's values, into the block's gradient)
            if (column_added_in_the_forward == &v1_o) {
                  v1_o.add_the_partials_of_the_rows(s, c, x2);
            } else if (column_added_in_the_forward == &v2_o) {
                  v2_o.add_the_partials_of_the_rows(s, c, x1);
            }
      }
      if (kind_of_the_partials == 3) {
            //// (cut DP2: v1's partial is v2's value, v2's is v1's, chunk by chunk in the reverse)
            const auto lines = [](const operand_run_by_chunks* operands,
                                  const long s,
                                  const long n,
                                  double* const* rooms) {

                  if (rooms[0] != nullptr) {
                        for (long i = s; i < s + n; i++) rooms[0][i - s] = operands[1].value(i);
                  }
                  if (rooms[1] != nullptr) {
                        for (long i = s; i < s + n; i++) rooms[1][i - s] = operands[0].value(i);
                  }

            };
            auto* node = new node_of_a_function_run_by_chunks<2, partial_lines_of_every_column_at_once<decltype(lines)>>(value, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines});
            node->adds_row_by_row_ = v1_o.has_vars && v2_o.has_vars;
            return stan::math::var(node);
      }
      //// (stock rev/fun/dot_product.hpp:49-52 adds both operands element by element: the node keeps that order)
      auto* node = new node_of_a_function_run_by_chunks<2>(value, o, R, rows_of_a_chunk);
      node->adds_row_by_row_ = v1_o.has_vars && v2_o.has_vars;
      return stan::math::var(node);

}

}  // namespace chunked_functions
}  // namespace nico
