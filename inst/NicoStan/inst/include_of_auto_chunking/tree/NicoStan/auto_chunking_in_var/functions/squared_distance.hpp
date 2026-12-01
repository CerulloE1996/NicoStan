#pragma once
//// squared_distance of two columns, either or both of vars, chunk by chunk (his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/rev/fun/squared_distance.hpp (sizes checked as
//// stock, the value the sum of (v1_i - v2_i)^2 in row order, the partial of v1_i is 2 (v1_i - v2_i) and of v2_i is
//// -2 (v1_i - v2_i), as squared_distance_vv_vari / _vd_vari chain), here one node. Copied from functions/dot_product.hpp.
//// Nothing bigger than min(50, chunk_size) is made: the operands' stores are the evaluation's, taken once.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/err/check_matching_sizes.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD18: streaming vari node for squared_distance(v_held, y_const) or squared_distance(y_const, v_held) over a
////  pure-numbers held column DAG, Task 20b: 4 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R)
////  stores; automatically upgrades distance_by_chunks too)
class node_of_streamed_squared_distance final : public stan::math::vari {

public:
      const long held_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const other_ptr_;

      node_of_streamed_squared_distance(const double value,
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
            const double two_seed = 2.0 * adj_;
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            stream_pure_numbers_held_reverse(held_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         adjs[k] = two_seed * (vals[k] - other_ptr_[b + k]);
                                                   }
                                             });

      }

};

//// (cut SD33: TH2 streaming vari node for squared_distance(v1_held, v2_held) over two pure-numbers held column DAGs,
////  4 scalar fields on Stan's arena, zero chain scratch, zero O(R) stores; automatically upgrades distance_by_chunks too)
class node_of_streamed_squared_distance_two_held final : public stan::math::vari {

public:
      const long v1_place_;
      const long v2_place_;
      const long R_;
      const long rows_of_a_chunk_;

      node_of_streamed_squared_distance_two_held(const double value,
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
            const double two_seed = 2.0 * adj_;
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const auto on_chunk = [two_seed](const long,
                                             const long m,
                                             const double* const v1_vals,
                                             double* const v1_adjs,
                                             const double* const v2_vals,
                                             double* const v2_adjs) {
                  for (long k = 0; k < m; k++) {
                        const double d = two_seed * (v1_vals[k] - v2_vals[k]);
                        v1_adjs[k] = d;
                        v2_adjs[k] = -d;
                  }
            };
            stream_pure_numbers_two_held_reverse(v1_place_, v2_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

template <typename T_v1, typename T_v2>
stan::math::var squared_distance_by_chunks(const T_v1& v1, const T_v2& v2) {
      stan::math::check_matching_sizes("squared_distance", "v1", v1, "v2", v2);
      const long R = static_cast<long>(stan::math::size(v1));
      //// (cut SD18: Task 20b O(chunk_size) streaming path for squared_distance(v_held, y_const) or squared_distance(y_const, v_held))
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
                                                             value += (Eigen::Map<const Eigen::Matrix<double, -1, 1>>(vals, m) - Eigen::Map<const Eigen::Matrix<double, -1, 1>>(other_ptr + b, m)).squaredNorm();
                                                       })) {
                        return stan::math::var(new node_of_streamed_squared_distance(value, held_place, R, stream_chunk, other_ptr));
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
                                                             value += (Eigen::Map<const Eigen::Matrix<double, -1, 1>>(other_ptr + b, m) - Eigen::Map<const Eigen::Matrix<double, -1, 1>>(vals, m)).squaredNorm();
                                                       })) {
                        return stan::math::var(new node_of_streamed_squared_distance(value, held_place, R, stream_chunk, other_ptr));
                  }
            }
      } else if constexpr (!stan::is_constant_all<T_v1>::value && !stan::is_constant_all<T_v2>::value) {
            //// (cut SD33: TH2 O(chunk_size) zero-scratch streaming path for squared_distance(v1_held, v2_held))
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
                        value += (Eigen::Map<const Eigen::Matrix<double, -1, 1>>(v1_vals, m) - Eigen::Map<const Eigen::Matrix<double, -1, 1>>(v2_vals, m)).squaredNorm();
                  };
                  if (stream_pure_numbers_two_held_forward(v1_place, v2_place, R, stream_chunk, on_chunk)) {
                        return stan::math::var(new node_of_streamed_squared_distance_two_held(value, v1_place, v2_place, R, stream_chunk));
                  }
            }
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_v1>() + bytes_of_a_row_of<T_v2>());
      //// (cut SQ1, DP2's rule: kind 3 for the columns of vars when they outnumber the number columns kind 3 copies and
      ////  their partials of R would take more bytes than a chunk of the calculator; the reverse works them out again)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_v1>() + bytes_of_a_row_of<T_v2>();
      constexpr int columns_of_vars = static_cast<int>(!stan::is_constant_all<T_v1>::value)
                                      + static_cast<int>(!stan::is_constant_all<T_v2>::value);
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_v1>() + number_column_copied_under_kind_3<T_v2>();
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      operand_run_by_chunks o[2] = {operand_of(v1, R, kind_of_the_partials), operand_of(v2, R, kind_of_the_partials)};
      operand_run_by_chunks& v1_o = o[0];
      operand_run_by_chunks& v2_o = o[1];
      double value = 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(v1_o, v1, s, c);
            fill_the_rows_of(v2_o, v2, s, c);
            const auto x1 = values_of_the_chunk(v1_o, v1, s, c);
            const auto x2 = values_of_the_chunk(v2_o, v2, s, c);
            //// (Stan's own body on the chunk: (v1_val - v2_val).squaredNorm(), partials 2 * diff and -2 * diff)
            value += (x1.matrix() - x2.matrix()).squaredNorm();
            if (kind_of_the_partials != 3) {
                  if (v1_o.has_vars) take_the_partials_of_the_chunk(v1_o, s, c, 2.0 * (x1 - x2));
                  if (v2_o.has_vars) take_the_partials_of_the_chunk(v2_o, s, c, -2.0 * (x1 - x2));
            }
      }
      if (kind_of_the_partials == 3) {
            //// (cut SQ1: the partials 2 (v1_i - v2_i) and -2 (v1_i - v2_i), chunk by chunk in the reverse)
            const auto lines = [](const operand_run_by_chunks* operands,
                                  const long s,
                                  const long n,
                                  double* const* rooms) {

                  for (long i = s; i < s + n; i++) {
                        const double diff = operands[0].value(i) - operands[1].value(i);
                        if (rooms[0] != nullptr) rooms[0][i - s] = 2.0 * diff;
                        if (rooms[1] != nullptr) rooms[1][i - s] = -2.0 * diff;
                  }

            };
            auto* node = new node_of_a_function_run_by_chunks<2, partial_lines_of_every_column_at_once<decltype(lines)>>(value, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines});
            node->adds_row_by_row_ = v1_o.has_vars && v2_o.has_vars;
            return stan::math::var(node);
      }
      //// (stock squared_distance_vv_vari::chain adds v1 then v2 element by element: the node keeps that order)
      auto* node = new node_of_a_function_run_by_chunks<2>(value, o, R, rows_of_a_chunk);
      node->adds_row_by_row_ = v1_o.has_vars && v2_o.has_vars;
      return stan::math::var(node);
}

template <typename T1, typename T2>
stan::math::var squared_distance_var_vec_by_chunks(const T1& A, const T2& B) {

      namespace ac = ::nico::auto_chunking;
      stan::math::check_matching_sizes("squared_distance", "A", A, "B", B);
      const long R = static_cast<long>(A.size());
      if (R == 0) {
            return stan::math::var(0.0);
      }
      constexpr bool a_is_var = stan::is_var_matrix<std::decay_t<T1>>::value;
      constexpr bool b_is_var = stan::is_var_matrix<std::decay_t<T2>>::value;
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, 16);
      const double* a_val = nullptr;
      double* a_adj = nullptr;
      if constexpr (a_is_var) {
            a_val = A.vi_->val_.data();
            a_adj = A.vi_->adj_.data();
      } else {
            double* const a_copy = ac::numbers_of_the_evaluation(R);
            const double* const a_src = A.data();
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long e = std::min(R, s + rows_of_a_chunk);
                  for (long i = s; i < e; i++) a_copy[i] = a_src[i];
            }
            a_val = a_copy;
      }
      const double* b_val = nullptr;
      double* b_adj = nullptr;
      if constexpr (b_is_var) {
            b_val = B.vi_->val_.data();
            b_adj = B.vi_->adj_.data();
      } else {
            double* const b_copy = ac::numbers_of_the_evaluation(R);
            const double* const b_src = B.data();
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long e = std::min(R, s + rows_of_a_chunk);
                  for (long i = s; i < e; i++) b_copy[i] = b_src[i];
            }
            b_val = b_copy;
      }
      double res_val = 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            for (long i = s; i < e; i++) {
                  const double diff = a_val[i] - b_val[i];
                  res_val += diff * diff;
            }
      }
      return stan::math::var(stan::math::make_callback_vari(res_val,
                                                            [a_val, a_adj, b_val, b_adj, R, rows_of_a_chunk](const auto& res) mutable {
                                                                  const double res_adj = 2.0 * res.adj_;
                                                                  for (long s = 0; s < R; s += rows_of_a_chunk) {
                                                                        const long e = std::min(R, s + rows_of_a_chunk);
                                                                        for (long i = s; i < e; i++) {
                                                                              const double d = res_adj * (a_val[i] - b_val[i]);
                                                                              if constexpr (a_is_var) a_adj[i] += d;
                                                                              if constexpr (b_is_var) b_adj[i] -= d;
                                                                        }
                                                                  }
                                                            }));

}

}  // namespace chunked_functions
}  // namespace nico
