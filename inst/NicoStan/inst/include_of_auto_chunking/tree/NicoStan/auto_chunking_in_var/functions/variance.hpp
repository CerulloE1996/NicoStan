#pragma once
//// variance of a column of vars, chunk by chunk (his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's
//// own maths of stan/math/rev/fun/variance.hpp internal::calc_variance (mean = the sum of the values / size; value =
//// the sum of (x_i - mean)^2 / (size - 1); the partial of x_i is 2 (x_i - mean) / (size - 1)), here one node. The
//// first pass over the chunks adds the values for the mean (stock's dtrs_map.val().sum()), the second takes each
//// chunk's squares and partials into the store of the evaluation made once. Nothing bigger than min(50, chunk_size)
//// is made. (The fixed width of 32 route in the 24 Nov CLC library tree is not his calculator and is not used.)
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/err/check_nonzero_size.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD18: streaming vari node for variance(m_held) over a pure-numbers held column DAG, Task 20b: 4 scalar fields
////  on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_variance final : public stan::math::vari {

public:
      const long m_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double mean_;

      node_of_streamed_variance(const double value,
                                const long m_place,
                                const long R,
                                const long rows_of_a_chunk,
                                const double mean)
          : stan::math::vari(value),
            m_place_(m_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            mean_(mean) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            const double mean_v = mean_;
            const double size_m1 = static_cast<double>(R_ - 1);
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            stream_pure_numbers_held_reverse(m_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         adjs[k] = seed * ((2.0 * (vals[k] - mean_v)) / size_m1);
                                                   }
                                             });

      }

};

//// (cut SD18: streaming vari node for sd(m_held) over a pure-numbers held column DAG, Task 20b: 5 scalar fields on
////  Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_sd final : public stan::math::vari {

public:
      const long m_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double mean_;
      const bool tiny_sum_of_squares_;

      node_of_streamed_sd(const double value,
                          const long m_place,
                          const long R,
                          const long rows_of_a_chunk,
                          const double mean,
                          const bool tiny_sum_of_squares)
          : stan::math::vari(value),
            m_place_(m_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            mean_(mean),
            tiny_sum_of_squares_(tiny_sum_of_squares) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            const double mean_v = mean_;
            const double sd_times_size_m1 = val_ * static_cast<double>(R_ - 1);
            const double inv_sqrt_n = 1.0 / std::sqrt(static_cast<double>(R_));
            const bool tiny = tiny_sum_of_squares_;
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            stream_pure_numbers_held_reverse(m_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long, const long m, const double* const vals, double* const adjs) {
                                                   if (tiny) {
                                                         const double c = seed * inv_sqrt_n;
                                                         for (long k = 0; k < m; k++) {
                                                               adjs[k] = c;
                                                         }
                                                   } else {
                                                         for (long k = 0; k < m; k++) {
                                                               adjs[k] = seed * ((vals[k] - mean_v) / sd_times_size_m1);
                                                         }
                                                   }
                                             });

      }

};

template <typename T_m>
stan::math::var variance_by_chunks(const T_m& m) {

      stan::math::check_nonzero_size("variance", "m", m);
      const long R = static_cast<long>(m.size());
      if (R == 1) {
            return stan::math::var{0.0};
      }
      //// (cut SD18: Task 20b O(chunk_size) 2-pass streaming path for variance(m_held) over a pure-numbers held column DAG)
      if constexpr (!stan::is_constant_all<T_m>::value && !stan::is_stan_scalar<std::decay_t<T_m>>::value) {
            long held_place = -1;
            if (R > 1 && can_stream_pure_numbers_held_operand(m, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  double sum_vals = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long, const long m_len, const double* const vals) {
                                                             sum_vals += Eigen::Map<const Eigen::Array<double, -1, 1>>(vals, m_len).sum();
                                                       })) {
                        const double mean_v = sum_vals / static_cast<double>(R);
                        double sum_sq = 0.0;
                        if (stream_pure_numbers_held_forward(held_place,
                                                             R,
                                                             stream_chunk,
                                                             [&](const long, const long m_len, const double* const vals) {
                                                                   for (long k = 0; k < m_len; k++) {
                                                                         const double d = vals[k] - mean_v;
                                                                         sum_sq += d * d;
                                                                   }
                                                             })) {
                              const double value = sum_sq / static_cast<double>(R - 1);
                              return stan::math::var(new node_of_streamed_variance(value, held_place, R, stream_chunk, mean_v));
                        }
                  }
            }
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_m>());
      //// (cut VR2: kind 3, the partials worked out again in the reverse by the node's lines; no partials stored)
      operand_run_by_chunks m_o = operand_of(m, R, 3);
      //// (stock calc_variance: double mean = dtrs_map.val().sum() / size)
      double sum_of_the_values = 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(m_o, m, s, c);
            const auto x = values_of_the_chunk(m_o, m, s, c);
            sum_of_the_values += x.sum();
      }
      const double mean = sum_of_the_values / static_cast<double>(R);
      //// (stock: sum_of_squares = ((val - mean)^2).sum(); variance = sum_of_squares / (size - 1);
      ////  partials 2 * (val - mean) / (size - 1))
      const double two_over_size_less_one = 2.0 / static_cast<double>(R - 1);
      double sum_of_squares = 0.0;
      workspace_of_a_chunk w;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            const auto x = values_of_the_chunk(m_o, m, s, c);
            auto centred = w.hold(x - mean, c);
            sum_of_squares += centred.square().sum();
      }
      const double value = sum_of_squares / static_cast<double>(R - 1);
      //// (cut VR2: stock's partial (v_i - mean) 2 / (R - 1), worked out chunk by chunk in the reverse)
      //// (cut VR3: in stock's grouping, (2 diff) / size_m1 (rev/fun/variance.hpp, its std::vector overload, times adj);
      ////  before, (v_i - mean) * two_over_size_less_one, kept)
      (void)two_over_size_less_one;
      const double size_less_one = static_cast<double>(R - 1);
      const auto lines = [mean, size_less_one](const operand_run_by_chunks* operands,
                                               const long s,
                                               const long n,
                                               double* const* rooms) {

            const operand_run_by_chunks& m_r = operands[0];
            double* const room = rooms[0];
            // for (long i = s; i < s + n; i++) room[i - s] = (m_r.value(i) - mean) * two_over_size_less_one;
            for (long i = s; i < s + n; i++) room[i - s] = (2.0 * (m_r.value(i) - mean)) / size_less_one;

      };
      return stan::math::var(new node_of_a_function_run_by_chunks<1, partial_lines_of_every_column_at_once<decltype(lines)>>(value, &m_o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));

}
//// (cut SD1) sd of a column of vars, chunk by chunk: Stan's own maths of stan/math/rev/fun/sd.hpp (mean = the sum of
//// the values / size; diff = x - mean; sum_of_squares = diff.squaredNorm(); sd = sqrt(sum_of_squares / (size - 1));
//// partials diff / (sd (size - 1)), or inv_sqrt(size) each when sum_of_squares < 1e-20), one node, as
//// variance_by_chunks above: the first pass adds the values for the mean, the second takes each chunk's diff into the
//// store of the partials; sd's last factor 1 / (sd (size - 1)) is the operand's factor_of_the_partials, set once,
//// which the node's reverse multiplies every partial by (operands_of_a_function_run_by_chunks.hpp), and stock's fill
//// is kind 1 with the factor inv_sqrt(size). The node copies the one operand record into the store of the evaluation
//// (its constructor), so it is passed by its address. Nothing bigger than min(50, chunk_size) is made.
template <typename T_m>
stan::math::var sd_by_chunks(const T_m& m) {

      stan::math::check_nonzero_size("sd", "x", m);
      const long R = static_cast<long>(m.size());
      if (R == 1) {
            return stan::math::var{0.0};
      }
      //// (cut SD18: Task 20b O(chunk_size) 2-pass streaming path for sd(m_held) over a pure-numbers held column DAG)
      if constexpr (!stan::is_constant_all<T_m>::value && !stan::is_stan_scalar<std::decay_t<T_m>>::value) {
            long held_place = -1;
            if (R > 1 && can_stream_pure_numbers_held_operand(m, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  double sum_vals = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long, const long m_len, const double* const vals) {
                                                             sum_vals += Eigen::Map<const Eigen::Array<double, -1, 1>>(vals, m_len).sum();
                                                       })) {
                        const double mean_v = sum_vals / static_cast<double>(R);
                        double sum_sq = 0.0;
                        if (stream_pure_numbers_held_forward(held_place,
                                                             R,
                                                             stream_chunk,
                                                             [&](const long, const long m_len, const double* const vals) {
                                                                   for (long k = 0; k < m_len; k++) {
                                                                         const double d = vals[k] - mean_v;
                                                                         sum_sq += d * d;
                                                                   }
                                                             })) {
                              const double sd_val = std::sqrt(sum_sq / static_cast<double>(R - 1));
                              return stan::math::var(new node_of_streamed_sd(sd_val, held_place, R, stream_chunk, mean_v, sum_sq < 1e-20));
                        }
                  }
            }
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_m>());
      //// (cut VR2: kind 3, the partials worked out again in the reverse by the node's lines; no partials stored)
      operand_run_by_chunks m_o = operand_of(m, R, 3);
      //// (stock: double mean = dtrs_val.mean())
      double sum_of_the_values = 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(m_o, m, s, c);
            const auto x = values_of_the_chunk(m_o, m, s, c);
            sum_of_the_values += x.sum();
      }
      const double mean = sum_of_the_values / static_cast<double>(R);
      //// (stock: diff = dtrs_val.array() - mean; sum_of_squares = diff.squaredNorm())
      double sum_of_squares = 0.0;
      workspace_of_a_chunk w;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            const auto x = values_of_the_chunk(m_o, m, s, c);
            auto diff = w.hold(x - mean, c);
            sum_of_squares += diff.square().sum();
      }
      //// (stock: size_m1 = size - 1; sd = sqrt(sum_of_squares / size_m1))
      const double size_m1 = static_cast<double>(R - 1);
      const double sd = std::sqrt(sum_of_squares / size_m1);
      if (sum_of_squares < 1e-20) {
            //// (stock: partials_map.fill(inv_sqrt(size)))
            m_o.kind_of_the_partial = 1;
            m_o.factor_of_the_partials = 1.0 / std::sqrt(static_cast<double>(R));
      } else {
            //// (stock: partials_map = diff / (sd * size_m1))
            //// (cut VR3 b: the division is in the line below, stock's grouping (rev/fun/sd.hpp :57); the factor before,
            ////  kept)
            // m_o.factor_of_the_partials = 1.0 / (sd * size_m1);
      }
      //// (cut VR2: stock's partial v_i - mean, times the factor above, worked out chunk by chunk in the reverse)
      const double sd_times_size_m1 = sd * size_m1;
      const auto lines = [mean, sd_times_size_m1](const operand_run_by_chunks* operands,
                                                  const long s,
                                                  const long n,
                                                  double* const* rooms) {

            const operand_run_by_chunks& m_r = operands[0];
            double* const room = rooms[0];
            // for (long i = s; i < s + n; i++) room[i - s] = m_r.value(i) - mean;
            for (long i = s; i < s + n; i++) room[i - s] = (m_r.value(i) - mean) / sd_times_size_m1;

      };
      return stan::math::var(new node_of_a_function_run_by_chunks<1, partial_lines_of_every_column_at_once<decltype(lines)>>(sd, &m_o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));

}
//// (cut VR4 b) variance of a var_value matrix, chunk by chunk: Stan's own lines of stan/math/rev/fun/variance.hpp's
//// var_matrix overload (mean = the mean of the values; squaredNorm = the sum of (v - mean)^2; res = squaredNorm /
//// (size - 1); its reverse adds (2.0 * res.adj() / (size - 1)) * diff into the adjoints), read where the values and the
//// adjoints are (x.vi_->val_ and x.vi_->adj_), chunk by chunk over the calculator's rows, as fill_by_chunks
//// (functions/fill.hpp) reads them. Stock's arena_diff of x.size() is not made: the reverse works the diff out again
//// from the values (as kind 3 above). The callback holds x, res and four numbers only.
template <typename Mat>
stan::math::var variance_of_a_var_matrix_by_chunks(const Mat& x) {

      stan::math::check_nonzero_size("variance", "x", x);
      const long n = static_cast<long>(x.size());
      if (n == 1) {
            return stan::math::var{0.0};
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(n, bytes_of_a_row_of<Mat>());
      const double* const values = x.vi_->val_.data();
      //// (stock: double mean = x.val().mean())
      double sum_of_the_values = 0.0;
      for (long s = 0; s < n; s += rows_of_a_chunk) {
            const long len = std::min(n - s, rows_of_a_chunk);
            sum_of_the_values += Eigen::Map<const Eigen::Array<double, -1, 1>>(values + s, len).sum();
      }
      const double mean = sum_of_the_values / static_cast<double>(n);
      //// (stock: diff = x.val().coeff(i) - mean; squaredNorm += diff * diff)
      double squared_norm = 0.0;
      for (long s = 0; s < n; s += rows_of_a_chunk) {
            const long len = std::min(n - s, rows_of_a_chunk);
            squared_norm += (Eigen::Map<const Eigen::Array<double, -1, 1>>(values + s, len) - mean).square().sum();
      }
      //// (stock: res = squaredNorm / (x.size() - 1), a stan::math::var)
      stan::math::var res = squared_norm / static_cast<double>(n - 1);
      stan::math::reverse_pass_callback([x, res, mean, n, rows_of_a_chunk]() mutable {
            //// (stock: x.adj() += (2.0 * res.adj() / (x.size() - 1)) * arena_diff)
            const double factor = 2.0 * res.adj() / static_cast<double>(n - 1);
            const double* const values_of_x = x.vi_->val_.data();
            double* const adjoints_of_x = x.vi_->adj_.data();
            for (long s = 0; s < n; s += rows_of_a_chunk) {
                  const long len = std::min(n - s, rows_of_a_chunk);
                  Eigen::Map<Eigen::Array<double, -1, 1>>(adjoints_of_x + s, len)
                      += factor * (Eigen::Map<const Eigen::Array<double, -1, 1>>(values_of_x + s, len) - mean);
            }
      });
      return res;

}

}  // namespace chunked_functions
}  // namespace nico
