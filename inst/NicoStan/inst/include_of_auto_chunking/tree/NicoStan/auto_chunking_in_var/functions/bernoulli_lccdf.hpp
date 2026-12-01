#pragma once
//// bernoulli_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/bernoulli_lccdf.hpp (its stock body), in its order, written into the store
//// of the evaluation made once. A sum over theta's own rows times broadcast_n: the forward runs the value and each
//// row's partial chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk. The integer
//// data n is read in place, never stored. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/bernoulli_lccdf_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX62: the streaming node of bernoulli_lccdf over a pure-numbers held theta, EX15's form (bernoulli_cdf.hpp): 5
////  scalar and pointer fields on Stan's arena, nothing of R. Theta's partial, stock's partials<0> = inv(theta_arr) *
////  broadcast_n with broadcast_n 1 here (prim/prob/bernoulli_lccdf.hpp), worked out again in the reverse row by row)
class node_of_streamed_bernoulli_lccdf final : public stan::math::vari {

public:
      const long theta_place_;
      const long R_;
      const long rows_of_a_chunk_;

      node_of_streamed_bernoulli_lccdf(const double value,
                                       const long theta_place,
                                       const long R,
                                       const long rows_of_a_chunk)
          : stan::math::vari(value),
            theta_place_(theta_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            stream_pure_numbers_held_reverse(theta_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         adjs[k] = seed * (stan::math::inv(vals[k]) * 1.0);
                                                   }
                                             });

      }

};

template <typename T_n, typename T_prob>
stan::return_type_t<T_prob> bernoulli_lccdf_by_chunks(const T_n& n,
                                                      const T_prob& theta) {

      using stan::math::inv;
      using stan::math::log;
      static constexpr const char* function = "bernoulli_lccdf";
      stan::math::check_consistent_sizes(function, "Random variable", n, "Probability parameter", theta);
      const long R = static_cast<long>(stan::math::max_size(n, theta));
      //// (cut EX62: streaming when theta is a pure-numbers held DAG and n ints that persist (guard 1); with theta of size
      ////  R and n of size R or 1, stock's broadcast_n is 1; any other operands, or a stream the helper does not take,
      ////  take the path below)
      if constexpr (std::is_same<std::decay_t<T_prob>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && (std::is_integral<std::decay_t<T_n>>::value || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)) {
            constexpr bool ex62_n_is_a_number = std::is_integral<std::decay_t<T_n>>::value;
            const bool n_persists = [&]() -> bool {
                  if constexpr (ex62_n_is_a_number) {
                        return true;
                  } else {
                        return static_cast<long>(n.size()) == R && !::nico::auto_chunking::is_on_the_stack(&n)
                               && !::nico::auto_chunking::is_on_the_stack(n.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && n_persists && can_stream_pure_numbers_held_operand(theta, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const int* const n_ptr = [&]() -> const int* {
                        if constexpr (ex62_n_is_a_number) {
                              return nullptr;
                        } else {
                              return n.data();
                        }
                  }();
                  const int n_sc = [&]() -> int {
                        if constexpr (ex62_n_is_a_number) {
                              return static_cast<int>(n);
                        } else {
                              return 0;
                        }
                  }();
                  double P = 0.0;
                  bool has_bad_theta = false;
                  double first_bad_theta = 0.0;
                  bool an_n_below_0 = false;
                  bool an_n_at_or_above_1 = false;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long c, const double* const vals) {
                                                             //// (guard 3: Stan's check_bounded and stock's two early returns on the chunk; a chunk that meets one is not computed)
                                                             for (long k = 0; k < c; k++) {
                                                                   if (!(vals[k] >= 0.0 && vals[k] <= 1.0) && !has_bad_theta) {
                                                                         has_bad_theta = true;
                                                                         first_bad_theta = vals[k];
                                                                   }
                                                                   const int n_int = n_ptr != nullptr ? n_ptr[b + k] : n_sc;
                                                                   if (n_int < 0) an_n_below_0 = true;
                                                                   if (n_int >= 1) an_n_at_or_above_1 = true;
                                                             }
                                                             if (has_bad_theta || an_n_below_0 || an_n_at_or_above_1) return;
                                                             //// (stock's sum(log(theta_arr)), row by row; broadcast_n is 1)
                                                             for (long k = 0; k < c; k++) P += std::log(vals[k]);
                                                       })) {
                        //// (guard 3: Stan's check: theta in [0, 1])
                        if (has_bad_theta) stan::math::check_bounded(function, "Probability parameter", first_bad_theta, 0.0, 1.0);
                        //// (stock's early returns, every partial 0: any n below 0 -> 0, else any n of 1 or more -> NEGATIVE_INFTY)
                        if (an_n_below_0) return stan::math::var(0.0);
                        if (an_n_at_or_above_1) return stan::math::var(stan::math::NEGATIVE_INFTY);
                        return stan::math::var(new node_of_streamed_bernoulli_lccdf(P * 1.0, held_place, R, stream_chunk));
                  }
            }
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_prob>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (kind 3 for the column of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as neg_binomial_2_lpmf.hpp :30-41,
      ////  the integer data not counted)
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_prob>>::value && !stan::is_constant_all<T_prob>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_prob>>::value && stan::is_constant_all<T_prob>::value);
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operand 0: theta; n is integer data, read in place)
      operand_run_by_chunks o[1] = {operand_of(theta, R, kind_of_the_partials)};
      operand_run_by_chunks& theta_o = o[0];
      constexpr bool theta_has_vars = !stan::is_constant_all<T_prob>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a theta
      ////  of size 1 keeps its one partial here)
      const bool theta_takes_it_here = theta_has_vars && !(theta_o.is_a_column && theta_o.kind_of_the_partial == 3);
      constexpr bool theta_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_prob>>::value;
      constexpr bool n_is_an_int = std::is_integral<std::decay_t<T_n>>::value;
      auto n_at = [&](const long i) -> int {
            if constexpr (std::is_integral<std::decay_t<T_n>>::value) {
                  return n;
            } else {
                  return n.data()[i];
            }
      };
      //// (Stan's broadcast_n: 1 when theta and n have the same size, else the size of n)
      const std::size_t theta_size = stan::math::size(theta);
      const std::size_t n_size = stan::math::size(n);
      const double broadcast_n = theta_size == n_size ? 1 : n_size;
      //// (chunk by chunk: Stan's check, theta in [0, 1]; Stan's any(n < 0) and any(n >= 1); the value,
      ////  sum(log(theta)) * broadcast_n, and the partials, inv(theta) * broadcast_n, over theta's own rows)
      double sum_log_theta = 0.0;
      bool every_row_checks = true;
      bool an_n_below_0 = false;
      bool an_n_of_1_or_more = false;
      //// (Stan's own Eigen body of bernoulli_lccdf on each chunk, term for term: the check of theta_arr, any(n_arr < 0),
      ////  any(n_arr >= 1), sum(log(theta_arr)) and inv(theta_arr) * broadcast_n; an int n tested once; a theta of
      ////  size 1 is worked out once, after the chunks, as stock works it out once)
      if constexpr (n_is_an_int) {
            an_n_below_0 = n_at(0) < 0;
            an_n_of_1_or_more = n_at(0) >= 1;
      }
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(theta_o, theta, s, m);
            const auto theta_arr = values_of_the_chunk(theta_o, theta, s, m);
            every_row_checks = every_row_checks && every_one_of((theta_arr >= 0.0) && (theta_arr <= 1.0));
            if constexpr (!n_is_an_int) {
                  //// (the chunk's n, mapped where it is)
                  const Eigen::Map<const Eigen::Array<int, -1, 1>> n_arr(n.data() + s, m);
                  an_n_below_0 = an_n_below_0 || (n_arr < 0).any();
                  an_n_of_1_or_more = an_n_of_1_or_more || (n_arr >= 1).any();
            }
            if constexpr (!theta_is_a_scalar) {
                  sum_log_theta += sum_of_the_chunk(log_of(theta_arr), m);
                  if (theta_takes_it_here) {
                        take_the_partials_of_the_chunk(theta_o, s, m, (1.0 / theta_arr) * broadcast_n);
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(theta_o, theta, s, m);
            for (long i = s; i < s + m; i++) {
                  const int n_int = n_at(i);
                  const double theta_dbl = theta_o.value(i);
                  if (!(theta_dbl >= 0.0 && theta_dbl <= 1.0)) {
                        every_row_checks = false;
                        continue;
                  }
                  if (n_int < 0) an_n_below_0 = true;
                  if (n_int >= 1) an_n_of_1_or_more = true;
                  if (theta_o.is_a_column) {
                        sum_log_theta += log(theta_dbl);
                        if constexpr (theta_has_vars) theta_o.take_the_partial(i, inv(theta_dbl) * broadcast_n);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own check on the whole operand throws Stan's message)
            stan::math::check_bounded(function, "Probability parameter", stan::math::value_of(theta), 0.0, 1.0);
      }
      //// (Stan's explicit returns for extreme values, their gradients treated as zero)
      if (an_n_below_0) return stan::math::var(0.0);
      if (an_n_of_1_or_more) return stan::math::var(stan::math::NEGATIVE_INFTY);
      if (!theta_o.is_a_column) {
            //// (a theta of size 1: its one log and its one partial)
            sum_log_theta = log(theta_o.number);
            if constexpr (theta_has_vars) theta_o.take_the_partial(0, inv(theta_o.number) * broadcast_n);
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partial of bernoulli_lccdf (prim/prob/bernoulli_lccdf.hpp), as the chunk loop above takes it for a
            ////  column theta: inv(theta) broadcast_n; broadcast_n, one number, taken by value; theta's values from its
            ////  own record)
            const auto lines = [broadcast_n](const operand_run_by_chunks* operands,
                                             const long s,
                                             const long m,
                                             double* const* rooms) {

                  const operand_run_by_chunks& theta_r = operands[0];
                  double* const theta_room = rooms[0];
                  if (theta_room == nullptr) return;
                  for (long i = s; i < s + m; i++) {
                        theta_room[i - s] = (1.0 / theta_r.value(i)) * broadcast_n;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<1, partial_lines_of_every_column_at_once<decltype(lines)>>(sum_log_theta * broadcast_n, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(sum_log_theta * broadcast_n, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
