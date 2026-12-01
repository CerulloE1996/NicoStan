#pragma once
//// norm2 of a column (or row) of numbers or of vars, chunk by chunk (the one design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/fun/norm2.hpp (the value
//// v.lpNorm<2>(), which Eigen computes as sqrt(squaredNorm()), the sum of v_i^2 in row order then its root) and
//// stan/math/rev/fun/norm2.hpp:23-27 (the partial of v_i is v_i / res, added as res.adj() * (v / res)), here one
//// node. The forward runs chunk by chunk over the rows (the calculator's chunk length), adding each chunk's
//// squaredNorm; the partial v_i / res is taken in the reverse from v_i itself (kind 2, cut NM2), the division by
//// res stock's last factor, times_every_partial_of_one(v_o, 1 / res); no partials stored. Numbers only: the
//// value alone, read in place. Nothing bigger than min(50, chunk_size) is made. (The older fixed 32-element norm2
//// of 24 Nov, with its whole arena copy of v, R_library_for_the_CLC_MVOP_real_APMS_fits_24_Nov/.../rev/fun/norm2.hpp,
//// breaks Rule 0 and is not used.)
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

//// (cut SD17: streaming vari node for norm2(v_held) over a pure-numbers held column DAG, Task 20b: 3 scalar fields on
////  Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_norm2 final : public stan::math::vari {

public:
      const long v_place_;
      const long R_;
      const long rows_of_a_chunk_;

      node_of_streamed_norm2(const double value,
                             const long v_place,
                             const long R,
                             const long rows_of_a_chunk)
          : stan::math::vari(value),
            v_place_(v_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            const double res_val = val_;
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            stream_pure_numbers_held_reverse(v_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         adjs[k] = seed * (vals[k] / res_val);
                                                   }
                                             });

      }

};

template <typename T_v>
stan::return_type_t<T_v> norm2_by_chunks(const T_v& v) {

      const long R = static_cast<long>(v.size());
      //// (cut SD17: Task 20b O(chunk_size) streaming path for norm2(v_held) over a pure-numbers held column DAG)
      if constexpr (stan::is_var<stan::scalar_type_t<T_v>>::value && !stan::is_stan_scalar<std::decay_t<T_v>>::value) {
            long held_place = -1;
            if (R > 0 && can_stream_pure_numbers_held_operand(v, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  double sum_of_squares = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long, const long m, const double* const vals) {
                                                             sum_of_squares += Eigen::Map<const Eigen::Matrix<double, -1, 1>>(vals, m).squaredNorm();
                                                       })) {
                        const double value = std::sqrt(sum_of_squares);
                        return stan::math::var(new node_of_streamed_norm2(value, held_place, R, stream_chunk));
                  }
            }
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_v>());
      //// (operand 0: v, a column of numbers or of vars; cut NM2: the partial of v_i is v_i / res, taken in the reverse
      ////  from v_i itself (kind 2, factor 1 / res), as dot_self takes 2 v_i; no partials stored, written or read)
      operand_run_by_chunks v_o = operand_of(v, R, 2);
      double sum_of_squares = 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(v_o, v, s, c);
            //// (Stan's own body on the chunk: squaredNorm of the values (lpNorm<2> before its root); the partial of
            ////  v is v, divided by res below)
            const auto x = values_of_the_chunk(v_o, v, s, c);
            sum_of_squares += x.matrix().squaredNorm();
      }
      const double value = std::sqrt(sum_of_squares);
      if constexpr (stan::is_var<stan::scalar_type_t<T_v>>::value) {
            //// (stock rev/fun/norm2.hpp:25: arena_v.val() / res.val(), the factor of kind 2)
            times_every_partial_of_one(v_o, 1.0 / value);
            return stan::math::var(new node_of_a_function_run_by_chunks<1>(value, &v_o, R, rows_of_a_chunk));
      } else {
            return value;
      }

}

}  // namespace chunked_functions
}  // namespace nico
