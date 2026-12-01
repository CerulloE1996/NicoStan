#pragma once
//// norm1 of a column (or row) of numbers or of vars, chunk by chunk (the one design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/fun/norm1.hpp (the value
//// v.lpNorm<1>(), the sum of |v_i| in row order) and stan/math/rev/fun/norm1.hpp:23-27 (the partial of v_i is
//// sign(v_i), added as res.adj() * sign(v)), here one node. The forward runs chunk by chunk over the rows (the
//// calculator's chunk length), adding each chunk's lpNorm<1> to the value and writing the chunk's sign(v) as the
//// partials in the store of the evaluation made once. Numbers only: the value alone, read in place. Nothing bigger
//// than min(50, chunk_size) is made. (The older fixed 32-element norm1 of 24 Nov, with its whole arena copy of v,
//// R_library_for_the_CLC_MVOP_real_APMS_fits_24_Nov/.../rev/fun/norm1.hpp, breaks Rule 0 and is not used.)
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/sign.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD17: streaming vari node for norm1(v_held) over a pure-numbers held column DAG, Task 20b: 3 scalar fields on
////  Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_norm1 final : public stan::math::vari {

public:
      const long v_place_;
      const long R_;
      const long rows_of_a_chunk_;

      node_of_streamed_norm1(const double value,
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
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            stream_pure_numbers_held_reverse(v_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         adjs[k] = seed * static_cast<double>(stan::math::sign(vals[k]));
                                                   }
                                             });

      }

};

template <typename T_v>
stan::return_type_t<T_v> norm1_by_chunks(const T_v& v) {

      const long R = static_cast<long>(v.size());
      //// (cut SD17: Task 20b O(chunk_size) streaming path for norm1(v_held) over a pure-numbers held column DAG)
      if constexpr (stan::is_var<stan::scalar_type_t<T_v>>::value && !stan::is_stan_scalar<std::decay_t<T_v>>::value) {
            long held_place = -1;
            if (R > 0 && can_stream_pure_numbers_held_operand(v, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  double value = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long, const long m, const double* const vals) {
                                                             value += Eigen::Map<const Eigen::Matrix<double, -1, 1>>(vals, m).template lpNorm<1>();
                                                       })) {
                        return stan::math::var(new node_of_streamed_norm1(value, held_place, R, stream_chunk));
                  }
            }
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_v>());
      //// (cut NM1, DP2's rule: kind 3 for a column of vars whose partials of R would take more bytes than a chunk of the
      ////  calculator; the reverse works sign(v_i) out again, as stock's reverse does)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_v>();
      const int kind_of_the_partials
          = !stan::is_constant_all<T_v>::value && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row ? 3 : 0;
      //// (operand 0: v, a column of numbers or of vars)
      operand_run_by_chunks o[1] = {operand_of(v, R, kind_of_the_partials)};
      operand_run_by_chunks& v_o = o[0];
      double value = 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(v_o, v, s, c);
            //// (Stan's own body on the chunk: lpNorm<1> of the values; the partial of v is sign(v))
            const auto x = values_of_the_chunk(v_o, v, s, c);
            value += x.matrix().template lpNorm<1>();
            if (kind_of_the_partials != 3 && v_o.has_vars) take_the_partials_of_the_chunk(v_o, s, c, stan::math::sign(x));
      }
      if constexpr (stan::is_var<stan::scalar_type_t<T_v>>::value) {
            if (kind_of_the_partials == 3) {
                  //// (cut NM1: the partial sign(v_i), chunk by chunk in the reverse, stock rev/fun/norm1.hpp :23-27)
                  const auto lines = [](const operand_run_by_chunks* operands,
                                        const long s,
                                        const long n,
                                        double* const* rooms) {

                        for (long i = s; i < s + n; i++) rooms[0][i - s] = static_cast<double>(stan::math::sign(operands[0].value(i)));

                  };
                  return stan::math::var(new node_of_a_function_run_by_chunks<1, partial_lines_of_every_column_at_once<decltype(lines)>>(value, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
            }
            return stan::math::var(new node_of_a_function_run_by_chunks<1>(value, o, R, rows_of_a_chunk));
      } else {
            return value;
      }

}

}  // namespace chunked_functions
}  // namespace nico
