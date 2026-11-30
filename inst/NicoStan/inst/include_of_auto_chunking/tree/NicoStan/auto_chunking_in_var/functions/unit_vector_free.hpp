#pragma once
//// unit_vector_free of a column of vars x, chunk by chunk (the one design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/constraint/unit_vector_free.hpp, which
//// checks x with check_unit_vector (stan/math/prim/err/check_unit_vector.hpp: ssq = squaredNorm of x's values,
//// |1 - ssq| <= CONSTRAINT_TOLERANCE) and returns x. The sum of squares runs chunk by chunk, Eigen's squaredNorm on
//// each chunk's values; stock's own check call on the whole x runs only when it failed (it throws). x is returned
//// through functions/elementwise_constrain_run_by_chunks.hpp with the identity (functions/identity_constrain.hpp's
//// identity_constrain_run_by_chunks: value x, partial 1), so nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/elementwise_constrain_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/identity_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/unit_vector_free_declared.hpp>
#include <stan/math/prim/err/check_unit_vector.hpp>
#include <stan/math/prim/err/constraint_tolerance.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <typename T>
stan::plain_type_t<T> unit_vector_free_by_chunks(const T& x) {

      const long R = static_cast<long>(x.size());
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T>());
      operand_run_by_chunks x_o = operand_of(x, R, 1);
      //// (stock's check_unit_vector: the sum of squares of x's values, chunk by chunk)
      double ssq = 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(x_o, x, s, c);
            const auto v = values_of_the_chunk(x_o, x, s, c);
            ssq += v.matrix().squaredNorm();
      }
      if (!(std::fabs(1.0 - ssq) <= stan::math::CONSTRAINT_TOLERANCE)) {
            stan::math::check_unit_vector("stan::math::unit_vector_free", "Unit vector variable", x);
      }
      //// (stock returns x: here the identity, chunk by chunk)
      return elementwise_constrain_by_chunks<false>(identity_constrain_run_by_chunks{}, x, nullptr);

}

}  // namespace chunked_functions
}  // namespace nico
