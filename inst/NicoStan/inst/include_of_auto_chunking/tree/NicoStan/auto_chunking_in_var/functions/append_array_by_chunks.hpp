#pragma once
//// append_array of two std::vectors (of numbers or of vars, at least one of vars) chunk by chunk, through the one gather
//// route (functions/gather_of_a_container_run_by_chunks.hpp, as reverse and segment take it): Stan's own body of
//// prim/fun/append_array.hpp makes z of x.size() + y.size() and assigns z[i] = x[i], then z[i + x.size()] = y[i], so
//// each element of Stan's result is the source's var itself and its reverse is the source's adjoint += the result's
//// adjoint. Here the result's values and adjoints are one piece of the store of the evaluation made once
//// (numbers_of_the_evaluation): x's gather into its first x.size() places, y's into the rest, each chunk by chunk at
//// the one calculator's chunk size, one node for each source with vars; the caller's result (its own, filled in by
//// reference, as reverse.hpp's nico_result) is the engine's held array over the two stores
//// (hold_the_result_over_two_stores), so the next function reads it chunk by chunk.
#include <NicoStan/auto_chunking_in_var/functions/gather_of_a_container_run_by_chunks.hpp>
#include <type_traits>

namespace nico {
namespace chunked_functions {

template <typename X, typename Y>
inline bool append_array_runs_by_chunks(const X& x,
                                        const Y& y) {

      if constexpr (is_a_source_of_a_gather<X>::value && is_a_source_of_a_gather<Y>::value
                    && (stan::is_var<stan::value_type_t<X>>::value || stan::is_var<stan::value_type_t<Y>>::value)) {
            const long n = static_cast<long>(x.size()) + static_cast<long>(y.size());
            return n > 0 && runs_by_chunks_at_or_above_min_of_50_and_chunk_size(n)
                   && source_of_a_gather_is_read_by_chunks(x) && source_of_a_gather_is_read_by_chunks(y);
      } else {
            return false;
      }

}

template <typename R, typename X, typename Y>
inline void append_array_by_chunks(R& result,
                                   const X& x,
                                   const Y& y) {

      namespace ac = ::nico::auto_chunking;
      const long n_x = static_cast<long>(x.size());
      const long n_y = static_cast<long>(y.size());
      const long n = n_x + n_y;
      double* const values = ac::numbers_of_the_evaluation(n);
      double* const adjoints = ac::numbers_of_the_evaluation(n);
      if (n_x > 0) gather_into_two_stores(values, adjoints, x, n_x, index_of_the_same_element{});
      if (n_y > 0) gather_into_two_stores(values + n_x, adjoints + n_x, y, n_y, index_of_the_same_element{});
      hold_the_result_over_two_stores(result, values, adjoints, n, 1);

}

}  // namespace chunked_functions
}  // namespace nico
