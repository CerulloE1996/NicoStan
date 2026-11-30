#pragma once
//// sort_asc(xs) and sort_desc(xs), chunk by chunk: Stan's own maths of stan/math/prim/fun/sort_asc.hpp and
//// sort_desc.hpp (check_not_nan("sort_asc", "container argument", x), then std::sort of the elements by value,
//// ascending, or with std::greater, descending; every element of the result is one element of xs). The values of xs
//// are read chunk by chunk into the store of the evaluation (Stan's check on each), the order of the elements is
//// std::sort over the store (one index for each element, in the store), and the result is the rearrangement of xs in
//// that order, run by functions/rearrangement_run_by_chunks.hpp.
#include <NicoStan/auto_chunking_in_var/functions/rearrangement_run_by_chunks.hpp>
#include <stan/math/prim/err/check_not_nan.hpp>
#include <algorithm>

namespace nico {
namespace chunked_functions {

struct index_of_a_sort {

      operand_of_a_rearrangement o;
      const long* order;
      __attribute__((always_inline)) inline const operand_of_a_rearrangement& operator()(const long k,
                                                                                          long& j) const {

            j = order[k];
            return o;

      }

};
template <bool Ascending, typename R, typename X>
R sort_by_chunks(const X& x) {

      namespace ac = ::nico::auto_chunking;
      bool read = false;
      const operand_of_a_rearrangement o = operand_of_a_rearrangement_of(x, read);
      const long n = static_cast<long>(x.size());
      const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(n, 16);
      double* const values = ac::numbers_of_the_evaluation(n);
      static_assert(sizeof(long) == sizeof(double), "an index fits in one number");
      long* const order = reinterpret_cast<long*>(ac::numbers_of_the_evaluation(n));
      for (long s = 0; s < n; s += elements_of_a_chunk) {
            const long e = std::min(n, s + elements_of_a_chunk);
            for (long i = s; i < e; i++) {
                  values[i] = o.value(i);
                  //// (Stan's own check, with Stan's own name for both: sort_desc.hpp also says "sort_asc")
                  stan::math::check_not_nan("sort_asc", "container argument", values[i]);
                  order[i] = i;
            }
      }
      if constexpr (Ascending) {
            std::sort(order, order + n, [values](const long a, const long b) { return values[a] < values[b]; });
      } else {
            std::sort(order, order + n, [values](const long a, const long b) { return values[a] > values[b]; });
      }
      const index_of_a_sort index_of{o, order};
      //// (a row sorted is a row; a column or a std::vector sorted is a column: Stan's own trait, which a std::vector
      ////  result has no RowsAtCompileTime for)
      if constexpr (stan::is_eigen_row_vector<std::decay_t<R>>::value) {
            return rearrangement_by_chunks<R>(1, n, o.has_vars, index_of);
      } else {
            return rearrangement_by_chunks<R>(n, 1, o.has_vars, index_of);
      }

}

}  // namespace chunked_functions
}  // namespace nico
