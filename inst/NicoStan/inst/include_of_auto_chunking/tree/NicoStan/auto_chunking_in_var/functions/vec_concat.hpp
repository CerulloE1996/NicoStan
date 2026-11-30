#pragma once
//// vec_concat(v1, args...), chunk by chunk: Stan's own maths of stan/math/prim/fun/vec_concat.hpp (vec.reserve of the
//// sizes, then every element of v1, then of each next vector, push_back in order: element k of the result is element
//// k - offset of the vector it falls in), run by functions/rearrangement_run_by_chunks.hpp. The operands are held one
//// after the other in a chain of the index map (no array).
#include <NicoStan/auto_chunking_in_var/functions/rearrangement_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <int K>
struct operands_of_a_concatenation {

      operand_of_a_rearrangement first;
      long size_of_the_first;
      operands_of_a_concatenation<K - 1> rest;
      __attribute__((always_inline)) inline const operand_of_a_rearrangement& at(const long k,
                                                                                  long& j) const {

            if (k < size_of_the_first) {
                  j = k;
                  return first;
            }
            return rest.at(k - size_of_the_first, j);

      }
      bool has_vars() const { return first.has_vars || rest.has_vars(); }

};
template <>
struct operands_of_a_concatenation<1> {

      operand_of_a_rearrangement first;
      long size_of_the_first;
      __attribute__((always_inline)) inline const operand_of_a_rearrangement& at(const long k,
                                                                                  long& j) const {

            j = k;
            return first;

      }
      bool has_vars() const { return first.has_vars; }

};
template <typename V>
inline operands_of_a_concatenation<1> operands_of_a_concatenation_of(const V& v) {

      bool read = false;
      return operands_of_a_concatenation<1>{operand_of_a_rearrangement_of(v, read), static_cast<long>(v.size())};

}
template <typename V, typename W, typename... Rest>
inline operands_of_a_concatenation<2 + static_cast<int>(sizeof...(Rest))> operands_of_a_concatenation_of(
    const V& v,
    const W& w,
    const Rest&... rest) {

      bool read = false;
      return {operand_of_a_rearrangement_of(v, read), static_cast<long>(v.size()),
              operands_of_a_concatenation_of(w, rest...)};

}
template <int K>
struct index_of_a_concatenation {

      operands_of_a_concatenation<K> operands;
      __attribute__((always_inline)) inline const operand_of_a_rearrangement& operator()(const long k,
                                                                                          long& j) const {

            return operands.at(k, j);

      }

};
template <typename R, typename... V>
R vec_concat_by_chunks(const V&... v) {

      constexpr int K = static_cast<int>(sizeof...(V));
      const long n = (static_cast<long>(v.size()) + ...);
      const index_of_a_concatenation<K> index_of{operands_of_a_concatenation_of(v...)};
      return rearrangement_by_chunks<R>(n, 1, index_of.operands.has_vars(), index_of);

}

}  // namespace chunked_functions
}  // namespace nico
