#pragma once
//// get_real and get_imag of a std::vector of complex vars chunk by chunk (the one design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own bodies of stan/math/prim/fun/get_real.hpp:74-77 and
//// get_imag.hpp:74-77 (std::transform of z, element k of the result is z[k].real() or z[k].imag(), the source's var
//// itself, so its reverse is the source's adjoint += the result's adjoint). It is the gather of
//// functions/gather_of_a_container_run_by_chunks.hpp, used as it is: std::complex<var> holds its two vars side by side
//// ({re_, im_}, stan/math/rev/core/std_complex.hpp), so the array of n complex vars is read in place as 2n vars (an
//// Eigen::Map, nothing made), and element k of the result is element 2k (the real part) or 2k + 1 (the imaginary
//// part). The result's values and adjoints sit in the store of the evaluation made once, the array held over them
//// (hold_the_result_over_two_stores); one node, chunk by chunk at the one calculator's chunk length. Nothing bigger
//// than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/gather_of_a_container_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/real_and_imaginary_parts_of_an_array_of_complex_vars_declared.hpp>
#include <complex>
#include <vector>

namespace nico {
namespace chunked_functions {

//// (element k of the result: element 2k + offset of the 2n vars, offset 0 the real part, 1 the imaginary part)
struct index_of_a_part_of_a_complex_element {
      long offset;
      long operator()(const long k) const { return 2 * k + offset; }
};

template <typename R, typename T>
inline R part_of_an_array_of_complex_vars_by_chunks(const T& z,
                                                    const long offset) {

      using V = stan::math::var_value<double>;
      static_assert(sizeof(std::complex<V>) == 2 * sizeof(V), "a complex var is its two vars side by side");
      const long n = static_cast<long>(z.size());
      const Eigen::Map<const Eigen::Matrix<V, -1, 1>> parts(reinterpret_cast<const V*>(z.data()), 2 * n);
      R result;
      gather_by_chunks(result, parts, n, 1L, index_of_a_part_of_a_complex_element{offset});
      return result;

}

template <typename R, typename T>
inline R get_real_by_chunks(const T& z) {

      return part_of_an_array_of_complex_vars_by_chunks<R>(z, 0L);

}

template <typename R, typename T>
inline R get_imag_by_chunks(const T& z) {

      return part_of_an_array_of_complex_vars_by_chunks<R>(z, 1L);

}
//// (a column of complex vars held as its two parts, the operations of its real and imaginary sources
////  (storage_of_a_vector_of_var.hpp, nico_storage_of_a_vector_of_complex_vars; a chunked to_complex holds it so):
////  get_real's or get_imag's result is a column of n vars holding that part's operation, read in place, as a part of
////  stock's element std::complex<var_value<double>>(re_i, im_i) IS its source's element; nothing made)
//// (a column of vars' own operation, for a column of complex vars held as its two parts (to_complex): the operation a
////  held column holds, or one identity operation over any other column (held_operation_handle_of,
////  operations_piece_03.hpp :6, after bind, as element_of_a_held_vector binds), marked shared as it gains a reader;
////  0 when the column does not bind)
template <typename V>
inline std::uintptr_t operation_of_a_column_of_vars(const V& v) {

      namespace ac = ::nico::auto_chunking;
      ac::operand source;
      if (!ac::bind(source, v)) return 0;
      const std::uintptr_t number = ac::held_operation_handle_of(source, static_cast<long>(v.size()));
      ac::operation_is_shared(number);
      return number;

}
template <typename R>
inline R part_of_a_complex_column_held_as_its_two_parts(const std::uintptr_t part,
                                                        const long n) {

      R result;
      ::nico::auto_chunking::operation_is_shared(part);
      ::nico::auto_chunking::storage_of(result).nico_hold(part, n);
      return result;

}

}  // namespace chunked_functions
}  // namespace nico
