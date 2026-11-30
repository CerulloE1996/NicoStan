#pragma once
//// Declarations only (defined in functions/real_and_imaginary_parts_of_an_array_of_complex_vars.hpp, included through
//// functions/included_by_the_one_worker_agent_086.hpp): get_real and get_imag of a std::vector of complex vars run by
//// chunks, read by stan/math/prim/fun/get_real.hpp and get_imag.hpp.
#include <cstdint>

namespace nico {
namespace chunked_functions {

template <typename V>
inline std::uintptr_t operation_of_a_column_of_vars(const V& v);
template <typename R, typename T>
inline R get_real_by_chunks(const T& z);
template <typename R, typename T>
inline R get_imag_by_chunks(const T& z);
template <typename R>
inline R part_of_a_complex_column_held_as_its_two_parts(const std::uintptr_t part,
                                                        const long n);

}  // namespace chunked_functions
}  // namespace nico
