#pragma once
//// (what stan/math/rev/fun/rep_row_vector.hpp reads to run itself chunk by chunk; defined in functions/rep_row_vector.hpp)
namespace nico {
namespace chunked_functions {

template <typename M>
stan::math::var_value<M> rep_of_a_var_by_chunks(const stan::math::var& x,
                                                const long rows,
                                                const long cols);

}  // namespace chunked_functions
}  // namespace nico
