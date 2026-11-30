#pragma once
//// (what stan/math/rev/fun/fft.hpp reads to run fft and inv_fft chunk by chunk; defined in functions/fft.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <bool inverse, typename V>
stan::plain_type_t<V> fft_by_chunks(const V& x);

template <bool inverse, typename M>
stan::plain_type_t<M> fft2_by_chunks(const M& x);

}  // namespace chunked_functions
}  // namespace nico
