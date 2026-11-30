#pragma once
//// (what stan/math/prim/fun/append_array.hpp reads to run itself by chunks; defined in
////  functions/append_array_by_chunks.hpp, included after the engine through functions/included_by_W_ROUTES.hpp)
#include <stan/math/prim/meta.hpp>

namespace nico {
namespace chunked_functions {

//// (two std::vectors of numbers or vars, at least one of vars, of min(50, chunk_size) or more elements together,
////  each read by chunks)
template <typename X, typename Y>
inline bool append_array_runs_by_chunks(const X& x,
                                        const Y& y);
//// (Stan's own append_array of prim/fun/append_array.hpp through the one gather route, chunk by chunk, into the
////  caller's result by reference)
template <typename R, typename X, typename Y>
inline void append_array_by_chunks(R& result,
                                   const X& x,
                                   const Y& y);

}  // namespace chunked_functions
}  // namespace nico
