#pragma once
//// The functions put on the one route by fixed_width_part_3 (25 Nov, the files whose old route had a fixed width of
//// 32): declared here, included by each function's own rev/fun file after Stan's includes, beside the shared
//// declarations; each defined in functions/<name>.hpp, all of them included after the engine by
//// functions/included_by_fixed_width_part_3.hpp.
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <stdexcept>

namespace nico {
namespace chunked_functions {

//// (withdrawn 25 Nov: sum is owned by Autochunking #3, which writes its chunked route; this chat writes no route for
////  it, so the declaration and functions/sum.hpp are kept only as comments)
// template <typename T_v>
// stan::math::var sum_by_chunks(const T_v& v);

//// (trace of a plain matrix of vars, its diagonal read chunk by chunk: functions/trace.hpp)
template <typename T_m>
stan::math::var trace_by_chunks(const T_m& m);

//// (no fallback, his rules B03 / G04: an overload that has no chunked route yet stops with the error naming it when its
////  input is bigger than min(50, chunk_size) elements in an evaluation run by chunks; at or below that size, or outside
////  a chunked evaluation, Stan's own body runs)
inline void stop_when_it_cannot_run_by_chunks_yet(const char* message,
                                                  const long elements) {

      //// (cut NT2 c: the size test itself, as stop_if_stans_whole_body_would_run's: runs_by_chunks also sends a few rows by
      ////  chunks by their bytes, which is a route, never a reason to stop)
      namespace ac = ::nico::auto_chunking;
      if (ac::bigger_than_min_of_50_and_chunk_size(elements) && ac::evaluation_runs() && !ac::inside_a_chunk()) {
            throw std::domain_error(message);
      }

}

}  // namespace chunked_functions
}  // namespace nico
