#pragma once
//// to_row_vector(x), chunk by chunk: Stan's own maths of stan/math/prim/fun/to_row_vector.hpp (res_map = matrix over
//// the matrix's shape, or Matrix::Map(vec.data(), vec.size()): element k of the result is element k of x in
//// column-major order), copy_by_chunks of functions/rearrangement_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/rearrangement_run_by_chunks.hpp>
