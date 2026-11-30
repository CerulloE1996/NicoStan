#pragma once
//// to_vector(x), chunk by chunk: Stan's own maths of stan/math/prim/fun/to_vector.hpp (res_map = matrix over the
//// matrix's shape, or Matrix::Map(vec.data(), vec.size()): element k of the result is element k of x in column-major
//// order), copy_by_chunks of functions/rearrangement_run_by_chunks.hpp. (rev/fun/to_vector.hpp's var_value overload is a
//// vari_view over the same values and adjoints, nothing made, and is left as Stan has it.)
#include <NicoStan/auto_chunking_in_var/functions/rearrangement_run_by_chunks.hpp>
