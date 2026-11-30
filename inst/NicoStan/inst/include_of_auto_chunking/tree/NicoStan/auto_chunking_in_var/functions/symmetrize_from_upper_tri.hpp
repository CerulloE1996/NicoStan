#pragma once
//// symmetrize_from_upper_tri(m), chunk by chunk: Stan's own maths of stan/math/prim/fun/symmetrize_from_upper_tri.hpp
//// (m.template selfadjointView<Eigen::Upper>()), the index map of functions/symmetrize_from_lower_tri.hpp with
//// Lower = false, run by functions/rearrangement_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/symmetrize_from_lower_tri.hpp>
