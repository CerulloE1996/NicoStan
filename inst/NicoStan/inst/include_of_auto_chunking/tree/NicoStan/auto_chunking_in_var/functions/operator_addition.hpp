#pragma once
//// add of a pair (a column of vars and a column, or a column and one number / one var), chunk by chunk (agent 056 of
//// the one worker, 25 Nov 2026): Stan's own maths of stan/math/rev/core/operator_addition.hpp (the value a + b, a
//// partial of 1 for each operand; struct and call in functions/operator_addition_declared.hpp), run by
//// functions/elementwise_function_of_a_pair_run_by_chunks.hpp: one node; values and adjoints in the store of the
//// evaluation made once; the reverse adds row by row, a then b, as stock's add(VarMat1, VarMat2) does.
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/operator_addition_declared.hpp>
