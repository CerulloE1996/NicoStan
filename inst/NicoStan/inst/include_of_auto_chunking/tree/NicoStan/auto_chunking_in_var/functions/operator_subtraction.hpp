#pragma once
//// subtract (operator-) of a pair (a column and a column, or a column and one number / one var), chunk by chunk.
//// The name's maths (struct operator_subtraction_run_by_chunks, Stan's own scalar maths of
//// stan/math/rev/core/operator_subtraction.hpp) is defined in full in functions/operator_subtraction_declared.hpp, so
//// it is complete wherever the wiring is reached; this file brings in the pair route's definition that runs it,
//// functions/elementwise_function_of_a_pair_run_by_chunks.hpp, the one design of every vectorised binary function
//// (as functions/fdim.hpp).
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/operator_subtraction_declared.hpp>
//// (and the var_value pair route that runs the var_value overloads of rev/core/operator_subtraction.hpp; agent 085)
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
