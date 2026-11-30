#pragma once
//// The files of agent 034 of the one worker (Autochunking #2), 25 Nov: eigenvectors_sym of a K x K matrix of vars
//// (rev/fun/eigenvectors_sym.hpp calls eigenvectors_sym_by_chunks); elt_divide, elt_multiply and erf are already
//// included by included_by_fixed_width_part_1.hpp:7-8 and included_by_agent_9.hpp:15 (one file of each thing).
#include <NicoStan/auto_chunking_in_var/functions/square_matrix_of_vars_run_by_columns.hpp>
#include <NicoStan/auto_chunking_in_var/functions/eigenvectors_sym_by_columns.hpp>
//// (elt_multiply and elt_divide of two plain columns: the pair route's definition, which runs the structs of
////  functions/elt_multiply_declared.hpp and elt_divide_declared.hpp)
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
