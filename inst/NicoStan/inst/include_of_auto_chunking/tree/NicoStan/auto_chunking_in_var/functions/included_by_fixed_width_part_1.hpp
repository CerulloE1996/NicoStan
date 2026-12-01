#pragma once
//// The bodies of the functions of the fixed-width part 1 that run chunk by chunk, each in its own file, included after
//// the engine (the last includes of operations.hpp).
#include <NicoStan/auto_chunking_in_var/functions/fill.hpp>
#include <NicoStan/auto_chunking_in_var/functions/rep_row_vector.hpp>
#include <NicoStan/auto_chunking_in_var/functions/rep_matrix_var_vec.hpp>
#include <NicoStan/auto_chunking_in_var/functions/from_var_value.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_of_var_value_matrices.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elt_multiply.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elt_divide.hpp>
#include <NicoStan/auto_chunking_in_var/functions/fma.hpp>
//// (kept as comments, 25 Nov: the dense functions' files, held by the coordinator until their design trace,
////  /tmp/chat_d_task1/stan_functions/design_traces_of_part_1.md, passes review; no rev file calls them)
// #include <NicoStan/auto_chunking_in_var/functions/square_matrix_of_vars_run_by_columns.hpp>
// #include <NicoStan/auto_chunking_in_var/functions/eigenvalues_sym_by_columns.hpp>
// #include <NicoStan/auto_chunking_in_var/functions/eigenvectors_sym_by_columns.hpp>
// #include <NicoStan/auto_chunking_in_var/functions/eigendecompose_sym_by_columns.hpp>
// #include <NicoStan/auto_chunking_in_var/functions/inverse_by_columns.hpp>
