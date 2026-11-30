#pragma once
//// The chunked files the rev wiring of agent 033 calls (stan/math/rev/fun/eigenvalues_sym.hpp and
//// eigendecompose_sym.hpp): the existing dense files of fixed-width part 1, reused, never copied.
#include <NicoStan/auto_chunking_in_var/functions/square_matrix_of_vars_run_by_columns.hpp>
#include <NicoStan/auto_chunking_in_var/functions/eigenvalues_sym_by_columns.hpp>
#include <NicoStan/auto_chunking_in_var/functions/eigendecompose_sym_by_columns.hpp>
//// (rev/fun/eigendecompose_sym.hpp's held-matrix branch calls eigenvectors_sym, whose wiring calls
////  eigenvectors_sym_by_chunks: its definition, reused)
#include <NicoStan/auto_chunking_in_var/functions/eigenvectors_sym_by_columns.hpp>
//// (written by agent 033)
#include <NicoStan/auto_chunking_in_var/functions/divide_columns.hpp>
