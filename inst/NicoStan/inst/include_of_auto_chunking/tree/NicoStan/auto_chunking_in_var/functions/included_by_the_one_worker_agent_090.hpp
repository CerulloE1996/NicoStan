#pragma once
//// (agent 090, 25 Nov: log_determinant_ldlt, log_determinant_spd, matrix_power run by chunks; matrix_exp_2x2 has
////  nothing to chunk (4 elements); matrix_exp_pade, prim matrix_exp_multiply and prim matrix_power stop by name;
////  rev matrix_exp_multiply runs Stan's two calls with their own wirings)
#include <NicoStan/auto_chunking_in_var/functions/log_determinant_spd.hpp>
#include <NicoStan/auto_chunking_in_var/functions/log_determinant_ldlt.hpp>
#include <NicoStan/auto_chunking_in_var/functions/matrix_power.hpp>
