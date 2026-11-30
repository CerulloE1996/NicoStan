#pragma once
//// (agent 087, 25 Nov: the chunked files of gp_dot_prod_cov, gp_exp_quad_cov (its prim forms added),
////  gp_exponential_cov, tcrossprod (prim and rev, added to functions/multiply.hpp) and to_array_2d (added to
////  functions/to_array_1d.hpp); sub_col and sub_row already have functions/sub_col.hpp and functions/sub_row.hpp)
#include <NicoStan/auto_chunking_in_var/functions/gp_dot_prod_cov.hpp>
#include <NicoStan/auto_chunking_in_var/functions/gp_exponential_cov.hpp>
#include <NicoStan/auto_chunking_in_var/functions/gp_exp_quad_cov.hpp>
#include <NicoStan/auto_chunking_in_var/functions/multiply.hpp>
#include <NicoStan/auto_chunking_in_var/functions/tcrossprod.hpp>
#include <NicoStan/auto_chunking_in_var/functions/gp_matern32_cov.hpp>
#include <NicoStan/auto_chunking_in_var/functions/gp_matern52_cov.hpp>
#include <NicoStan/auto_chunking_in_var/functions/gp_periodic_cov.hpp>
#include <NicoStan/auto_chunking_in_var/functions/to_array_1d.hpp>
#include <NicoStan/auto_chunking_in_var/functions/to_array_2d.hpp>
#include <NicoStan/auto_chunking_in_var/functions/sub_col.hpp>
#include <NicoStan/auto_chunking_in_var/functions/sub_row.hpp>
