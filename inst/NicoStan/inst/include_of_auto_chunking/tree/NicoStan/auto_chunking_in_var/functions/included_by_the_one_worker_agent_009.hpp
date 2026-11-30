#pragma once
//// (agent 009 of the one worker, batch_009: the chunked files of cholesky_corr_constrain, cholesky_factor_constrain,
////  corr_constrain (fixed in place), cholesky_factor_free and corr_free (written); cholesky_corr_free has nothing to
////  chunk: stock prim/constraint/cholesky_corr_free.hpp:27 keeps sum_sqs in a double, so it never takes vars)
#include <NicoStan/auto_chunking_in_var/functions/cholesky_corr_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/cholesky_factor_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/corr_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/cholesky_factor_free.hpp>
#include <NicoStan/auto_chunking_in_var/functions/corr_free.hpp>
