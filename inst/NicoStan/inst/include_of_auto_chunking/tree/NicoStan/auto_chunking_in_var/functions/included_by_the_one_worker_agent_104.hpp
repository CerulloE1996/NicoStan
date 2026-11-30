#pragma once
//// The chunked files of agent 104 of the one worker (25 Nov): multi_student_t_rng (its draws in the storage made once,
//// with draws_of_an_rng_in_storage_made_once.hpp's eigen_columns_of_draws_in_storage_made_once for an array of
//// locations) and rev/fun hypergeometric_pFq (Stan's own value and grad_pFq partials, chunk by chunk).
#include <NicoStan/auto_chunking_in_var/functions/multi_student_t_rng.hpp>
#include <NicoStan/auto_chunking_in_var/functions/hypergeometric_pFq.hpp>
