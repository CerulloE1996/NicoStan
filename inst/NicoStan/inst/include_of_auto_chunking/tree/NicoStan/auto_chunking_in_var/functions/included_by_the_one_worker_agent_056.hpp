#pragma once
//// Agent 056 of the one worker (Autochunking #2), 25 Nov 2026: one_hot_int_array, one_hot_row_vector, one_hot_vector,
//// ones_array, operator_addition (add of a pair of columns). ones_int_array already fills storage made once
//// (integers_repeated); ones_vector and ones_row_vector return Stan's own lazy Constant(K, 1), which makes nothing.
#include <NicoStan/auto_chunking_in_var/functions/one_hot_int_array.hpp>
#include <NicoStan/auto_chunking_in_var/functions/one_hot_row_vector.hpp>
#include <NicoStan/auto_chunking_in_var/functions/one_hot_vector.hpp>
#include <NicoStan/auto_chunking_in_var/functions/ones_array.hpp>
#include <NicoStan/auto_chunking_in_var/functions/operator_addition.hpp>
