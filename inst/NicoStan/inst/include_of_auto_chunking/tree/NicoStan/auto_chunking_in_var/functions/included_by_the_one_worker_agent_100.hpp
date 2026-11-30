#pragma once
//// The functions/ files of agent 100 of the one worker (Autochunking #2), 25 Nov: erf, tanh, tgamma, inv_cloglog,
//// inv_erfc, inv (their structs, read by the column route of each prim/fun wiring and by the var_value matrix route
//// of each rev/fun wiring), elt_divide and elt_multiply (their var_value matrix routes; their pair structs are in
//// elt_divide_declared.hpp / elt_multiply_declared.hpp). Each is #pragma once, so a file another list also includes
//// does no harm. #2 adds this one file to operations.hpp.
#include <NicoStan/auto_chunking_in_var/functions/erf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/tanh.hpp>
#include <NicoStan/auto_chunking_in_var/functions/tgamma.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inv_cloglog.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inv_erfc.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inv.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elt_divide_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elt_divide.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elt_multiply_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elt_multiply.hpp>
