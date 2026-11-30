#pragma once
//// The chunked files of agent 019 of the one worker (batch_019: gumbel_lpdf .. lkj_corr_lpdf). gumbel_lpdf,
//// inv_chi_square_lpdf and inv_gamma_lpdf are already included by included_by_agent_2.hpp /
//// included_by_agent_2_of_autochunking_2.hpp / included_by_agent_3.hpp (each file is #pragma once, so one more include
//// is harmless and keeps this list complete).
#include <NicoStan/auto_chunking_in_var/functions/gumbel_lpdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/hypergeometric_lpmf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inv_chi_square_lpdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inv_gamma_lpdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/lkj_corr_cholesky_lpdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inv_wishart_cholesky_lpdf.hpp>
