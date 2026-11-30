#pragma once
//// (agent 103 of the one worker: the chunked files of lkj_corr_lpdf, lkj_cov_lpdf, multi_gp_cholesky_lpdf,
////  multi_gp_lpdf, inv_wishart_lpdf and matrix_normal_prec_lpdf; lkj_corr_lpdf.hpp also holds the pieces the six share)
#include <NicoStan/auto_chunking_in_var/functions/lkj_corr_lpdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/lkj_cov_lpdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/multi_gp_cholesky_lpdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/multi_gp_lpdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inv_wishart_lpdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/matrix_normal_prec_lpdf.hpp>
//// (cut GD1: gaussian_dlm_obs_lpdf with V a column, on the pieces of lkj_corr_lpdf.hpp)
#include <NicoStan/auto_chunking_in_var/functions/gaussian_dlm_obs_lpdf.hpp>
