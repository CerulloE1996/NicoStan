#pragma once
//// Agent 000 of the one worker (Autochunking #2), 25 Nov 2026. Its 8 functions (bernoulli_cdf, bernoulli_lccdf,
//// bernoulli_lcdf, beta_binomial_cdf, beta_binomial_lccdf, beta_binomial_lcdf, beta_cdf, beta_lccdf) already had their
//// chunked files, and those are already included once by functions/included_by_agent_5.hpp lines 3-9 and 11, so no
//// include line is repeated here (one place for each include). Agent 000 fixed their wirings in stan/math/prim/prob/:
//// the stop of Stan's whole body (stop_if_stans_whole_body_would_run) and its include.
