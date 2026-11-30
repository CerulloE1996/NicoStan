#pragma once
//// Agent 027 of the one worker (Autochunking #2), 25 Nov 2026. Its functions bessel_first_kind, bessel_second_kind,
//// beta and binary_log_loss already had their chunked files (functions/NAME.hpp, run by
//// functions/elementwise_function_of_a_pair_run_by_chunks.hpp), and those are already included once by
//// functions/included_by_agent_12.hpp lines 3-6, so no include line is repeated here (one place for each include).
//// Agent 027 fixed their wirings in stan/math/prim/fun/: the stop of Stan's whole body
//// (stop_if_stans_whole_body_would_run) after the pair route, and its include. autocovariance has nothing to chunk
//// (double only, called by stan/mcmc/chains.hpp:199 on the draws, never on the tape).
