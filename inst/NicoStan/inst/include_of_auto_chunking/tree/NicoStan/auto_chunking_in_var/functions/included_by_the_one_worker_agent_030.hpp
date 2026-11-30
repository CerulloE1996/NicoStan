#pragma once
//// Agent 030 of the one worker (Autochunking #2), 25 Nov 2026. Its chunked files already exist and are already
//// included once, so no include line is repeated here (one place for each include):
////   functions/cosh.hpp                       functions/included_by_agent_9.hpp:13
////   functions/cov_matrix_constrain_lkj.hpp   functions/included_by_agent_15.hpp:8
//// Agent 030 wired, in stan/math/: rev/fun/cosh.hpp (the var_value matrix route, functions/
//// elementwise_function_run_by_chunks.hpp's var_matrix_elementwise_by_chunks with cosh_run_by_chunks, then the stop),
//// prim/fun/cosh.hpp (the stop where no chunked route took the call), prim/constraint/cov_matrix_constrain_lkj.hpp
//// (its two plain overloads: the chunked route, then the stop), and the stop of Stan's whole body in
//// prim/constraint/cov_matrix_free_lkj.hpp, prim/fun/csr_extract.hpp and prim/fun/csr_extract_u.hpp.
